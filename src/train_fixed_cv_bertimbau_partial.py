"""Train the last BERTimbau encoder layer on fixed artist-group folds."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import Counter
from pathlib import Path

from .config import (
    DEFAULT_RANDOM_STATE,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    PREDICTIONS_DIR,
    UFMG_BENCHMARK_DATA,
    UFMG_BENCHMARK_MANIFEST,
)
from .evaluate import compute_metrics, save_confusion_matrix
from .io_utils import require_package, safe_slug, write_json
from .neural_models import resolve_device, save_training_history
from .train_bertimbau import autocast_context, configure_trainable_layers, resolve_fp16
from .train_fixed_cv_baselines import (
    file_sha256,
    fold_metric_summary,
    fold_partitions,
    load_fixed_benchmark,
    validate_fixed_benchmark,
    write_csv,
)
from .train_fixed_cv_bertimbau import (
    DEFAULT_MODEL_NAME,
    assert_fresh_experiment,
    directory_size,
    environment_report,
    evaluate_end_to_end,
    sequence_sha256,
)
from .train_fixed_cv_neural import balanced_class_weights, set_random_seed


CONFIGURATION_NAME = "bertimbau_partial_one_layer"


def load_trainable_model(
    model_name: str,
    revision: str,
    labels: list[str],
    device,
    *,
    trainable_encoder_layers: int,
    gradient_checkpointing: bool,
):
    transformers = require_package("transformers")
    label_to_id = {label: index for index, label in enumerate(labels)}
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_name, revision=revision, do_lower_case=False
    )
    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        model_name,
        revision=revision,
        num_labels=len(labels),
        id2label={index: label for label, index in label_to_id.items()},
        label2id=label_to_id,
        ignore_mismatched_sizes=True,
    )
    counts = configure_trainable_layers(model, trainable_encoder_layers)
    layers = model.base_model.encoder.layer
    if trainable_encoder_layers == -1:
        if not all(p.requires_grad for p in model.base_model.parameters()):
            raise RuntimeError("Full fine-tuning left frozen encoder parameters")
    else:
        if not all(
            p.requires_grad
            for layer in layers[-trainable_encoder_layers:]
            for p in layer.parameters()
        ):
            raise RuntimeError("A selected encoder layer is not trainable")
        frozen_layers = layers[:-trainable_encoder_layers]
        if any(p.requires_grad for layer in frozen_layers for p in layer.parameters()):
            raise RuntimeError("A lower encoder layer is trainable")
        if any(p.requires_grad for p in model.base_model.embeddings.parameters()):
            raise RuntimeError("Encoder embeddings are trainable")
    if gradient_checkpointing:
        if not hasattr(model, "gradient_checkpointing_enable"):
            raise RuntimeError("Model does not support gradient checkpointing")
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False
    resolved_revision = getattr(model.config, "_commit_hash", None)
    if revision != "main" and resolved_revision != revision:
        raise RuntimeError(
            f"Loaded revision {resolved_revision!r} differs from {revision!r}"
        )
    return tokenizer, model.to(device), {
        "base_model": model_name,
        "base_model_revision": resolved_revision,
        "transformers_version": transformers.__version__,
        "trainable_encoder_layers": trainable_encoder_layers,
        "gradient_checkpointing": gradient_checkpointing,
        **counts,
    }


def load_partial_model(model_name: str, revision: str, labels: list[str], device):
    return load_trainable_model(
        model_name,
        revision,
        labels,
        device,
        trainable_encoder_layers=1,
        gradient_checkpointing=False,
    )


def trainable_state_on_cpu(model):
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def restore_trainable_state(model, state) -> None:
    names = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    if set(state) != names:
        raise RuntimeError("Checkpoint does not match trainable parameters")
    for name, parameter in model.named_parameters():
        if name in state:
            parameter.data.copy_(state[name].to(parameter.device))


def run_experiment(
    data_path: Path,
    manifest_path: Path,
    *,
    experiment_name: str,
    fold_indices: list[int],
    n_splits: int,
    random_state: int,
    device_name: str,
    model_name: str = DEFAULT_MODEL_NAME,
    model_revision: str = "94d69c95f98f7d5b2a8700c420230ae10def0baa",
    configuration_name: str = CONFIGURATION_NAME,
    trainable_encoder_layers: int = 1,
    gradient_checkpointing: bool = False,
    optimizer_foreach: bool | None = None,
    mixed_precision: str = "fp16",
    max_len: int = 128,
    batch_size: int = 8,
    gradient_accumulation_steps: int = 2,
    epochs: int = 5,
    learning_rate: float = 2e-5,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.1,
    gradient_clip: float = 1.0,
    patience: int = 2,
    class_weighting: str = "balanced",
    resume: bool = False,
    models_base: Path = MODELS_DIR,
    metrics_base: Path = METRICS_DIR,
    predictions_base: Path = PREDICTIONS_DIR,
    figures_base: Path = FIGURES_DIR,
) -> dict[str, object]:
    if not fold_indices or set(fold_indices).difference(range(n_splits)):
        raise ValueError("Fold indices must be within the frozen manifest")
    if class_weighting not in {"none", "balanced"}:
        raise ValueError("Unsupported class weighting")
    if trainable_encoder_layers == 0 or trainable_encoder_layers < -1:
        raise ValueError("Trainable encoder layers must be -1 or a positive integer")
    if min(max_len, batch_size, gradient_accumulation_steps, epochs, patience) < 1:
        raise ValueError("Lengths, batch sizes, epochs and patience must be positive")
    if learning_rate <= 0 or gradient_clip <= 0 or not 0 <= warmup_ratio < 1:
        raise ValueError("Invalid optimizer configuration")
    fold_indices = sorted(set(fold_indices))
    experiment_slug = safe_slug(experiment_name)
    model_root = models_base / "fixed_cv_bertimbau" / experiment_slug
    metrics_root = metrics_base / "fixed_cv_bertimbau" / experiment_slug
    predictions_root = predictions_base / "fixed_cv_bertimbau" / experiment_slug
    figures_root = figures_base / "fixed_cv_bertimbau" / experiment_slug
    if not resume:
        assert_fresh_experiment([model_root, metrics_root, predictions_root, figures_root])

    data, manifest = load_fixed_benchmark(data_path, manifest_path)
    audit = validate_fixed_benchmark(data, manifest, n_splits)
    development = data[data["split"] == "development"]
    labels = sorted(development["genre"].astype(str).unique())
    label_to_id = {label: index for index, label in enumerate(labels)}
    configuration = {
        "experiment_name": experiment_name,
        "configuration": configuration_name,
        "model_name": model_name,
        "model_revision": model_revision,
        "trainable_encoder_layers": trainable_encoder_layers,
        "gradient_checkpointing": gradient_checkpointing,
        "optimizer_foreach": optimizer_foreach,
        "n_splits": n_splits,
        "fold_indices": fold_indices,
        "random_state": random_state,
        "device_requested": device_name,
        "mixed_precision": mixed_precision,
        "max_len": max_len,
        "batch_size": batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "effective_batch_size": batch_size * gradient_accumulation_steps,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "warmup_ratio": warmup_ratio,
        "gradient_clip": gradient_clip,
        "patience": patience,
        "class_weighting": class_weighting,
    }
    data_report = {
        "path": str(data_path),
        "sha256": file_sha256(data_path),
        "manifest_path": str(manifest_path),
        "manifest_sha256": file_sha256(manifest_path),
        "audit": audit,
    }
    methodology = {
        "input_columns": ["lyrics"],
        "target_column": "genre",
        "control_columns_not_used_as_features": [
            "lyric_id", "group_id", "split", "artist_fold", "song_fold"
        ],
        "validation_protocol": "frozen artist-group folds",
        "encoder_training": (
            "all encoder layers and classifier"
            if trainable_encoder_layers == -1
            else f"last {trainable_encoder_layers} encoder layer(s) and classifier"
        ),
        "class_weights_fit_scope": "training partition of each fold only",
        "epoch_selection": "validation macro F1",
        "test_evaluated": False,
        "probability_output": "softmax probabilities from the selected epoch",
    }
    torch = require_package("torch")
    transformers = require_package("transformers")
    device = resolve_device(device_name)
    use_fp16 = resolve_fp16(mixed_precision, device.type)
    started = time.perf_counter()
    metadata_path = model_root / "experiment_metadata.json"
    metadata = {
        "configuration": configuration, "data": data_report, "methodology": methodology
    }
    if resume:
        if not metadata_path.exists():
            raise FileNotFoundError("No experiment metadata to resume")
        saved_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if saved_metadata != metadata:
            raise ValueError("Experiment configuration or benchmark changed")
    else:
        model_root.mkdir(parents=True)
        write_json(metadata_path, metadata)

    fold_metrics = []
    prediction_rows = []
    model_metadata_path = model_root / "model_metadata.json"
    model_metadata = (
        json.loads(model_metadata_path.read_text(encoding="utf-8"))
        if model_metadata_path.exists() else None
    )
    for fold, train, validation in fold_partitions(data, "artist", n_splits):
        if fold not in fold_indices:
            continue
        checkpoint_dir = model_root / configuration_name / f"fold_{fold}"
        checkpoint_path = checkpoint_dir / "trainable_state.pt"
        fold_metrics_path = metrics_root / configuration_name / f"fold_{fold}.json"
        fold_predictions_path = (
            predictions_root / configuration_name / f"fold_{fold}.csv"
        )
        if resume and all(path.exists() for path in (
            checkpoint_path, fold_metrics_path, fold_predictions_path
        )):
            metrics = json.loads(fold_metrics_path.read_text(encoding="utf-8"))
            with fold_predictions_path.open(encoding="utf-8", newline="") as source:
                rows = list(csv.DictReader(source))
            expected_fold_ids = set(validation["lyric_id"].astype(str))
            if (
                metrics.get("fold") != fold
                or metrics.get("group_overlap") != 0
                or len(rows) != len(expected_fold_ids)
                or {row["lyric_id"] for row in rows} != expected_fold_ids
            ):
                raise ValueError(f"Saved fold {fold} does not match the manifest")
            fold_metrics.append(metrics)
            prediction_rows.extend(rows)
            print(f"{configuration_name} fold {fold}: resumed", flush=True)
            continue
        fold_started = time.perf_counter()
        set_random_seed(random_state)
        if (
            configuration_name == CONFIGURATION_NAME
            and trainable_encoder_layers == 1
            and not gradient_checkpointing
        ):
            tokenizer, model, model_metadata = load_partial_model(
                model_name, model_revision, labels, device
            )
        else:
            tokenizer, model, model_metadata = load_trainable_model(
                model_name,
                model_revision,
                labels,
                device,
                trainable_encoder_layers=trainable_encoder_layers,
                gradient_checkpointing=gradient_checkpointing,
            )
        write_json(model_metadata_path, model_metadata)
        if fold == fold_indices[0]:
            tokenizer.save_pretrained(model_root / "tokenizer")
            model.config.save_pretrained(model_root / "base_config")
            write_json(model_root / "labels.json", {
                "labels": labels, "label_to_id": label_to_id
            })
        train_encoded = tokenizer(
            train["lyrics"].tolist(), truncation=True, padding="max_length",
            max_length=max_len, return_tensors="pt"
        )
        valid_encoded = tokenizer(
            validation["lyrics"].tolist(), truncation=True, padding="max_length",
            max_length=max_len, return_tensors="pt"
        )
        train_targets = torch.tensor(
            [label_to_id[str(label)] for label in train["genre"]], dtype=torch.long
        )
        valid_targets = torch.tensor(
            [label_to_id[str(label)] for label in validation["genre"]], dtype=torch.long
        )
        train_generator = torch.Generator().manual_seed(random_state)
        train_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(
                train_encoded["input_ids"], train_encoded["attention_mask"], train_targets
            ),
            batch_size=batch_size, shuffle=True, generator=train_generator, num_workers=0
        )
        valid_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(
                valid_encoded["input_ids"], valid_encoded["attention_mask"], valid_targets
            ),
            batch_size=batch_size, shuffle=False, num_workers=0
        )
        class_weight_values = (
            balanced_class_weights(train_targets.numpy(), len(labels))
            if class_weighting == "balanced" else None
        )
        loss_weights = (
            torch.tensor(class_weight_values, dtype=torch.float32, device=device)
            if class_weight_values is not None else None
        )
        criterion = torch.nn.CrossEntropyLoss(weight=loss_weights)
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer_options = {
            "lr": learning_rate,
            "weight_decay": weight_decay,
        }
        if optimizer_foreach is not None:
            optimizer_options["foreach"] = optimizer_foreach
        optimizer = torch.optim.AdamW(trainable, **optimizer_options)
        updates_per_epoch = math.ceil(len(train_loader) / gradient_accumulation_steps)
        warmup_steps = int(updates_per_epoch * epochs * warmup_ratio)
        scheduler = transformers.get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=updates_per_epoch * epochs,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
        history = []
        best_f1 = float("-inf")
        best_epoch = 0
        best_state = None
        epochs_without_improvement = 0
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        training_started = time.perf_counter()
        for epoch in range(1, epochs + 1):
            model.train()
            optimizer.zero_grad()
            loss_total = 0.0
            correct = 0
            for step, (ids, mask, targets) in enumerate(train_loader, start=1):
                targets = targets.to(device)
                with autocast_context(torch, device, use_fp16):
                    logits = model(
                        input_ids=ids.to(device), attention_mask=mask.to(device)
                    ).logits
                    batch_loss = criterion(logits.float(), targets)
                window_size = min(
                    gradient_accumulation_steps,
                    len(train_loader) - ((step - 1) // gradient_accumulation_steps)
                    * gradient_accumulation_steps,
                )
                scaler.scale(batch_loss / window_size).backward()
                if step % gradient_accumulation_steps == 0 or step == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable, gradient_clip)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad()
                loss_total += float(batch_loss.item()) * len(targets)
                correct += int((logits.argmax(dim=1) == targets).sum().item())
            valid_loss, true_ids, predicted_ids, _ = evaluate_end_to_end(
                model, valid_loader, criterion, device, use_fp16=use_fp16
            )
            valid_metrics = compute_metrics(
                [labels[index] for index in true_ids],
                [labels[index] for index in predicted_ids],
            )
            row = {
                "epoch": epoch,
                "train_loss": loss_total / len(train),
                "train_accuracy": correct / len(train),
                "valid_loss": valid_loss,
                "valid_accuracy": valid_metrics["accuracy"],
                "valid_f1_macro": valid_metrics["f1_macro"],
            }
            history.append(row)
            print(
                f"{configuration_name} fold {fold} epoch {epoch:02d}/{epochs}: "
                f"loss={row['train_loss']:.4f} valid_f1={row['valid_f1_macro']:.4f}",
                flush=True,
            )
            if row["valid_f1_macro"] > best_f1:
                best_f1 = row["valid_f1_macro"]
                best_epoch = epoch
                best_state = trainable_state_on_cpu(model)
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    break
        training_seconds = time.perf_counter() - training_started
        if best_state is None:
            raise RuntimeError("No checkpoint selected")
        restore_trainable_state(model, best_state)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        inference_started = time.perf_counter()
        valid_loss, true_ids, predicted_ids, probabilities = evaluate_end_to_end(
            model, valid_loader, criterion, device, use_fp16=use_fp16
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        inference_seconds = time.perf_counter() - inference_started
        y_true = [labels[index] for index in true_ids]
        y_pred = [labels[index] for index in predicted_ids]
        metrics = compute_metrics(y_true, y_pred)
        checkpoint_dir.mkdir(parents=True)
        torch.save({
            "trainable_state_dict": best_state,
            "configuration": configuration,
            "base_model_revision": model_metadata["base_model_revision"],
            "labels": labels,
            "fold": fold,
            "best_epoch": best_epoch,
            "benchmark_sha256": data_report["sha256"],
            "manifest_sha256": data_report["manifest_sha256"],
        }, checkpoint_path)
        metrics.update({
            "configuration": configuration_name,
            "fold": fold,
            "fold_column": "artist_fold",
            "random_state": random_state,
            "device": str(device),
            "mixed_precision": mixed_precision,
            "train_size": len(train),
            "validation_size": len(validation),
            "train_groups": int(train["group_id"].nunique()),
            "validation_groups": int(validation["group_id"].nunique()),
            "group_overlap": len(set(train["group_id"]) & set(validation["group_id"])),
            "epochs_requested": epochs,
            "epochs_trained": len(history),
            "best_epoch": best_epoch,
            "monitor": "valid_f1_macro",
            "best_monitor_value": best_f1,
            "selected_validation_loss": valid_loss,
            "class_weighting": class_weighting,
            "class_weights": (
                {label: float(class_weight_values[index]) for index, label in enumerate(labels)}
                if class_weight_values is not None else None
            ),
            "batch_size": batch_size,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "gradient_checkpointing": gradient_checkpointing,
            "optimizer_foreach": optimizer_foreach,
            "warmup_steps": warmup_steps,
            "history": history,
            "training_seconds": training_seconds,
            "inference_seconds": inference_seconds,
            "inference_seconds_per_sample": inference_seconds / len(validation),
            "fold_seconds": time.perf_counter() - fold_started,
            "peak_cuda_memory_allocated_bytes": (
                int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
            ),
            "peak_cuda_memory_reserved_bytes": (
                int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None
            ),
            "total_parameters": model_metadata["total_parameters"],
            "trainable_parameters": model_metadata["trainable_parameters"],
            "prediction_distribution": dict(Counter(y_pred)),
            "checkpoint_path": str(checkpoint_path),
            "artifact_size_bytes": checkpoint_path.stat().st_size,
            "test_evaluated": False,
        })
        fold_metrics.append(metrics)
        write_json(fold_metrics_path, metrics)
        save_training_history(
            history,
            figures_root / configuration_name / f"training_history_fold_{fold}.png",
            title=f"{configuration_name} - fold {fold}",
        )
        columns = [f"probability_{safe_slug(label)}" for label in labels]
        for index, (_, row) in enumerate(validation.iterrows()):
            prediction_row = {
                "lyric_id": str(row["lyric_id"]),
                "group_id": str(row["group_id"]),
                "genre": y_true[index],
                "prediction": y_pred[index],
                "fold": fold,
                "protocol": "artist",
                "configuration": configuration_name,
            }
            prediction_row.update({
                column: probabilities[index][class_index]
                for class_index, column in enumerate(columns)
            })
            prediction_rows.append(prediction_row)
        fold_prediction_rows = prediction_rows[-len(validation):]
        write_csv(fold_predictions_path, fold_prediction_rows, list(fold_prediction_rows[0]))
        del model, optimizer, scheduler, scaler
        if device.type == "cuda":
            torch.cuda.empty_cache()

    expected_ids = set(development.loc[
        development["artist_fold"].isin(fold_indices), "lyric_id"
    ].astype(str))
    predicted_ids = [str(row["lyric_id"]) for row in prediction_rows]
    if len(predicted_ids) != len(expected_ids) or set(predicted_ids) != expected_ids:
        raise RuntimeError("OOF predictions do not cover selected folds exactly once")
    test_ids = set(data.loc[data["split"] == "test", "lyric_id"].astype(str))
    if test_ids & set(predicted_ids):
        raise RuntimeError("Test identifiers appeared in OOF predictions")
    prediction_rows.sort(key=lambda row: str(row["lyric_id"]))
    predictions_path = predictions_root / f"{configuration_name}_oof.csv"
    write_csv(predictions_path, prediction_rows, list(prediction_rows[0]))
    oof_metrics = compute_metrics(
        [str(row["genre"]) for row in prediction_rows],
        [str(row["prediction"]) for row in prediction_rows],
    )
    save_confusion_matrix(
        [str(row["genre"]) for row in prediction_rows],
        [str(row["prediction"]) for row in prediction_rows],
        labels,
        figures_root / configuration_name / "confusion_matrix_oof.png",
        title=f"OOF - {configuration_name} - folds por artista",
    )
    summary = {
        "configuration": configuration_name,
        "protocol": "artist",
        "folds_requested": n_splits,
        "folds_completed": fold_indices,
        "full_cross_validation": fold_indices == list(range(n_splits)),
        "random_state": random_state,
        "class_weighting": class_weighting,
        "test_evaluated": False,
        "fold_summary": fold_metric_summary(fold_metrics),
        "oof_metrics": oof_metrics,
        "folds": fold_metrics,
        "training_seconds_total": sum(float(item["training_seconds"]) for item in fold_metrics),
        "inference_seconds_total": sum(float(item["inference_seconds"]) for item in fold_metrics),
        "checkpoint_size_bytes_total": sum(int(item["artifact_size_bytes"]) for item in fold_metrics),
    }
    write_json(metrics_root / "summary.json", summary)
    comparison = {
        "configuration": configuration_name,
        "protocol": "artist",
        "folds_completed": len(fold_indices),
        "full_cross_validation": summary["full_cross_validation"],
        "f1_macro_mean": summary["fold_summary"]["f1_macro_mean"],
        "f1_macro_std": summary["fold_summary"]["f1_macro_std"],
        "accuracy_mean": summary["fold_summary"]["accuracy_mean"],
        "accuracy_std": summary["fold_summary"]["accuracy_std"],
        "oof_f1_macro": oof_metrics["f1_macro"],
        "oof_accuracy": oof_metrics["accuracy"],
        "training_seconds_total": summary["training_seconds_total"],
        "inference_seconds_total": summary["inference_seconds_total"],
        "checkpoint_size_bytes_total": summary["checkpoint_size_bytes_total"],
        "test_evaluated": False,
    }
    write_csv(metrics_root / "comparison.csv", [comparison], list(comparison))
    report = {
        "configuration": configuration,
        "environment": environment_report(device),
        "model": model_metadata,
        "data": data_report,
        "methodology": methodology,
        "development_ids_sha256": sequence_sha256(development["lyric_id"]),
        "wall_seconds": time.perf_counter() - started,
        "comparison": [comparison],
        "summaries": [summary],
        "outputs": {
            "models": str(model_root),
            "metrics": str(metrics_root),
            "predictions": str(predictions_root),
            "figures": str(figures_root),
            "model_directory_size_bytes": directory_size(model_root),
        },
    }
    write_json(metrics_root / "experiment_report.json", report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=UFMG_BENCHMARK_DATA)
    parser.add_argument("--manifest", type=Path, default=UFMG_BENCHMARK_MANIFEST)
    parser.add_argument("--experiment-name", default="ufmg_benchmark_cv5_bertimbau_partial_v1")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument(
        "--model-revision", default="94d69c95f98f7d5b2a8700c420230ae10def0baa"
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--fold-indices", nargs="+", type=int)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--mixed-precision", choices=["none", "fp16"], default="fp16")
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--class-weighting", choices=["none", "balanced"], default="balanced")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run_experiment(
        args.data, args.manifest,
        experiment_name=args.experiment_name,
        fold_indices=args.fold_indices or list(range(args.folds)),
        n_splits=args.folds,
        random_state=args.random_state,
        device_name=args.device,
        model_name=args.model_name,
        model_revision=args.model_revision,
        mixed_precision=args.mixed_precision,
        max_len=args.max_len,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        gradient_clip=args.gradient_clip,
        patience=args.patience,
        class_weighting=args.class_weighting,
        resume=args.resume,
    )
    row = report["comparison"][0]
    if row["full_cross_validation"]:
        print(
            f"{CONFIGURATION_NAME}: F1={row['f1_macro_mean']:.4f} "
            f"+/- {row['f1_macro_std']:.4f}"
        )
    else:
        print(
            f"{CONFIGURATION_NAME}: F1={row['f1_macro_mean']:.4f} "
            f"on {row['folds_completed']} pilot fold(s)"
        )
    print(f"Test evaluated: {report['methodology']['test_evaluated']}")


if __name__ == "__main__":
    main()
