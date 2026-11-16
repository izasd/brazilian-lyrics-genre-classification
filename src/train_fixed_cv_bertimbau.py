"""Train frozen BERTimbau heads with the fixed artist-group folds."""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
import sys
import time
import tracemalloc
from collections import Counter
from pathlib import Path
from typing import Any

from .config import (
    DEFAULT_RANDOM_STATE,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    PREDICTIONS_DIR,
    UFMG_BENCHMARK_DATA,
    UFMG_BENCHMARK_MANIFEST,
    ensure_project_dirs,
)
from .evaluate import compute_metrics, save_confusion_matrix
from .io_utils import require_package, safe_slug, write_json
from .neural_models import resolve_device, save_training_history
from .train_bertimbau import (
    autocast_context,
    configure_trainable_layers,
    make_feature_loader,
    resolve_fp16,
)
from .train_fixed_cv_baselines import (
    file_sha256,
    fold_metric_summary,
    fold_partitions,
    load_fixed_benchmark,
    validate_fixed_benchmark,
    write_csv,
)
from .train_fixed_cv_neural import (
    balanced_class_weights,
    package_version,
    set_random_seed,
    state_dict_on_cpu,
)


CONFIGURATION_NAME = "bertimbau_frozen"
DEFAULT_MODEL_NAME = "neuralmind/bert-base-portuguese-cased"


def environment_report(device) -> dict[str, object]:
    torch = require_package("torch")
    report: dict[str, object] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor()
        or os.environ.get("PROCESSOR_IDENTIFIER", "unknown"),
        "logical_cpu_count": os.cpu_count(),
        "device": str(device),
        "packages": {
            "huggingface-hub": package_version("huggingface-hub"),
            "matplotlib": package_version("matplotlib"),
            "numpy": package_version("numpy"),
            "pandas": package_version("pandas"),
            "safetensors": package_version("safetensors"),
            "scikit-learn": package_version("scikit-learn"),
            "torch": torch.__version__,
            "transformers": package_version("transformers"),
        },
    }
    try:
        psutil = require_package("psutil")
    except SystemExit:
        psutil = None
    if psutil is not None:
        report["system_memory_bytes"] = int(psutil.virtual_memory().total)
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        report["cuda"] = {
            "runtime": torch.version.cuda,
            "device_name": properties.name,
            "total_memory_bytes": int(properties.total_memory),
        }
    return report


def sequence_sha256(values) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(str(value).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def directory_size(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def assert_fresh_experiment(paths: list[Path]) -> None:
    existing = [path for path in paths if path.exists()]
    if existing:
        joined = ", ".join(str(path) for path in existing)
        raise FileExistsError(
            f"Experiment outputs already exist: {joined}. Use a new experiment name."
        )


def load_frozen_model(
    model_name: str,
    labels: list[str],
    device,
):
    transformers = require_package("transformers")
    label_to_id = {label: index for index, label in enumerate(labels)}
    id_to_label = {index: label for label, index in label_to_id.items()}
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_name,
        do_lower_case=False,
    )
    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(labels),
        id2label=id_to_label,
        label2id=label_to_id,
        ignore_mismatched_sizes=True,
    )
    parameter_counts = configure_trainable_layers(model, 0)
    if any(parameter.requires_grad for parameter in model.base_model.parameters()):
        raise RuntimeError("The frozen encoder still has trainable parameters")
    if not hasattr(model, "classifier") or not hasattr(model, "dropout"):
        raise RuntimeError("Unsupported sequence-classification head")
    model = model.to(device)
    revision = getattr(model.config, "_commit_hash", None)
    if revision is None:
        revision = getattr(tokenizer, "init_kwargs", {}).get("_commit_hash")
    metadata = {
        "base_model": model_name,
        "base_model_revision": revision,
        "transformers_version": transformers.__version__,
        **parameter_counts,
    }
    return tokenizer, model, metadata


def make_encoded_loader(
    input_ids,
    attention_mask,
    targets,
    *,
    batch_size: int,
    random_state: int,
):
    torch = require_package("torch")
    dataset = torch.utils.data.TensorDataset(input_ids, attention_mask, targets)
    generator = torch.Generator()
    generator.manual_seed(random_state)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        generator=generator,
        num_workers=0,
        pin_memory=False,
    )


def tokenize_and_extract_features(
    texts: list[str],
    tokenizer,
    model,
    *,
    max_len: int,
    encoder_batch_size: int,
    random_state: int,
    device,
    use_fp16: bool,
):
    torch = require_package("torch")
    tokenization_started = time.perf_counter()
    encoded = tokenizer(
        texts,
        truncation=True,
        padding="max_length",
        max_length=max_len,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].cpu()
    attention_mask = encoded["attention_mask"].cpu()
    tokenization_seconds = time.perf_counter() - tokenization_started

    dummy_targets = torch.zeros(len(texts), dtype=torch.long)
    loader = make_encoded_loader(
        input_ids,
        attention_mask,
        dummy_targets,
        batch_size=encoder_batch_size,
        random_state=random_state,
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    extraction_started = time.perf_counter()
    features = []
    model.base_model.eval()
    with torch.inference_mode():
        for batch_input_ids, batch_attention_mask, _ in loader:
            with autocast_context(torch, device, use_fp16):
                outputs = model.base_model(
                    input_ids=batch_input_ids.to(device),
                    attention_mask=batch_attention_mask.to(device),
                    return_dict=True,
                )
            pooled = outputs.pooler_output
            if pooled is None:
                pooled = outputs.last_hidden_state[:, 0]
            features.append(pooled.float().cpu())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    extraction_seconds = time.perf_counter() - extraction_started
    feature_tensor = torch.cat(features)
    if len(feature_tensor) != len(texts):
        raise RuntimeError("Frozen feature cache has an unexpected row count")
    report = {
        "rows": len(texts),
        "hidden_size": int(feature_tensor.shape[1]),
        "tokenization_seconds": tokenization_seconds,
        "feature_extraction_seconds": extraction_seconds,
        "rows_per_second": len(texts) / max(extraction_seconds, 1e-12),
        "peak_cuda_memory_allocated_bytes": (
            int(torch.cuda.max_memory_allocated(device))
            if device.type == "cuda"
            else None
        ),
        "peak_cuda_memory_reserved_bytes": (
            int(torch.cuda.max_memory_reserved(device))
            if device.type == "cuda"
            else None
        ),
    }
    return input_ids, attention_mask, feature_tensor, report


def evaluate_cached_classifier(
    model,
    data_loader,
    criterion,
    device,
):
    torch = require_package("torch")
    model.dropout.eval()
    model.classifier.eval()
    total_loss = 0.0
    target_ids: list[int] = []
    prediction_ids: list[int] = []
    probabilities: list[list[float]] = []
    with torch.inference_mode():
        for features, targets in data_loader:
            features = features.to(device)
            targets = targets.to(device)
            logits = model.classifier(model.dropout(features))
            total_loss += float(criterion(logits, targets).item()) * len(targets)
            batch_probabilities = torch.softmax(logits.float(), dim=1)
            target_ids.extend(targets.cpu().tolist())
            prediction_ids.extend(batch_probabilities.argmax(dim=1).cpu().tolist())
            probabilities.extend(batch_probabilities.cpu().tolist())
    return (
        total_loss / max(1, len(target_ids)),
        target_ids,
        prediction_ids,
        probabilities,
    )


def evaluate_end_to_end(
    model,
    data_loader,
    criterion,
    device,
    *,
    use_fp16: bool,
):
    torch = require_package("torch")
    model.eval()
    total_loss = 0.0
    target_ids: list[int] = []
    prediction_ids: list[int] = []
    probabilities: list[list[float]] = []
    with torch.inference_mode():
        for input_ids, attention_mask, targets in data_loader:
            targets = targets.to(device)
            with autocast_context(torch, device, use_fp16):
                outputs = model(
                    input_ids=input_ids.to(device),
                    attention_mask=attention_mask.to(device),
                )
                logits = outputs.logits
                loss = criterion(logits.float(), targets)
            total_loss += float(loss.item()) * len(targets)
            batch_probabilities = torch.softmax(logits.float(), dim=1)
            target_ids.extend(targets.cpu().tolist())
            prediction_ids.extend(batch_probabilities.argmax(dim=1).cpu().tolist())
            probabilities.extend(batch_probabilities.cpu().tolist())
    return (
        total_loss / max(1, len(target_ids)),
        target_ids,
        prediction_ids,
        probabilities,
    )


def train_fold(
    train,
    validation,
    *,
    fold: int,
    development_positions: dict[str, int],
    all_targets,
    features,
    input_ids,
    attention_mask,
    labels: list[str],
    model,
    initial_classifier_state: dict[str, object],
    model_metadata: dict[str, object],
    random_state: int,
    device,
    use_fp16: bool,
    epochs: int,
    encoder_batch_size: int,
    classifier_batch_size: int,
    learning_rate: float,
    weight_decay: float,
    warmup_ratio: float,
    gradient_clip: float,
    patience: int,
    class_weighting: str,
    model_directory: Path,
    metrics_directory: Path,
    figures_directory: Path,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    torch = require_package("torch")
    transformers = require_package("transformers")
    set_random_seed(random_state)
    model.classifier.load_state_dict(initial_classifier_state)
    fold_started = time.perf_counter()
    tracemalloc.start()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    train_positions = [development_positions[str(value)] for value in train["lyric_id"]]
    validation_positions = [
        development_positions[str(value)] for value in validation["lyric_id"]
    ]
    train_targets = all_targets[train_positions]
    validation_targets = all_targets[validation_positions]
    class_weight_values = None
    if class_weighting == "balanced":
        class_weight_values = balanced_class_weights(
            train_targets.numpy(), len(labels)
        )
    elif class_weighting != "none":
        raise ValueError(f"Unsupported class weighting: {class_weighting}")
    loss_weights = (
        torch.tensor(class_weight_values, dtype=torch.float32, device=device)
        if class_weight_values is not None
        else None
    )
    criterion = torch.nn.CrossEntropyLoss(weight=loss_weights)
    train_loader = make_feature_loader(
        features[train_positions],
        train_targets,
        batch_size=classifier_batch_size,
        shuffle=True,
        random_state=random_state,
    )
    validation_feature_loader = make_feature_loader(
        features[validation_positions],
        validation_targets,
        batch_size=classifier_batch_size,
        shuffle=False,
        random_state=random_state,
    )
    validation_encoded_loader = make_encoded_loader(
        input_ids[validation_positions],
        attention_mask[validation_positions],
        validation_targets,
        batch_size=encoder_batch_size,
        random_state=random_state,
    )

    trainable_parameters = list(model.classifier.parameters())
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    total_updates = max(1, len(train_loader) * epochs)
    warmup_steps = int(total_updates * warmup_ratio)
    scheduler = transformers.get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_updates,
    )
    history: list[dict[str, float]] = []
    best_f1_macro = float("-inf")
    best_epoch = 0
    best_state = state_dict_on_cpu(model.classifier)
    epochs_without_improvement = 0
    training_started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.base_model.eval()
        model.dropout.train()
        model.classifier.train()
        train_loss_total = 0.0
        train_correct = 0
        train_examples = 0
        for batch_features, batch_targets in train_loader:
            batch_features = batch_features.to(device)
            batch_targets = batch_targets.to(device)
            optimizer.zero_grad()
            logits = model.classifier(model.dropout(batch_features))
            loss = criterion(logits, batch_targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_parameters, gradient_clip)
            optimizer.step()
            scheduler.step()
            train_loss_total += float(loss.item()) * len(batch_targets)
            train_correct += int(
                (logits.argmax(dim=1) == batch_targets).sum().item()
            )
            train_examples += len(batch_targets)

        valid_loss, valid_ids, valid_predictions, _ = evaluate_cached_classifier(
            model,
            validation_feature_loader,
            criterion,
            device,
        )
        id_to_label = {index: label for index, label in enumerate(labels)}
        valid_true = [id_to_label[index] for index in valid_ids]
        valid_predicted = [id_to_label[index] for index in valid_predictions]
        valid_metrics = compute_metrics(valid_true, valid_predicted)
        row = {
            "epoch": float(epoch),
            "train_loss": train_loss_total / max(1, train_examples),
            "train_accuracy": train_correct / max(1, train_examples),
            "valid_loss": valid_loss,
            "valid_accuracy": valid_metrics["accuracy"],
            "valid_f1_macro": valid_metrics["f1_macro"],
        }
        history.append(row)
        print(
            f"{CONFIGURATION_NAME} fold {fold} epoch {epoch:02d}/{epochs}: "
            f"loss={row['train_loss']:.4f} valid_loss={valid_loss:.4f} "
            f"valid_f1={row['valid_f1_macro']:.4f}"
        )
        if row["valid_f1_macro"] > best_f1_macro:
            best_f1_macro = row["valid_f1_macro"]
            best_epoch = epoch
            best_state = state_dict_on_cpu(model.classifier)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    training_seconds = time.perf_counter() - training_started
    model.classifier.load_state_dict(best_state)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inference_started = time.perf_counter()
    validation_loss, target_ids, prediction_ids, probabilities = evaluate_end_to_end(
        model,
        validation_encoded_loader,
        criterion,
        device,
        use_fp16=use_fp16,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inference_seconds = time.perf_counter() - inference_started
    _, python_peak_memory_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    id_to_label = {index: label for index, label in enumerate(labels)}
    y_true = [id_to_label[index] for index in target_ids]
    y_pred = [id_to_label[index] for index in prediction_ids]
    metrics = compute_metrics(y_true, y_pred)
    model_directory.mkdir(parents=True, exist_ok=True)
    metrics_directory.mkdir(parents=True, exist_ok=True)
    figures_directory.mkdir(parents=True, exist_ok=True)
    checkpoint_path = model_directory / "classifier.pt"
    torch.save(
        {
            "classifier_state_dict": best_state,
            "configuration_name": CONFIGURATION_NAME,
            "base_model": model_metadata["base_model"],
            "base_model_revision": model_metadata["base_model_revision"],
            "labels": labels,
            "fold": fold,
            "random_state": random_state,
            "class_weighting": class_weighting,
            "max_len": int(input_ids.shape[1]),
        },
        checkpoint_path,
    )
    artifact_size_bytes = checkpoint_path.stat().st_size
    fold_seconds = time.perf_counter() - fold_started
    metrics.update(
        {
            "configuration": CONFIGURATION_NAME,
            "fold": fold,
            "fold_column": "artist_fold",
            "random_state": random_state,
            "device": str(device),
            "mixed_precision": "fp16" if use_fp16 else "none",
            "train_size": int(len(train)),
            "validation_size": int(len(validation)),
            "train_groups": int(train["group_id"].nunique()),
            "validation_groups": int(validation["group_id"].nunique()),
            "group_overlap": int(
                len(set(train["group_id"]) & set(validation["group_id"]))
            ),
            "epochs_requested": epochs,
            "epochs_trained": len(history),
            "best_epoch": best_epoch,
            "monitor": "valid_f1_macro",
            "class_weighting": class_weighting,
            "class_weights": (
                {
                    label: float(class_weight_values[index])
                    for index, label in enumerate(labels)
                }
                if class_weight_values is not None
                else None
            ),
            "best_monitor_value": best_f1_macro,
            "selected_validation_loss": validation_loss,
            "history": history,
            "training_seconds": training_seconds,
            "inference_seconds": inference_seconds,
            "inference_seconds_per_sample": inference_seconds / len(validation),
            "fold_seconds": fold_seconds,
            "python_tracemalloc_peak_bytes": int(python_peak_memory_bytes),
            "peak_cuda_memory_allocated_bytes": (
                int(torch.cuda.max_memory_allocated(device))
                if device.type == "cuda"
                else None
            ),
            "peak_cuda_memory_reserved_bytes": (
                int(torch.cuda.max_memory_reserved(device))
                if device.type == "cuda"
                else None
            ),
            "total_parameters": model_metadata["total_parameters"],
            "trainable_parameters": model_metadata["trainable_parameters"],
            "prediction_distribution": dict(Counter(y_pred)),
            "checkpoint_path": str(checkpoint_path),
            "artifact_size_bytes": artifact_size_bytes,
            "warmup_steps": warmup_steps,
        }
    )
    write_json(metrics_directory / f"fold_{fold}.json", metrics)
    save_training_history(
        history,
        figures_directory / f"training_history_fold_{fold}.png",
        title=f"BERTimbau congelado - fold {fold}",
    )

    probability_columns = [f"probability_{safe_slug(label)}" for label in labels]
    prediction_rows: list[dict[str, object]] = []
    for row_index, (_, row) in enumerate(validation.iterrows()):
        output_row: dict[str, object] = {
            "lyric_id": str(row["lyric_id"]),
            "group_id": str(row["group_id"]),
            "genre": y_true[row_index],
            "prediction": y_pred[row_index],
            "fold": fold,
            "protocol": "artist",
            "configuration": CONFIGURATION_NAME,
        }
        for probability_index, column in enumerate(probability_columns):
            output_row[column] = probabilities[row_index][probability_index]
        prediction_rows.append(output_row)
    return metrics, prediction_rows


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
    mixed_precision: str = "none",
    max_len: int = 128,
    encoder_batch_size: int = 32,
    classifier_batch_size: int = 256,
    epochs: int = 20,
    learning_rate: float = 0.001,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.1,
    gradient_clip: float = 1.0,
    patience: int = 4,
    class_weighting: str = "balanced",
    models_base: Path = MODELS_DIR,
    metrics_base: Path = METRICS_DIR,
    predictions_base: Path = PREDICTIONS_DIR,
    figures_base: Path = FIGURES_DIR,
) -> dict[str, object]:
    if not fold_indices:
        raise ValueError("At least one fold index is required")
    invalid_folds = set(fold_indices).difference(range(n_splits))
    if invalid_folds:
        raise ValueError(f"Invalid fold indices: {sorted(invalid_folds)}")
    if class_weighting not in {"none", "balanced"}:
        raise ValueError(f"Unsupported class weighting: {class_weighting}")
    if min(
        max_len,
        encoder_batch_size,
        classifier_batch_size,
        epochs,
        patience,
    ) < 1:
        raise ValueError("Lengths, batch sizes, epochs and patience must be positive")
    if learning_rate <= 0 or gradient_clip <= 0:
        raise ValueError("Learning rate and gradient clip must be positive")
    if not 0 <= warmup_ratio < 1:
        raise ValueError("Warmup ratio must be in [0, 1)")
    fold_indices = sorted(set(fold_indices))
    ensure_project_dirs()

    experiment_slug = safe_slug(experiment_name)
    model_root = models_base / "fixed_cv_bertimbau" / experiment_slug
    metrics_root = metrics_base / "fixed_cv_bertimbau" / experiment_slug
    predictions_root = predictions_base / "fixed_cv_bertimbau" / experiment_slug
    figures_root = figures_base / "fixed_cv_bertimbau" / experiment_slug
    assert_fresh_experiment(
        [model_root, metrics_root, predictions_root, figures_root]
    )

    data, manifest = load_fixed_benchmark(data_path, manifest_path)
    audit = validate_fixed_benchmark(data, manifest, n_splits)
    development = data[data["split"] == "development"].copy().reset_index(drop=True)
    labels = sorted(str(label) for label in development["genre"].unique())
    label_to_id = {label: index for index, label in enumerate(labels)}
    torch = require_package("torch")
    all_targets = torch.tensor(
        [label_to_id[str(label)] for label in development["genre"]],
        dtype=torch.long,
    )
    development_positions = {
        str(lyric_id): index
        for index, lyric_id in enumerate(development["lyric_id"])
    }

    experiment_configuration = {
        "experiment_name": experiment_name,
        "experiment_slug": experiment_slug,
        "configuration": CONFIGURATION_NAME,
        "model_name": model_name,
        "n_splits": n_splits,
        "fold_indices": fold_indices,
        "random_state": random_state,
        "device_requested": device_name,
        "mixed_precision": mixed_precision,
        "max_len": max_len,
        "encoder_batch_size": encoder_batch_size,
        "classifier_batch_size": classifier_batch_size,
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
            "lyric_id",
            "group_id",
            "split",
            "artist_fold",
            "song_fold",
        ],
        "validation_protocol": "frozen artist-group folds",
        "encoder_training": "fully frozen",
        "feature_cache_scope": "entire development split, labels not used by encoder",
        "feature_cache_contains_test": False,
        "class_weights_fit_scope": "training partition of each fold only",
        "epoch_selection": "validation macro F1",
        "test_evaluated": False,
        "probability_output": "softmax probabilities from the selected epoch",
    }

    model_root.mkdir(parents=True, exist_ok=True)
    experiment_started = time.perf_counter()
    set_random_seed(random_state)
    device = resolve_device(device_name)
    use_fp16 = resolve_fp16(mixed_precision, device.type)
    model_loading_started = time.perf_counter()
    tokenizer, model, model_metadata = load_frozen_model(
        model_name,
        labels,
        device,
    )
    model_loading_seconds = time.perf_counter() - model_loading_started
    initial_classifier_state = state_dict_on_cpu(model.classifier)

    tracemalloc.start()
    input_ids, attention_mask, features, feature_report = (
        tokenize_and_extract_features(
            development["lyrics"].tolist(),
            tokenizer,
            model,
            max_len=max_len,
            encoder_batch_size=encoder_batch_size,
            random_state=random_state,
            device=device,
            use_fp16=use_fp16,
        )
    )
    _, cache_python_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    if len(input_ids) != len(development) or len(features) != len(development):
        raise RuntimeError("Feature cache does not cover development exactly once")

    cache_path = model_root / "development_frozen_cache.pt"
    cache_metadata_path = model_root / "development_frozen_cache.json"
    torch.save(
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "features": features,
        },
        cache_path,
    )
    cache_metadata = {
        **feature_report,
        "cache_path": str(cache_path),
        "cache_size_bytes": cache_path.stat().st_size,
        "python_tracemalloc_peak_bytes": int(cache_python_peak_bytes),
        "development_rows": int(len(development)),
        "test_rows": 0,
        "lyric_ids_sha256": sequence_sha256(development["lyric_id"]),
        "genres_sha256": sequence_sha256(development["genre"]),
        "benchmark_sha256": data_report["sha256"],
        "manifest_sha256": data_report["manifest_sha256"],
        "base_model": model_metadata["base_model"],
        "base_model_revision": model_metadata["base_model_revision"],
        "max_len": max_len,
        "mixed_precision": mixed_precision,
        "contains_test_rows": False,
    }
    write_json(cache_metadata_path, cache_metadata)
    write_json(
        model_root / "labels.json",
        {"labels": labels, "label_to_id": label_to_id},
    )
    tokenizer.save_pretrained(model_root / "tokenizer")
    model.config.save_pretrained(model_root / "base_config")
    write_json(
        model_root / "experiment_metadata.json",
        {
            "configuration": experiment_configuration,
            "model": model_metadata,
            "data": data_report,
            "methodology": methodology,
            "feature_cache": cache_metadata,
        },
    )

    partitions = {
        fold: (train, validation)
        for fold, train, validation in fold_partitions(data, "artist", n_splits)
    }
    fold_metrics: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, object]] = []
    for fold in fold_indices:
        train, validation = partitions[fold]
        metrics, rows = train_fold(
            train,
            validation,
            fold=fold,
            development_positions=development_positions,
            all_targets=all_targets,
            features=features,
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            model=model,
            initial_classifier_state=initial_classifier_state,
            model_metadata=model_metadata,
            random_state=random_state,
            device=device,
            use_fp16=use_fp16,
            epochs=epochs,
            encoder_batch_size=encoder_batch_size,
            classifier_batch_size=classifier_batch_size,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            warmup_ratio=warmup_ratio,
            gradient_clip=gradient_clip,
            patience=patience,
            class_weighting=class_weighting,
            model_directory=model_root / CONFIGURATION_NAME / f"fold_{fold}",
            metrics_directory=metrics_root / CONFIGURATION_NAME,
            figures_directory=figures_root / CONFIGURATION_NAME,
        )
        fold_metrics.append(metrics)
        prediction_rows.extend(rows)

    expected_ids = set(
        development.loc[
            development["artist_fold"].isin(fold_indices), "lyric_id"
        ].astype(str)
    )
    predicted_ids = {str(row["lyric_id"]) for row in prediction_rows}
    if len(prediction_rows) != len(expected_ids) or predicted_ids != expected_ids:
        raise RuntimeError("OOF predictions do not cover the selected folds exactly once")
    test_ids = set(data.loc[data["split"] == "test", "lyric_id"].astype(str))
    if predicted_ids & test_ids:
        raise RuntimeError("Test identifiers appeared in OOF predictions")
    prediction_rows.sort(key=lambda row: str(row["lyric_id"]))
    base_fields = [
        "lyric_id",
        "group_id",
        "genre",
        "prediction",
        "fold",
        "protocol",
        "configuration",
    ]
    probability_fields = [
        key for key in prediction_rows[0] if key not in base_fields
    ]
    predictions_root.mkdir(parents=True, exist_ok=True)
    predictions_path = predictions_root / f"{CONFIGURATION_NAME}_oof.csv"
    write_csv(
        predictions_path,
        prediction_rows,
        base_fields + probability_fields,
    )
    oof_metrics = compute_metrics(
        [str(row["genre"]) for row in prediction_rows],
        [str(row["prediction"]) for row in prediction_rows],
    )
    save_confusion_matrix(
        [str(row["genre"]) for row in prediction_rows],
        [str(row["prediction"]) for row in prediction_rows],
        labels,
        figures_root / CONFIGURATION_NAME / "confusion_matrix_oof.png",
        title="OOF - BERTimbau congelado - folds por artista",
    )
    summary: dict[str, object] = {
        "configuration": CONFIGURATION_NAME,
        "protocol": "artist",
        "fold_column": "artist_fold",
        "folds_requested": n_splits,
        "folds_completed": fold_indices,
        "full_cross_validation": fold_indices == list(range(n_splits)),
        "random_state": random_state,
        "class_weighting": class_weighting,
        "input_columns": ["lyrics"],
        "target_column": "genre",
        "test_evaluated": False,
        "model": model_metadata,
        "fold_summary": fold_metric_summary(fold_metrics),
        "oof_metrics": oof_metrics,
        "folds": fold_metrics,
        "training_seconds_total": sum(
            float(item["training_seconds"]) for item in fold_metrics
        ),
        "inference_seconds_total": sum(
            float(item["inference_seconds"]) for item in fold_metrics
        ),
        "fold_seconds_total": sum(
            float(item["fold_seconds"]) for item in fold_metrics
        ),
        "checkpoint_size_bytes_total": sum(
            int(item["artifact_size_bytes"]) for item in fold_metrics
        ),
        "peak_cuda_memory_allocated_bytes_max": max(
            int(item["peak_cuda_memory_allocated_bytes"] or 0)
            for item in fold_metrics
        ),
        "peak_cuda_memory_reserved_bytes_max": max(
            int(item["peak_cuda_memory_reserved_bytes"] or 0)
            for item in fold_metrics
        ),
        "python_tracemalloc_peak_bytes_max": max(
            int(item["python_tracemalloc_peak_bytes"]) for item in fold_metrics
        ),
        "feature_cache": cache_metadata,
        "oof_predictions_path": str(predictions_path),
        "model_directory": str(model_root / CONFIGURATION_NAME),
    }
    metrics_root.mkdir(parents=True, exist_ok=True)
    summary_path = metrics_root / f"{CONFIGURATION_NAME}_summary.json"
    summary["summary_path"] = str(summary_path)
    write_json(summary_path, summary)

    comparison = {
        "configuration": CONFIGURATION_NAME,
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
    comparison_path = metrics_root / "comparison.csv"
    write_csv(comparison_path, [comparison], list(comparison))
    wall_seconds = time.perf_counter() - experiment_started
    report = {
        "configuration": experiment_configuration,
        "environment": environment_report(device),
        "model": model_metadata,
        "data": data_report,
        "methodology": methodology,
        "model_loading_seconds": model_loading_seconds,
        "feature_cache": cache_metadata,
        "wall_seconds": wall_seconds,
        "comparison": [comparison],
        "summaries": [summary],
        "outputs": {
            "models": str(model_root),
            "metrics": str(metrics_root),
            "predictions": str(predictions_root),
            "figures": str(figures_root),
            "comparison": str(comparison_path),
            "model_directory_size_bytes": directory_size(model_root),
        },
    }
    write_json(metrics_root / "experiment_report.json", report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=UFMG_BENCHMARK_DATA)
    parser.add_argument("--manifest", type=Path, default=UFMG_BENCHMARK_MANIFEST)
    parser.add_argument(
        "--experiment-name",
        default="ufmg_benchmark_cv5_bertimbau_frozen_v1",
    )
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--fold-indices", nargs="+", type=int)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--mixed-precision",
        choices=["none", "fp16"],
        default="none",
    )
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--encoder-batch-size", type=int, default=32)
    parser.add_argument("--classifier-batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument(
        "--class-weighting",
        choices=["none", "balanced"],
        default="balanced",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fold_indices = args.fold_indices or list(range(args.folds))
    report = run_experiment(
        args.data,
        args.manifest,
        experiment_name=args.experiment_name,
        fold_indices=fold_indices,
        n_splits=args.folds,
        random_state=args.random_state,
        device_name=args.device,
        model_name=args.model_name,
        mixed_precision=args.mixed_precision,
        max_len=args.max_len,
        encoder_batch_size=args.encoder_batch_size,
        classifier_batch_size=args.classifier_batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        gradient_clip=args.gradient_clip,
        patience=args.patience,
        class_weighting=args.class_weighting,
    )
    row = report["comparison"][0]
    print(
        f"{row['configuration']}: "
        f"F1={float(row['f1_macro_mean']):.4f} "
        f"+/- {float(row['f1_macro_std']):.4f}"
    )
    print(f"Test evaluated: {report['methodology']['test_evaluated']}")


if __name__ == "__main__":
    main()
