"""Train CNN and BiLSTM models with the frozen artist-group folds."""

from __future__ import annotations

import argparse
import copy
import importlib.metadata
import os
import platform
import random
import sys
import time
import tracemalloc
from collections import Counter
from pathlib import Path
from statistics import mean, pstdev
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
from .neural_models import (
    build_torch_model,
    build_vocabulary,
    encode_text,
    evaluate_model,
    initialize_pretrained_embeddings,
    make_data_loader,
    resolve_device,
    save_training_history,
)
from .train_fixed_cv_baselines import (
    file_sha256,
    fold_partitions,
    load_fixed_benchmark,
    validate_fixed_benchmark,
    write_csv,
)


NEURAL_CONFIGURATIONS: dict[str, dict[str, object]] = {
    "cnn": {
        "model_kind": "cnn",
        "epochs": 8,
        "batch_size": 128,
        "max_words": 30000,
        "max_len": 300,
        "embedding_dim": 128,
        "hidden_dim": 96,
        "dropout": 0.5,
        "learning_rate": 0.001,
        "weight_decay": 0.01,
        "label_smoothing": 0.0,
        "gradient_clip": None,
        "monitor": "valid_loss",
        "patience": 2,
        "pretrained_embeddings": None,
        "freeze_embeddings": False,
        "historical_reference": "Execucao 06",
    },
    "bilstm_random": {
        "model_kind": "lstm",
        "epochs": 8,
        "batch_size": 128,
        "max_words": 30000,
        "max_len": 300,
        "embedding_dim": 128,
        "hidden_dim": 96,
        "dropout": 0.5,
        "learning_rate": 0.001,
        "weight_decay": 0.01,
        "label_smoothing": 0.0,
        "gradient_clip": None,
        "monitor": "valid_loss",
        "patience": 2,
        "pretrained_embeddings": None,
        "freeze_embeddings": False,
        "historical_reference": "Execucao 07",
    },
    "bilstm_glove": {
        "model_kind": "lstm",
        "epochs": 10,
        "batch_size": 128,
        "max_words": 30000,
        "max_len": 300,
        "embedding_dim": 100,
        "hidden_dim": 64,
        "dropout": 0.6,
        "learning_rate": 0.001,
        "weight_decay": 0.02,
        "label_smoothing": 0.05,
        "gradient_clip": 1.0,
        "monitor": "valid_f1_macro",
        "patience": 3,
        "pretrained_embeddings": "nilc-glove-100d",
        "freeze_embeddings": False,
        "historical_reference": "Execucao 09",
    },
}

SUMMARY_METRICS = (
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "f1_weighted",
)


def package_version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def set_random_seed(random_state: int) -> None:
    np = require_package("numpy")
    torch = require_package("torch")
    random.seed(random_state)
    np.random.seed(random_state)
    torch.manual_seed(random_state)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_state)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def balanced_class_weights(targets, num_classes: int):
    np = require_package("numpy")
    counts = np.bincount(targets, minlength=num_classes)
    if (counts == 0).any():
        raise ValueError("Every class must be present in the training partition")
    return len(targets) / (num_classes * counts.astype(float))


def validate_configuration(name: str, config: dict[str, object]) -> None:
    required = {
        "model_kind",
        "epochs",
        "batch_size",
        "max_words",
        "max_len",
        "embedding_dim",
        "hidden_dim",
        "dropout",
        "learning_rate",
        "weight_decay",
        "label_smoothing",
        "gradient_clip",
        "monitor",
        "patience",
        "pretrained_embeddings",
        "freeze_embeddings",
    }
    missing = required.difference(config)
    if missing:
        raise ValueError(f"Configuration {name!r} is missing: {sorted(missing)}")
    if config["model_kind"] not in {"cnn", "lstm"}:
        raise ValueError(f"Invalid model kind in configuration {name!r}")
    if config["monitor"] not in {"valid_loss", "valid_f1_macro"}:
        raise ValueError(f"Invalid monitor in configuration {name!r}")
    label_smoothing = float(config["label_smoothing"])
    if not 0.0 <= label_smoothing < 1.0:
        raise ValueError("label_smoothing must be in [0, 1)")
    gradient_clip = config["gradient_clip"]
    if gradient_clip is not None and float(gradient_clip) <= 0:
        raise ValueError("gradient_clip must be greater than zero")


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
        },
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        report["cuda"] = {
            "runtime": torch.version.cuda,
            "device_name": properties.name,
            "total_memory_bytes": int(properties.total_memory),
        }
    return report


def evaluate_probabilities(model, data_loader, criterion, device):
    torch = require_package("torch")
    model.eval()
    total_loss = 0.0
    target_ids: list[int] = []
    prediction_ids: list[int] = []
    probabilities: list[list[float]] = []
    with torch.no_grad():
        for inputs, targets in data_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            logits = model(inputs)
            total_loss += float(criterion(logits, targets).item()) * len(targets)
            batch_probabilities = torch.softmax(logits.float(), dim=1)
            target_ids.extend(targets.cpu().tolist())
            prediction_ids.extend(batch_probabilities.argmax(dim=1).cpu().tolist())
            probabilities.extend(batch_probabilities.cpu().tolist())
    average_loss = total_loss / max(1, len(target_ids))
    return average_loss, target_ids, prediction_ids, probabilities


def state_dict_on_cpu(model) -> dict[str, object]:
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def fold_metric_summary(fold_metrics: list[dict[str, Any]]) -> dict[str, object]:
    summary: dict[str, object] = {"standard_deviation_ddof": 0}
    for metric_name in SUMMARY_METRICS:
        values = [float(item[metric_name]) for item in fold_metrics]
        summary[f"{metric_name}_mean"] = mean(values)
        summary[f"{metric_name}_std"] = pstdev(values) if len(values) > 1 else 0.0
    return summary


def train_fold(
    train,
    validation,
    *,
    configuration_name: str,
    config: dict[str, object],
    fold: int,
    labels: list[str],
    random_state: int,
    device,
    class_weighting: str,
    monitor_f1_for_all: bool,
    model_directory: Path,
    metrics_directory: Path,
    figures_directory: Path,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    np = require_package("numpy")
    torch = require_package("torch")
    from sklearn.metrics import f1_score

    validate_configuration(configuration_name, config)
    set_random_seed(random_state)
    fold_started = time.perf_counter()
    tracemalloc.start()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    label_to_id = {label: index for index, label in enumerate(labels)}
    id_to_label = {index: label for label, index in label_to_id.items()}
    vocabulary = build_vocabulary(
        train["lyrics"].tolist(), int(config["max_words"])
    )
    x_train = [
        encode_text(text, vocabulary, int(config["max_len"]))
        for text in train["lyrics"]
    ]
    x_validation = [
        encode_text(text, vocabulary, int(config["max_len"]))
        for text in validation["lyrics"]
    ]
    y_train = np.asarray([label_to_id[str(label)] for label in train["genre"]])
    y_validation = np.asarray(
        [label_to_id[str(label)] for label in validation["genre"]]
    )
    class_weight_values = None
    if class_weighting == "balanced":
        class_weight_values = balanced_class_weights(y_train, len(labels))
    elif class_weighting != "none":
        raise ValueError(f"Unsupported class weighting: {class_weighting}")
    train_loader = make_data_loader(
        x_train,
        y_train,
        batch_size=int(config["batch_size"]),
        shuffle=True,
        random_state=random_state,
    )
    validation_loader = make_data_loader(
        x_validation,
        y_validation,
        batch_size=int(config["batch_size"]),
        shuffle=False,
        random_state=random_state,
    )

    model = build_torch_model(
        str(config["model_kind"]),
        vocab_size=len(vocabulary),
        num_classes=len(labels),
        embedding_dim=int(config["embedding_dim"]),
        hidden_dim=int(config["hidden_dim"]),
        dropout=float(config["dropout"]),
    )
    embedding_metadata: dict[str, object] = {
        "embedding_source": "random",
        "pretrained_tokens_found": 0,
        "pretrained_tokens_total": max(1, len(vocabulary) - 2),
        "pretrained_coverage": 0.0,
        "embeddings_frozen": False,
    }
    if config["pretrained_embeddings"]:
        embedding_metadata = initialize_pretrained_embeddings(
            model,
            vocabulary,
            str(config["pretrained_embeddings"]),
            freeze=bool(config["freeze_embeddings"]),
        )

    model = model.to(device)
    loss_weights = (
        torch.tensor(class_weight_values, dtype=torch.float32, device=device)
        if class_weight_values is not None
        else None
    )
    criterion = torch.nn.CrossEntropyLoss(
        weight=loss_weights,
        label_smoothing=float(config["label_smoothing"]),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    preprocessing_seconds = time.perf_counter() - fold_started

    history: list[dict[str, float]] = []
    best_state = state_dict_on_cpu(model)
    monitor = "valid_f1_macro" if monitor_f1_for_all else str(config["monitor"])
    best_metric = float("inf") if monitor == "valid_loss" else float("-inf")
    best_epoch = 0
    epochs_without_improvement = 0
    training_started = time.perf_counter()

    for epoch in range(1, int(config["epochs"]) + 1):
        model.train()
        train_loss_total = 0.0
        train_correct = 0
        train_examples = 0
        for inputs, targets in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            if config["gradient_clip"] is not None:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(config["gradient_clip"])
                )
            optimizer.step()
            train_loss_total += float(loss.item()) * len(targets)
            train_correct += int((logits.argmax(dim=1) == targets).sum().item())
            train_examples += len(targets)

        valid_loss, valid_accuracy, valid_targets, valid_predictions = evaluate_model(
            model, validation_loader, criterion, device
        )
        valid_f1_macro = float(
            f1_score(
                valid_targets,
                valid_predictions,
                average="macro",
                zero_division=0,
            )
        )
        history_row = {
            "epoch": float(epoch),
            "train_loss": train_loss_total / max(1, train_examples),
            "train_accuracy": train_correct / max(1, train_examples),
            "valid_loss": valid_loss,
            "valid_accuracy": valid_accuracy,
            "valid_f1_macro": valid_f1_macro,
        }
        history.append(history_row)
        print(
            f"{configuration_name} fold {fold} epoch {epoch:02d}/"
            f"{int(config['epochs'])}: loss={history_row['train_loss']:.4f} "
            f"valid_loss={valid_loss:.4f} valid_f1={valid_f1_macro:.4f}"
        )

        current_metric = valid_loss if monitor == "valid_loss" else valid_f1_macro
        improved = (
            current_metric < best_metric
            if monitor == "valid_loss"
            else current_metric > best_metric
        )
        if improved:
            best_metric = current_metric
            best_epoch = epoch
            best_state = state_dict_on_cpu(model)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= int(config["patience"]):
                break

    training_seconds = time.perf_counter() - training_started
    model.load_state_dict(best_state)
    inference_started = time.perf_counter()
    validation_loss, target_ids, prediction_ids, probabilities = (
        evaluate_probabilities(model, validation_loader, criterion, device)
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inference_seconds = time.perf_counter() - inference_started
    _, python_peak_memory_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    y_true = [id_to_label[index] for index in target_ids]
    y_pred = [id_to_label[index] for index in prediction_ids]
    metrics = compute_metrics(y_true, y_pred)
    model_directory.mkdir(parents=True, exist_ok=True)
    metrics_directory.mkdir(parents=True, exist_ok=True)
    figures_directory.mkdir(parents=True, exist_ok=True)
    checkpoint_path = model_directory / "model.pt"
    vocabulary_path = model_directory / "vocabulary.json"
    labels_path = model_directory / "labels.json"
    torch.save(
        {
            "model_state_dict": best_state,
            "model_kind": config["model_kind"],
            "vocab_size": len(vocabulary),
            "num_classes": len(labels),
            "embedding_dim": config["embedding_dim"],
            "hidden_dim": config["hidden_dim"],
            "dropout": config["dropout"],
            "max_len": config["max_len"],
            "embedding_source": embedding_metadata["embedding_source"],
            "configuration_name": configuration_name,
            "fold": fold,
            "random_state": random_state,
            "class_weighting": class_weighting,
            "monitor_f1_for_all": monitor_f1_for_all,
        },
        checkpoint_path,
    )
    write_json(vocabulary_path, {"vocabulary": vocabulary})
    write_json(labels_path, {"labels": labels, "label_to_id": label_to_id})
    artifact_size_bytes = sum(
        path.stat().st_size for path in (checkpoint_path, vocabulary_path, labels_path)
    )
    cuda_peak_allocated = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
    )
    cuda_peak_reserved = (
        int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None
    )
    fold_seconds = time.perf_counter() - fold_started

    metrics.update(
        {
            "configuration": configuration_name,
            "fold": fold,
            "fold_column": "artist_fold",
            "random_state": random_state,
            "device": str(device),
            "train_size": int(len(train)),
            "validation_size": int(len(validation)),
            "train_groups": int(train["group_id"].nunique()),
            "validation_groups": int(validation["group_id"].nunique()),
            "group_overlap": int(
                len(set(train["group_id"]) & set(validation["group_id"]))
            ),
            "vocab_size": len(vocabulary),
            "epochs_requested": int(config["epochs"]),
            "epochs_trained": len(history),
            "best_epoch": best_epoch,
            "monitor": monitor,
            "class_weighting": class_weighting,
            "class_weights": (
                {
                    label: float(class_weight_values[index])
                    for index, label in enumerate(labels)
                }
                if class_weight_values is not None
                else None
            ),
            "best_monitor_value": best_metric,
            "final_validation_loss": validation_loss,
            "history": history,
            "preprocessing_seconds": preprocessing_seconds,
            "training_seconds": training_seconds,
            "inference_seconds": inference_seconds,
            "inference_seconds_per_sample": inference_seconds / len(validation),
            "fold_seconds": fold_seconds,
            "python_tracemalloc_peak_bytes": int(python_peak_memory_bytes),
            "peak_cuda_memory_allocated_bytes": cuda_peak_allocated,
            "peak_cuda_memory_reserved_bytes": cuda_peak_reserved,
            "total_parameters": total_parameters,
            "trainable_parameters": trainable_parameters,
            "prediction_distribution": dict(Counter(y_pred)),
            "checkpoint_path": str(checkpoint_path),
            "vocabulary_path": str(vocabulary_path),
            "labels_path": str(labels_path),
            "artifact_size_bytes": artifact_size_bytes,
            "config": config,
            **embedding_metadata,
        }
    )
    write_json(metrics_directory / f"fold_{fold}.json", metrics)
    save_training_history(
        history,
        figures_directory / f"training_history_fold_{fold}.png",
        title=f"{configuration_name} - fold {fold}",
    )

    probability_columns = [f"probability_{safe_slug(label)}" for label in labels]
    prediction_rows: list[dict[str, object]] = []
    for row_index, (_, row) in enumerate(validation.iterrows()):
        output_row: dict[str, object] = {
            "lyric_id": str(row["lyric_id"]),
            "group_id": str(row["group_id"]),
            "genre": str(row["genre"]),
            "prediction": y_pred[row_index],
            "fold": fold,
            "protocol": "artist",
            "configuration": configuration_name,
        }
        for column, value in zip(
            probability_columns, probabilities[row_index], strict=True
        ):
            output_row[column] = float(value)
        prediction_rows.append(output_row)

    model.to("cpu")
    del model, optimizer, criterion, train_loader, validation_loader
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metrics, prediction_rows


def run_configuration(
    data,
    *,
    configuration_name: str,
    config: dict[str, object],
    fold_indices: list[int],
    n_splits: int,
    random_state: int,
    device,
    class_weighting: str,
    monitor_f1_for_all: bool,
    model_root: Path,
    metrics_root: Path,
    predictions_root: Path,
    figures_root: Path,
) -> dict[str, object]:
    labels = sorted(str(label) for label in data["genre"].unique())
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
            configuration_name=configuration_name,
            config=config,
            fold=fold,
            labels=labels,
            random_state=random_state,
            device=device,
            class_weighting=class_weighting,
            monitor_f1_for_all=monitor_f1_for_all,
            model_directory=model_root / configuration_name / f"fold_{fold}",
            metrics_directory=metrics_root / configuration_name,
            figures_directory=figures_root / configuration_name,
        )
        fold_metrics.append(metrics)
        prediction_rows.extend(rows)

    development = data[data["split"] == "development"]
    expected_ids = set(
        development.loc[development["artist_fold"].isin(fold_indices), "lyric_id"]
    )
    predicted_ids = {str(row["lyric_id"]) for row in prediction_rows}
    if len(prediction_rows) != len(expected_ids) or predicted_ids != expected_ids:
        raise RuntimeError("OOF predictions do not cover the selected folds exactly once")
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
    predictions_path = predictions_root / f"{configuration_name}_oof.csv"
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
        figures_root / configuration_name / "confusion_matrix_oof.png",
        title=f"OOF - {configuration_name} - folds por artista",
    )
    summary: dict[str, object] = {
        "configuration": configuration_name,
        "protocol": "artist",
        "fold_column": "artist_fold",
        "folds_requested": n_splits,
        "folds_completed": fold_indices,
        "full_cross_validation": fold_indices == list(range(n_splits)),
        "random_state": random_state,
        "class_weighting": class_weighting,
        "monitor_f1_for_all": monitor_f1_for_all,
        "input_columns": ["lyrics"],
        "target_column": "genre",
        "control_columns": [
            "lyric_id",
            "group_id",
            "split",
            "artist_fold",
            "song_fold",
        ],
        "test_evaluated": False,
        "config": config,
        "fold_summary": fold_metric_summary(fold_metrics),
        "oof_metrics": oof_metrics,
        "folds": fold_metrics,
        "preprocessing_seconds_total": sum(
            float(item["preprocessing_seconds"]) for item in fold_metrics
        ),
        "training_seconds_total": sum(
            float(item["training_seconds"]) for item in fold_metrics
        ),
        "inference_seconds_total": sum(
            float(item["inference_seconds"]) for item in fold_metrics
        ),
        "fold_seconds_total": sum(
            float(item["fold_seconds"]) for item in fold_metrics
        ),
        "artifact_size_bytes_total": sum(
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
        "oof_predictions_path": str(predictions_path),
        "model_directory": str(model_root / configuration_name),
    }
    metrics_root.mkdir(parents=True, exist_ok=True)
    summary_path = metrics_root / f"{configuration_name}_summary.json"
    summary["summary_path"] = str(summary_path)
    write_json(summary_path, summary)
    return summary


def comparison_row(summary: dict[str, object]) -> dict[str, object]:
    fold_summary = summary["fold_summary"]
    oof_metrics = summary["oof_metrics"]
    assert isinstance(fold_summary, dict)
    assert isinstance(oof_metrics, dict)
    return {
        "configuration": summary["configuration"],
        "protocol": summary["protocol"],
        "folds_completed": len(summary["folds_completed"]),
        "full_cross_validation": summary["full_cross_validation"],
        "f1_macro_mean": fold_summary["f1_macro_mean"],
        "f1_macro_std": fold_summary["f1_macro_std"],
        "accuracy_mean": fold_summary["accuracy_mean"],
        "accuracy_std": fold_summary["accuracy_std"],
        "oof_f1_macro": oof_metrics["f1_macro"],
        "oof_accuracy": oof_metrics["accuracy"],
        "training_seconds_total": summary["training_seconds_total"],
        "inference_seconds_total": summary["inference_seconds_total"],
        "artifact_size_bytes_total": summary["artifact_size_bytes_total"],
        "peak_cuda_memory_allocated_bytes_max": summary[
            "peak_cuda_memory_allocated_bytes_max"
        ],
        "peak_cuda_memory_reserved_bytes_max": summary[
            "peak_cuda_memory_reserved_bytes_max"
        ],
        "test_evaluated": summary["test_evaluated"],
    }


def assert_fresh_experiment(paths: list[Path]) -> None:
    existing = [path for path in paths if path.exists()]
    if existing:
        joined = ", ".join(str(path) for path in existing)
        raise FileExistsError(
            f"Experiment outputs already exist: {joined}. Use a new experiment name."
        )


def run_experiment(
    data_path: Path,
    manifest_path: Path,
    *,
    experiment_name: str,
    configurations: list[str],
    fold_indices: list[int],
    n_splits: int,
    random_state: int,
    device_name: str,
    class_weighting: str = "none",
    monitor_f1_for_all: bool = False,
    models_base: Path = MODELS_DIR,
    metrics_base: Path = METRICS_DIR,
    predictions_base: Path = PREDICTIONS_DIR,
    figures_base: Path = FIGURES_DIR,
) -> dict[str, object]:
    ensure_project_dirs()
    unknown = set(configurations).difference(NEURAL_CONFIGURATIONS)
    if unknown:
        raise ValueError(f"Unknown neural configurations: {sorted(unknown)}")
    if not fold_indices:
        raise ValueError("At least one fold index is required")
    if class_weighting not in {"none", "balanced"}:
        raise ValueError(f"Unsupported class weighting: {class_weighting}")
    invalid_folds = set(fold_indices).difference(range(n_splits))
    if invalid_folds:
        raise ValueError(f"Invalid fold indices: {sorted(invalid_folds)}")
    fold_indices = sorted(set(fold_indices))
    for name in configurations:
        validate_configuration(name, NEURAL_CONFIGURATIONS[name])

    experiment_slug = safe_slug(experiment_name)
    model_root = models_base / "fixed_cv_neural" / experiment_slug
    metrics_root = metrics_base / "fixed_cv_neural" / experiment_slug
    predictions_root = predictions_base / "fixed_cv_neural" / experiment_slug
    figures_root = figures_base / "fixed_cv_neural" / experiment_slug
    assert_fresh_experiment(
        [model_root, metrics_root, predictions_root, figures_root]
    )

    data, manifest = load_fixed_benchmark(data_path, manifest_path)
    audit = validate_fixed_benchmark(data, manifest, n_splits)
    device = resolve_device(device_name)
    experiment_configuration = {
        "experiment_name": experiment_name,
        "experiment_slug": experiment_slug,
        "configurations": configurations,
        "configuration_details": {
            name: NEURAL_CONFIGURATIONS[name] for name in configurations
        },
        "n_splits": n_splits,
        "fold_indices": fold_indices,
        "random_state": random_state,
        "device": str(device),
        "class_weighting": class_weighting,
        "monitor_f1_for_all": monitor_f1_for_all,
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
        "vocabulary_fit_scope": "training partition of each fold only",
        "validation_protocol": "frozen artist-group folds",
        "test_evaluated": False,
        "probability_output": "softmax probabilities from the selected epoch",
    }
    model_root.mkdir(parents=True, exist_ok=True)
    write_json(
        model_root / "experiment_metadata.json",
        {
            "configuration": experiment_configuration,
            "data": data_report,
            "methodology": methodology,
        },
    )

    experiment_started = time.perf_counter()
    summaries: list[dict[str, object]] = []
    for configuration_name in configurations:
        print(f"Training configuration {configuration_name}...")
        summaries.append(
            run_configuration(
                data,
                configuration_name=configuration_name,
                config=NEURAL_CONFIGURATIONS[configuration_name],
                fold_indices=fold_indices,
                n_splits=n_splits,
                random_state=random_state,
                device=device,
                class_weighting=class_weighting,
                monitor_f1_for_all=monitor_f1_for_all,
                model_root=model_root,
                metrics_root=metrics_root,
                predictions_root=predictions_root,
                figures_root=figures_root,
            )
        )
    wall_seconds = time.perf_counter() - experiment_started
    comparison = [comparison_row(summary) for summary in summaries]
    metrics_root.mkdir(parents=True, exist_ok=True)
    comparison_path = metrics_root / "comparison.csv"
    write_csv(comparison_path, comparison, list(comparison[0]))
    report = {
        "configuration": experiment_configuration,
        "environment": environment_report(device),
        "data": data_report,
        "methodology": methodology,
        "wall_seconds": wall_seconds,
        "comparison": comparison,
        "summaries": summaries,
        "outputs": {
            "models": str(model_root),
            "metrics": str(metrics_root),
            "predictions": str(predictions_root),
            "figures": str(figures_root),
            "comparison": str(comparison_path),
        },
    }
    write_json(metrics_root / "experiment_report.json", report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=UFMG_BENCHMARK_DATA)
    parser.add_argument("--manifest", type=Path, default=UFMG_BENCHMARK_MANIFEST)
    parser.add_argument(
        "--experiment-name", default="ufmg_benchmark_cv5_neural_v1"
    )
    parser.add_argument(
        "--configurations",
        nargs="+",
        choices=list(NEURAL_CONFIGURATIONS),
        default=list(NEURAL_CONFIGURATIONS),
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--fold-indices", nargs="+", type=int)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--class-weighting",
        choices=["none", "balanced"],
        default="none",
        help="Calcula pesos de classe usando apenas o treino de cada fold.",
    )
    parser.add_argument(
        "--monitor-f1-for-all",
        action="store_true",
        help="Usa F1 macro para selecionar a epoca de todas as configuracoes.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fold_indices = args.fold_indices or list(range(args.folds))
    report = run_experiment(
        args.data,
        args.manifest,
        experiment_name=args.experiment_name,
        configurations=args.configurations,
        fold_indices=fold_indices,
        n_splits=args.folds,
        random_state=args.random_state,
        device_name=args.device,
        class_weighting=args.class_weighting,
        monitor_f1_for_all=args.monitor_f1_for_all,
    )
    for row in report["comparison"]:
        print(
            f"{row['configuration']}: "
            f"F1={float(row['f1_macro_mean']):.4f} "
            f"+/- {float(row['f1_macro_std']):.4f}"
        )
    print(f"Test evaluated: {report['methodology']['test_evaluated']}")


if __name__ == "__main__":
    main()
