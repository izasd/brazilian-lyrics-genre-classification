"""Evaluate frozen fold models once on the final test and build fold ensembles."""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Callable

from .config import (
    FIGURES_DIR,
    MANIFESTS_DIR,
    METRICS_DIR,
    PREDICTIONS_DIR,
    PROJECT_ROOT,
    UFMG_BENCHMARK_DATA,
    UFMG_BENCHMARK_MANIFEST,
    ensure_project_dirs,
)
from .evaluate import compute_metrics, save_confusion_matrix
from .io_utils import read_json, require_package, safe_slug, write_json
from .neural_models import build_torch_model, encode_text, resolve_device
from .train_bertimbau import (
    autocast_context,
    configure_trainable_layers,
    resolve_fp16,
)
from .train_fixed_cv_baselines import (
    environment_report as baseline_environment_report,
    file_sha256,
    load_fixed_benchmark,
    prediction_scores,
    validate_fixed_benchmark,
    write_csv,
)
from .train_fixed_cv_bertimbau import environment_report as bert_environment_report
from .train_fixed_cv_bertimbau_partial import restore_trainable_state


DEFAULT_CONFIG = MANIFESTS_DIR / "ufmg_final_evaluation_v1.json"
DEFAULT_LOCK = MANIFESTS_DIR / "ufmg_final_evaluation_artifacts_v1.json"
DEFAULT_EXPERIMENT_NAME = "ufmg_final_test_ensemble_v1"
FINAL_TEST_CONFIRMATION = "FINAL_TEST_LOCKED"
PREFLIGHT_TEXT = "texto sintetico exclusivo para verificar inferencia"
SUPPORTED_FAMILIES = {
    "sklearn",
    "torch_text",
    "bert_frozen",
    "bert_trainable",
}
METHOD_BY_OUTPUT_KIND = {
    "probability": "soft_voting",
    "decision_score": "mean_decision_score",
}
SUMMARY_METRICS = (
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "f1_weighted",
)


def resolve_project_path(path: str | Path, project_root: Path = PROJECT_ROOT) -> Path:
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = project_root / resolved
    return resolved.resolve()


def load_evaluation_config(path: Path) -> dict[str, Any]:
    config = read_json(path)
    validate_evaluation_config(config)
    return config


def validate_evaluation_config(config: dict[str, Any]) -> None:
    if int(config.get("schema_version", 0)) != 1:
        raise ValueError("Final-evaluation config must use schema_version 1")
    if config.get("test_used_for_selection") is not False:
        raise ValueError("The config must forbid test-based model selection")

    benchmark = config.get("benchmark")
    if not isinstance(benchmark, dict):
        raise ValueError("The config is missing benchmark metadata")
    required_benchmark = {
        "sha256",
        "manifest_sha256",
        "split",
        "expected_rows",
        "expected_groups",
        "labels",
    }
    missing_benchmark = required_benchmark.difference(benchmark)
    if missing_benchmark:
        raise ValueError(
            f"Benchmark config is missing: {sorted(missing_benchmark)}"
        )
    if benchmark["split"] != "test":
        raise ValueError("Final evaluation must target the frozen test split")
    labels = benchmark["labels"]
    if not isinstance(labels, list) or labels != sorted(set(labels)):
        raise ValueError("Benchmark labels must be a sorted unique list")
    if int(benchmark["expected_rows"]) < 1 or int(benchmark["expected_groups"]) < 1:
        raise ValueError("Expected test rows and groups must be positive")

    folds = config.get("folds")
    if not isinstance(folds, list) or folds != list(range(len(folds))):
        raise ValueError("Folds must be the contiguous list [0, ..., n-1]")
    if len(folds) < 2:
        raise ValueError("At least two folds are required for an ensemble")

    runtime_artifacts = config.get("evaluation_runtime_artifacts")
    if (
        not isinstance(runtime_artifacts, list)
        or not runtime_artifacts
        or any(not isinstance(path, str) or not path for path in runtime_artifacts)
    ):
        raise ValueError(
            "Evaluation runtime artifacts must be a non-empty list of paths"
        )
    if len(runtime_artifacts) != len(set(runtime_artifacts)):
        raise ValueError("Evaluation runtime artifact paths must be unique")

    models = config.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("At least one frozen model specification is required")
    names = [spec.get("name") for spec in models]
    if len(names) != len(set(names)) or any(not name for name in names):
        raise ValueError("Model specification names must be non-empty and unique")

    for spec in models:
        family = spec.get("family")
        if family not in SUPPORTED_FAMILIES:
            raise ValueError(f"Unsupported final-evaluation family: {family!r}")
        output_kind = spec.get("output_kind")
        expected_method = METHOD_BY_OUTPUT_KIND.get(output_kind)
        if expected_method is None:
            raise ValueError(f"Unsupported output kind: {output_kind!r}")
        if spec.get("ensemble_method") != expected_method:
            raise ValueError(
                f"{spec['name']} must use {expected_method} for {output_kind}"
            )
        if not isinstance(spec.get("training_report"), str):
            raise ValueError(f"{spec['name']} is missing its training report")
        selector = spec.get("training_selector")
        if not isinstance(selector, dict) or not selector:
            raise ValueError(f"{spec['name']} needs a training selector")
        fold_artifacts = spec.get("fold_artifacts")
        if not isinstance(fold_artifacts, dict) or not fold_artifacts:
            raise ValueError(f"{spec['name']} needs fold artifacts")
        if any("{fold}" not in value for value in fold_artifacts.values()):
            raise ValueError(
                f"Every fold artifact for {spec['name']} must contain {{fold}}"
            )
        shared_artifacts = spec.get("shared_artifacts", {})
        if not isinstance(shared_artifacts, dict):
            raise ValueError(f"Shared artifacts for {spec['name']} must be an object")

        required_fold_keys = {
            "sklearn": {"model"},
            "torch_text": {"model", "vocabulary", "labels"},
            "bert_frozen": {"checkpoint"},
            "bert_trainable": {"checkpoint"},
        }[family]
        missing_keys = required_fold_keys.difference(fold_artifacts)
        if missing_keys:
            raise ValueError(
                f"{spec['name']} is missing fold artifacts: {sorted(missing_keys)}"
            )
        if family.startswith("bert_"):
            required_shared = {"labels", "tokenizer", "tokenizer_config", "base_config"}
            missing_shared = required_shared.difference(shared_artifacts)
            if missing_shared:
                raise ValueError(
                    f"{spec['name']} is missing shared artifacts: "
                    f"{sorted(missing_shared)}"
                )
            for key in ("model_name", "model_revision", "max_len", "batch_size"):
                if key not in spec:
                    raise ValueError(f"{spec['name']} is missing {key}")
        if family == "bert_trainable" and spec.get("trainable_encoder_layers") not in {
            -1,
            1,
        }:
            raise ValueError(
                "Trainable BERT specs must select one layer or full fine-tuning"
            )


def _training_summary(report: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    selector = spec["training_selector"]
    summaries = report.get("summaries")
    if not isinstance(summaries, list):
        raise ValueError(f"Training report for {spec['name']} has no summaries")
    matches = [
        summary
        for summary in summaries
        if all(summary.get(key) == value for key, value in selector.items())
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Training selector for {spec['name']} matched {len(matches)} summaries"
        )
    return matches[0]


def validate_training_report(
    report_path: Path,
    spec: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    report = read_json(report_path)
    benchmark = config["benchmark"]
    data_report = report.get("data", {})
    if data_report.get("sha256") != benchmark["sha256"]:
        raise ValueError(f"Benchmark hash mismatch in {spec['name']} training report")
    if data_report.get("manifest_sha256") != benchmark["manifest_sha256"]:
        raise ValueError(f"Manifest hash mismatch in {spec['name']} training report")
    if report.get("methodology", {}).get("test_evaluated") is not False:
        raise ValueError(f"Training report for {spec['name']} accessed the test")

    summary = _training_summary(report, spec)
    if summary.get("test_evaluated") is not False:
        raise ValueError(f"Training summary for {spec['name']} accessed the test")
    folds = config["folds"]
    if "full_cross_validation" in summary:
        if summary["full_cross_validation"] is not True:
            raise ValueError(f"{spec['name']} did not finish full cross-validation")
        completed = summary.get("folds_completed")
        if isinstance(completed, list) and completed != folds:
            raise ValueError(f"{spec['name']} completed unexpected folds")
    elif int(summary.get("n_splits", 0)) != len(folds):
        raise ValueError(f"{spec['name']} did not use all configured folds")
    if summary.get("score_kind", spec["output_kind"]) != spec["output_kind"]:
        raise ValueError(f"Output kind mismatch for {spec['name']}")
    return summary


def _format_artifact_pattern(pattern: str, fold: int) -> str:
    return pattern.format(fold=fold).replace("\\", "/")


def artifact_paths_for_spec(
    spec: dict[str, Any],
    folds: list[int],
    *,
    project_root: Path = PROJECT_ROOT,
    include_report: bool = False,
) -> list[Path]:
    paths: set[Path] = set()
    if include_report:
        paths.add(resolve_project_path(spec["training_report"], project_root))
    for value in spec.get("shared_artifacts", {}).values():
        paths.add(resolve_project_path(value, project_root))
    for fold in folds:
        for pattern in spec["fold_artifacts"].values():
            paths.add(
                resolve_project_path(
                    _format_artifact_pattern(pattern, fold), project_root
                )
            )
    return sorted(paths, key=lambda path: str(path).lower())


def prepare_artifact_lock(
    config_path: Path,
    lock_path: Path,
    *,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    config_path = resolve_project_path(config_path, project_root)
    lock_path = resolve_project_path(lock_path, project_root)
    if lock_path.exists():
        raise FileExistsError(f"Artifact lock already exists: {lock_path}")
    config = load_evaluation_config(config_path)
    owners: dict[Path, set[str]] = {}
    for value in config["evaluation_runtime_artifacts"]:
        path = resolve_project_path(value, project_root)
        owners.setdefault(path, set()).add("evaluation_runtime")
    for spec in config["models"]:
        report_path = resolve_project_path(spec["training_report"], project_root)
        if not report_path.is_file():
            raise FileNotFoundError(report_path)
        validate_training_report(report_path, spec, config)
        for path in artifact_paths_for_spec(
            spec,
            config["folds"],
            project_root=project_root,
            include_report=True,
        ):
            owners.setdefault(path, set()).add(spec["name"])

    artifacts: list[dict[str, Any]] = []
    for path in sorted(owners, key=lambda item: str(item).lower()):
        if not path.is_file():
            raise FileNotFoundError(path)
        try:
            relative = path.relative_to(project_root.resolve()).as_posix()
        except ValueError:
            relative = str(path)
        artifacts.append(
            {
                "path": relative,
                "size_bytes": path.stat().st_size,
                "sha256": file_sha256(path),
                "owners": sorted(owners[path]),
            }
        )

    lock = {
        "schema_version": 1,
        "evaluation_config": config_path.relative_to(project_root.resolve()).as_posix(),
        "evaluation_config_sha256": file_sha256(config_path),
        "benchmark_sha256": config["benchmark"]["sha256"],
        "manifest_sha256": config["benchmark"]["manifest_sha256"],
        "folds": config["folds"],
        "models": [spec["name"] for spec in config["models"]],
        "artifact_count": len(artifacts),
        "artifact_size_bytes_total": sum(item["size_bytes"] for item in artifacts),
        "artifacts": artifacts,
        "test_data_loaded": False,
        "test_evaluated": False,
    }
    write_json(lock_path, lock)
    return lock


def validate_artifact_lock(
    config_path: Path,
    lock_path: Path,
    *,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    config_path = resolve_project_path(config_path, project_root)
    lock_path = resolve_project_path(lock_path, project_root)
    config = load_evaluation_config(config_path)
    lock = read_json(lock_path)
    if lock.get("schema_version") != 1:
        raise ValueError("Artifact lock must use schema_version 1")
    if lock.get("evaluation_config_sha256") != file_sha256(config_path):
        raise ValueError("Evaluation config changed after the artifact lock was created")
    if lock.get("test_data_loaded") is not False or lock.get("test_evaluated") is not False:
        raise ValueError("Artifact lock must be created without loading the final test")

    expected_paths: set[str] = set()
    for value in config["evaluation_runtime_artifacts"]:
        path = resolve_project_path(value, project_root)
        try:
            expected_paths.add(path.relative_to(project_root.resolve()).as_posix())
        except ValueError:
            expected_paths.add(str(path))
    for spec in config["models"]:
        for path in artifact_paths_for_spec(
            spec,
            config["folds"],
            project_root=project_root,
            include_report=True,
        ):
            try:
                expected_paths.add(path.relative_to(project_root.resolve()).as_posix())
            except ValueError:
                expected_paths.add(str(path))
    records = lock.get("artifacts")
    if not isinstance(records, list):
        raise ValueError("Artifact lock has no artifact records")
    locked_paths = {record.get("path") for record in records}
    if locked_paths != expected_paths:
        raise ValueError("Artifact lock paths differ from the evaluation config")

    started = time.perf_counter()
    for record in records:
        path = resolve_project_path(record["path"], project_root)
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size != int(record["size_bytes"]):
            raise ValueError(f"Artifact size changed: {record['path']}")
        if file_sha256(path) != record["sha256"]:
            raise ValueError(f"Artifact hash changed: {record['path']}")
    return {
        "artifact_count": len(records),
        "artifact_size_bytes_total": sum(
            int(record["size_bytes"]) for record in records
        ),
        "validation_seconds": time.perf_counter() - started,
        "test_data_loaded": False,
        "test_evaluated": False,
    }


def aggregate_fold_outputs(
    fold_outputs,
    *,
    output_kind: str,
    ensemble_method: str,
):
    np = require_package("numpy")
    expected_method = METHOD_BY_OUTPUT_KIND.get(output_kind)
    if ensemble_method != expected_method:
        raise ValueError(
            f"{output_kind} outputs require ensemble method {expected_method}"
        )
    scores = np.asarray(fold_outputs, dtype=float)
    if scores.ndim != 3 or scores.shape[0] < 2:
        raise ValueError("Fold outputs must have shape [fold, sample, class]")
    if not np.isfinite(scores).all():
        raise ValueError("Fold outputs contain non-finite values")
    if output_kind == "probability":
        if (scores < -1e-7).any() or (scores > 1.0 + 1e-7).any():
            raise ValueError("Probability outputs must be between zero and one")
        row_sums = scores.sum(axis=2)
        if not np.allclose(row_sums, 1.0, atol=1e-4):
            raise ValueError("Probability rows must sum to one")
    return scores.mean(axis=0)


def _artifact_path(
    spec: dict[str, Any],
    key: str,
    *,
    fold: int | None = None,
    project_root: Path = PROJECT_ROOT,
) -> Path:
    if fold is None:
        value = spec["shared_artifacts"][key]
    else:
        value = _format_artifact_pattern(spec["fold_artifacts"][key], fold)
    return resolve_project_path(value, project_root)


def predict_sklearn_fold(
    *,
    spec: dict[str, Any],
    fold: int,
    texts: list[str],
    labels: list[str],
    device,
    project_root: Path,
    benchmark: dict[str, Any],
) -> dict[str, Any]:
    del device, benchmark
    joblib = require_package("joblib")
    model_path = _artifact_path(spec, "model", fold=fold, project_root=project_root)
    load_started = time.perf_counter()
    pipeline = joblib.load(model_path)
    load_seconds = time.perf_counter() - load_started
    inference_started = time.perf_counter()
    _, scores, score_kind = prediction_scores(
        pipeline, texts, str(spec["classifier"]), labels
    )
    inference_seconds = time.perf_counter() - inference_started
    if score_kind != spec["output_kind"]:
        raise RuntimeError(f"Unexpected output kind for {spec['name']}")
    return {
        "scores": scores,
        "output_kind": score_kind,
        "load_seconds": load_seconds,
        "preprocessing_seconds": 0.0,
        "inference_seconds": inference_seconds,
        "peak_cuda_memory_allocated_bytes": None,
        "peak_cuda_memory_reserved_bytes": None,
    }


def predict_torch_text_fold(
    *,
    spec: dict[str, Any],
    fold: int,
    texts: list[str],
    labels: list[str],
    device,
    project_root: Path,
    benchmark: dict[str, Any],
) -> dict[str, Any]:
    del benchmark
    np = require_package("numpy")
    torch = require_package("torch")
    model_path = _artifact_path(spec, "model", fold=fold, project_root=project_root)
    vocabulary_path = _artifact_path(
        spec, "vocabulary", fold=fold, project_root=project_root
    )
    labels_path = _artifact_path(spec, "labels", fold=fold, project_root=project_root)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    load_started = time.perf_counter()
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    vocabulary = read_json(vocabulary_path)["vocabulary"]
    stored_labels = read_json(labels_path)["labels"]
    if stored_labels != labels:
        raise RuntimeError(f"Label order mismatch for {spec['name']} fold {fold}")
    if int(checkpoint["fold"]) != fold:
        raise RuntimeError(f"Checkpoint fold mismatch for {spec['name']}")
    if checkpoint["configuration_name"] != spec["training_selector"]["configuration"]:
        raise RuntimeError(f"Checkpoint configuration mismatch for {spec['name']}")
    model = build_torch_model(
        str(checkpoint["model_kind"]),
        vocab_size=int(checkpoint["vocab_size"]),
        num_classes=int(checkpoint["num_classes"]),
        embedding_dim=int(checkpoint["embedding_dim"]),
        hidden_dim=int(checkpoint["hidden_dim"]),
        dropout=float(checkpoint["dropout"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    load_seconds = time.perf_counter() - load_started

    preprocessing_started = time.perf_counter()
    encoded = np.asarray(
        [encode_text(text, vocabulary, int(checkpoint["max_len"])) for text in texts],
        dtype="int64",
    )
    inputs = torch.tensor(encoded, dtype=torch.long)
    preprocessing_seconds = time.perf_counter() - preprocessing_started
    batch_size = int(spec.get("batch_size", 128))
    probabilities: list[list[float]] = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inference_started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(inputs), batch_size):
            logits = model(inputs[start : start + batch_size].to(device))
            probabilities.extend(torch.softmax(logits.float(), dim=1).cpu().tolist())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inference_seconds = time.perf_counter() - inference_started
    peak_allocated = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
    )
    peak_reserved = (
        int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None
    )
    model.to("cpu")
    del model, checkpoint, inputs
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return {
        "scores": probabilities,
        "output_kind": "probability",
        "load_seconds": load_seconds,
        "preprocessing_seconds": preprocessing_seconds,
        "inference_seconds": inference_seconds,
        "peak_cuda_memory_allocated_bytes": peak_allocated,
        "peak_cuda_memory_reserved_bytes": peak_reserved,
    }


def _load_bert_model(
    spec: dict[str, Any],
    labels: list[str],
    device,
    project_root: Path,
):
    transformers = require_package("transformers")
    label_to_id = {label: index for index, label in enumerate(labels)}
    tokenizer_directory = _artifact_path(
        spec, "tokenizer", project_root=project_root
    ).parent
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        tokenizer_directory,
        do_lower_case=False,
        local_files_only=True,
    )
    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        spec["model_name"],
        revision=spec["model_revision"],
        local_files_only=True,
        num_labels=len(labels),
        id2label={index: label for label, index in label_to_id.items()},
        label2id=label_to_id,
        ignore_mismatched_sizes=True,
    )
    trainable_layers = 0
    if spec["family"] == "bert_trainable":
        trainable_layers = int(spec["trainable_encoder_layers"])
    configure_trainable_layers(model, trainable_layers)
    resolved_revision = getattr(model.config, "_commit_hash", None)
    if resolved_revision != spec["model_revision"]:
        raise RuntimeError(
            f"Loaded BERT revision {resolved_revision!r} differs from the lock"
        )
    return tokenizer, model.to(device)


def predict_bert_fold(
    *,
    spec: dict[str, Any],
    fold: int,
    texts: list[str],
    labels: list[str],
    device,
    project_root: Path,
    benchmark: dict[str, Any],
) -> dict[str, Any]:
    torch = require_package("torch")
    checkpoint_path = _artifact_path(
        spec, "checkpoint", fold=fold, project_root=project_root
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    load_started = time.perf_counter()
    tokenizer, model = _load_bert_model(spec, labels, device, project_root)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if int(checkpoint["fold"]) != fold or checkpoint["labels"] != labels:
        raise RuntimeError(f"BERT checkpoint metadata mismatch for {spec['name']}")
    if spec["family"] == "bert_frozen":
        if checkpoint["base_model_revision"] != spec["model_revision"]:
            raise RuntimeError("Frozen BERT revision differs from the evaluation lock")
        model.classifier.load_state_dict(checkpoint["classifier_state_dict"])
    else:
        if checkpoint["base_model_revision"] != spec["model_revision"]:
            raise RuntimeError("Trainable BERT revision differs from the evaluation lock")
        if checkpoint["benchmark_sha256"] != benchmark["sha256"]:
            raise RuntimeError("Trainable BERT benchmark hash mismatch")
        if checkpoint["manifest_sha256"] != benchmark["manifest_sha256"]:
            raise RuntimeError("Trainable BERT manifest hash mismatch")
        restore_trainable_state(model, checkpoint["trainable_state_dict"])
    del checkpoint
    model.eval()
    load_seconds = time.perf_counter() - load_started

    preprocessing_started = time.perf_counter()
    encoded = tokenizer(
        texts,
        truncation=True,
        padding="max_length",
        max_length=int(spec["max_len"]),
        return_tensors="pt",
    )
    preprocessing_seconds = time.perf_counter() - preprocessing_started
    use_fp16 = resolve_fp16(str(spec.get("mixed_precision", "none")), device.type)
    batch_size = int(spec["batch_size"])
    probabilities: list[list[float]] = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inference_started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            with autocast_context(torch, device, use_fp16):
                output = model(
                    input_ids=encoded["input_ids"][start : start + batch_size].to(device),
                    attention_mask=encoded["attention_mask"][
                        start : start + batch_size
                    ].to(device),
                )
            probabilities.extend(
                torch.softmax(output.logits.float(), dim=1).cpu().tolist()
            )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inference_seconds = time.perf_counter() - inference_started
    peak_allocated = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
    )
    peak_reserved = (
        int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None
    )
    model.to("cpu")
    del model, tokenizer, encoded
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return {
        "scores": probabilities,
        "output_kind": "probability",
        "load_seconds": load_seconds,
        "preprocessing_seconds": preprocessing_seconds,
        "inference_seconds": inference_seconds,
        "peak_cuda_memory_allocated_bytes": peak_allocated,
        "peak_cuda_memory_reserved_bytes": peak_reserved,
    }


FOLD_PREDICTORS: dict[str, Callable[..., dict[str, Any]]] = {
    "sklearn": predict_sklearn_fold,
    "torch_text": predict_torch_text_fold,
    "bert_frozen": predict_bert_fold,
    "bert_trainable": predict_bert_fold,
}


def preflight_artifacts(
    config_path: Path,
    lock_path: Path,
    *,
    device_name: str,
    project_root: Path = PROJECT_ROOT,
    predictors: dict[str, Callable[..., dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Load one frozen fold per model using synthetic text only."""
    config_path = resolve_project_path(config_path, project_root)
    lock_path = resolve_project_path(lock_path, project_root)
    config = load_evaluation_config(config_path)
    lock_validation = validate_artifact_lock(
        config_path, lock_path, project_root=project_root
    )
    device = resolve_device(device_name)
    predictors = predictors or FOLD_PREDICTORS
    fold = int(config["folds"][0])
    checks: list[dict[str, Any]] = []
    for spec in config["models"]:
        output = predictors[spec["family"]](
            spec=spec,
            fold=fold,
            texts=[PREFLIGHT_TEXT],
            labels=config["benchmark"]["labels"],
            device=device,
            project_root=project_root,
            benchmark=config["benchmark"],
        )
        if output.get("output_kind") != spec["output_kind"]:
            raise RuntimeError(f"Output kind mismatch for {spec['name']} preflight")
        scores = _validate_fold_scores(
            output["scores"], 1, config["benchmark"]["labels"], spec["output_kind"]
        )
        checks.append(
            {
                "configuration": spec["name"],
                "family": spec["family"],
                "fold_checked": fold,
                "output_kind": spec["output_kind"],
                "output_shape": list(scores.shape),
                "load_seconds": float(output.get("load_seconds", 0.0)),
                "preprocessing_seconds": float(
                    output.get("preprocessing_seconds", 0.0)
                ),
                "inference_seconds": float(output.get("inference_seconds", 0.0)),
                "peak_cuda_memory_allocated_bytes": output.get(
                    "peak_cuda_memory_allocated_bytes"
                ),
                "peak_cuda_memory_reserved_bytes": output.get(
                    "peak_cuda_memory_reserved_bytes"
                ),
            }
        )
    return {
        "configuration_sha256": file_sha256(config_path),
        "artifact_lock_sha256": file_sha256(lock_path),
        "artifact_lock_validation": lock_validation,
        "device": str(device),
        "synthetic_rows": 1,
        "all_artifacts_hash_validated": True,
        "test_data_loaded": False,
        "test_evaluated": False,
        "checks": checks,
    }


def _validate_fold_scores(scores, expected_rows: int, labels: list[str], output_kind: str):
    np = require_package("numpy")
    values = np.asarray(scores, dtype=float)
    if values.shape != (expected_rows, len(labels)):
        raise RuntimeError(
            f"Unexpected score shape {values.shape}; "
            f"expected {(expected_rows, len(labels))}"
        )
    if not np.isfinite(values).all():
        raise RuntimeError("Model output contains non-finite values")
    if output_kind == "probability":
        if (values < -1e-7).any() or (values > 1.0 + 1e-7).any():
            raise RuntimeError("Probability output is outside [0, 1]")
        if not np.allclose(values.sum(axis=1), 1.0, atol=1e-4):
            raise RuntimeError("Probability output does not sum to one")
    return values


def _prediction_rows(
    test,
    labels: list[str],
    scores,
    predictions: list[str],
    *,
    output_kind: str,
    fold: int | None,
    ensemble_method: str | None,
) -> tuple[list[dict[str, Any]], list[str]]:
    prefix = "probability" if output_kind == "probability" else "score"
    score_fields = [f"{prefix}_{safe_slug(label)}" for label in labels]
    rows: list[dict[str, Any]] = []
    for row_index, (_, source) in enumerate(test.iterrows()):
        row: dict[str, Any] = {
            "lyric_id": str(source["lyric_id"]),
            "group_id": str(source["group_id"]),
            "genre": str(source["genre"]),
            "prediction": predictions[row_index],
            "fold": "ensemble" if fold is None else fold,
            "ensemble_method": ensemble_method or "individual",
        }
        for column, value in zip(score_fields, scores[row_index], strict=True):
            row[column] = float(value)
        rows.append(row)
    return rows, score_fields


def evaluate_model_spec(
    test,
    spec: dict[str, Any],
    config: dict[str, Any],
    *,
    device,
    metrics_root: Path,
    predictions_root: Path,
    figures_root: Path,
    project_root: Path = PROJECT_ROOT,
    predictors: dict[str, Callable[..., dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    np = require_package("numpy")
    predictors = predictors or FOLD_PREDICTORS
    predictor = predictors[spec["family"]]
    labels = config["benchmark"]["labels"]
    true_labels = test["genre"].astype(str).tolist()
    model_slug = safe_slug(spec["name"])
    model_metrics_root = metrics_root / model_slug
    model_predictions_root = predictions_root / model_slug
    model_figures_root = figures_root / model_slug
    fold_scores = []
    fold_metrics: list[dict[str, Any]] = []

    for fold in config["folds"]:
        output = predictor(
            spec=spec,
            fold=fold,
            texts=test["lyrics"].astype(str).tolist(),
            labels=labels,
            device=device,
            project_root=project_root,
            benchmark=config["benchmark"],
        )
        if output.get("output_kind") != spec["output_kind"]:
            raise RuntimeError(f"Output kind mismatch for {spec['name']} fold {fold}")
        scores = _validate_fold_scores(
            output["scores"], len(test), labels, spec["output_kind"]
        )
        fold_scores.append(scores)
        prediction_ids = scores.argmax(axis=1)
        predictions = [labels[int(index)] for index in prediction_ids]
        metrics = compute_metrics(true_labels, predictions)
        metrics.update(
            {
                "configuration": spec["name"],
                "family": spec["family"],
                "fold": fold,
                "output_kind": spec["output_kind"],
                "role": "individual_fold_descriptive_only",
                "used_for_selection": False,
                "test_rows": len(test),
                "load_seconds": float(output.get("load_seconds", 0.0)),
                "preprocessing_seconds": float(
                    output.get("preprocessing_seconds", 0.0)
                ),
                "inference_seconds": float(output.get("inference_seconds", 0.0)),
                "inference_seconds_per_sample": float(
                    output.get("inference_seconds", 0.0)
                )
                / len(test),
                "peak_cuda_memory_allocated_bytes": output.get(
                    "peak_cuda_memory_allocated_bytes"
                ),
                "peak_cuda_memory_reserved_bytes": output.get(
                    "peak_cuda_memory_reserved_bytes"
                ),
            }
        )
        fold_metrics.append(metrics)
        write_json(model_metrics_root / f"fold_{fold}.json", metrics)
        rows, score_fields = _prediction_rows(
            test,
            labels,
            scores,
            predictions,
            output_kind=spec["output_kind"],
            fold=fold,
            ensemble_method=None,
        )
        write_csv(
            model_predictions_root / f"fold_{fold}.csv",
            rows,
            [
                "lyric_id",
                "group_id",
                "genre",
                "prediction",
                "fold",
                "ensemble_method",
                *score_fields,
            ],
        )
        save_confusion_matrix(
            true_labels,
            predictions,
            labels,
            model_figures_root / f"confusion_matrix_fold_{fold}.png",
            title=f"Teste final - {spec['name']} - fold {fold}",
        )

    aggregation_started = time.perf_counter()
    ensemble_scores = aggregate_fold_outputs(
        fold_scores,
        output_kind=spec["output_kind"],
        ensemble_method=spec["ensemble_method"],
    )
    ensemble_predictions = [
        labels[int(index)] for index in ensemble_scores.argmax(axis=1)
    ]
    aggregation_seconds = time.perf_counter() - aggregation_started
    ensemble_metrics = compute_metrics(true_labels, ensemble_predictions)
    ensemble_metrics.update(
        {
            "configuration": spec["name"],
            "family": spec["family"],
            "fold": "ensemble",
            "fold_count": len(config["folds"]),
            "output_kind": spec["output_kind"],
            "ensemble_method": spec["ensemble_method"],
            "used_for_selection": False,
            "test_rows": len(test),
            "aggregation_seconds": aggregation_seconds,
        }
    )
    ensemble_rows, score_fields = _prediction_rows(
        test,
        labels,
        ensemble_scores,
        ensemble_predictions,
        output_kind=spec["output_kind"],
        fold=None,
        ensemble_method=spec["ensemble_method"],
    )
    write_csv(
        model_predictions_root / "ensemble.csv",
        ensemble_rows,
        [
            "lyric_id",
            "group_id",
            "genre",
            "prediction",
            "fold",
            "ensemble_method",
            *score_fields,
        ],
    )
    write_json(model_metrics_root / "ensemble.json", ensemble_metrics)
    save_confusion_matrix(
        true_labels,
        ensemble_predictions,
        labels,
        model_figures_root / "confusion_matrix_ensemble.png",
        title=f"Teste final - ensemble - {spec['name']}",
    )

    metric_summary: dict[str, Any] = {"standard_deviation_ddof": 0}
    for metric in SUMMARY_METRICS:
        values = [float(item[metric]) for item in fold_metrics]
        metric_summary[f"{metric}_mean"] = mean(values)
        metric_summary[f"{metric}_std"] = pstdev(values)
    best_individual = max(fold_metrics, key=lambda item: float(item["f1_macro"]))
    artifact_paths = artifact_paths_for_spec(
        spec, config["folds"], project_root=project_root, include_report=False
    )
    load_seconds_total = sum(float(item["load_seconds"]) for item in fold_metrics)
    preprocessing_seconds_total = sum(
        float(item["preprocessing_seconds"]) for item in fold_metrics
    )
    inference_seconds_total = sum(
        float(item["inference_seconds"]) for item in fold_metrics
    )
    summary = {
        "configuration": spec["name"],
        "family": spec["family"],
        "output_kind": spec["output_kind"],
        "ensemble_method": spec["ensemble_method"],
        "folds": config["folds"],
        "test_rows": len(test),
        "test_evaluated": True,
        "test_used_for_selection": False,
        "individual_fold_summary": metric_summary,
        "individual_fold_metrics": fold_metrics,
        "best_individual_fold_descriptive": int(best_individual["fold"]),
        "best_individual_f1_macro_descriptive": float(best_individual["f1_macro"]),
        "ensemble_metrics": ensemble_metrics,
        "ensemble_delta_f1_vs_individual_mean": float(
            ensemble_metrics["f1_macro"] - metric_summary["f1_macro_mean"]
        ),
        "ensemble_delta_f1_vs_best_individual_descriptive": float(
            ensemble_metrics["f1_macro"] - best_individual["f1_macro"]
        ),
        "load_seconds_total": load_seconds_total,
        "preprocessing_seconds_total": preprocessing_seconds_total,
        "inference_seconds_total": inference_seconds_total,
        "ensemble_serial_seconds_total": (
            preprocessing_seconds_total + inference_seconds_total + aggregation_seconds
        ),
        "ensemble_serial_seconds_per_sample": (
            preprocessing_seconds_total + inference_seconds_total + aggregation_seconds
        )
        / len(test),
        "aggregation_seconds": aggregation_seconds,
        "artifact_size_bytes_total": sum(path.stat().st_size for path in artifact_paths),
        "artifact_paths": [str(path) for path in artifact_paths],
        "peak_cuda_memory_allocated_bytes_max": max(
            int(item["peak_cuda_memory_allocated_bytes"] or 0)
            for item in fold_metrics
        ),
        "peak_cuda_memory_reserved_bytes_max": max(
            int(item["peak_cuda_memory_reserved_bytes"] or 0)
            for item in fold_metrics
        ),
    }
    write_json(model_metrics_root / "summary.json", summary)
    return summary


def _comparison_row(summary: dict[str, Any]) -> dict[str, Any]:
    fold_summary = summary["individual_fold_summary"]
    ensemble = summary["ensemble_metrics"]
    return {
        "configuration": summary["configuration"],
        "family": summary["family"],
        "output_kind": summary["output_kind"],
        "ensemble_method": summary["ensemble_method"],
        "individual_f1_macro_mean": fold_summary["f1_macro_mean"],
        "individual_f1_macro_std": fold_summary["f1_macro_std"],
        "best_individual_fold_descriptive": summary[
            "best_individual_fold_descriptive"
        ],
        "best_individual_f1_macro_descriptive": summary[
            "best_individual_f1_macro_descriptive"
        ],
        "ensemble_f1_macro": ensemble["f1_macro"],
        "ensemble_accuracy": ensemble["accuracy"],
        "ensemble_delta_f1_vs_individual_mean": summary[
            "ensemble_delta_f1_vs_individual_mean"
        ],
        "ensemble_delta_f1_vs_best_individual_descriptive": summary[
            "ensemble_delta_f1_vs_best_individual_descriptive"
        ],
        "ensemble_serial_seconds_total": summary["ensemble_serial_seconds_total"],
        "ensemble_serial_seconds_per_sample": summary[
            "ensemble_serial_seconds_per_sample"
        ],
        "load_seconds_total": summary["load_seconds_total"],
        "artifact_size_bytes_total": summary["artifact_size_bytes_total"],
        "test_used_for_selection": False,
    }


def run_final_evaluation(
    config_path: Path,
    lock_path: Path,
    data_path: Path,
    manifest_path: Path,
    *,
    experiment_name: str,
    device_name: str,
    project_root: Path = PROJECT_ROOT,
    metrics_base: Path = METRICS_DIR,
    predictions_base: Path = PREDICTIONS_DIR,
    figures_base: Path = FIGURES_DIR,
    predictors: dict[str, Callable[..., dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    ensure_project_dirs()
    config_path = resolve_project_path(config_path, project_root)
    lock_path = resolve_project_path(lock_path, project_root)
    data_path = resolve_project_path(data_path, project_root)
    manifest_path = resolve_project_path(manifest_path, project_root)
    config = load_evaluation_config(config_path)
    lock_validation = validate_artifact_lock(
        config_path, lock_path, project_root=project_root
    )
    if file_sha256(data_path) != config["benchmark"]["sha256"]:
        raise ValueError("Final benchmark hash differs from the frozen config")
    if file_sha256(manifest_path) != config["benchmark"]["manifest_sha256"]:
        raise ValueError("Final manifest hash differs from the frozen config")

    experiment_slug = safe_slug(experiment_name)
    metrics_root = metrics_base / "fixed_test" / experiment_slug
    predictions_root = predictions_base / "fixed_test" / experiment_slug
    figures_root = figures_base / "fixed_test" / experiment_slug
    existing = [
        path for path in (metrics_root, predictions_root, figures_root) if path.exists()
    ]
    if existing:
        raise FileExistsError(
            "Final-test outputs already exist: "
            + ", ".join(str(path) for path in existing)
        )

    data, manifest = load_fixed_benchmark(data_path, manifest_path)
    audit = validate_fixed_benchmark(data, manifest, len(config["folds"]))
    test = (
        data[data["split"] == config["benchmark"]["split"]]
        .copy()
        .sort_values("lyric_id")
        .reset_index(drop=True)
    )
    if len(test) != int(config["benchmark"]["expected_rows"]):
        raise ValueError("Frozen test row count differs from the evaluation config")
    if test["group_id"].nunique() != int(config["benchmark"]["expected_groups"]):
        raise ValueError("Frozen test group count differs from the evaluation config")
    if sorted(test["genre"].astype(str).unique()) != config["benchmark"]["labels"]:
        raise ValueError("Frozen test labels differ from the evaluation config")

    device = resolve_device(device_name)
    evaluation_started = time.perf_counter()
    summaries = [
        evaluate_model_spec(
            test,
            spec,
            config,
            device=device,
            metrics_root=metrics_root,
            predictions_root=predictions_root,
            figures_root=figures_root,
            project_root=project_root,
            predictors=predictors,
        )
        for spec in config["models"]
    ]
    comparison = [_comparison_row(summary) for summary in summaries]
    comparison_path = metrics_root / "comparison.csv"
    write_csv(comparison_path, comparison, list(comparison[0]))
    report = {
        "configuration": config,
        "configuration_path": str(config_path),
        "configuration_sha256": file_sha256(config_path),
        "artifact_lock_path": str(lock_path),
        "artifact_lock_sha256": file_sha256(lock_path),
        "artifact_lock_validation": lock_validation,
        "environment": (
            bert_environment_report(device)
            if any(spec["family"].startswith("bert_") for spec in config["models"])
            else baseline_environment_report()
        ),
        "data": {
            "path": str(data_path),
            "sha256": file_sha256(data_path),
            "manifest_path": str(manifest_path),
            "manifest_sha256": file_sha256(manifest_path),
            "audit": audit,
            "evaluated_split": "test",
            "test_rows": len(test),
            "test_groups": int(test["group_id"].nunique()),
        },
        "methodology": {
            "input_columns": ["lyrics"],
            "target_column": "genre",
            "control_columns_not_used_as_features": [
                "lyric_id",
                "group_id",
                "split",
                "artist_fold",
                "song_fold",
            ],
            "models_frozen_before_test": True,
            "test_used_for_selection": False,
            "individual_fold_results": "descriptive_only",
            "probability_ensemble": "soft voting by arithmetic mean",
            "svm_ensemble": "mean raw decision score; not probability voting",
            "test_evaluated": True,
        },
        "wall_seconds": time.perf_counter() - evaluation_started,
        "comparison": comparison,
        "summaries": summaries,
        "outputs": {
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
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--prepare-lock",
        action="store_true",
        help="Hash frozen artifacts without loading the benchmark or final test.",
    )
    action.add_argument(
        "--validate-lock",
        action="store_true",
        help="Validate frozen artifact hashes without loading the benchmark or final test.",
    )
    action.add_argument(
        "--preflight-artifacts",
        action="store_true",
        help="Run fold-zero inference on synthetic text without loading the benchmark.",
    )
    action.add_argument(
        "--execute-final-test",
        action="store_true",
        help="Run the one-time final-test evaluation.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    parser.add_argument("--data", type=Path, default=UFMG_BENCHMARK_DATA)
    parser.add_argument("--manifest", type=Path, default=UFMG_BENCHMARK_MANIFEST)
    parser.add_argument("--experiment-name", default=DEFAULT_EXPERIMENT_NAME)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--confirm-final-test",
        help=f"Required for execution; must equal {FINAL_TEST_CONFIRMATION}.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.prepare_lock:
        lock = prepare_artifact_lock(args.config, args.lock)
        print(
            f"Locked {lock['artifact_count']} artifacts; "
            "final test data was not loaded."
        )
        return
    if args.validate_lock:
        validation = validate_artifact_lock(args.config, args.lock)
        print(
            f"Validated {validation['artifact_count']} artifacts; "
            "final test data was not loaded."
        )
        return
    if args.preflight_artifacts:
        preflight = preflight_artifacts(
            args.config,
            args.lock,
            device_name=args.device,
        )
        for check in preflight["checks"]:
            print(
                f"Preflight OK: {check['configuration']} "
                f"shape={check['output_shape']}"
            )
        print("Final test data was not loaded.")
        return
    if args.confirm_final_test != FINAL_TEST_CONFIRMATION:
        raise SystemExit(
            "Final test execution requires "
            f"--confirm-final-test {FINAL_TEST_CONFIRMATION}"
        )
    report = run_final_evaluation(
        args.config,
        args.lock,
        args.data,
        args.manifest,
        experiment_name=args.experiment_name,
        device_name=args.device,
    )
    print(f"Final-test configurations evaluated: {len(report['summaries'])}")
    print("Test used for selection: False")


if __name__ == "__main__":
    main()
