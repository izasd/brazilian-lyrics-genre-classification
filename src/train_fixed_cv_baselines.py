"""Train classical baselines with the frozen UFMG cross-validation folds."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import os
import platform
import sys
import time
import tracemalloc
from collections import defaultdict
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
from .train_baseline import build_pipeline, load_dataframe


PROTOCOL_COLUMNS = {
    "artist": "artist_fold",
    "song": "song_fold",
}
CONTROL_COLUMNS = (
    "lyric_id",
    "group_id",
    "genre",
    "split",
    "artist_fold",
    "song_fold",
)
SUMMARY_METRICS = (
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "f1_weighted",
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def environment_report() -> dict[str, object]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor()
        or os.environ.get("PROCESSOR_IDENTIFIER", "unknown"),
        "logical_cpu_count": os.cpu_count(),
        "device": "cpu",
        "packages": {
            "joblib": package_version("joblib"),
            "numpy": package_version("numpy"),
            "pandas": package_version("pandas"),
            "scikit-learn": package_version("scikit-learn"),
        },
    }


def load_manifest(path: Path):
    pd = require_package("pandas")
    manifest = pd.read_csv(path)
    missing = set(CONTROL_COLUMNS).difference(manifest.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    manifest = manifest[list(CONTROL_COLUMNS)].copy()
    for column in ("lyric_id", "group_id", "genre"):
        manifest[column] = manifest[column].astype(str)
    manifest["split"] = manifest["split"].astype(str).str.lower()
    for column in PROTOCOL_COLUMNS.values():
        manifest[column] = pd.to_numeric(manifest[column], errors="raise").astype(int)
    return manifest


def load_fixed_benchmark(data_path: Path, manifest_path: Path):
    pd = require_package("pandas")
    data = load_dataframe(data_path)
    missing = set(CONTROL_COLUMNS).difference(data.columns)
    if missing:
        raise ValueError(f"Benchmark is missing columns: {sorted(missing)}")
    for column in ("lyric_id", "group_id"):
        data[column] = data[column].astype(str)
    for column in PROTOCOL_COLUMNS.values():
        data[column] = pd.to_numeric(data[column], errors="raise").astype(int)
    manifest = load_manifest(manifest_path)
    return data, manifest


def validate_fixed_benchmark(data, manifest, n_splits: int) -> dict[str, object]:
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    if data["lyric_id"].duplicated().any():
        raise ValueError("Benchmark contains duplicate lyric_id values")
    if manifest["lyric_id"].duplicated().any():
        raise ValueError("Manifest contains duplicate lyric_id values")

    data_control = data[list(CONTROL_COLUMNS)].sort_values("lyric_id").reset_index(drop=True)
    manifest_control = (
        manifest[list(CONTROL_COLUMNS)].sort_values("lyric_id").reset_index(drop=True)
    )
    if not data_control.equals(manifest_control):
        raise ValueError("Benchmark control columns do not match the frozen manifest")

    split_values = set(data["split"])
    if split_values != {"development", "test"}:
        raise ValueError(
            "Frozen benchmark must contain only development and test splits"
        )
    development = data[data["split"] == "development"].copy()
    test = data[data["split"] == "test"].copy()
    if development.empty or test.empty:
        raise ValueError("Development and test splits must both be non-empty")

    development_groups = set(development["group_id"])
    test_groups = set(test["group_id"])
    overlap = development_groups & test_groups
    if overlap:
        raise ValueError(f"Found {len(overlap)} groups across development and test")

    expected_folds = set(range(n_splits))
    expected_genres = set(data["genre"])
    for fold_column in PROTOCOL_COLUMNS.values():
        if set(development[fold_column]) != expected_folds:
            raise ValueError(
                f"{fold_column} must contain exactly folds {sorted(expected_folds)}"
            )
        if set(test[fold_column]) != {-1}:
            raise ValueError(f"Test rows must use -1 in {fold_column}")
        for fold in expected_folds:
            genres = set(development.loc[development[fold_column] == fold, "genre"])
            if genres != expected_genres:
                raise ValueError(f"{fold_column} fold {fold} does not contain every genre")

    artist_fold_counts = development.groupby("group_id")["artist_fold"].nunique()
    artist_fold_conflicts = int((artist_fold_counts > 1).sum())
    if artist_fold_conflicts:
        raise ValueError(
            f"Found {artist_fold_conflicts} groups split across artist folds"
        )
    song_fold_counts = development.groupby("group_id")["song_fold"].nunique()

    return {
        "rows": int(len(data)),
        "development_rows": int(len(development)),
        "test_rows": int(len(test)),
        "groups": int(data["group_id"].nunique()),
        "development_groups": int(development["group_id"].nunique()),
        "test_groups": int(test["group_id"].nunique()),
        "development_test_group_overlap": 0,
        "artist_fold_group_conflicts": 0,
        "song_fold_groups_spanning_multiple_folds": int((song_fold_counts > 1).sum()),
        "genres": sorted(expected_genres),
        "n_splits": n_splits,
    }


def fold_partitions(data, protocol: str, n_splits: int):
    fold_column = PROTOCOL_COLUMNS[protocol]
    development = data[data["split"] == "development"]
    for fold in range(n_splits):
        train = development[development[fold_column] != fold].copy()
        validation = development[development[fold_column] == fold].copy()
        if train.empty or validation.empty:
            raise ValueError(f"Empty partition for {protocol} fold {fold}")
        if set(train["lyric_id"]) & set(validation["lyric_id"]):
            raise ValueError(f"Lyric overlap in {protocol} fold {fold}")
        if protocol == "artist":
            group_overlap = set(train["group_id"]) & set(validation["group_id"])
            if group_overlap:
                raise ValueError(
                    f"Found {len(group_overlap)} artist groups across fold {fold}"
                )
        yield fold, train, validation


def prediction_scores(pipeline, texts, classifier: str, labels: list[str]):
    np = require_package("numpy")
    fitted_classifier = pipeline.named_steps["classifier"]
    classes = [str(value) for value in fitted_classifier.classes_]
    if classifier == "logreg":
        raw_scores = pipeline.predict_proba(texts)
        score_kind = "probability"
    elif classifier == "linearsvc":
        raw_scores = pipeline.decision_function(texts)
        score_kind = "decision_score"
        if getattr(raw_scores, "ndim", 1) == 1:
            raw_scores = np.column_stack((-raw_scores, raw_scores))
    else:
        raise ValueError(f"Unsupported fixed-CV classifier: {classifier}")

    missing_labels = set(labels).difference(classes)
    if missing_labels:
        raise ValueError(f"Fold model is missing labels: {sorted(missing_labels)}")
    class_indices = [classes.index(label) for label in labels]
    ordered_scores = np.asarray(raw_scores)[:, class_indices]
    predictions = [labels[int(index)] for index in ordered_scores.argmax(axis=1)]
    return predictions, ordered_scores, score_kind


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fold_metric_summary(fold_metrics: list[dict[str, Any]]) -> dict[str, object]:
    summary: dict[str, object] = {"standard_deviation_ddof": 0}
    for metric_name in SUMMARY_METRICS:
        values = [float(item[metric_name]) for item in fold_metrics]
        summary[f"{metric_name}_mean"] = mean(values)
        summary[f"{metric_name}_std"] = pstdev(values) if len(values) > 1 else 0.0
    return summary


def run_configuration(
    data,
    *,
    classifier: str,
    protocol: str,
    n_splits: int,
    random_state: int,
    feature_set: str,
    analyzer: str,
    ngram_range: tuple[int, int],
    min_df: int,
    max_df: float,
    max_features: int,
    model_root: Path,
    metrics_root: Path,
    predictions_root: Path,
    figures_root: Path,
) -> dict[str, object]:
    joblib = require_package("joblib")
    labels = sorted(str(label) for label in data["genre"].unique())
    config_name = f"{classifier}_{protocol}"
    config_model_dir = model_root / classifier / protocol
    config_model_dir.mkdir(parents=True, exist_ok=True)
    metrics_root.mkdir(parents=True, exist_ok=True)
    predictions_root.mkdir(parents=True, exist_ok=True)
    figures_root.mkdir(parents=True, exist_ok=True)

    fold_metrics: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, object]] = []
    score_kind = ""

    for fold, train, validation in fold_partitions(data, protocol, n_splits):
        pipeline = build_pipeline(
            classifier,
            feature_set=feature_set,
            analyzer=analyzer,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            max_features=max_features,
            random_state=random_state,
        )

        tracemalloc.start()
        training_started = time.perf_counter()
        try:
            pipeline.fit(train["lyrics"], train["genre"])
            training_seconds = time.perf_counter() - training_started
            inference_started = time.perf_counter()
            predictions, scores, score_kind = prediction_scores(
                pipeline, validation["lyrics"], classifier, labels
            )
            inference_seconds = time.perf_counter() - inference_started
            _, peak_memory_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        model_path = config_model_dir / f"fold_{fold}.joblib"
        joblib.dump(pipeline, model_path)
        metrics = compute_metrics(list(validation["genre"]), predictions)
        metrics.update(
            {
                "fold": fold,
                "protocol": protocol,
                "fold_column": PROTOCOL_COLUMNS[protocol],
                "classifier": classifier,
                "score_kind": score_kind,
                "train_size": int(len(train)),
                "validation_size": int(len(validation)),
                "train_groups": int(train["group_id"].nunique()),
                "validation_groups": int(validation["group_id"].nunique()),
                "group_overlap": int(
                    len(set(train["group_id"]) & set(validation["group_id"]))
                ),
                "training_seconds": training_seconds,
                "inference_seconds": inference_seconds,
                "inference_seconds_per_sample": inference_seconds / len(validation),
                "python_tracemalloc_peak_bytes": int(peak_memory_bytes),
                "memory_measurement_note": (
                    "Python allocations measured with tracemalloc; native library "
                    "allocations may not be fully represented."
                ),
                "model_path": str(model_path),
                "model_size_bytes": model_path.stat().st_size,
            }
        )
        fold_metrics.append(metrics)
        write_json(metrics_root / f"{config_name}_fold_{fold}.json", metrics)

        score_columns = [
            f"{'probability' if score_kind == 'probability' else 'score'}_{safe_slug(label)}"
            for label in labels
        ]
        for row_index, (_, row) in enumerate(validation.iterrows()):
            prediction_row: dict[str, object] = {
                "lyric_id": str(row["lyric_id"]),
                "group_id": str(row["group_id"]),
                "genre": str(row["genre"]),
                "prediction": predictions[row_index],
                "fold": fold,
                "protocol": protocol,
            }
            for column, value in zip(score_columns, scores[row_index], strict=True):
                prediction_row[column] = float(value)
            prediction_rows.append(prediction_row)

    development = data[data["split"] == "development"]
    expected_ids = set(development["lyric_id"])
    predicted_ids = {str(row["lyric_id"]) for row in prediction_rows}
    if len(prediction_rows) != len(development) or predicted_ids != expected_ids:
        raise RuntimeError("OOF predictions do not cover development exactly once")

    prediction_rows.sort(key=lambda row: str(row["lyric_id"]))
    base_fields = ["lyric_id", "group_id", "genre", "prediction", "fold", "protocol"]
    score_fields = [key for key in prediction_rows[0] if key not in base_fields]
    predictions_path = predictions_root / f"{config_name}_oof.csv"
    write_csv(predictions_path, prediction_rows, base_fields + score_fields)

    oof_metrics = compute_metrics(
        [str(row["genre"]) for row in prediction_rows],
        [str(row["prediction"]) for row in prediction_rows],
    )
    summary = {
        "classifier": classifier,
        "protocol": protocol,
        "fold_column": PROTOCOL_COLUMNS[protocol],
        "n_splits": n_splits,
        "score_kind": score_kind,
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
        "fold_summary": fold_metric_summary(fold_metrics),
        "oof_metrics": oof_metrics,
        "folds": fold_metrics,
        "training_seconds_total": sum(
            float(item["training_seconds"]) for item in fold_metrics
        ),
        "inference_seconds_total": sum(
            float(item["inference_seconds"]) for item in fold_metrics
        ),
        "model_size_bytes_total": sum(
            int(item["model_size_bytes"]) for item in fold_metrics
        ),
        "python_tracemalloc_peak_bytes_max": max(
            int(item["python_tracemalloc_peak_bytes"]) for item in fold_metrics
        ),
        "oof_predictions_path": str(predictions_path),
        "model_directory": str(config_model_dir),
    }
    summary_path = metrics_root / f"{config_name}_summary.json"
    summary["summary_path"] = str(summary_path)
    write_json(summary_path, summary)
    save_confusion_matrix(
        [str(row["genre"]) for row in prediction_rows],
        [str(row["prediction"]) for row in prediction_rows],
        labels,
        figures_root / f"confusion_matrix_{config_name}_oof.png",
        title=f"OOF - {classifier} - folds por {protocol}",
    )
    return summary


def comparison_row(summary: dict[str, object]) -> dict[str, object]:
    fold_summary = summary["fold_summary"]
    oof_metrics = summary["oof_metrics"]
    assert isinstance(fold_summary, dict)
    assert isinstance(oof_metrics, dict)
    return {
        "classifier": summary["classifier"],
        "protocol": summary["protocol"],
        "fold_column": summary["fold_column"],
        "score_kind": summary["score_kind"],
        "folds": summary["n_splits"],
        "f1_macro_mean": fold_summary["f1_macro_mean"],
        "f1_macro_std": fold_summary["f1_macro_std"],
        "accuracy_mean": fold_summary["accuracy_mean"],
        "accuracy_std": fold_summary["accuracy_std"],
        "oof_f1_macro": oof_metrics["f1_macro"],
        "oof_accuracy": oof_metrics["accuracy"],
        "training_seconds_total": summary["training_seconds_total"],
        "inference_seconds_total": summary["inference_seconds_total"],
        "model_size_bytes_total": summary["model_size_bytes_total"],
        "python_tracemalloc_peak_bytes_max": summary[
            "python_tracemalloc_peak_bytes_max"
        ],
        "test_evaluated": summary["test_evaluated"],
    }


def leakage_rows(summaries: list[dict[str, object]]) -> list[dict[str, object]]:
    by_classifier: dict[str, dict[str, dict[str, object]]] = defaultdict(dict)
    for summary in summaries:
        by_classifier[str(summary["classifier"])][str(summary["protocol"])] = summary

    rows: list[dict[str, object]] = []
    for classifier, protocols in sorted(by_classifier.items()):
        if not {"artist", "song"}.issubset(protocols):
            continue
        artist_folds = protocols["artist"]["fold_summary"]
        song_folds = protocols["song"]["fold_summary"]
        assert isinstance(artist_folds, dict)
        assert isinstance(song_folds, dict)
        artist_f1 = float(artist_folds["f1_macro_mean"])
        song_f1 = float(song_folds["f1_macro_mean"])
        rows.append(
            {
                "classifier": classifier,
                "artist_f1_macro_mean": artist_f1,
                "artist_f1_macro_std": artist_folds["f1_macro_std"],
                "song_f1_macro_mean": song_f1,
                "song_f1_macro_std": song_folds["f1_macro_std"],
                "delta_song_minus_artist": song_f1 - artist_f1,
            }
        )
    return rows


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
    classifiers: list[str],
    protocols: list[str],
    n_splits: int,
    random_state: int,
    feature_set: str,
    analyzer: str,
    ngram_range: tuple[int, int],
    min_df: int,
    max_df: float,
    max_features: int,
    models_base: Path = MODELS_DIR,
    metrics_base: Path = METRICS_DIR,
    predictions_base: Path = PREDICTIONS_DIR,
    figures_base: Path = FIGURES_DIR,
) -> dict[str, object]:
    ensure_project_dirs()
    if ngram_range[0] > ngram_range[1]:
        raise ValueError("ngram_range minimum cannot exceed maximum")
    unsupported = set(classifiers).difference({"logreg", "linearsvc"})
    if unsupported:
        raise ValueError(f"Unsupported classifiers: {sorted(unsupported)}")
    unsupported_protocols = set(protocols).difference(PROTOCOL_COLUMNS)
    if unsupported_protocols:
        raise ValueError(f"Unsupported protocols: {sorted(unsupported_protocols)}")

    experiment_slug = safe_slug(experiment_name)
    model_root = models_base / "fixed_cv_baselines" / experiment_slug
    metrics_root = metrics_base / "fixed_cv_baselines" / experiment_slug
    predictions_root = predictions_base / "fixed_cv_baselines" / experiment_slug
    figures_root = figures_base / "fixed_cv_baselines" / experiment_slug
    assert_fresh_experiment(
        [model_root, metrics_root, predictions_root, figures_root]
    )

    data, manifest = load_fixed_benchmark(data_path, manifest_path)
    audit = validate_fixed_benchmark(data, manifest, n_splits)
    configuration = {
        "experiment_name": experiment_name,
        "experiment_slug": experiment_slug,
        "classifiers": classifiers,
        "protocols": protocols,
        "n_splits": n_splits,
        "random_state": random_state,
        "feature_set": feature_set,
        "analyzer": analyzer,
        "ngram_range": list(ngram_range),
        "min_df": min_df,
        "max_df": max_df,
        "max_features": max_features,
        "classifier_parameters": {
            "logreg": {
                "max_iter": 1000,
                "class_weight": "balanced",
                "random_state": random_state,
            },
            "linearsvc": {
                "class_weight": "balanced",
                "random_state": random_state,
            },
        },
    }

    summaries: list[dict[str, object]] = []
    for classifier in classifiers:
        for protocol in protocols:
            print(f"Training {classifier} with {protocol} folds...")
            summaries.append(
                run_configuration(
                    data,
                    classifier=classifier,
                    protocol=protocol,
                    n_splits=n_splits,
                    random_state=random_state,
                    feature_set=feature_set,
                    analyzer=analyzer,
                    ngram_range=ngram_range,
                    min_df=min_df,
                    max_df=max_df,
                    max_features=max_features,
                    model_root=model_root,
                    metrics_root=metrics_root,
                    predictions_root=predictions_root,
                    figures_root=figures_root,
                )
            )

    comparison = [comparison_row(summary) for summary in summaries]
    leakage = leakage_rows(summaries)
    comparison_path = metrics_root / "comparison.csv"
    leakage_path = metrics_root / "artist_leakage_comparison.csv"
    write_csv(comparison_path, comparison, list(comparison[0]))
    if leakage:
        write_csv(leakage_path, leakage, list(leakage[0]))

    report = {
        "configuration": configuration,
        "environment": environment_report(),
        "data": {
            "path": str(data_path),
            "sha256": file_sha256(data_path),
            "manifest_path": str(manifest_path),
            "manifest_sha256": file_sha256(manifest_path),
            "audit": audit,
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
            "tfidf_fit_scope": "training partition of each fold only",
            "test_evaluated": False,
            "svm_output": "raw decision scores, not calibrated probabilities",
        },
        "comparison": comparison,
        "artist_leakage_comparison": leakage,
        "summaries": summaries,
        "outputs": {
            "models": str(model_root),
            "metrics": str(metrics_root),
            "predictions": str(predictions_root),
            "figures": str(figures_root),
            "comparison": str(comparison_path),
            "artist_leakage_comparison": str(leakage_path) if leakage else None,
        },
    }
    write_json(metrics_root / "experiment_report.json", report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=UFMG_BENCHMARK_DATA)
    parser.add_argument("--manifest", type=Path, default=UFMG_BENCHMARK_MANIFEST)
    parser.add_argument(
        "--experiment-name", default="ufmg_benchmark_cv5_baselines_v1"
    )
    parser.add_argument(
        "--classifiers",
        nargs="+",
        choices=["logreg", "linearsvc"],
        default=["logreg", "linearsvc"],
    )
    parser.add_argument(
        "--protocols",
        nargs="+",
        choices=list(PROTOCOL_COLUMNS),
        default=list(PROTOCOL_COLUMNS),
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--feature-set", choices=["single", "word-char"], default="single")
    parser.add_argument("--analyzer", choices=["word", "char", "char_wb"], default="word")
    parser.add_argument("--ngram-min", type=int, default=1)
    parser.add_argument("--ngram-max", type=int, default=2)
    parser.add_argument("--min-df", type=int, default=2)
    parser.add_argument("--max-df", type=float, default=0.95)
    parser.add_argument("--max-features", type=int, default=50000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run_experiment(
        args.data,
        args.manifest,
        experiment_name=args.experiment_name,
        classifiers=args.classifiers,
        protocols=args.protocols,
        n_splits=args.folds,
        random_state=args.random_state,
        feature_set=args.feature_set,
        analyzer=args.analyzer,
        ngram_range=(args.ngram_min, args.ngram_max),
        min_df=args.min_df,
        max_df=args.max_df,
        max_features=args.max_features,
    )
    for row in report["comparison"]:
        print(
            f"{row['classifier']} {row['protocol']}: "
            f"F1={float(row['f1_macro_mean']):.4f} "
            f"+/- {float(row['f1_macro_std']):.4f}"
        )
    print(f"Test evaluated: {report['methodology']['test_evaluated']}")


if __name__ == "__main__":
    main()
