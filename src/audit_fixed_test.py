"""Audit final-test outputs without changing the frozen evaluation results."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any

from .config import (
    FIGURES_DIR,
    METRICS_DIR,
    PREDICTIONS_DIR,
    PROJECT_ROOT,
    UFMG_BENCHMARK_DATA,
    UFMG_BENCHMARK_MANIFEST,
)
from .evaluate import compute_metrics
from .evaluate_fixed_test import (
    DEFAULT_CONFIG,
    DEFAULT_EXPERIMENT_NAME,
    DEFAULT_LOCK,
    SUMMARY_METRICS,
    load_evaluation_config,
    resolve_project_path,
    validate_artifact_lock,
)
from .io_utils import read_json, require_package, safe_slug, write_json
from .train_fixed_cv_baselines import (
    file_sha256,
    load_fixed_benchmark,
    validate_fixed_benchmark,
)


def _assert_close(actual: float, expected: float, description: str) -> None:
    if abs(float(actual) - float(expected)) > 1e-12:
        raise ValueError(
            f"{description} differs: actual={actual!r}, expected={expected!r}"
        )


def _relative_path(path: Path, project_root: Path) -> str:
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _output_manifest(
    roots: list[Path], output_path: Path, project_root: Path
) -> dict[str, Any]:
    files = sorted(
        {
            path.resolve()
            for root in roots
            if root.exists()
            for path in root.rglob("*")
            if path.is_file() and path.resolve() != output_path.resolve()
        },
        key=lambda path: str(path).lower(),
    )
    digest = hashlib.sha256()
    total_bytes = 0
    for path in files:
        relative = _relative_path(path, project_root)
        size = path.stat().st_size
        sha256 = file_sha256(path)
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(size).encode("ascii"))
        digest.update(b"\0")
        digest.update(sha256.encode("ascii"))
        digest.update(b"\n")
        total_bytes += size
    return {
        "algorithm": "sha256(path + NUL + size + NUL + sha256 + LF)",
        "file_count": len(files),
        "size_bytes_total": total_bytes,
        "sha256": digest.hexdigest(),
    }


def audit_final_evaluation(
    config_path: Path,
    lock_path: Path,
    data_path: Path,
    manifest_path: Path,
    report_path: Path,
    predictions_root: Path,
    figures_root: Path,
    output_path: Path,
    *,
    project_root: Path = PROJECT_ROOT,
    require_figures: bool = True,
) -> dict[str, Any]:
    np = require_package("numpy")
    pd = require_package("pandas")

    config_path = resolve_project_path(config_path, project_root)
    lock_path = resolve_project_path(lock_path, project_root)
    data_path = resolve_project_path(data_path, project_root)
    manifest_path = resolve_project_path(manifest_path, project_root)
    report_path = resolve_project_path(report_path, project_root)
    predictions_root = resolve_project_path(predictions_root, project_root)
    figures_root = resolve_project_path(figures_root, project_root)
    output_path = resolve_project_path(output_path, project_root)

    config = load_evaluation_config(config_path)
    lock_validation = validate_artifact_lock(
        config_path, lock_path, project_root=project_root
    )
    report = read_json(report_path)
    if report.get("configuration_sha256") != file_sha256(config_path):
        raise ValueError("Final report configuration hash mismatch")
    if report.get("artifact_lock_sha256") != file_sha256(lock_path):
        raise ValueError("Final report artifact-lock hash mismatch")
    methodology = report.get("methodology", {})
    if methodology.get("test_evaluated") is not True:
        raise ValueError("Final report does not declare test evaluation")
    if methodology.get("test_used_for_selection") is not False:
        raise ValueError("Final report used the test for selection")
    if methodology.get("individual_fold_results") != "descriptive_only":
        raise ValueError("Individual test-fold results are not marked descriptive")

    if file_sha256(data_path) != config["benchmark"]["sha256"]:
        raise ValueError("Benchmark hash differs from the final config")
    if file_sha256(manifest_path) != config["benchmark"]["manifest_sha256"]:
        raise ValueError("Manifest hash differs from the final config")
    data, manifest = load_fixed_benchmark(data_path, manifest_path)
    benchmark_audit = validate_fixed_benchmark(
        data, manifest, len(config["folds"])
    )
    test = (
        data[data["split"] == config["benchmark"]["split"]]
        .copy()
        .sort_values("lyric_id")
        .reset_index(drop=True)
    )
    expected_rows = int(config["benchmark"]["expected_rows"])
    if len(test) != expected_rows:
        raise ValueError("Final test row count mismatch")
    expected_ids = test["lyric_id"].astype(str).tolist()
    expected_groups = test["group_id"].astype(str).tolist()
    expected_genres = test["genre"].astype(str).tolist()
    labels = config["benchmark"]["labels"]

    report_summaries = {
        summary["configuration"]: summary for summary in report["summaries"]
    }
    comparison = pd.read_csv(report_path.parent / "comparison.csv")
    if set(comparison["configuration"].astype(str)) != {
        spec["name"] for spec in config["models"]
    }:
        raise ValueError("Comparison configurations differ from the final config")
    if not comparison["test_used_for_selection"].astype(str).str.lower().eq(
        "false"
    ).all():
        raise ValueError("Comparison marks a test result as selected")

    model_checks: list[dict[str, Any]] = []
    expected_prediction_files: set[Path] = set()
    expected_figure_files: set[Path] = set()
    for spec in config["models"]:
        model_slug = safe_slug(spec["name"])
        model_predictions_root = predictions_root / model_slug
        model_metrics_root = report_path.parent / model_slug
        model_figures_root = figures_root / model_slug
        prefix = "probability" if spec["output_kind"] == "probability" else "score"
        score_columns = [f"{prefix}_{safe_slug(label)}" for label in labels]
        expected_columns = [
            "lyric_id",
            "group_id",
            "genre",
            "prediction",
            "fold",
            "ensemble_method",
            *score_columns,
        ]
        fold_scores = []
        max_probability_sum_error = 0.0
        fold_metrics = []

        runs = [(f"fold_{fold}", fold) for fold in config["folds"]]
        runs.append(("ensemble", None))
        ensemble_frame = None
        ensemble_scores = None
        for run_name, fold in runs:
            prediction_path = model_predictions_root / f"{run_name}.csv"
            metric_path = model_metrics_root / f"{run_name}.json"
            figure_path = model_figures_root / f"confusion_matrix_{run_name}.png"
            expected_prediction_files.add(prediction_path.resolve())
            expected_figure_files.add(figure_path.resolve())
            if not prediction_path.is_file() or not metric_path.is_file():
                raise FileNotFoundError(
                    f"Missing final output for {spec['name']} {run_name}"
                )
            if require_figures and (
                not figure_path.is_file() or figure_path.stat().st_size == 0
            ):
                raise FileNotFoundError(figure_path)

            frame = pd.read_csv(prediction_path)
            if list(frame.columns) != expected_columns:
                raise ValueError(f"Unexpected columns in {prediction_path}")
            if "lyrics" in frame.columns or len(frame) != expected_rows:
                raise ValueError(f"Unsafe or incomplete predictions in {prediction_path}")
            if frame["lyric_id"].astype(str).duplicated().any():
                raise ValueError(f"Duplicate lyric_id in {prediction_path}")
            if frame["lyric_id"].astype(str).tolist() != expected_ids:
                raise ValueError(f"lyric_id mismatch in {prediction_path}")
            if frame["group_id"].astype(str).tolist() != expected_groups:
                raise ValueError(f"group_id mismatch in {prediction_path}")
            if frame["genre"].astype(str).tolist() != expected_genres:
                raise ValueError(f"Genre mismatch in {prediction_path}")

            expected_fold = "ensemble" if fold is None else str(fold)
            if set(frame["fold"].astype(str)) != {expected_fold}:
                raise ValueError(f"Fold marker mismatch in {prediction_path}")
            expected_method = (
                spec["ensemble_method"] if fold is None else "individual"
            )
            if set(frame["ensemble_method"].astype(str)) != {expected_method}:
                raise ValueError(f"Ensemble marker mismatch in {prediction_path}")

            scores = frame[score_columns].to_numpy(dtype=float)
            if scores.shape != (expected_rows, len(labels)):
                raise ValueError(f"Score shape mismatch in {prediction_path}")
            if not np.isfinite(scores).all():
                raise ValueError(f"Non-finite score in {prediction_path}")
            if spec["output_kind"] == "probability":
                if (scores < -1e-7).any() or (scores > 1.0 + 1e-7).any():
                    raise ValueError(f"Invalid probability in {prediction_path}")
                sum_error = float(np.abs(scores.sum(axis=1) - 1.0).max())
                max_probability_sum_error = max(
                    max_probability_sum_error, sum_error
                )
                if sum_error > 1e-4:
                    raise ValueError(f"Probability sum mismatch in {prediction_path}")
            predictions = [labels[int(index)] for index in scores.argmax(axis=1)]
            if frame["prediction"].astype(str).tolist() != predictions:
                raise ValueError(f"Prediction argmax mismatch in {prediction_path}")

            stored_metrics = read_json(metric_path)
            recalculated = compute_metrics(expected_genres, predictions)
            for metric in SUMMARY_METRICS:
                _assert_close(
                    stored_metrics[metric],
                    recalculated[metric],
                    f"{spec['name']} {run_name} {metric}",
                )
            if stored_metrics.get("used_for_selection") is not False:
                raise ValueError(f"{metric_path} was marked as selected")
            if fold is None:
                ensemble_frame = frame
                ensemble_scores = scores
            else:
                if stored_metrics.get("role") != "individual_fold_descriptive_only":
                    raise ValueError(f"{metric_path} has an invalid fold role")
                fold_scores.append(scores)
                fold_metrics.append(stored_metrics)

        recalculated_ensemble = np.stack(fold_scores, axis=0).mean(axis=0)
        max_aggregation_error = float(
            np.abs(recalculated_ensemble - ensemble_scores).max()
        )
        if max_aggregation_error > 1e-12:
            raise ValueError(f"Ensemble aggregation mismatch for {spec['name']}")
        if ensemble_frame is None:
            raise RuntimeError(f"Missing ensemble frame for {spec['name']}")

        summary_path = model_metrics_root / "summary.json"
        summary = read_json(summary_path)
        if summary != report_summaries.get(spec["name"]):
            raise ValueError(f"Report summary mismatch for {spec['name']}")
        if summary.get("test_used_for_selection") is not False:
            raise ValueError(f"Summary selected a model using test for {spec['name']}")
        comparison_row = comparison.loc[
            comparison["configuration"] == spec["name"]
        ].iloc[0]
        _assert_close(
            comparison_row["ensemble_f1_macro"],
            summary["ensemble_metrics"]["f1_macro"],
            f"{spec['name']} comparison F1",
        )
        model_checks.append(
            {
                "configuration": spec["name"],
                "output_kind": spec["output_kind"],
                "ensemble_method": spec["ensemble_method"],
                "prediction_files": len(runs),
                "rows_per_file": expected_rows,
                "unique_ids_per_file": expected_rows,
                "folds_reaggregated": len(fold_scores),
                "max_probability_sum_error": (
                    max_probability_sum_error
                    if spec["output_kind"] == "probability"
                    else None
                ),
                "max_ensemble_aggregation_error": max_aggregation_error,
                "ensemble_f1_macro": float(
                    summary["ensemble_metrics"]["f1_macro"]
                ),
                "ensemble_accuracy": float(
                    summary["ensemble_metrics"]["accuracy"]
                ),
            }
        )

    actual_prediction_files = {
        path.resolve() for path in predictions_root.rglob("*.csv")
    }
    if actual_prediction_files != expected_prediction_files:
        raise ValueError("Prediction file inventory differs from the final config")
    if require_figures:
        actual_figure_files = {
            path.resolve() for path in figures_root.rglob("*.png")
        }
        if actual_figure_files != expected_figure_files:
            raise ValueError("Figure file inventory differs from the final config")

    output_manifest = _output_manifest(
        [report_path.parent, predictions_root, figures_root],
        output_path,
        project_root,
    )
    audit = {
        "schema_version": 1,
        "all_checks_passed": True,
        "configuration_path": _relative_path(config_path, project_root),
        "configuration_sha256": file_sha256(config_path),
        "artifact_lock_path": _relative_path(lock_path, project_root),
        "artifact_lock_sha256": file_sha256(lock_path),
        "artifact_lock_validation": lock_validation,
        "final_report_path": _relative_path(report_path, project_root),
        "final_report_sha256": file_sha256(report_path),
        "benchmark_sha256": file_sha256(data_path),
        "manifest_sha256": file_sha256(manifest_path),
        "benchmark_audit": benchmark_audit,
        "test_rows": expected_rows,
        "test_groups": int(test["group_id"].nunique()),
        "test_used_for_selection": False,
        "prediction_files": len(expected_prediction_files),
        "figure_files": len(expected_figure_files) if require_figures else None,
        "lyrics_columns_in_predictions": 0,
        "model_checks": model_checks,
        "output_manifest": output_manifest,
    }
    write_json(output_path, audit)
    return audit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    parser.add_argument("--data", type=Path, default=UFMG_BENCHMARK_DATA)
    parser.add_argument("--manifest", type=Path, default=UFMG_BENCHMARK_MANIFEST)
    parser.add_argument("--experiment-name", default=DEFAULT_EXPERIMENT_NAME)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    experiment_slug = safe_slug(args.experiment_name)
    metrics_root = METRICS_DIR / "fixed_test" / experiment_slug
    predictions_root = PREDICTIONS_DIR / "fixed_test" / experiment_slug
    figures_root = FIGURES_DIR / "fixed_test" / experiment_slug
    audit = audit_final_evaluation(
        args.config,
        args.lock,
        args.data,
        args.manifest,
        metrics_root / "experiment_report.json",
        predictions_root,
        figures_root,
        metrics_root / "audit_report.json",
    )
    print(
        f"Audit passed for {len(audit['model_checks'])} configurations and "
        f"{audit['prediction_files']} prediction files."
    )
    print("Test used for selection: False")


if __name__ == "__main__":
    main()
