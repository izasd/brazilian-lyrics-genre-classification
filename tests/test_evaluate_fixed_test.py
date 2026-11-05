from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.audit_fixed_test import audit_final_evaluation
from src.evaluate_fixed_test import (
    FINAL_TEST_CONFIRMATION,
    aggregate_fold_outputs,
    main,
    preflight_artifacts,
    prepare_artifact_lock,
    run_final_evaluation,
    validate_artifact_lock,
)
from src.train_fixed_cv_baselines import CONTROL_COLUMNS, file_sha256


def write_synthetic_benchmark(directory: Path) -> tuple[Path, Path]:
    rows: list[dict[str, object]] = []
    for genre in ("rock", "samba"):
        for group_number in range(10):
            for song_number in range(2):
                rows.append(
                    {
                        "lyrics": (
                            f"development text {genre} {group_number} {song_number}"
                        ),
                        "genre": genre,
                        "group_id": f"{genre}-development-{group_number}",
                        "lyric_id": (
                            f"{genre}-development-{group_number}-{song_number}"
                        ),
                        "split": "development",
                        "artist_fold": group_number % 5,
                        "song_fold": (group_number + song_number) % 5,
                    }
                )
        for group_number in range(2):
            rows.append(
                {
                    "lyrics": f"reserved test text {genre} {group_number}",
                    "genre": genre,
                    "group_id": f"{genre}-test-{group_number}",
                    "lyric_id": f"{genre}-test-{group_number}",
                    "split": "test",
                    "artist_fold": -1,
                    "song_fold": -1,
                }
            )
    data_path = directory / "benchmark.csv"
    manifest_path = directory / "manifest.csv"
    frame = pd.DataFrame(rows)
    frame.to_csv(data_path, index=False)
    frame[list(CONTROL_COLUMNS)].to_csv(manifest_path, index=False)
    return data_path, manifest_path


def write_synthetic_evaluation_files(
    root: Path, data_path: Path, manifest_path: Path
) -> tuple[Path, Path]:
    folds = list(range(5))
    (root / "runtime.py").write_text("# frozen runtime\n", encoding="utf-8")
    report_path = root / "training_report.json"
    report = {
        "data": {
            "sha256": file_sha256(data_path),
            "manifest_sha256": file_sha256(manifest_path),
        },
        "methodology": {"test_evaluated": False},
        "summaries": [
            {
                "classifier": "logreg",
                "protocol": "artist",
                "n_splits": 5,
                "score_kind": "probability",
                "test_evaluated": False,
            },
            {
                "classifier": "linearsvc",
                "protocol": "artist",
                "n_splits": 5,
                "score_kind": "decision_score",
                "test_evaluated": False,
            },
        ],
    }
    report_path.write_text(json.dumps(report), encoding="utf-8")

    for model_name in ("probability", "decision"):
        model_root = root / "models" / model_name
        model_root.mkdir(parents=True)
        for fold in folds:
            (model_root / f"fold_{fold}.bin").write_bytes(
                f"{model_name}-{fold}".encode("ascii")
            )

    config = {
        "schema_version": 1,
        "name": "synthetic_final_evaluation",
        "test_used_for_selection": False,
        "evaluation_runtime_artifacts": ["runtime.py"],
        "benchmark": {
            "sha256": file_sha256(data_path),
            "manifest_sha256": file_sha256(manifest_path),
            "split": "test",
            "expected_rows": 4,
            "expected_groups": 4,
            "labels": ["rock", "samba"],
        },
        "folds": folds,
        "models": [
            {
                "name": "probability_model",
                "family": "sklearn",
                "classifier": "logreg",
                "output_kind": "probability",
                "ensemble_method": "soft_voting",
                "training_report": "training_report.json",
                "training_selector": {
                    "classifier": "logreg",
                    "protocol": "artist",
                },
                "fold_artifacts": {
                    "model": "models/probability/fold_{fold}.bin"
                },
            },
            {
                "name": "decision_model",
                "family": "sklearn",
                "classifier": "linearsvc",
                "output_kind": "decision_score",
                "ensemble_method": "mean_decision_score",
                "training_report": "training_report.json",
                "training_selector": {
                    "classifier": "linearsvc",
                    "protocol": "artist",
                },
                "fold_artifacts": {
                    "model": "models/decision/fold_{fold}.bin"
                },
            },
        ],
    }
    config_path = root / "evaluation.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return config_path, root / "artifact_lock.json"


class FoldAggregationTests(unittest.TestCase):
    def test_soft_voting_averages_probabilities(self) -> None:
        result = aggregate_fold_outputs(
            [
                [[0.8, 0.2], [0.1, 0.9]],
                [[0.6, 0.4], [0.3, 0.7]],
            ],
            output_kind="probability",
            ensemble_method="soft_voting",
        )
        np.testing.assert_allclose(result, [[0.7, 0.3], [0.2, 0.8]])

    def test_soft_voting_rejects_invalid_probabilities(self) -> None:
        with self.assertRaisesRegex(ValueError, "sum to one"):
            aggregate_fold_outputs(
                [
                    [[0.8, 0.3]],
                    [[0.7, 0.4]],
                ],
                output_kind="probability",
                ensemble_method="soft_voting",
            )

    def test_decision_scores_are_averaged_without_probability_claim(self) -> None:
        result = aggregate_fold_outputs(
            [
                [[-2.0, 1.0], [4.0, -1.0]],
                [[0.0, 3.0], [2.0, 1.0]],
            ],
            output_kind="decision_score",
            ensemble_method="mean_decision_score",
        )
        np.testing.assert_allclose(result, [[-1.0, 2.0], [3.0, 0.0]])
        with self.assertRaisesRegex(ValueError, "require ensemble method"):
            aggregate_fold_outputs(
                [[[0.0, 1.0]], [[1.0, 0.0]]],
                output_kind="decision_score",
                ensemble_method="soft_voting",
            )


class FinalEvaluationSafetyTests(unittest.TestCase):
    def test_cli_requires_explicit_confirmation_before_execution(self) -> None:
        argv = ["evaluate_fixed_test", "--execute-final-test"]
        with patch.object(sys, "argv", argv), patch(
            "src.evaluate_fixed_test.run_final_evaluation"
        ) as run_mock:
            with self.assertRaisesRegex(SystemExit, FINAL_TEST_CONFIRMATION):
                main()
        run_mock.assert_not_called()

    def test_lock_and_evaluation_use_only_the_synthetic_test_split(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_path, manifest_path = write_synthetic_benchmark(root)
            config_path, lock_path = write_synthetic_evaluation_files(
                root, data_path, manifest_path
            )

            with patch(
                "src.evaluate_fixed_test.load_fixed_benchmark",
                side_effect=AssertionError("lock preparation loaded benchmark data"),
            ):
                lock = prepare_artifact_lock(
                    config_path, lock_path, project_root=root
                )
            self.assertFalse(lock["test_data_loaded"])
            self.assertFalse(lock["test_evaluated"])
            validation = validate_artifact_lock(
                config_path, lock_path, project_root=root
            )
            self.assertFalse(validation["test_data_loaded"])

            observed_texts: list[list[str]] = []

            def fake_predictor(*, spec, fold, texts, **kwargs):
                del fold, kwargs
                observed_texts.append(list(texts))
                if spec["output_kind"] == "probability":
                    scores = [
                        [0.9, 0.1] if "rock" in text else [0.1, 0.9]
                        for text in texts
                    ]
                else:
                    scores = [
                        [2.0, -1.0] if "rock" in text else [-1.0, 2.0]
                        for text in texts
                    ]
                return {
                    "scores": scores,
                    "output_kind": spec["output_kind"],
                    "load_seconds": 0.01,
                    "preprocessing_seconds": 0.02,
                    "inference_seconds": 0.03,
                    "peak_cuda_memory_allocated_bytes": None,
                    "peak_cuda_memory_reserved_bytes": None,
                }

            preflight = preflight_artifacts(
                config_path,
                lock_path,
                device_name="cpu",
                project_root=root,
                predictors={"sklearn": fake_predictor},
            )
            self.assertFalse(preflight["test_data_loaded"])
            self.assertFalse(preflight["test_evaluated"])
            self.assertEqual(len(preflight["checks"]), 2)
            self.assertTrue(
                all(
                    batch == [
                        "texto sintetico exclusivo para verificar inferencia"
                    ]
                    for batch in observed_texts
                )
            )
            observed_texts.clear()

            with patch("src.evaluate_fixed_test.save_confusion_matrix"):
                report = run_final_evaluation(
                    config_path,
                    lock_path,
                    data_path,
                    manifest_path,
                    experiment_name="synthetic_final_test",
                    device_name="cpu",
                    project_root=root,
                    metrics_base=root / "results" / "metrics",
                    predictions_base=root / "results" / "predictions",
                    figures_base=root / "results" / "figures",
                    predictors={"sklearn": fake_predictor},
                )

            self.assertEqual(len(observed_texts), 10)
            self.assertTrue(
                all(
                    all(text.startswith("reserved test text") for text in batch)
                    for batch in observed_texts
                )
            )
            self.assertFalse(report["methodology"]["test_used_for_selection"])
            self.assertTrue(report["methodology"]["test_evaluated"])
            self.assertEqual(
                [row["ensemble_method"] for row in report["comparison"]],
                ["soft_voting", "mean_decision_score"],
            )
            self.assertTrue(
                all(
                    not summary["test_used_for_selection"]
                    for summary in report["summaries"]
                )
            )
            self.assertTrue(
                all(
                    not fold["used_for_selection"]
                    for summary in report["summaries"]
                    for fold in summary["individual_fold_metrics"]
                )
            )

            prediction_path = (
                root
                / "results"
                / "predictions"
                / "fixed_test"
                / "synthetic_final_test"
                / "probability_model"
                / "ensemble.csv"
            )
            with prediction_path.open(encoding="utf-8", newline="") as source:
                reader = csv.DictReader(source)
                self.assertNotIn("lyrics", reader.fieldnames or [])
                self.assertEqual(len(list(reader)), 4)

            audit = audit_final_evaluation(
                config_path,
                lock_path,
                data_path,
                manifest_path,
                root
                / "results"
                / "metrics"
                / "fixed_test"
                / "synthetic_final_test"
                / "experiment_report.json",
                root
                / "results"
                / "predictions"
                / "fixed_test"
                / "synthetic_final_test",
                root
                / "results"
                / "figures"
                / "fixed_test"
                / "synthetic_final_test",
                root
                / "results"
                / "metrics"
                / "fixed_test"
                / "synthetic_final_test"
                / "audit_report.json",
                project_root=root,
                require_figures=False,
            )
            self.assertTrue(audit["all_checks_passed"])
            self.assertEqual(audit["prediction_files"], 12)
            self.assertEqual(audit["lyrics_columns_in_predictions"], 0)


if __name__ == "__main__":
    unittest.main()
