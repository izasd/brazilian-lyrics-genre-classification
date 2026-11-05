from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src import predict


class FakeProbabilityModel:
    def __init__(self, classes: list[str], probabilities: list[float]) -> None:
        self.classes_ = np.asarray(classes)
        self.probabilities = np.asarray([probabilities], dtype=float)
        self.calls = 0

    def predict_proba(self, texts: list[str]):
        self.calls += 1
        return np.repeat(self.probabilities, len(texts), axis=0)


class EnsemblePredictionTests(unittest.TestCase):
    def write_manifest(self, directory: Path, artifacts: list[Path]) -> Path:
        manifest = {
            "name": "test_ensemble",
            "artifact_type": "sklearn_probability_ensemble",
            "ensemble_method": "soft_voting",
            "folds": list(range(len(artifacts))),
            "labels": ["a", "b"],
            "fold_artifact_pattern": str(directory / "fold_{fold}.joblib"),
        }
        path = directory / "ensemble.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        return path

    def test_soft_voting_reorders_classes_and_averages_probabilities(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            artifacts = [directory / "fold_0.joblib", directory / "fold_1.joblib"]
            for artifact in artifacts:
                artifact.write_bytes(b"model")
            manifest = self.write_manifest(directory, artifacts)
            models = [
                FakeProbabilityModel(["a", "b"], [0.8, 0.2]),
                FakeProbabilityModel(["b", "a"], [0.6, 0.4]),
            ]
            fake_joblib = type(
                "FakeJoblib",
                (),
                {"load": staticmethod(lambda path: models[artifacts.index(Path(path))])},
            )

            def require_package(name: str, package_name: str | None = None):
                del package_name
                return fake_joblib if name == "joblib" else np

            with patch.object(predict, "require_package", side_effect=require_package):
                with redirect_stdout(StringIO()):
                    report = predict.predict_sklearn_ensemble(
                        manifest,
                        "texto sintetico",
                        verbose=False,
                        benchmark_runs=3,
                        benchmark_output=None,
                    )

        self.assertEqual(report["predicted_genre"], "a")
        self.assertAlmostEqual(report["probabilities"]["a"], 0.6)
        self.assertAlmostEqual(report["probabilities"]["b"], 0.4)
        self.assertEqual([model.calls for model in models], [3, 3])
        self.assertFalse(report["input_text_stored"])

    def test_rejects_member_with_classes_different_from_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            artifacts = [directory / "fold_0.joblib", directory / "fold_1.joblib"]
            for artifact in artifacts:
                artifact.write_bytes(b"model")
            manifest = self.write_manifest(directory, artifacts)
            invalid_model = FakeProbabilityModel(["a", "c"], [0.5, 0.5])
            fake_joblib = type(
                "FakeJoblib",
                (),
                {"load": staticmethod(lambda path: invalid_model)},
            )

            def require_package(name: str, package_name: str | None = None):
                del package_name
                return fake_joblib if name == "joblib" else np

            with patch.object(predict, "require_package", side_effect=require_package):
                with self.assertRaisesRegex(ValueError, "classes"):
                    predict.predict_sklearn_ensemble(
                        manifest,
                        "texto sintetico",
                        verbose=False,
                        benchmark_runs=1,
                        benchmark_output=None,
                    )

    def test_best_prefers_final_ensemble_when_all_members_exist(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            artifacts = [directory / "fold_0.joblib", directory / "fold_1.joblib"]
            for artifact in artifacts:
                artifact.write_bytes(b"model")
            manifest = self.write_manifest(directory, artifacts)

            with patch.object(predict, "FINAL_ENSEMBLE_MANIFEST", manifest):
                resolved = predict.resolve_model_path("best")

        self.assertEqual(resolved, manifest)


if __name__ == "__main__":
    unittest.main()
