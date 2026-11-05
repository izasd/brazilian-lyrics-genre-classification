from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.train_fixed_cv_baselines import CONTROL_COLUMNS
from src.train_fixed_cv_neural import (
    NEURAL_CONFIGURATIONS,
    balanced_class_weights,
    run_experiment,
    validate_configuration,
)


TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None


def benchmark_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for genre in ("rock", "samba"):
        for group_number in range(10):
            for song_number in range(2):
                validation_marker = (
                    "validationonlytoken" if group_number % 5 == 0 else "commonword"
                )
                rows.append(
                    {
                        "lyrics": (
                            f"musica {genre} artista {group_number} cancao {song_number} "
                            f"{validation_marker}"
                        ),
                        "genre": genre,
                        "group_id": f"{genre}-development-{group_number}",
                        "lyric_id": f"{genre}-development-{group_number}-{song_number}",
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
    return rows


def write_benchmark_files(directory: Path) -> tuple[Path, Path]:
    pd = __import__("pandas")
    rows = benchmark_rows()
    data_path = directory / "benchmark.csv"
    manifest_path = directory / "manifest.csv"
    pd.DataFrame(rows).to_csv(data_path, index=False)
    pd.DataFrame(rows)[list(CONTROL_COLUMNS)].to_csv(manifest_path, index=False)
    return data_path, manifest_path


TINY_CNN_CONFIG: dict[str, object] = {
    "model_kind": "cnn",
    "epochs": 1,
    "batch_size": 8,
    "max_words": 100,
    "max_len": 12,
    "embedding_dim": 8,
    "hidden_dim": 4,
    "dropout": 0.1,
    "learning_rate": 0.001,
    "weight_decay": 0.0,
    "label_smoothing": 0.0,
    "gradient_clip": None,
    "monitor": "valid_loss",
    "patience": 1,
    "pretrained_embeddings": None,
    "freeze_embeddings": False,
    "historical_reference": "synthetic test",
}


class FixedCvNeuralConfigurationTests(unittest.TestCase):
    def test_historical_configurations_are_complete(self) -> None:
        self.assertEqual(
            set(NEURAL_CONFIGURATIONS),
            {"cnn", "bilstm_random", "bilstm_glove"},
        )
        for name, config in NEURAL_CONFIGURATIONS.items():
            validate_configuration(name, config)

    def test_balanced_weights_are_inverse_to_class_frequency(self) -> None:
        np = __import__("numpy")
        weights = balanced_class_weights(np.asarray([0, 0, 0, 1]), 2)
        self.assertAlmostEqual(float(weights[0]), 4 / 6)
        self.assertAlmostEqual(float(weights[1]), 2.0)


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is an optional dependency")
class FixedCvNeuralIntegrationTests(unittest.TestCase):
    def test_single_fold_excludes_test_and_fits_vocabulary_on_train_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_path, manifest_path = write_benchmark_files(root)
            with patch.dict(
                NEURAL_CONFIGURATIONS,
                {"tiny_cnn": TINY_CNN_CONFIG},
                clear=False,
            ):
                report = run_experiment(
                    data_path,
                    manifest_path,
                    experiment_name="synthetic_neural_pilot",
                    configurations=["tiny_cnn"],
                    fold_indices=[0],
                    n_splits=5,
                    random_state=42,
                    device_name="cpu",
                    class_weighting="balanced",
                    monitor_f1_for_all=True,
                    models_base=root / "models",
                    metrics_base=root / "metrics",
                    predictions_base=root / "predictions",
                    figures_base=root / "figures",
                )

            self.assertFalse(report["methodology"]["test_evaluated"])
            self.assertEqual(report["configuration"]["class_weighting"], "balanced")
            self.assertTrue(report["configuration"]["monitor_f1_for_all"])
            self.assertEqual(len(report["comparison"]), 1)
            self.assertFalse(report["comparison"][0]["full_cross_validation"])

            pd = __import__("pandas")
            predictions_path = (
                root
                / "predictions"
                / "fixed_cv_neural"
                / "synthetic_neural_pilot"
                / "tiny_cnn_oof.csv"
            )
            predictions = pd.read_csv(predictions_path)
            self.assertEqual(len(predictions), 8)
            self.assertFalse(predictions["lyric_id"].str.contains("-test-").any())
            probability_columns = [
                column
                for column in predictions.columns
                if column.startswith("probability_")
            ]
            probability_sums = predictions[probability_columns].sum(axis=1)
            self.assertTrue(((probability_sums - 1.0).abs() < 1e-6).all())

            vocabulary_path = (
                root
                / "models"
                / "fixed_cv_neural"
                / "synthetic_neural_pilot"
                / "tiny_cnn"
                / "fold_0"
                / "vocabulary.json"
            )
            vocabulary = __import__("json").loads(
                vocabulary_path.read_text(encoding="utf-8")
            )["vocabulary"]
            self.assertNotIn("validationonlytoken", vocabulary)


if __name__ == "__main__":
    unittest.main()
