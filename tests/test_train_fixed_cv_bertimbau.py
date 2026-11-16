from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.train_fixed_cv_baselines import CONTROL_COLUMNS
from src.train_fixed_cv_bertimbau import run_experiment, sequence_sha256


TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
TRANSFORMERS_AVAILABLE = importlib.util.find_spec("transformers") is not None


def benchmark_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for genre in ("rock", "samba"):
        for group_number in range(10):
            for song_number in range(2):
                rows.append(
                    {
                        "lyrics": (
                            f"musica {genre} artista {group_number} "
                            f"cancao {song_number}"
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
    return rows


def write_benchmark_files(directory: Path) -> tuple[Path, Path]:
    pd = __import__("pandas")
    rows = benchmark_rows()
    data_path = directory / "benchmark.csv"
    manifest_path = directory / "manifest.csv"
    pd.DataFrame(rows).to_csv(data_path, index=False)
    pd.DataFrame(rows)[list(CONTROL_COLUMNS)].to_csv(manifest_path, index=False)
    return data_path, manifest_path


class TinyTokenizer:
    def save_pretrained(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        (path / "tokenizer_config.json").write_text("{}", encoding="utf-8")


class TinyConfig:
    def save_pretrained(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.json").write_text("{}", encoding="utf-8")


def fake_model_bundle(labels, device):
    torch = __import__("torch")

    class TinySequenceClassifier(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base_model = torch.nn.Identity()
            self.dropout = torch.nn.Dropout(0.0)
            self.classifier = torch.nn.Linear(4, len(labels))
            self.config = TinyConfig()

        def forward(self, *, input_ids, attention_mask):
            del attention_mask
            logits = self.classifier(self.dropout(input_ids.float()))
            return SimpleNamespace(logits=logits)

    model = TinySequenceClassifier().to(device)
    metadata = {
        "base_model": "synthetic/bert",
        "base_model_revision": "test-revision",
        "transformers_version": "test",
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.classifier.parameters()),
    }
    return TinyTokenizer(), model, metadata


def fake_feature_extraction(texts, *args, **kwargs):
    del args, kwargs
    torch = __import__("torch")
    rows = []
    for text in texts:
        if "rock" in text:
            rows.append([4, 0, 1, 0])
        else:
            rows.append([0, 4, 0, 1])
    input_ids = torch.tensor(rows, dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    features = input_ids.float()
    report = {
        "rows": len(texts),
        "hidden_size": 4,
        "tokenization_seconds": 0.001,
        "feature_extraction_seconds": 0.001,
        "rows_per_second": float(len(texts) * 1000),
        "peak_cuda_memory_allocated_bytes": None,
        "peak_cuda_memory_reserved_bytes": None,
    }
    return input_ids, attention_mask, features, report


class FixedCvBertimbauUnitTests(unittest.TestCase):
    def test_sequence_hash_is_order_sensitive(self) -> None:
        self.assertEqual(sequence_sha256(["a", "b"]), sequence_sha256(["a", "b"]))
        self.assertNotEqual(
            sequence_sha256(["a", "b"]), sequence_sha256(["b", "a"])
        )


@unittest.skipUnless(
    TORCH_AVAILABLE and TRANSFORMERS_AVAILABLE,
    "PyTorch and Transformers are optional dependencies",
)
class FixedCvBertimbauIntegrationTests(unittest.TestCase):
    def test_single_frozen_fold_excludes_test_and_saves_probabilities(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_path, manifest_path = write_benchmark_files(root)

            def fake_load(model_name, labels, device):
                del model_name
                return fake_model_bundle(labels, device)

            with patch(
                "src.train_fixed_cv_bertimbau.load_frozen_model",
                side_effect=fake_load,
            ), patch(
                "src.train_fixed_cv_bertimbau.tokenize_and_extract_features",
                side_effect=fake_feature_extraction,
            ):
                report = run_experiment(
                    data_path,
                    manifest_path,
                    experiment_name="synthetic_bertimbau_pilot",
                    fold_indices=[0],
                    n_splits=5,
                    random_state=42,
                    device_name="cpu",
                    model_name="synthetic/bert",
                    mixed_precision="none",
                    max_len=4,
                    encoder_batch_size=4,
                    classifier_batch_size=8,
                    epochs=1,
                    learning_rate=0.01,
                    weight_decay=0.0,
                    warmup_ratio=0.0,
                    gradient_clip=1.0,
                    patience=1,
                    class_weighting="balanced",
                    models_base=root / "models",
                    metrics_base=root / "metrics",
                    predictions_base=root / "predictions",
                    figures_base=root / "figures",
                )

            self.assertFalse(report["methodology"]["test_evaluated"])
            self.assertFalse(report["feature_cache"]["contains_test_rows"])
            self.assertEqual(report["feature_cache"]["development_rows"], 40)
            self.assertEqual(report["feature_cache"]["test_rows"], 0)
            self.assertEqual(len(report["comparison"]), 1)
            self.assertFalse(report["comparison"][0]["full_cross_validation"])

            pd = __import__("pandas")
            predictions_path = (
                root
                / "predictions"
                / "fixed_cv_bertimbau"
                / "synthetic_bertimbau_pilot"
                / "bertimbau_frozen_oof.csv"
            )
            predictions = pd.read_csv(predictions_path)
            self.assertEqual(len(predictions), 8)
            self.assertFalse(predictions["lyric_id"].str.contains("-test-").any())
            probability_columns = [
                column
                for column in predictions.columns
                if column.startswith("probability_")
            ]
            self.assertEqual(len(probability_columns), 2)
            probability_sums = predictions[probability_columns].sum(axis=1)
            self.assertTrue(((probability_sums - 1.0).abs() < 1e-6).all())

            fold_metrics_path = (
                root
                / "metrics"
                / "fixed_cv_bertimbau"
                / "synthetic_bertimbau_pilot"
                / "bertimbau_frozen"
                / "fold_0.json"
            )
            fold_metrics = json.loads(fold_metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(fold_metrics["group_overlap"], 0)
            self.assertEqual(fold_metrics["class_weighting"], "balanced")
            self.assertEqual(fold_metrics["monitor"], "valid_f1_macro")


if __name__ == "__main__":
    unittest.main()
