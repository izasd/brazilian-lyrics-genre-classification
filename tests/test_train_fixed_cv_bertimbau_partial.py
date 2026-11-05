from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.train_fixed_cv_bertimbau_partial import (
    restore_trainable_state,
    run_experiment,
    trainable_state_on_cpu,
)
from test_train_fixed_cv_bertimbau import write_benchmark_files


TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
TRANSFORMERS_AVAILABLE = importlib.util.find_spec("transformers") is not None


@unittest.skipUnless(
    TORCH_AVAILABLE and TRANSFORMERS_AVAILABLE,
    "PyTorch and Transformers are optional dependencies",
)
class FixedCvPartialBertimbauTests(unittest.TestCase):
    def test_one_fold_uses_only_development_and_saves_trainable_weights(self) -> None:
        torch = __import__("torch")

        class TinyTokenizer:
            def __call__(self, texts, **kwargs):
                del kwargs
                self.seen.extend(texts)
                ids = [[4, 0, 1, 0] if "rock" in text else [0, 4, 0, 1]
                       for text in texts]
                return {
                    "input_ids": torch.tensor(ids),
                    "attention_mask": torch.ones(len(ids), 4, dtype=torch.long),
                }

            def __init__(self):
                self.seen = []

            def save_pretrained(self, path):
                Path(path).mkdir(parents=True)

        class TinyConfig:
            def save_pretrained(self, path):
                Path(path).mkdir(parents=True)

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.base_model = torch.nn.Linear(4, 4)
                self.classifier = torch.nn.Linear(4, 2)
                self.config = TinyConfig()
                for parameter in self.base_model.parameters():
                    parameter.requires_grad = False

            def forward(self, *, input_ids, attention_mask):
                del attention_mask
                features = self.base_model(input_ids.float())
                return SimpleNamespace(logits=self.classifier(features))

        tokenizer = TinyTokenizer()

        def fake_load(model_name, revision, labels, device):
            del model_name, revision
            model = TinyModel().to(device)
            return tokenizer, model, {
                "base_model": "synthetic/bert",
                "base_model_revision": "test-revision",
                "transformers_version": "test",
                "trainable_encoder_layers": 1,
                "total_parameters": sum(p.numel() for p in model.parameters()),
                "trainable_parameters": sum(
                    p.numel() for p in model.parameters() if p.requires_grad
                ),
            }

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_path, manifest_path = write_benchmark_files(root)
            with patch(
                "src.train_fixed_cv_bertimbau_partial.load_partial_model",
                side_effect=fake_load,
            ):
                report = run_experiment(
                    data_path, manifest_path,
                    experiment_name="synthetic_partial_pilot",
                    fold_indices=[0], n_splits=5, random_state=42,
                    device_name="cpu", model_name="synthetic/bert",
                    model_revision="test-revision", mixed_precision="none",
                    max_len=4, batch_size=4, gradient_accumulation_steps=2,
                    epochs=1, learning_rate=0.01, warmup_ratio=0,
                    models_base=root / "models", metrics_base=root / "metrics",
                    predictions_base=root / "predictions", figures_base=root / "figures",
                )
            self.assertFalse(report["methodology"]["test_evaluated"])
            self.assertEqual(len(tokenizer.seen), 40)
            self.assertFalse(any("reserved test" in text for text in tokenizer.seen))
            self.assertFalse(report["comparison"][0]["full_cross_validation"])
            pd = __import__("pandas")
            predictions = pd.read_csv(
                root / "predictions" / "fixed_cv_bertimbau"
                / "synthetic_partial_pilot" / "bertimbau_partial_one_layer_oof.csv"
            )
            self.assertEqual(len(predictions), 8)
            self.assertFalse(predictions["lyric_id"].str.contains("-test-").any())
            probabilities = predictions.filter(regex="^probability_")
            self.assertTrue(((probabilities.sum(axis=1) - 1).abs() < 1e-6).all())
            checkpoint = torch.load(
                root / "models" / "fixed_cv_bertimbau"
                / "synthetic_partial_pilot" / "bertimbau_partial_one_layer"
                / "fold_0" / "trainable_state.pt",
                weights_only=False,
            )
            self.assertEqual(set(checkpoint["trainable_state_dict"]), {
                "classifier.weight", "classifier.bias"
            })
            metrics_path = (
                root / "metrics" / "fixed_cv_bertimbau"
                / "synthetic_partial_pilot" / "bertimbau_partial_one_layer"
                / "fold_0.json"
            )
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(metrics["group_overlap"], 0)
            self.assertEqual(metrics["monitor"], "valid_f1_macro")
            with patch(
                "src.train_fixed_cv_bertimbau_partial.load_partial_model",
                side_effect=AssertionError("Completed fold should be reused"),
            ):
                resumed = run_experiment(
                    data_path, manifest_path,
                    experiment_name="synthetic_partial_pilot",
                    fold_indices=[0], n_splits=5, random_state=42,
                    device_name="cpu", model_name="synthetic/bert",
                    model_revision="test-revision", mixed_precision="none",
                    max_len=4, batch_size=4, gradient_accumulation_steps=2,
                    epochs=1, learning_rate=0.01, warmup_ratio=0,
                    resume=True,
                    models_base=root / "models", metrics_base=root / "metrics",
                    predictions_base=root / "predictions", figures_base=root / "figures",
                )
            self.assertEqual(
                resumed["comparison"][0]["oof_f1_macro"],
                report["comparison"][0]["oof_f1_macro"],
            )

    def test_restoring_trainable_state_preserves_frozen_weights(self) -> None:
        torch = __import__("torch")
        model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 1))
        for parameter in model[0].parameters():
            parameter.requires_grad = False
        state = trainable_state_on_cpu(model)
        frozen_before = model[0].weight.detach().clone()
        with torch.no_grad():
            model[1].weight.add_(1)
        restore_trainable_state(model, state)
        self.assertTrue(torch.equal(model[0].weight, frozen_before))
        self.assertTrue(torch.equal(model[1].weight, state["1.weight"]))


if __name__ == "__main__":
    unittest.main()
