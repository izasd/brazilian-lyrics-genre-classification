from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.train_fixed_cv_bertimbau_full import main, parse_args, run_experiment
from test_train_fixed_cv_bertimbau import write_benchmark_files


TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
TRANSFORMERS_AVAILABLE = importlib.util.find_spec("transformers") is not None


@unittest.skipUnless(
    TORCH_AVAILABLE and TRANSFORMERS_AVAILABLE,
    "PyTorch and Transformers are optional dependencies",
)
class FixedCvFullBertimbauTests(unittest.TestCase):
    def test_cli_defaults_to_all_folds(self) -> None:
        with patch("sys.argv", ["train_fixed_cv_bertimbau_full"]):
            args = parse_args()

        self.assertIsNone(args.fold_indices)
        self.assertEqual(
            args.experiment_name,
            "ufmg_benchmark_cv5_bertimbau_full_balanced_v1",
        )

        fake_report = {
            "comparison": [{
                "full_cross_validation": True,
                "f1_macro_mean": 0.2,
                "f1_macro_std": 0.01,
            }],
            "methodology": {"test_evaluated": False},
        }
        with (
            patch("sys.argv", ["train_fixed_cv_bertimbau_full"]),
            patch(
                "src.train_fixed_cv_bertimbau_full.run_experiment",
                return_value=fake_report,
            ) as mocked_run,
            patch("builtins.print"),
        ):
            main()

        self.assertEqual(
            mocked_run.call_args.kwargs["fold_indices"],
            list(range(5)),
        )

    def test_full_pilot_excludes_test_and_saves_all_trainable_weights(self) -> None:
        torch = __import__("torch")
        seen_texts: list[str] = []
        loader_options: dict[str, object] = {}

        class TinyTokenizer:
            def __call__(self, texts, **kwargs):
                del kwargs
                seen_texts.extend(texts)
                rows = [
                    [4, 0, 1, 0] if "rock" in text else [0, 4, 0, 1]
                    for text in texts
                ]
                return {
                    "input_ids": torch.tensor(rows),
                    "attention_mask": torch.ones(len(rows), 4, dtype=torch.long),
                }

            def save_pretrained(self, path):
                Path(path).mkdir(parents=True)

        class TinyConfig:
            use_cache = True

            def save_pretrained(self, path):
                Path(path).mkdir(parents=True)

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.base_model = torch.nn.Linear(4, 4)
                self.classifier = torch.nn.Linear(4, 2)
                self.config = TinyConfig()

            def forward(self, *, input_ids, attention_mask):
                del attention_mask
                features = self.base_model(input_ids.float())
                return SimpleNamespace(logits=self.classifier(features))

        def fake_load(
            model_name,
            revision,
            labels,
            device,
            *,
            trainable_encoder_layers,
            gradient_checkpointing,
        ):
            del model_name, revision
            loader_options.update({
                "trainable_encoder_layers": trainable_encoder_layers,
                "gradient_checkpointing": gradient_checkpointing,
            })
            model = TinyModel().to(device)
            return TinyTokenizer(), model, {
                "base_model": "synthetic/bert",
                "base_model_revision": "test-revision",
                "transformers_version": "test",
                "trainable_encoder_layers": trainable_encoder_layers,
                "gradient_checkpointing": gradient_checkpointing,
                "total_parameters": sum(p.numel() for p in model.parameters()),
                "trainable_parameters": sum(
                    p.numel() for p in model.parameters() if p.requires_grad
                ),
            }

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_path, manifest_path = write_benchmark_files(root)
            with patch(
                "src.train_fixed_cv_bertimbau_partial.load_trainable_model",
                side_effect=fake_load,
            ):
                report = run_experiment(
                    data_path,
                    manifest_path,
                    experiment_name="synthetic_full_pilot",
                    fold_indices=[0],
                    n_splits=5,
                    random_state=42,
                    device_name="cpu",
                    model_name="synthetic/bert",
                    model_revision="test-revision",
                    mixed_precision="none",
                    max_len=4,
                    batch_size=4,
                    gradient_accumulation_steps=2,
                    epochs=1,
                    learning_rate=0.01,
                    warmup_ratio=0,
                    models_base=root / "models",
                    metrics_base=root / "metrics",
                    predictions_base=root / "predictions",
                    figures_base=root / "figures",
                )

            self.assertEqual(loader_options["trainable_encoder_layers"], -1)
            self.assertTrue(loader_options["gradient_checkpointing"])
            self.assertFalse(report["methodology"]["test_evaluated"])
            self.assertEqual(
                report["methodology"]["encoder_training"],
                "all encoder layers and classifier",
            )
            self.assertTrue(report["configuration"]["gradient_checkpointing"])
            self.assertFalse(report["configuration"]["optimizer_foreach"])
            self.assertEqual(len(seen_texts), 40)
            self.assertFalse(any("reserved test" in text for text in seen_texts))

            checkpoint = torch.load(
                root / "models" / "fixed_cv_bertimbau"
                / "synthetic_full_pilot" / "bertimbau_full_finetuning"
                / "fold_0" / "trainable_state.pt",
                weights_only=False,
            )
            self.assertEqual(set(checkpoint["trainable_state_dict"]), {
                "base_model.weight",
                "base_model.bias",
                "classifier.weight",
                "classifier.bias",
            })

            pd = __import__("pandas")
            predictions = pd.read_csv(
                root / "predictions" / "fixed_cv_bertimbau"
                / "synthetic_full_pilot" / "bertimbau_full_finetuning_oof.csv"
            )
            self.assertEqual(len(predictions), 8)
            self.assertFalse(predictions["lyric_id"].str.contains("-test-").any())


if __name__ == "__main__":
    unittest.main()
