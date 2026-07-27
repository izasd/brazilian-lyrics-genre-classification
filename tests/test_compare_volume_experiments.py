from __future__ import annotations

import unittest

from src.compare_volume_experiments import build_source_summary


def metrics(model: str, train_size: int, test_size: int, f1: float):
    return {
        "model": model,
        "train_size": train_size,
        "test_size": test_size,
        "accuracy": f1,
        "f1_macro": f1,
        "training_seconds": 1.0,
        "model_size_bytes": 100,
        "classification_report": {
            "rock": {"f1-score": f1},
            "macro avg": {"f1-score": f1},
        },
    }


class VolumeComparisonTests(unittest.TestCase):
    def test_computes_delta_only_for_identical_tests(self) -> None:
        summary = build_source_summary(
            "source",
            metrics("balanced", 100, 20, 0.4),
            metrics("expanded", 300, 20, 0.5),
            test_matches_balanced_exactly=True,
        )

        self.assertAlmostEqual(summary["f1_macro_delta"], 0.1)
        self.assertEqual(summary["training_size_multiplier"], 3.0)

    def test_rejects_different_test_sizes(self) -> None:
        with self.assertRaises(RuntimeError):
            build_source_summary(
                "source",
                metrics("balanced", 100, 20, 0.4),
                metrics("expanded", 300, 21, 0.5),
                test_matches_balanced_exactly=True,
            )


if __name__ == "__main__":
    unittest.main()
