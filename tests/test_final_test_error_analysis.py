from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.final_test_error_analysis import (
    format_percent,
    largest_confusions,
    mean_coefficients,
    normalized_confusion,
    plot_confusion,
    top_terms,
)


class MeanCoefficientTests(unittest.TestCase):
    def test_absent_term_counts_as_zero_weight(self) -> None:
        classes = ["a", "b"]
        fold_one = (["x", "y"], np.array([[2.0, 1.0], [0.0, -1.0]]), classes)
        fold_two = (["x", "z"], np.array([[4.0, 3.0], [1.0, 0.5]]), classes)
        mean, counts = mean_coefficients([fold_one, fold_two])
        self.assertAlmostEqual(mean.loc["x", "a"], 3.0)
        self.assertAlmostEqual(mean.loc["y", "a"], 0.5)
        self.assertAlmostEqual(mean.loc["z", "b"], 0.25)
        self.assertEqual(int(counts["x"]), 2)
        self.assertEqual(int(counts["y"]), 1)

    def test_rejects_different_class_order(self) -> None:
        with self.assertRaises(ValueError):
            mean_coefficients(
                [
                    (["x"], np.array([[1.0], [0.0]]), ["a", "b"]),
                    (["x"], np.array([[1.0], [0.0]]), ["b", "a"]),
                ]
            )


class TopTermsTests(unittest.TestCase):
    def test_orders_by_weight_then_term(self) -> None:
        classes = ["a"]
        fold = (["beta", "alfa", "gama"], np.array([[1.0, 1.0, 2.0]]), classes)
        mean, counts = mean_coefficients([fold])
        terms = top_terms(mean, counts, 2)
        self.assertEqual([item["term"] for item in terms["a"]], ["gama", "alfa"])
        self.assertEqual(terms["a"][0]["folds_present"], 1)


class ConfusionTests(unittest.TestCase):
    def test_rows_are_normalized_by_true_label(self) -> None:
        labels = ["a", "b", "c"]
        counts, proportions = normalized_confusion(
            ["a", "a", "a", "b"], ["a", "b", "b", "b"], labels
        )
        self.assertEqual(counts.tolist(), [[1, 2, 0], [0, 1, 0], [0, 0, 0]])
        self.assertAlmostEqual(proportions[0, 1], 2 / 3)
        self.assertEqual(proportions[2].tolist(), [0.0, 0.0, 0.0])

    def test_largest_confusions_skip_diagonal(self) -> None:
        labels = ["a", "b"]
        counts, proportions = normalized_confusion(["a", "a", "b"], ["b", "a", "b"], labels)
        cells = largest_confusions(counts, proportions, labels, 5)
        self.assertEqual(cells[0]["true"], "a")
        self.assertEqual(cells[0]["predicted"], "b")
        self.assertTrue(all(cell["true"] != cell["predicted"] for cell in cells))

    def test_format_percent(self) -> None:
        self.assertEqual(format_percent(0.255), "26%")
        self.assertEqual(format_percent(0.0), "0%")

    def test_plot_writes_image(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "matriz.png"
            plot_confusion(np.array([[0.7, 0.3], [0.1, 0.9]]), ["forró", "samba"], path)
            self.assertTrue(path.exists())
            self.assertGreater(path.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
