from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.final_test_statistics import (
    expected_chance_f1,
    holm_adjust,
    macro_f1,
    mcnemar_exact,
    paired_bootstrap,
    percentile_interval,
    score_matrix,
    simulate_chance_f1,
    top_k_hits,
)


class MacroF1Tests(unittest.TestCase):
    def test_matches_sklearn_including_absent_classes(self) -> None:
        rng = np.random.default_rng(0)
        for _ in range(20):
            y_true = rng.integers(0, 5, size=60)
            y_pred = rng.integers(0, 6, size=60)
            expected = f1_score(
                y_true, y_pred, labels=list(range(7)), average="macro", zero_division=0
            )
            self.assertAlmostEqual(macro_f1(y_true, y_pred, 7), expected, places=12)

    def test_perfect_prediction_is_one(self) -> None:
        y_true = np.array([0, 1, 2, 2])
        self.assertEqual(macro_f1(y_true, y_true.copy(), 3), 1.0)


class TopKTests(unittest.TestCase):
    def test_marks_true_class_among_highest_scores(self) -> None:
        scores = np.array(
            [
                [0.5, 0.3, 0.2, 0.0],
                [0.1, 0.2, 0.3, 0.4],
                [-1.0, 2.0, 0.5, 0.0],
            ]
        )
        y_true = np.array([2, 0, 3])
        self.assertEqual(top_k_hits(y_true, scores, 1).tolist(), [False, False, False])
        self.assertEqual(top_k_hits(y_true, scores, 3).tolist(), [True, False, True])

    def test_rejects_invalid_k(self) -> None:
        with self.assertRaises(ValueError):
            top_k_hits(np.array([0]), np.array([[0.2, 0.8]]), 3)


class StatisticalTestTests(unittest.TestCase):
    def test_mcnemar_uses_only_discordant_pairs(self) -> None:
        reference = np.array([True] * 10 + [False] * 5 + [True] * 7)
        other = np.array([False] * 10 + [False] * 5 + [True] * 7)
        result = mcnemar_exact(reference, other)
        self.assertEqual(result["reference_only_correct"], 10)
        self.assertEqual(result["other_only_correct"], 0)
        self.assertAlmostEqual(result["p_value"], 2 * 0.5**10, places=12)

    def test_mcnemar_balanced_disagreement_is_not_significant(self) -> None:
        reference = np.array([True, False, True, False])
        other = np.array([False, True, False, True])
        self.assertEqual(mcnemar_exact(reference, other)["p_value"], 1.0)

    def test_mcnemar_without_disagreement(self) -> None:
        same = np.array([True, False, True])
        self.assertEqual(mcnemar_exact(same, same)["p_value"], 1.0)

    def test_holm_adjustment_keeps_input_order_and_monotonicity(self) -> None:
        adjusted = holm_adjust([0.01, 0.04, 0.03, 0.005])
        expected = [0.03, 0.06, 0.06, 0.02]
        for value, target in zip(adjusted, expected):
            self.assertAlmostEqual(value, target, places=12)

    def test_holm_caps_at_one(self) -> None:
        self.assertEqual(holm_adjust([0.6, 0.9]), [1.0, 1.0])


class BootstrapTests(unittest.TestCase):
    def test_identical_models_have_zero_difference(self) -> None:
        y_true = np.array([0, 1, 2, 0, 1, 2, 0, 1])
        prediction = np.array([0, 1, 1, 0, 2, 2, 0, 0])
        hits = prediction == y_true
        samples = paired_bootstrap(
            y_true,
            {"a": prediction, "b": prediction.copy()},
            {"a": hits, "b": hits.copy()},
            n_classes=3,
            n_resamples=50,
            seed=1,
        )
        difference = samples["a"]["f1_macro"] - samples["b"]["f1_macro"]
        self.assertTrue(np.all(difference == 0))
        self.assertEqual(percentile_interval(difference), (0.0, 0.0))

    def test_same_seed_reproduces_samples(self) -> None:
        y_true = np.array([0, 1, 1, 0, 1])
        prediction = np.array([0, 1, 0, 0, 1])
        hits = prediction == y_true
        first = paired_bootstrap(y_true, {"a": prediction}, {"a": hits}, 2, 20, 42)
        second = paired_bootstrap(y_true, {"a": prediction}, {"a": hits}, 2, 20, 42)
        self.assertTrue(np.array_equal(first["a"]["f1_macro"], second["a"]["f1_macro"]))

    def test_group_bootstrap_keeps_whole_groups(self) -> None:
        # Grupo "a" (3 letras) sempre certo e grupo "b" (1 letra) sempre errado:
        # sorteando grupos inteiros, a acuracia so pode ser 1, 0 ou 3/4.
        y_true = np.array([0, 0, 0, 1])
        prediction = np.array([0, 0, 0, 0])
        hits = prediction == y_true
        samples = paired_bootstrap(
            y_true,
            {"a": prediction},
            {"a": hits},
            n_classes=2,
            n_resamples=200,
            seed=3,
            groups=np.array(["a", "a", "a", "b"]),
        )
        observed = set(np.round(samples["a"]["accuracy"], 10))
        self.assertTrue(observed <= {0.0, 0.75, 1.0})
        self.assertIn(0.75, observed)

    def test_group_bootstrap_rejects_misaligned_groups(self) -> None:
        y_true = np.array([0, 1])
        with self.assertRaises(ValueError):
            paired_bootstrap(
                y_true,
                {"a": y_true},
                {"a": y_true == y_true},
                2,
                5,
                0,
                groups=np.array(["x"]),
            )

    def test_percentile_interval_of_known_values(self) -> None:
        low, high = percentile_interval(np.arange(101, dtype=float))
        self.assertAlmostEqual(low, 2.5)
        self.assertAlmostEqual(high, 97.5)


class ChanceTests(unittest.TestCase):
    def test_proportional_guess_gives_one_over_number_of_classes(self) -> None:
        proportions = [0.5, 0.3, 0.2]
        self.assertAlmostEqual(expected_chance_f1(proportions, proportions), 1 / 3)

    def test_simulation_is_close_to_expected_value(self) -> None:
        y_true = np.repeat(np.arange(3), [500, 300, 200])
        values = simulate_chance_f1(y_true, [0.5, 0.3, 0.2], 3, 300, seed=7)
        self.assertAlmostEqual(float(values.mean()), 1 / 3, delta=0.01)


class ScoreMatrixTests(unittest.TestCase):
    def test_reads_probability_or_score_columns_in_label_order(self) -> None:
        frame = pd.DataFrame(
            {
                "score_gospel_religioso": [0.1],
                "score_forró": [0.9],
            }
        )
        prefix, matrix = score_matrix(frame, ["forró", "gospel/religioso"])
        self.assertEqual(prefix, "score")
        self.assertEqual(matrix.tolist(), [[0.9, 0.1]])

    def test_missing_columns_raise(self) -> None:
        with self.assertRaises(ValueError):
            score_matrix(pd.DataFrame({"probability_rock": [1.0]}), ["rock", "rap"])


if __name__ == "__main__":
    unittest.main()
