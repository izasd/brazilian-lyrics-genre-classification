from __future__ import annotations

import unittest

from src.investigate_kaggle_pop import (
    balanced_class_weights,
    build_candidate_specs,
    sample_per_genre,
    select_candidate,
)


class KagglePopInvestigationTests(unittest.TestCase):
    def test_candidate_specs_always_include_default_weight(self) -> None:
        specs = build_candidate_specs([3000], [1.5])

        self.assertIn("full_pop_1", {spec.name for spec in specs})

    def test_pop_multiplier_only_changes_pop_weight(self) -> None:
        labels = ["pop", "pop", "rock", "rock", "rock", "rock"]

        baseline = balanced_class_weights(labels, pop_multiplier=1.0)
        adjusted = balanced_class_weights(labels, pop_multiplier=1.5)

        self.assertAlmostEqual(adjusted["pop"], baseline["pop"] * 1.5)
        self.assertAlmostEqual(adjusted["rock"], baseline["rock"])

    def test_sampling_is_deterministic_and_limits_each_genre(self) -> None:
        import pandas as pd

        dataframe = pd.DataFrame(
            {
                "lyrics": [f"letra {index}" for index in range(10)],
                "genre": ["pop"] * 5 + ["rock"] * 5,
            }
        )

        first = sample_per_genre(dataframe, 3, random_state=42)
        second = sample_per_genre(dataframe, 3, random_state=42)

        self.assertEqual(first.index.tolist(), second.index.tolist())
        self.assertEqual(first["genre"].value_counts().to_dict(), {"pop": 3, "rock": 3})

    def test_selects_best_macro_that_recovers_reference_pop(self) -> None:
        rows = [
            {
                "name": "balanced_reference",
                "source": "balanced",
                "f1_macro": 0.50,
                "pop_f1": 0.40,
            },
            {
                "name": "full_pop_1",
                "source": "expanded",
                "f1_macro": 0.55,
                "pop_f1": 0.35,
            },
            {
                "name": "full_pop_1.25",
                "source": "expanded",
                "f1_macro": 0.54,
                "pop_f1": 0.41,
            },
            {
                "name": "cap_5000_pop_1.5",
                "source": "expanded",
                "f1_macro": 0.545,
                "pop_f1": 0.42,
            },
        ]

        selected, reason = select_candidate(rows)

        self.assertEqual(selected["name"], "cap_5000_pop_1.5")
        self.assertIn("recupera", reason)


if __name__ == "__main__":
    unittest.main()
