from __future__ import annotations

import unittest

from src.run_final_pipeline import build_comparison_rows, build_recommendation


class FinalPipelineTests(unittest.TestCase):
    def test_recommendation_preserves_cross_validated_primary_model(self) -> None:
        common = {
            "precision_macro": 0.3,
            "recall_macro": 0.3,
            "f1_weighted": 0.3,
            "training_seconds": 1.0,
            "model_size_bytes": 100,
        }
        metrics = {
            "baseline_tfidf_logreg_word_1_2_final": {
                **common,
                "accuracy": 0.28,
                "f1_macro": 0.27,
            },
            "baseline_tfidf_logreg_word_char_final": {
                **common,
                "accuracy": 0.29,
                "f1_macro": 0.28,
            },
        }

        recommendation = build_recommendation(build_comparison_rows(metrics))

        self.assertEqual(
            recommendation["recommended_primary_model"],
            "baseline_tfidf_logreg_word_1_2_final",
        )
        self.assertEqual(
            recommendation["best_external_test_model"],
            "baseline_tfidf_logreg_word_char_final",
        )


if __name__ == "__main__":
    unittest.main()
