from __future__ import annotations

import unittest

from scripts.check_repository_hygiene import normalize_path, violation_reason


class RepositoryHygieneTests(unittest.TestCase):
    def test_normalizes_windows_paths_and_case(self) -> None:
        self.assertEqual(
            normalize_path(".\\Docs\\ProjetoPesquisa-LyricPulseAI.PDF"),
            "docs/projetopesquisa-lyricpulseai.pdf",
        )

    def test_rejects_private_and_generated_files(self) -> None:
        forbidden = {
            "docs/plano_acao_finalizacao.md": "private document",
            "docs/ProjetoPesquisa-LyricPulseAI.pdf": "private document",
            "docs/registro_treinamento_interno.md": "private document",
            "data/external/ufmg/treino_avaliacao.csv": "generated data, model, or result",
            "data/raw/letras.csv": "raw dataset",
            "models/fold_0.joblib": "generated data, model, or result",
            "results/metrics/report.json": "generated data, model, or result",
            "kaggle.json": "credential file",
            ".env.local": "credential file",
            "checkpoint.pt": "binary model artifact",
        }
        for path, reason in forbidden.items():
            with self.subTest(path=path):
                self.assertEqual(violation_reason(path), reason)

    def test_allows_public_manifests_source_and_documentation(self) -> None:
        allowed = (
            "docs/manifests/ufmg_benchmark_cv5.csv",
            "docs/model_card.md",
            "src/predict.py",
            "tests/test_predict.py",
            "data/raw/.gitkeep",
        )
        for path in allowed:
            with self.subTest(path=path):
                self.assertIsNone(violation_reason(path))


if __name__ == "__main__":
    unittest.main()
