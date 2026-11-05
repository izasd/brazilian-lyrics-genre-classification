from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.train_fixed_cv_baselines import (
    CONTROL_COLUMNS,
    fold_partitions,
    load_fixed_benchmark,
    run_experiment,
    validate_fixed_benchmark,
)


def benchmark_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for genre in ("rock", "samba"):
        for group_number in range(10):
            for song_number in range(2):
                rows.append(
                    {
                        "lyrics": (
                            f"palavras da musica {genre} artista {group_number} "
                            f"cancao {song_number} refrao {genre}"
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
                    "lyrics": f"texto reservado de teste {genre} {group_number}",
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


class FixedCvBaselineTests(unittest.TestCase):
    def test_validates_manifest_and_frozen_folds(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            data_path, manifest_path = write_benchmark_files(Path(directory))
            data, manifest = load_fixed_benchmark(data_path, manifest_path)
            audit = validate_fixed_benchmark(data, manifest, n_splits=5)

        self.assertEqual(audit["development_rows"], 40)
        self.assertEqual(audit["test_rows"], 4)
        self.assertEqual(audit["development_test_group_overlap"], 0)
        self.assertEqual(audit["artist_fold_group_conflicts"], 0)

    def test_rejects_manifest_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            data_path, manifest_path = write_benchmark_files(Path(directory))
            pd = __import__("pandas")
            manifest = pd.read_csv(manifest_path)
            manifest.loc[0, "artist_fold"] = 4
            manifest.to_csv(manifest_path, index=False)
            data, manifest = load_fixed_benchmark(data_path, manifest_path)

            with self.assertRaisesRegex(ValueError, "frozen manifest"):
                validate_fixed_benchmark(data, manifest, n_splits=5)

    def test_artist_partitions_exclude_test_and_isolate_groups(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            data_path, manifest_path = write_benchmark_files(Path(directory))
            data, manifest = load_fixed_benchmark(data_path, manifest_path)
            validate_fixed_benchmark(data, manifest, n_splits=5)

            for _, train, validation in fold_partitions(data, "artist", 5):
                self.assertEqual(set(train["split"]), {"development"})
                self.assertEqual(set(validation["split"]), {"development"})
                self.assertFalse(
                    set(train["group_id"]) & set(validation["group_id"])
                )

    def test_runs_both_classifiers_without_evaluating_test(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_path, manifest_path = write_benchmark_files(root)
            report = run_experiment(
                data_path,
                manifest_path,
                experiment_name="synthetic_fixed_cv",
                classifiers=["logreg", "linearsvc"],
                protocols=["artist"],
                n_splits=5,
                random_state=42,
                feature_set="single",
                analyzer="word",
                ngram_range=(1, 2),
                min_df=1,
                max_df=1.0,
                max_features=1000,
                models_base=root / "models",
                metrics_base=root / "metrics",
                predictions_base=root / "predictions",
                figures_base=root / "figures",
            )

            self.assertFalse(report["methodology"]["test_evaluated"])
            self.assertEqual(len(report["comparison"]), 2)
            score_kinds = {
                row["classifier"]: row["score_kind"]
                for row in report["comparison"]
            }
            self.assertEqual(score_kinds["logreg"], "probability")
            self.assertEqual(score_kinds["linearsvc"], "decision_score")

            pd = __import__("pandas")
            output_root = root / "predictions" / "fixed_cv_baselines" / "synthetic_fixed_cv"
            for classifier in ("logreg", "linearsvc"):
                predictions = pd.read_csv(output_root / f"{classifier}_artist_oof.csv")
                self.assertEqual(len(predictions), 40)
                self.assertNotIn("test", " ".join(predictions["lyric_id"]))


if __name__ == "__main__":
    unittest.main()
