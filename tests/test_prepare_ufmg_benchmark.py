from __future__ import annotations

import csv
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

from src.prepare_ufmg_benchmark import (
    MANIFEST_FIELDS,
    build_benchmark,
    cap_rows_per_genre_preserving_groups,
    cap_rows_per_group,
    write_csv,
)


def synthetic_rows() -> list[dict[str, object]]:
    return [
        {
            "lyrics": f"letra de teste {genre} {group_number} {song_number}",
            "genre": genre,
            "group_id": f"{genre}-artist-{group_number}",
            "lyric_id": f"{genre}-{group_number}-{song_number}",
        }
        for genre in ("rock", "samba")
        for group_number in range(12)
        for song_number in range(4)
    ]


class UfmgBenchmarkTests(unittest.TestCase):
    def test_caps_each_artist_deterministically(self) -> None:
        rows = synthetic_rows()
        selected = cap_rows_per_group(rows, max_per_group=2, random_state=42)
        counts = Counter(str(row["group_id"]) for row in selected)

        self.assertEqual(len(selected), 48)
        self.assertTrue(all(count == 2 for count in counts.values()))
        self.assertEqual(
            selected,
            cap_rows_per_group(rows, max_per_group=2, random_state=42),
        )

    def test_genre_cap_preserves_every_artist(self) -> None:
        rows = synthetic_rows()
        selected = cap_rows_per_genre_preserving_groups(
            rows, max_per_genre=18, random_state=42
        )

        self.assertEqual(
            Counter(row["genre"] for row in selected),
            {"rock": 18, "samba": 18},
        )
        self.assertEqual(
            {row["group_id"] for row in selected},
            {row["group_id"] for row in rows},
        )

    def test_fixed_folds_keep_artist_groups_isolated(self) -> None:
        benchmark, report = build_benchmark(
            synthetic_rows(),
            max_per_group=4,
            max_per_genre=48,
            test_size=0.20,
            min_test_groups=2,
            n_splits=5,
            random_state=42,
        )
        splits_by_group: dict[str, set[str]] = defaultdict(set)
        artist_folds_by_group: dict[str, set[int]] = defaultdict(set)
        for row in benchmark:
            group_id = str(row["group_id"])
            splits_by_group[group_id].add(str(row["split"]))
            if row["split"] == "development":
                artist_folds_by_group[group_id].add(int(row["artist_fold"]))

        self.assertTrue(all(len(splits) == 1 for splits in splits_by_group.values()))
        self.assertTrue(
            all(len(folds) == 1 for folds in artist_folds_by_group.values())
        )
        self.assertEqual(report["validation"]["development_test_group_overlap"], 0)
        self.assertEqual(report["validation"]["artist_fold_group_conflicts"], 0)
        self.assertEqual(
            {
                int(row["artist_fold"])
                for row in benchmark
                if row["split"] == "development"
            },
            set(range(5)),
        )
        self.assertEqual(
            {
                int(row["song_fold"])
                for row in benchmark
                if row["split"] == "development"
            },
            set(range(5)),
        )

    def test_manifest_does_not_include_lyrics(self) -> None:
        benchmark, _ = build_benchmark(
            synthetic_rows(),
            max_per_group=4,
            max_per_genre=48,
            test_size=0.20,
            min_test_groups=2,
            n_splits=5,
            random_state=42,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.csv"
            write_csv(benchmark, path, MANIFEST_FIELDS)
            with path.open("r", encoding="utf-8", newline="") as source:
                reader = csv.DictReader(source)
                first = next(reader)

        self.assertEqual(tuple(first), MANIFEST_FIELDS)
        self.assertNotIn("lyrics", first)


if __name__ == "__main__":
    unittest.main()
