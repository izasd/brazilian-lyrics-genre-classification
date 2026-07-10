from __future__ import annotations

import unittest

from src.prepare_kaggle_vagalume import (
    apply_splits,
    assign_group_splits,
    classify_artist_genres,
    normalize_lyrics_for_deduplication,
)


class GenreMappingTests(unittest.TestCase):
    def test_single_target_genre_is_eligible(self) -> None:
        self.assertEqual(classify_artist_genres("Rap; Hip Hop"), ("rap", "eligible"))
        self.assertEqual(classify_artist_genres("Forró; Regional"), ("forró", "eligible"))

    def test_multiple_target_genres_are_ambiguous(self) -> None:
        self.assertEqual(
            classify_artist_genres("Pop; Axé; Romântico"),
            (None, "ambiguous_target_genres"),
        )

    def test_non_target_genre_is_rejected(self) -> None:
        self.assertEqual(classify_artist_genres("Pop/Rock"), (None, "no_target_genre"))

    def test_deduplication_normalization_ignores_case_and_punctuation(self) -> None:
        first = normalize_lyrics_for_deduplication("Meu amor,\nmeu coração!")
        second = normalize_lyrics_for_deduplication("MEU AMOR meu coração")
        self.assertEqual(first, second)


class GroupSplitTests(unittest.TestCase):
    def test_artist_group_never_crosses_splits(self) -> None:
        rows = [
            {
                "lyrics": f"letra {group_id} {index}",
                "genre": genre,
                "group_id": group_id,
                "lyric_id": f"{group_id}-{index}",
            }
            for genre in ("rock", "samba")
            for group_number in range(8)
            for group_id in [f"{genre}-{group_number}"]
            for index in range(group_number + 1)
        ]
        assignments = assign_group_splits(
            rows,
            valid_size=0.15,
            test_size=0.15,
            random_state=42,
        )
        apply_splits(rows, assignments)

        splits_by_group: dict[str, set[str]] = {}
        for row in rows:
            splits_by_group.setdefault(row["group_id"], set()).add(row["split"])
        self.assertTrue(all(len(splits) == 1 for splits in splits_by_group.values()))
        self.assertEqual(set(assignments.values()), {"train", "valid", "test"})


if __name__ == "__main__":
    unittest.main()
