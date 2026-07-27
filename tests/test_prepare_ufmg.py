from __future__ import annotations

import unittest
from collections import Counter

from src.prepare_ufmg import assign_mixed_group_splits, balance_each_split


class UfmgGroupSplitTests(unittest.TestCase):
    def test_mixed_genre_artist_stays_in_one_split(self) -> None:
        rows = [
            {
                "lyrics": f"letra {group_id} {genre} {index}",
                "genre": genre,
                "group_id": group_id,
                "lyric_id": f"{group_id}-{genre}-{index}",
            }
            for group_number in range(18)
            for group_id in [f"artist-{group_number}"]
            for genre in (("rock", "pop") if group_number % 4 == 0 else ("rock", "samba"))
            for index in range(1 + group_number % 3)
        ]

        assignments = assign_mixed_group_splits(
            rows,
            valid_size=0.15,
            test_size=0.15,
            random_state=42,
        )

        self.assertEqual(set(assignments), {row["group_id"] for row in rows})
        self.assertEqual(set(assignments.values()), {"train", "valid", "test"})

    def test_balances_every_split_independently(self) -> None:
        rows = [
            {
                "lyrics": f"letra {split} {genre} {index}",
                "genre": genre,
                "group_id": f"{split}-{genre}-{index}",
                "lyric_id": f"{split}-{genre}-{index}",
                "split": split,
            }
            for split, base in (("train", 5), ("valid", 3), ("test", 2))
            for genre, extra in (("rock", 0), ("samba", 2))
            for index in range(base + extra)
        ]

        balanced, targets = balance_each_split(rows, random_state=42)

        self.assertEqual(targets, {"train": 5, "valid": 3, "test": 2})
        counts = Counter((row["split"], row["genre"]) for row in balanced)
        self.assertTrue(
            all(
                counts[(split, genre)] == targets[split]
                for split in targets
                for genre in ("rock", "samba")
            )
        )


if __name__ == "__main__":
    unittest.main()
