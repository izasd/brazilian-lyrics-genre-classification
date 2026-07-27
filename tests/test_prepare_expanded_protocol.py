from __future__ import annotations

import unittest

from src.prepare_expanded_protocol import build_expanded_rows, row_key


class ExpandedProtocolTests(unittest.TestCase):
    def test_uses_full_training_and_exact_balanced_test(self) -> None:
        full_rows = [
            {"lyrics": "treino a", "genre": "rock", "split": "train", "group_id": "a"},
            {"lyrics": "treino b", "genre": "rock", "split": "train", "group_id": "b"},
            {"lyrics": "valida c", "genre": "samba", "split": "valid", "group_id": "c"},
            {"lyrics": "teste d", "genre": "rock", "split": "test", "group_id": "d"},
            {"lyrics": "teste e", "genre": "samba", "split": "test", "group_id": "e"},
            {"lyrics": "teste f", "genre": "samba", "split": "test", "group_id": "f"},
        ]
        balanced_rows = [full_rows[0], full_rows[2], full_rows[3], full_rows[4]]

        expanded = build_expanded_rows(full_rows, balanced_rows)

        self.assertEqual(len(expanded), 5)
        self.assertEqual(
            {row_key(row) for row in expanded if row["split"] == "test"},
            {row_key(full_rows[3]), row_key(full_rows[4])},
        )


if __name__ == "__main__":
    unittest.main()
