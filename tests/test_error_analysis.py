from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.error_analysis import load_evaluation_split


class EvaluationSplitTests(unittest.TestCase):
    def test_predefined_test_split_is_used_when_available(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            data_path = Path(tmpdir) / "dataset.csv"
            data_path.write_text(
                "lyrics,genre,split\n"
                "treino a,rock,train\n"
                "valid a,rock,valid\n"
                "teste a,rock,test\n"
                "treino b,samba,train\n"
                "valid b,samba,valid\n"
                "teste b,samba,test\n",
                encoding="utf-8",
            )

            test_df, strategy = load_evaluation_split(
                data_path,
                test_size=0.2,
                random_state=42,
            )

        self.assertEqual(strategy, "predefined_test_split")
        self.assertEqual(set(test_df["lyrics"]), {"teste a", "teste b"})


if __name__ == "__main__":
    unittest.main()
