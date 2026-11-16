from __future__ import annotations

import unittest

from src.train_bertimbau import resolve_fp16


class BertimbauPrecisionTests(unittest.TestCase):
    def test_fp16_is_enabled_only_for_cuda(self) -> None:
        self.assertTrue(resolve_fp16("fp16", "cuda"))
        self.assertFalse(resolve_fp16("none", "cpu"))

    def test_fp16_rejects_cpu(self) -> None:
        with self.assertRaises(SystemExit):
            resolve_fp16("fp16", "cpu")


if __name__ == "__main__":
    unittest.main()
