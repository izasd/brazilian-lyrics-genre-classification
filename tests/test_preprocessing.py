from __future__ import annotations

import unittest

from src.preprocessing import clean_lyrics


class CleanLyricsTests(unittest.TestCase):
    def test_removes_vagalume_credit_footer(self) -> None:
        text = "Essa e a letra principal\n\n******** Enviado por: Luiza - RJ"

        self.assertEqual(clean_lyrics(text), "Essa e a letra principal")

    def test_removes_decorative_separators(self) -> None:
        self.assertEqual(clean_lyrics("verso *** refrão"), "verso refrão")


if __name__ == "__main__":
    unittest.main()
