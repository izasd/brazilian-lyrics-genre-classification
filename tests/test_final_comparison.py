import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import final_comparison


class ArtifactSizeTests(unittest.TestCase):
    def test_falls_back_to_local_models_directory_for_stale_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            models_dir = Path(temp_dir)
            model_path = models_dir / "example.joblib"
            model_path.write_bytes(b"model")
            (models_dir / "example_vocabulary.json").write_bytes(b"vocab")
            (models_dir / "example_labels.json").write_bytes(b"labels")

            metrics = {"model_path": "C:/old/location/example.joblib"}
            with patch.object(final_comparison, "MODELS_DIR", models_dir):
                size = final_comparison.artifact_size_bytes("example", metrics)

        self.assertEqual(size, len(b"modelvocablabels"))


if __name__ == "__main__":
    unittest.main()
