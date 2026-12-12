"""strata-poly can exit without learning any expert counts."""
import json
from pathlib import Path
import tempfile
import unittest

from strata_control import doctor


class PolyProfileTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.profile = self.root / "expert-profile.txt"
        self.shards = [self.root / f"model-{n:05d}-of-00003.gguf" for n in range(1, 4)]
        for path in self.shards:
            path.write_bytes(b"GGUF")

    def missing(self, engine="strata-poly"):
        config = self.root / "strata-example.json"
        config.write_text(json.dumps({
            "exe": str(self.root / engine), "tokenizer": str(self.root),
            "args": ["--model", str(self.shards[0]), "--expert-profile", str(self.profile)],
        }))
        return {row["name"] for row in doctor.inspect(config)["components"]
                if row["required"] and row["status"] == "missing"}

    def test_empty_session_keeps_model_selectable(self):
        self.assertNotIn("expert-profile", self.missing())
        self.profile.touch()
        self.assertNotIn("expert-profile", self.missing())
        self.assertIn("expert-profile", self.missing("strata"))

    def test_missing_weights_still_block_loading(self):
        self.assertFalse(self.missing() & {"model", "model/2", "model/3"})
        self.shards[1].unlink()
        self.shards[2].write_bytes(b"")
        self.assertTrue({"model/2", "model/3"} <= self.missing())
