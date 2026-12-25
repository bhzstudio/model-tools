import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tools" / "ai_rig_pipeline"))
import unirig_to_family as U  # noqa: E402


def _synth_biped_with_fingers():
    bones = [
        {"name": "b0", "parent": None, "head": [0, 0, 0.0], "tail": [0, 0, 0.1]},
        {"name": "b1", "parent": "b0", "head": [0, 0, 0.1], "tail": [0, 0, 0.4]},
        {"name": "b2", "parent": "b1", "head": [0, 0, 0.4], "tail": [0, 0, 0.7]},
        {"name": "b3", "parent": "b2", "head": [0, 0, 0.7], "tail": [0, 0, 0.9]},
        # Left arm + 2 finger bones
        {"name": "la0", "parent": "b2", "head": [0.1, 0, 0.65], "tail": [0.25, 0, 0.6]},
        {"name": "la1", "parent": "la0", "head": [0.25, 0, 0.6], "tail": [0.4, 0, 0.4]},
        {"name": "la2", "parent": "la1", "head": [0.4, 0, 0.4], "tail": [0.5, 0, 0.25]},
        {"name": "lf1", "parent": "la2", "head": [0.5, 0, 0.25], "tail": [0.55, 0, 0.18]},
        {"name": "lf2", "parent": "la2", "head": [0.5, 0, 0.25], "tail": [0.55, 0.02, 0.18]},
        # Right arm
        {"name": "ra0", "parent": "b2", "head": [-0.1, 0, 0.65], "tail": [-0.25, 0, 0.6]},
        {"name": "ra1", "parent": "ra0", "head": [-0.25, 0, 0.6], "tail": [-0.4, 0, 0.4]},
        {"name": "ra2", "parent": "ra1", "head": [-0.4, 0, 0.4], "tail": [-0.5, 0, 0.25]},
        # Legs branching from root
        {"name": "ll0", "parent": "b0", "head": [0.1, 0, -0.05], "tail": [0.12, 0, -0.35]},
        {"name": "ll1", "parent": "ll0", "head": [0.12, 0, -0.35], "tail": [0.12, 0, -0.65]},
        {"name": "ll2", "parent": "ll1", "head": [0.12, 0, -0.65], "tail": [0.12, 0.1, -0.7]},
        {"name": "rl0", "parent": "b0", "head": [-0.1, 0, -0.05], "tail": [-0.12, 0, -0.35]},
        {"name": "rl1", "parent": "rl0", "head": [-0.12, 0, -0.35], "tail": [-0.12, 0, -0.65]},
        {"name": "rl2", "parent": "rl1", "head": [-0.12, 0, -0.65], "tail": [-0.12, 0.1, -0.7]},
    ]
    return {"bones": bones, "game_h": 1.8}


class UnirigToFamilyTests(unittest.TestCase):
    def test_collapses_fingers_and_fits_max_bones(self):
        rep = U.map_biped(_synth_biped_with_fingers()["bones"], max_bones=32)
        self.assertTrue(rep["ok"], rep)
        self.assertEqual(rep["source_bones"], 18)
        self.assertEqual(rep["kept_bones"], 13)
        self.assertEqual(rep["mapping"]["lf1"], "forearm.L")
        self.assertEqual(rep["mapping"]["lf2"], "forearm.L")

    def test_fails_closed_on_missing_or_empty(self):
        with tempfile.TemporaryDirectory() as d:
            empty = Path(d) / "empty.json"
            empty.write_text(json.dumps({"bones": []}))
            self.assertNotEqual(U.main([str(empty)]), 0)
            self.assertNotEqual(U.main([str(Path(d) / "missing.json")]), 0)


if __name__ == "__main__":
    unittest.main()
