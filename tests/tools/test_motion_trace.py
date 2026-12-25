"""Motion trace (#12): a bone that goes back and forth three times in 0.2 s reads >= 3 reversals and is painted red in
the trails; the same clip clean reads 0 and has no red; samples without tracks fail."""
import json
import pathlib
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/blender"))

import motion_trace as MT  # noqa: E402

PX, N = 64, 30          # one second at MT.FPS


def samples(work, jitter):
    """What the Blender half writes: tracks in world space and per view, and the exposure renders."""
    tracks = {}
    for name, role, z in (("spine", "body", 1.0), ("hand.r", "body", 0.6), ("hand.r:tip", "weapon", 0.4)):
        world = [[0.4 * np.sin(np.pi * i / N), 0.0, z] for i in range(N)]
        if jitter and name == "hand.r":
            for k in range(6):                       # frames 10..15: 0.2 s at 30 fps, three times there and back
                world[10 + k][0] += 0.05 * (-1) ** k
        uv = [[PX / 2 + 50 * x, PX * (1 - z / 1.2)] for x, _, z in world]
        tracks[name] = {"role": role, "world": world, "game": uv, "side": uv}
    for view in MT.VIEWS:
        for k in range(3):
            Image.new("RGBA", (PX, PX), (120, 120, 120, 255 if k else 0)).save(work / f"{view}_e{k:02d}.png")
    meta = {"clip": "walk", "fps": MT.FPS, "scene_fps": 24.0, "window_s": 0.067, "exposures": 3,
            "views": list(MT.VIEWS), "tracks": tracks}
    (work / "samples.json").write_text(json.dumps(meta))


def red_pixels(path):
    a = np.asarray(Image.open(path).convert("RGB"))
    return int((a == MT.RED).all(axis=2).sum())


class Trace(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = pathlib.Path(tmp.name)

    def test_jitter_counts_and_paints_red(self):
        samples(self.work, jitter=True)
        report = MT.compose(self.work, self.work / "trace.png")
        self.assertGreaterEqual(report["bones"]["hand.r"]["reversals"], 3)
        self.assertEqual(report["bones"]["spine"]["reversals"], 0)
        self.assertGreater(report["bones"]["hand.r"]["max_step"], report["bones"]["spine"]["max_step"])
        self.assertGreater(red_pixels(self.work / "trace.png"), 0)

    def test_clean_clip_reads_zero_and_no_red(self):
        samples(self.work, jitter=False)
        report = MT.compose(self.work, self.work / "trace.png")
        self.assertEqual(report["reversals"], 0)
        self.assertEqual(red_pixels(self.work / "trace.png"), 0)
        self.assertGreater(report["bones"]["spine"]["trail_length"], 0)

    def test_contact_excuses_its_turns(self):
        samples(self.work, jitter=True)
        free = MT.measure(json.loads((self.work / "samples.json").read_text()), contact=12)
        self.assertLess(free["hand.r"]["reversals"], 5)

    def test_no_tracks_fails(self):
        samples(self.work, jitter=False)
        meta = json.loads((self.work / "samples.json").read_text())
        (self.work / "samples.json").write_text(json.dumps({**meta, "tracks": {}}))
        with self.assertRaises(ValueError):
            MT.compose(self.work, self.work / "trace.png")


if __name__ == "__main__":
    unittest.main()
