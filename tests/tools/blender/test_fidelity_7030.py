import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tools" / "blender"))
import fidelity_7030  # noqa: E402


def _save_mask(path, arr):
    rgb = np.zeros((*arr.shape, 3), dtype=np.uint8)
    rgb[arr] = 255
    Image.fromarray(rgb).save(path)


class Fidelity7030Tests(unittest.TestCase):
    def test_identical_passes(self):
        with tempfile.TemporaryDirectory() as d:
            ref = Path(d) / "ref.png"
            out = Path(d) / "r.json"
            mask = np.zeros((10, 10), dtype=bool)
            mask[1:9, 1:9] = True
            _save_mask(ref, mask)
            self.assertEqual(fidelity_7030.main([str(ref), str(ref), "--json-out", str(out)]), 0)
            rep = json.loads(out.read_text())
            self.assertEqual(rep["silhouette_iou"], 1.0)
            self.assertEqual(rep["detail_budget"], 0.0)

    def test_20pct_detail_passes_and_45pct_fails(self):
        with tempfile.TemporaryDirectory() as d:
            ref_p, ok_p, bad_p = Path(d) / "ref.png", Path(d) / "ok.png", Path(d) / "bad.png"
            ref = np.zeros((10, 10), dtype=bool)
            ref[0:10, 0:10] = True
            ok = ref.copy()
            ok[0:2, 0:10] = False  # 80% overlap -> detail 0.20
            bad = ref.copy()
            bad[0:5, 0:9] = False  # 55% overlap -> detail 0.45
            _save_mask(ref_p, ref)
            _save_mask(ok_p, ok)
            _save_mask(bad_p, bad)
            self.assertEqual(fidelity_7030.main([str(ref_p), str(ok_p)]), 0)
            self.assertEqual(fidelity_7030.main([str(ref_p), str(bad_p)]), 1)

    def test_fails_closed_on_missing_or_empty(self):
        with tempfile.TemporaryDirectory() as d:
            empty = Path(d) / "empty.png"
            _save_mask(empty, np.zeros((8, 8), dtype=bool))
            self.assertNotEqual(fidelity_7030.main([str(empty), str(empty)]), 0)
            self.assertNotEqual(fidelity_7030.main([str(Path(d) / "nope.png"), str(empty)]), 0)


if __name__ == "__main__":
    unittest.main()
