import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools import lut_cube


class LutCubeTests(unittest.TestCase):
    def test_pq_roundtrip(self):
        vals = np.array([0.0, 0.001, 0.05, 0.25, 0.5, 1.0])
        rt = lut_cube.pq_decode(lut_cube.pq_encode(vals))
        np.testing.assert_allclose(rt, vals, atol=1e-5)

    def test_generate_validate_identity_and_de(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "id.cube"
            self.assertEqual(lut_cube.main(["generate", "--size", "33", "--out", str(p)]), 0)
            self.assertEqual(lut_cube.main(["validate", str(p)]), 0)
            lut = lut_cube.parse_cube(p)
            rng = np.random.default_rng(0)
            img = rng.uniform(0.0, 1.0, (8, 8, 3))
            out = lut_cube.apply_lut(img, lut)
            self.assertLessEqual(lut_cube.mean_oklab_de(img, out), 0.005)

    def test_truncated_and_bad_size_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            trunc = Path(d) / "trunc.cube"
            trunc.write_text("LUT_3D_SIZE 4\n0.0 0.0 0.0\n", encoding="utf-8")
            self.assertNotEqual(lut_cube.main(["validate", str(trunc)]), 0)
            bad = Path(d) / "bad.cube"
            bad.write_text("LUT_3D_SIZE 1\n0.0 0.0 0.0\n", encoding="utf-8")
            self.assertNotEqual(lut_cube.main(["validate", str(bad)]), 0)
            missing = Path(d) / "nope.cube"
            self.assertNotEqual(lut_cube.main(["validate", str(missing)]), 0)


if __name__ == "__main__":
    unittest.main()
