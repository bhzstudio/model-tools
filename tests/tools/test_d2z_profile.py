import unittest
from pathlib import Path

from model_tools.core.profile import load

ROOT = Path(__file__).resolve().parents[2]


class D2ZProfileTests(unittest.TestCase):
    def test_loads_d2z_profile_with_webgl_limits(self):
        p = load(ROOT / "profiles" / "d2z.toml")
        self.assertEqual(p.name, "d2z")
        self.assertEqual(p.camera.projection, "ortho")
        self.assertEqual(p.camera.yaw, 45)
        self.assertEqual(p.camera.pitch, 55)
        self.assertAlmostEqual(p.camera.ppu, 22.6274, places=3)
        self.assertEqual(p.gates["max_bones"], 32)
        self.assertEqual(p.gates["max_lights"], 8)
        self.assertEqual(p.gates["detail_budget"], 0.30)


if __name__ == "__main__":
    unittest.main()
