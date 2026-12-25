"""anim_gate motion metrics (#15): one synthetic clip per defect; each metric flags its own and reads 0 on the clean clip."""
import json
import math
import pathlib
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
GATE = ROOT / "tools/ai_rig_pipeline/anim_gate.py"
sys.path.insert(0, str(GATE.parent))
import anim_gate  # noqa: E402

FPS, G, N = 24, 9.81, 18
HOLD = [12, 17]


def smooth(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def quat(angle):
    return [math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2)]


def clip(hand_x=None, hand_quat=None, accel=G):
    """HAND reaches x=1 with an ease over frames 0..12 then holds; PELVIS flies a parabola under `accel`."""
    hand_x = hand_x or [smooth(i / 12) for i in range(N)]
    hand_quat = hand_quat or [quat(0.8 * smooth(i / 12)) for i in range(N)]
    frames = []
    for i in range(N):
        t = i / FPS
        frames.append({
            "HAND": {"head": [0, 0, 1], "tail": [hand_x[i], 0, 1], "quat": hand_quat[i]},
            "PELVIS": {"head": [0, 0, 0], "tail": [1.0 * t, 0, 0.3 + 2.0 * t - 0.5 * accel * t * t]},
        })
    return {"game_h": 1.8, "floor_z": 0.0, "fps": FPS, "holds": {"HAND": [HOLD]},
            "ballistic": {"bone": "PELVIS", "frames": [0, N - 1]}, "frames": frames}


def defects():
    clean_x = [smooth(i / 12) for i in range(N)]
    pop = list(clean_x)
    pop[6] += 0.5
    stop_go = [0.5 * smooth(i / 5) + 0.5 * smooth((i - 7) / 5) for i in range(N)]
    drift = [x + (0.05 * (i - 12) / 5 if i > 12 else 0.0) for i, x in enumerate(clean_x)]
    over = [1.25 * math.sin(math.pi / 2 * i / 8) if i <= 8 else 1.0 + 0.25 * (1 + math.cos(math.pi * min(i - 8, 4) / 4)) / 2
            for i in range(N)]
    flipped = [quat(0.8 * smooth(i / 12)) for i in range(N)]
    flipped[6] = [-v for v in flipped[6]]
    return {
        "rotation_flips": clip(hand_quat=flipped),
        "pops": clip(hand_x=pop),
        "start_stops": clip(hand_x=stop_go),
        "hold_drift": clip(hand_x=drift),
        "overshoots": clip(hand_x=over),
        "ballistic_err": clip(accel=G / 2),
        "reversals": jitter(clip()),
    }


def jitter(d, first=3, a=0.02):
    """Adds TOOL, still but for six frames (0.21 s at FPS) where it goes back and forth three times."""
    for i, f in enumerate(d["frames"]):
        k = i - first
        x = a * (-1) ** k if 0 <= k < 6 else 0.0
        f["TOOL"] = {"head": [0, 0, 1], "tail": [x, 0, 1.5]}
    return d


class MotionMetrics(unittest.TestCase):
    def test_clean_clip_reads_zero(self):
        m = anim_gate.motion_metrics(clip())["clip"]
        for key in ("rotation_flips", "pops", "start_stops", "overshoots", "hold_drift", "reversals"):
            self.assertEqual(m[key], 0, key)
        self.assertLess(m["ballistic_err"], 0.01)
        self.assertAlmostEqual(m["ballistic_accel"], -G, places=2)

    def test_each_defect_is_flagged_by_its_metric(self):
        for key, d in defects().items():
            with self.subTest(key):
                m = anim_gate.motion_metrics(d)["clip"]
                self.assertGreater(m[key], anim_gate.LIMITS[key] or 0, m)

    def test_half_g_drop_reads_as_factor_two(self):
        m = anim_gate.motion_metrics(clip(accel=G / 2))["clip"]
        self.assertAlmostEqual(m["ballistic_err"], 0.5, places=2)

    def test_jitter_reads_three_reversals_on_its_bone(self):
        bones = anim_gate.motion_metrics(jitter(clip()))["bones"]
        self.assertGreaterEqual(bones["TOOL"]["reversals"], 3)
        self.assertEqual(bones["HAND"]["reversals"], 0)

    def test_fix_flips_negates_and_clears(self):
        d = defects()["rotation_flips"]
        m = anim_gate.motion_metrics(d, fix=True)["clip"]
        self.assertEqual((m["rotation_flips"], m["rotation_flips_fixed"]), (0, 2))
        q = np.array([f["HAND"]["quat"] for f in d["frames"]])
        self.assertTrue((np.einsum("ij,ij->i", q[:-1], q[1:]) >= 0).all())


def biped(d):
    """Adds a static biped so the rest of the 3D gate can read the clip."""
    still = {"head": [0, 0, 1], "tail": [0, 0, 1.2]}
    limb = [{"head": [x, 0, 1], "tail": [x, 0, 0.5]} for x in (-0.2, 0.2)]
    for f in d["frames"]:
        f.update({"CHEST": still, "HEAD": still, "PELVIS_ROOT": still,
                  "LEG_R": limb, "LEG_L": limb, "ARM_R": limb, "ARM_L": limb})
        f["PELVIS"]["head"] = [0, 0, 1]
    return d


class GateExit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)
        for i in range(2):
            img = np.zeros((32, 32, 4), np.uint8)
            img[8:24, 4 + 8 * i:12 + 8 * i] = 255
            Image.fromarray(img).save(self.dir / f"u_f{i:02d}.png")

    def gate(self, d, *flags):
        path = self.dir / "anim_3d.json"
        path.write_text(json.dumps(biped(d)))
        run = subprocess.run([sys.executable, GATE, self.dir, "u", "--clip", "attack", "--anim-3d", path, *flags],
                             capture_output=True, text=True, check=False)
        return run.returncode, run.stdout + run.stderr

    def test_clean_passes(self):
        self.assertEqual(self.gate(clip())[0], 0)

    def test_max_thresholds_gate_each_defect(self):
        for key, d in defects().items():
            flag = f"--max-{key.replace('_', '-')}"
            with self.subTest(key):
                code, out = self.gate(d, flag, "0")
                self.assertEqual(code, 1, out)
                code, out = self.gate(d, flag, "1e9")
                self.assertEqual(code, 0, out)

    def test_fix_flips_rewrites_and_passes(self):
        code, out = self.gate(defects()["rotation_flips"], "--fix-flips")
        self.assertEqual(code, 0, out)
        q = np.array([f["HAND"]["quat"] for f in json.loads((self.dir / "anim_3d.json").read_text())["frames"]])
        self.assertTrue((np.einsum("ij,ij->i", q[:-1], q[1:]) >= 0).all())


if __name__ == "__main__":
    unittest.main()
