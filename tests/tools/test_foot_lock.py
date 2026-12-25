"""foot_lock (#1): a synthetic biped (2 legs, 1 step, root motion) whose planted feet slide with the body."""
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools/ai_rig_pipeline"
sys.path.insert(0, str(TOOLS))
import foot_lock  # noqa: E402

N, HIP_Z, LEN, ANKLE_Z, SPEED, SLIDE = 16, 0.85, 0.45, 0.08, 0.02, 0.007
SIDES = {"LEG_R": 0.1, "LEG_L": -0.1}


def knee(hip, ankle):
    """Equal-length thigh and shin; the knee bends forward (+y)."""
    mid, half = (hip + ankle) / 2, np.linalg.norm(ankle - hip) / 2
    u = (ankle - hip) / (2 * half)
    fwd = np.array([0, 1.0, 0]) - u[1] * u
    return mid + fwd / np.linalg.norm(fwd) * np.sqrt(LEN * LEN - half * half)


def ankle_path(leg, i):
    """LEG_L stays planted the whole clip; LEG_R plants, swings one step (frames 4..11), plants again. Planted
    ankles slide forward SLIDE per frame, the defect."""
    x = SIDES[leg]
    if leg == "LEG_L":
        return np.array([x, 0.10 + SLIDE * i, ANKLE_Z])
    if i < 4:
        return np.array([x, -0.10 + SLIDE * i, ANKLE_Z])
    if i < 12:
        t = (i - 3) / 9
        t = t * t * (3 - 2 * t)  # eased, so the swing itself is not a pop
        return np.array([x, -0.079 + 0.429 * t, ANKLE_Z + 0.10 * np.sin(np.pi * t)])
    return np.array([x, 0.35 + SLIDE * (i - 12), ANKLE_Z])


def bone(name, head, tail):
    return {"name": name, "head": [float(c) for c in head], "tail": [float(c) for c in tail]}


def leg_bones(leg, hip, ankle):
    k, s = knee(hip, ankle), leg[-1]
    toe = ankle + np.array([0, 0.12, -ANKLE_Z])
    return [bone(f"thigh_{s}", hip, k), bone(f"shin_{s}", k, ankle), bone(f"foot_{s}", ankle, toe)]


def clip():
    frames = []
    for i in range(N):
        pelvis = np.array([0, SPEED * i, HIP_Z])
        f = {"PELVIS": bone("pelvis", pelvis, pelvis + [0, 0, 0.3])}
        for leg, x in SIDES.items():
            f[leg] = leg_bones(leg, pelvis + [x, 0, 0], ankle_path(leg, i))
        frames.append(f)
    return {"game_h": 1.8, "floor_z": 0.0, "frames": frames}


def in_place(d):
    """Removes the root motion, as game clips have it (the game moves the unit)."""
    for i, f in enumerate(d["frames"]):
        for val in f.values():
            for e in val if isinstance(val, list) else [val]:
                e["head"][1] -= SPEED * i
                e["tail"][1] -= SPEED * i
    return d


def bind():
    """Rest pose (straight legs) + a sole grid under each foot and one low ornament vertex under LEG_R."""
    bones, mesh = [bone("pelvis", [0, 0, HIP_Z], [0, 0, HIP_Z + 0.3])], []
    for leg, x in SIDES.items():
        hip, ankle = np.array([x, 0, HIP_Z]), np.array([x, 0, ANKLE_Z])
        s = leg[-1]
        bones += [bone(f"thigh_{s}", hip, hip + [0, 0, -LEN]), bone(f"shin_{s}", hip + [0, 0, -LEN], ankle),
                  bone(f"foot_{s}", ankle, ankle + [0, 0.12, -ANKLE_Z])]
        mesh += [[x + dx, y, z] for dx in (-0.03, 0.03) for y in np.linspace(-0.03, 0.12, 6) for z in (0.0, 0.005)]
    mesh.append([0.1, 0.05, -0.05])
    return {"game_h": 1.8, "mesh": mesh, "bones": bones}


def bends(d, leg):
    """Knee offset off the hip-ankle line, per frame."""
    out = []
    for f in d["frames"]:
        h, k, a = (np.array(p) for p in (f[leg][0]["head"], f[leg][0]["tail"], f[leg][1]["tail"]))
        u = (a - h) / np.linalg.norm(a - h)
        out.append((k - h) - ((k - h) @ u) * u)
    return np.array(out)


class FootLock(unittest.TestCase):
    def test_stance_detected_on_both_feet(self):
        d = clip()
        tracks = foot_lock.ground(d, bind())[1]
        planted = {leg: [p is not None for p in pin] for leg, (_, pin) in tracks.items()}
        self.assertTrue(all(planted["LEG_L"]))
        self.assertTrue(all(planted["LEG_R"][:3]) and all(planted["LEG_R"][13:]))
        self.assertFalse(any(planted["LEG_R"][5:11]))

    def test_planted_foot_stays_put(self):
        d, b = clip(), bind()
        self.assertGreater(foot_lock.foot_slide_cm(d, b), 3)
        foot_lock.lock(d, b)
        self.assertLess(foot_lock.foot_slide_cm(d, b), 0.5)
        toe = np.array([f["LEG_L"][-1]["tail"] for f in d["frames"]])
        self.assertLess(np.linalg.norm(toe[:, :2] - toe[0, :2], axis=1).max(), 0.005)

    def test_knee_does_not_invert(self):
        d = clip()
        before = {leg: bends(d, leg) for leg in SIDES}
        foot_lock.lock(d, bind())
        for leg in SIDES:
            self.assertTrue(((bends(d, leg) * before[leg]).sum(1) > 0).all(), leg)

    def test_in_place_clip_slides_relative_to_treadmill(self):
        """Pelvis held in place: planted feet ride the ground backward; only a hitch off that speed is slide."""
        d, b = in_place(clip()), bind()
        self.assertLess(foot_lock.foot_slide_cm(d, b), 0.5)
        for f in d["frames"][8:10]:
            for e in f["LEG_L"][1:]:
                e["tail"][1] += 0.04
            f["LEG_L"][2]["head"][1] += 0.04
        self.assertGreater(foot_lock.foot_slide_cm(d, b), 3)
        foot_lock.lock(d, b)
        self.assertLess(foot_lock.foot_slide_cm(d, b), 0.5)
        toe = np.array([f["LEG_L"][-1]["tail"] for f in d["frames"]])
        np.testing.assert_allclose(np.diff(toe[:, 1]), SLIDE - SPEED, atol=0.002)

    def test_legs_keep_length(self):
        d = clip()
        foot_lock.lock(d, bind())
        for f in d["frames"]:
            for leg in SIDES:
                for e in f[leg][:2]:
                    self.assertAlmostEqual(np.linalg.norm(np.subtract(e["tail"], e["head"])), LEN, places=4)


class GateSlide(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)
        for i in range(2):
            img = np.zeros((32, 32, 4), np.uint8)
            img[8:24, 4 + 8 * i:12 + 8 * i] = 255
            Image.fromarray(img).save(self.dir / f"u_f{i:02d}.png")
        d = clip()
        arm = [bone("arm", [0, 0, 1.5], [0, 0, 1.2])] * 2
        for f in d["frames"]:
            f.update({"HEAD": f["PELVIS"], "ARM_R": arm, "ARM_L": arm})
        (self.dir / "anim_3d.json").write_text(json.dumps(d))
        (self.dir / "gate.json").write_text(json.dumps(bind()))

    def run_tool(self, *args):
        run = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, check=False)
        return run.returncode, run.stdout + run.stderr

    def gate(self):
        """--max-pops off: the 1-step swing of this tiny clip reads as pops; the test isolates foot_slide_cm."""
        out = self.dir / "r.json"
        code, log = self.run_tool(TOOLS / "anim_gate.py", self.dir, "u", "--clip", "attack", "--max-slide-cm", "3",
                                  "--max-pops", "1e9", "--json-out", out)
        return code, json.loads(out.read_text())["metrics"]["motion"]["clip"]["foot_slide_cm"], log

    def test_max_slide_fails_before_and_passes_after_lock(self):
        code, slide, log = self.gate()
        self.assertEqual(code, 1, log)
        self.assertGreater(slide, 3)
        code, log = self.run_tool(TOOLS / "foot_lock.py", self.dir / "anim_3d.json", "--write")
        self.assertEqual(code, 0, log)
        code, slide, log = self.gate()
        self.assertEqual(code, 0, log)
        self.assertLess(slide, 3)

    def test_unreadable_bind_fails_closed(self):
        (self.dir / "gate.json").write_text("{")
        self.assertNotEqual(self.run_tool(TOOLS / "foot_lock.py", self.dir / "anim_3d.json", "-o",
                                          self.dir / "out.json")[0], 0)


if __name__ == "__main__":
    unittest.main()
