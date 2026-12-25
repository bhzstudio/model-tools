"""Synthetic unit tests for tools/vfx_study (issue #5).

Covers:
- growing/fading circle milestone accuracy (start, peak, half-life within <= 1 frame)
- study.json milestone -> effect parameter mapping and separate light/mist/particle envelopes
- capture-rule rejection/warning (comment 8066696245)
- strike trim window and axis check
- vid2joints.py output schema compatible with rig_retarget.MAPS["kaykit_biped"]
- non-human body types fail closed with a clear error
- missing / empty / unparseable inputs fail closed
"""
import json
import math
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from vfx_study import common as VC  # noqa: E402
from vfx_study import measure as VM  # noqa: E402
from vfx_study import vid2joints as VJ  # noqa: E402

MEASURE_CLI = ROOT / "tools/vfx_study/measure.py"
VID2JOINTS_CLI = ROOT / "tools/vfx_study/vid2joints.py"

EXPECTED_KAYKIT_BONES = {
    "hips",
    "spine",
    "head",
    "upperarm.l",
    "lowerarm.l",
    "hand.l",
    "upperarm.r",
    "lowerarm.r",
    "hand.r",
    "upperleg.l",
    "lowerleg.l",
    "foot.l",
    "toes.l",
    "upperleg.r",
    "lowerleg.r",
    "foot.r",
    "toes.r",
}


def _circle_frame(size, cx, cy, radius, intensity):
    grid = []
    for y in range(size):
        row = []
        for x in range(size):
            dist = math.hypot((x + 0.5) - cx, (y + 0.5) - cy)
            row.append(intensity if dist <= radius and intensity > 0.0 else 0.0)
        grid.append(row)
    return grid


def _synthetic_pulse_frames(size=32, start=4, peak=10, half_after_peak=6, total=26):
    """Circle grows from frame `start` to `peak`, then fades exponentially with half-life `half_after_peak`."""
    frames = []
    for f in range(total):
        if f < start:
            frames.append(_circle_frame(size, 16.0, 16.0, 0.0, 0.0))
        elif f <= peak:
            t = (f - start) / max(1, peak - start)
            radius = 2.0 + 6.0 * t
            frames.append(_circle_frame(size, 16.0, 16.0, radius, 1.0))
        else:
            radius = 8.0
            intensity = 0.5 ** ((f - peak) / float(half_after_peak))
            frames.append(_circle_frame(size, 16.0, 16.0, radius, intensity))
    return frames


def _human_pose_frame(shift_x=0.0):
    return {
        "head": [0.0 + shift_x, 0.0, 1.45],
        "upperarm.l": [0.2 + shift_x, 0.0, 1.15],
        "upperarm.r": [-0.2 + shift_x, 0.0, 1.15],
        "lowerarm.l": [0.4 + shift_x, 0.0, 1.0],
        "lowerarm.r": [-0.4 + shift_x, 0.0, 1.0],
        "wrist.l": [0.55 + shift_x, 0.0, 0.85],
        "wrist.r": [-0.55 + shift_x, 0.0, 0.85],
        "hand.l": [0.6 + shift_x, 0.0, 0.8],
        "hand.r": [-0.6 + shift_x, 0.0, 0.8],
        "upperleg.l": [0.15 + shift_x, 0.0, 0.55],
        "upperleg.r": [-0.15 + shift_x, 0.0, 0.55],
        "lowerleg.l": [0.15 + shift_x, 0.0, 0.3],
        "lowerleg.r": [-0.15 + shift_x, 0.0, 0.3],
        "foot.l": [0.15 + shift_x, 0.0, 0.05],
        "foot.r": [-0.15 + shift_x, 0.0, 0.05],
        "toes.l": [0.15 + shift_x, -0.15, 0.02],
        "toes.r": [-0.15 + shift_x, -0.15, 0.02],
    }


class MeasureTests(unittest.TestCase):
    def test_circle_start_peak_and_half_life_within_one_frame(self):
        start, peak, half_life = 4, 10, 6
        frames = _synthetic_pulse_frames(start=start, peak=peak, half_after_peak=half_life)
        meta = {"body_type": "human_biped", "hand": [0.2, 0.5], "target": [0.8, 0.5]}
        study = VM.measure_frames(frames, fps=24.0, meta=meta, threshold=0.1)
        s = study["summary"]
        self.assertLessEqual(abs(s["start_frame"] - start), 1, s)
        self.assertLessEqual(abs(s["peak_frame"] - peak), 1, s)
        self.assertIsNotNone(s["half_life_frames"], s)
        self.assertLessEqual(abs(s["half_life_frames"] - half_life), 1, s)
        self.assertGreater(s["max_spread"], 0.0)
        self.assertIsNotNone(s["origin_offset_vs_hand"])
        self.assertIsNotNone(s["final_residue_position"])
        self.assertEqual(set(study["envelopes"]), {"light", "mist", "particle"})
        params = {row["effect_param"] for row in study["milestones"]}
        self.assertEqual(
            params,
            {"socket_offset", "curve", "light.onset", "radius", "duration", "residue_anchor"},
        )

    def test_trim_to_strike_shifts_indices(self):
        frames = _synthetic_pulse_frames(start=6, peak=10, half_after_peak=4, total=22)
        study = VM.measure_frames(frames, fps=24.0, threshold=0.1, start_frame=4, end_frame=18)
        self.assertEqual(study["trim"], [4, 18])
        self.assertGreaterEqual(study["summary"]["start_frame"], 4)
        self.assertLess(study["summary"]["peak_frame"], 18)

    def test_capture_rules_reject_bad_clips_and_warn_loose_clothing(self):
        bad_cases = [
            {"people_count": 2},
            {"full_body_visible": False},
            {"feet_visible": False},
            {"camera_motion": 0.1},
            {"occluded": True},
        ]
        for meta in bad_cases:
            res = VC.evaluate_capture(meta)
            self.assertFalse(res["ok"], meta)
            self.assertTrue(res["errors"], meta)
        warn = VC.evaluate_capture({"people_count": 1, "full_body_visible": True, "feet_visible": True, "loose_clothing": True})
        self.assertTrue(warn["ok"])
        self.assertTrue(warn["warnings"])

    def test_cli_fails_closed_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            missing = subprocess.run([sys.executable, str(MEASURE_CLI), str(tmp / "nope.json")], capture_output=True, text=True)
            self.assertNotEqual(missing.returncode, 0)
            empty = tmp / "empty.json"
            empty.write_text("", encoding="utf-8")
            self.assertNotEqual(subprocess.run([sys.executable, str(MEASURE_CLI), str(empty)], capture_output=True, text=True).returncode, 0)
            bad = tmp / "bad.json"
            bad.write_text(json.dumps({"fps": 24, "frames": _synthetic_pulse_frames(), "meta": {"feet_visible": False}}), encoding="utf-8")
            res = subprocess.run([sys.executable, str(MEASURE_CLI), str(bad)], capture_output=True, text=True)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("feet", res.stderr)
            good = tmp / "good.json"
            good.write_text(json.dumps({"fps": 24, "frames": _synthetic_pulse_frames()}), encoding="utf-8")
            out = tmp / "study.json"
            out.write_text("existing\n", encoding="utf-8")
            refuse = subprocess.run([sys.executable, str(MEASURE_CLI), str(good), "--out", str(out)], capture_output=True, text=True)
            self.assertNotEqual(refuse.returncode, 0)
            ok = subprocess.run([sys.executable, str(MEASURE_CLI), str(good), "--out", str(out), "--write", "--threshold", "0.1"], capture_output=True, text=True)
            self.assertEqual(ok.returncode, 0, ok.stderr)


class Vid2JointsTests(unittest.TestCase):
    def test_emits_kaykit_biped_joints_json(self):
        poses = [_human_pose_frame(shift_x=0.01 * i) for i in range(6)]
        doc = VJ.build_joints_doc("Slash", poses, fps=24.0, body_type="human_biped")
        self.assertEqual(doc["fps"], 24.0)
        self.assertIn("Slash", doc["clips"])
        self.assertEqual(doc["frames"]["Slash"], [0, 5])
        self.assertTrue(EXPECTED_KAYKIT_BONES.issubset(set(doc["rest"].keys())))
        self.assertTrue(doc["axis_check"]["ok"])

    def test_axis_check_detects_sideways_and_upside_down(self):
        poses = [_human_pose_frame()]
        y_up = VJ.build_joints_doc("Test", poses, axes="swap_yz")
        self.assertFalse(y_up["axis_check"]["ok"])
        self.assertEqual(y_up["axis_check"]["orientation"], "sideways_y_up")
        upside = VJ.build_joints_doc("Test", poses, axes="flip_z")
        self.assertFalse(upside["axis_check"]["ok"])
        self.assertEqual(upside["axis_check"]["orientation"], "upside_down")

    def test_rejects_non_human_creatures(self):
        for body in ("quadruped", "spider", "eight_leg", "winged", "legless"):
            with self.assertRaises(ValueError):
                VC.validate_body_type(body)
            with self.assertRaises(ValueError):
                VJ.build_joints_doc("Walk", [_human_pose_frame()], body_type=body)
            with self.assertRaises(ValueError):
                VM.measure_frames(_synthetic_pulse_frames(), meta={"body_type": body})

    def test_cli_writes_joints_json(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            src = tmp / "poses.json"
            src.write_text(json.dumps({"fps": 24, "body_type": "human_biped", "frames": [_human_pose_frame(), _human_pose_frame(0.05)]}), encoding="utf-8")
            out = tmp / "joints.json"
            res = subprocess.run([sys.executable, str(VID2JOINTS_CLI), str(src), "--clip", "Strike", "--out", str(out)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            doc = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(len(doc["clips"]["Strike"]), 2)
            self.assertTrue(EXPECTED_KAYKIT_BONES.issubset(set(doc["rest"].keys())))


if __name__ == "__main__":
    unittest.main()
