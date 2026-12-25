"""Contact markers per attack clip (#2): attack_gate puts the contact on the tip's fastest frame, clip_markers exits 1
when a marked clip lacks a marker that holds (0 < contact < frames - 1, contact < recover), --stamp writes them, and
inject_clips' before/after check sees a lost marker."""
import json
import math
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/blender"))
sys.path.insert(0, str(ROOT / "tools"))

import attack_gate as AG  # noqa: E402
import glb_summary as G  # noqa: E402
import inject_clips as I  # noqa: E402

TOOL = ROOT / "tools/clip_markers.py"
MARK = {"contact_frame": 9, "recover_frame": 14, "frames": 24, "fps": 24.0}


def doc(**extras):
    """A glTF with an idle clip and the clips named in `extras` ({name: extras or None})."""
    names = ["idle", *extras]
    return {"asset": {"version": "2.0"}, "accessors": [{"count": 2, "max": [1.0]}],
            "animations": [{"name": n, "samplers": [{"input": 0}], "channels": [],
                            **({"extras": extras[n]} if extras.get(n) else {})} for n in names]}


def glb(path, d):
    body = json.dumps(d).encode()
    body += b" " * (-len(body) % 4)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 20 + len(body)) + struct.pack("<I4s", len(body), b"JSON") + body)
    return path


def swing(peak, frames=24, width=1.2):
    """A tip that thrusts one body height forward (-y), fastest on frame `peak`, then holds."""
    return [(0.0, -1.0 / (1.0 + math.exp(-(f - peak) / width)), 1.0) for f in range(frames)]


class Contact(unittest.TestCase):
    def test_contact_is_the_tips_fastest_frame(self):
        for peak in (6, 9, 13):
            tip = swing(peak)
            still = [(0.0, 0.0, 0.0)] * len(tip)
            m = AG.grade({"hand": tip}, {"hand": tip}, still, [(0.0, 0.0, 1.0)] * len(tip), 1.0)
            self.assertLessEqual(abs(m["contact"] - peak), 1, peak)
            self.assertTrue(0 < m["contact"] < m["frames"] - 1 and m["contact"] < m["recover"], m)

    def test_a_shot_is_marked_by_its_release(self):
        mark = AG.marker({"kind": "ranged", "contact": 5, "recover": 8, "frames": 12}, 24.0)
        self.assertEqual(mark, {"release_frame": 5, "recover_frame": 8, "frames": 12, "fps": 24.0})


class Check(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = pathlib.Path(tmp.name)

    def run_tool(self, *args):
        return subprocess.run([sys.executable, TOOL, *map(str, args)], capture_output=True, text=True, check=False)

    def test_every_marked_clip_needs_a_marker_that_holds(self):
        spell = {"release_frame": 3, "recover_frame": 6, "frames": 10, "fps": 24.0}
        cases = {0: doc(attack=MARK, spell=spell), 1: doc(attack=MARK, attack2=None)}
        for code, d in cases.items():
            run = self.run_tool(glb(self.tmp / f"{code}.glb", d))
            self.assertEqual(run.returncode, code, run.stdout)
        self.assertIn("attack2\tFAIL no marker", run.stdout)
        bad = {"contact at the last frame": {**MARK, "contact_frame": 23}, "contact at 0": {**MARK, "contact_frame": 0},
               "recover before contact": {**MARK, "recover_frame": 9}}
        for name, extras in bad.items():
            self.assertEqual(self.run_tool(glb(self.tmp / "bad.glb", doc(attack=extras))).returncode, 1, name)

    def test_fails_closed(self):
        self.assertEqual(self.run_tool(glb(self.tmp / "none.glb", doc())).returncode, 1)      # no attack clip at all
        (self.tmp / "broken.glb").write_bytes(b"glTF\x02\x00\x00\x00junk")
        self.assertEqual(self.run_tool(self.tmp / "broken.glb").returncode, 2)

    def test_stamp_writes_attack_gates_markers_only_when_all_hold(self):
        model = glb(self.tmp / "m.glb", doc(attack=None, spell=None))
        report = self.tmp / "attack.json"
        report.write_text(json.dumps({"markers": {"attack": MARK}}))                # the spell has none
        self.assertEqual(self.run_tool("--stamp", report, model, "--write").returncode, 1)
        self.assertEqual(self.run_tool(model).returncode, 1)                          # nothing written
        spell = {"release_frame": 4, "recover_frame": 6, "frames": 10, "fps": 24.0}
        report.write_text(json.dumps({"markers": {"attack": MARK, "spell": spell}}))
        self.assertEqual(self.run_tool("--stamp", report, model, "--write").returncode, 0)
        run = self.run_tool(model)
        self.assertEqual(run.returncode, 0, run.stdout)
        self.assertIn("attack\tcontact_frame=9 recover_frame=14 frames=24 fps=24.0", run.stdout)

    def test_inject_clips_sees_a_lost_marker(self):
        before, after = doc(attack=MARK), doc(attack=None)
        self.assertEqual(G.compare(I.untouched(G.summary(before)), I.untouched(G.summary(before))), [])
        lost = G.compare(I.untouched(G.summary(before)), I.untouched(G.summary(after)))
        self.assertTrue(any(line.startswith("animations attack:") for line in lost), lost)


if __name__ == "__main__":
    unittest.main()
