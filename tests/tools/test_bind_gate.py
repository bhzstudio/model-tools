"""tools/ai_rig_pipeline/bind_gate.py (#3): exits 0 on a good reference rig and 1 on three rigs broken on
purpose (swapped joint order, zeroed leg weights, a skinned piece also parented to a bone), the JSON naming
the culprit joint each time."""
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools/ai_rig_pipeline/bind_gate.py"
sys.path.insert(0, str(ROOT / "tools"))

import inject_clips as IC  # noqa: E402
import rig_static as R  # noqa: E402

# (name, parent, local translation): a small biped, glTF y-up
JOINTS = [("hips", None, (0, 1.0, 0)), ("spine", 0, (0, 0.3, 0)),
          ("thigh.L", 0, (0.15, -0.05, 0)), ("shin.L", 2, (0, -0.45, 0)),
          ("thigh.R", 0, (-0.15, -0.05, 0)), ("shin.R", 4, (0, -0.45, 0))]
# one rigid box (centre, half size) per joint; no two boxes touch
BOXES = [((0, 1.05, 0), (0.2, 0.07, 0.1)), ((0, 1.5, 0), (0.15, 0.15, 0.08)),
         ((0.15, 0.72, 0), (0.06, 0.18, 0.06)), ((0.15, 0.27, 0), (0.05, 0.2, 0.05)),
         ((-0.15, 0.72, 0), (0.06, 0.18, 0.06)), ((-0.15, 0.27, 0), (0.05, 0.2, 0.05))]
CUBE = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
FACES = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
         (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
MESH = len(JOINTS)


def rig(path, weights_to=None, edit=None):
    """Write the reference rig (box k weighted 1 on joint k; `weights_to` {k: k'} moves box k's weights)."""
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0, MESH]}], "nodes": [],
           "buffers": [{}]}
    bin_, worlds = bytearray(), []
    for name, parent, t in JOINTS:
        doc["nodes"].append({"name": name, "translation": list(t)})
        base = worlds[parent] if parent is not None else (0, 0, 0)
        worlds.append(tuple(b + c for b, c in zip(base, t)))
        if parent is not None:
            doc["nodes"][parent].setdefault("children", []).append(len(doc["nodes"]) - 1)
    pos, jts, wts, idx = [], [], [], []
    for k, (centre, half) in enumerate(BOXES):
        idx += [len(pos) + i for face in FACES for i in face]
        pos += [tuple(c + h * s for c, h, s in zip(centre, half, corner)) for corner in CUBE]
        jts += [((weights_to or {}).get(k, k), 0, 0, 0)] * 8
        wts += [(1.0, 0.0, 0.0, 0.0)] * 8
    attrs = {"POSITION": R.append(doc, bin_, [c for v in pos for c in v], "f", "VEC3", len(pos)),
             "JOINTS_0": R.append(doc, bin_, [c for v in jts for c in v], "B", "VEC4", len(jts)),
             "WEIGHTS_0": R.append(doc, bin_, [c for v in wts for c in v], "f", "VEC4", len(wts))}
    ibm = [c for x, y, z in worlds for c in (1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -x, -y, -z, 1)]
    doc["skins"] = [{"joints": list(range(MESH)),
                     "inverseBindMatrices": R.append(doc, bin_, ibm, "f", "MAT4", MESH)}]
    doc["meshes"] = [{"primitives": [{"attributes": attrs,
                                      "indices": R.append(doc, bin_, idx, "H", "SCALAR", len(idx))}]}]
    doc["nodes"].append({"name": "body", "mesh": 0, "skin": 0})
    if edit:
        edit(doc, worlds)
    doc["buffers"][0]["byteLength"] = len(bin_)
    IC.write_glb(path, doc, bin_)
    return path


def swap_thighs(doc, _worlds):
    joints = doc["skins"][0]["joints"]
    joints[2], joints[4] = joints[4], joints[2]


def body_under_spine(doc, worlds):
    """The skinned body also parented to the spine (world transform kept: identity)."""
    doc["scenes"][0]["nodes"].remove(MESH)
    doc["nodes"][1].setdefault("children", []).append(MESH)
    doc["nodes"][MESH]["translation"] = [-c for c in worlds[1]]


class BindGate(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = pathlib.Path(tmp.name)

    def gate(self, glb):
        out = self.tmp / "bind.json"
        run = subprocess.run([sys.executable, TOOL, glb, out, self.tmp / "bind.png"],
                             capture_output=True, text=True, check=False)
        return run, json.loads(out.read_text()) if out.exists() else None

    def test_reference_rig_passes(self):
        run, report = self.gate(rig(self.tmp / "good.glb"))
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertEqual((report["status"], report["culprits"]), ("PASS", []))
        self.assertTrue((self.tmp / "bind.png").stat().st_size > 0)

    def test_broken_rigs_fail_naming_the_joint(self):
        cases = {"thigh.L": dict(edit=swap_thighs),
                 "shin.L": dict(weights_to={3: 2}),
                 "spine": dict(edit=body_under_spine)}
        for culprit, kwargs in cases.items():
            with self.subTest(culprit=culprit):
                run, report = self.gate(rig(self.tmp / f"{culprit}.glb", **kwargs))
                self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
                self.assertEqual(report["status"], "FAIL")
                self.assertIn(culprit, report["culprits"])


if __name__ == "__main__":
    unittest.main()
