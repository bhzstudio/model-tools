"""tools/glb_summary.py (#17): --compare is silent and exits 0 on the same file, exits 1 naming a lost clip,
joint or a changed root scale, and fails closed (exit != 0) on a file that is not glTF 2.0 or broken JSON."""
import copy
import json
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools/glb_summary.py"

DOC = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
       "nodes": [{"name": "Armature", "scale": [1, 1, 1], "children": [1, 2]}, {"name": "hips"}, {"name": "spine"}],
       "skins": [{"name": "rig", "joints": [1, 2]}],
       "accessors": [{"count": 3, "max": [0.5]}, {"count": 3, "max": [1.0]}],
       "animations": [{"name": n, "samplers": [{"input": i}], "channels": [{}]} for i, n in enumerate(["idle", "walk"])]}


def glb(path, doc):
    body = json.dumps(doc).encode()
    body += b" " * (-len(body) % 4)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 20 + len(body)) + struct.pack("<I4s", len(body), b"JSON") + body)
    return path


class Compare(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = pathlib.Path(tmp.name)
        self.a = glb(self.tmp / "a.glb", DOC)

    def run_tool(self, *args):
        return subprocess.run([sys.executable, TOOL, *map(str, args)], capture_output=True, text=True, check=False)

    def changed(self, edit):
        doc = copy.deepcopy(DOC)
        edit(doc)
        return self.run_tool("--compare", self.a, glb(self.tmp / "b.glb", doc))

    def test_same_file_is_silent(self):
        run = self.run_tool("--compare", self.a, self.a)
        self.assertEqual((run.returncode, run.stdout), (0, ""))

    def test_lost_clip_joint_or_scale_is_named(self):
        cases = {"walk": lambda d: d["animations"].pop(),
                 "spine": lambda d: d["skins"][0]["joints"].pop(),
                 "root_scale Armature": lambda d: d["nodes"][0].update(scale=[1.01, 1, 1])}
        for name, edit in cases.items():
            run = self.changed(edit)
            self.assertEqual(run.returncode, 1, name)
            self.assertIn(name, run.stdout)

    def test_duration_within_tolerance_is_same(self):
        self.assertEqual(self.changed(lambda d: d["accessors"][0]["max"].__setitem__(0, 0.5001)).returncode, 0)

    def test_fails_closed(self):
        bad = {"version1.glb": glb(self.tmp / "v1.glb", dict(DOC, asset={"version": "1.0"})),
               "broken json": self.tmp / "broken.gltf", "not gltf": self.tmp / "x.png", "missing": self.tmp / "no"}
        bad["broken json"].write_text('{"asset": {"version": "2.0"')
        bad["not gltf"].write_bytes(b"\x89PNG\r\n")
        for name, path in bad.items():
            self.assertNotIn(self.run_tool(path).returncode, (0, 1), name)
            self.assertNotEqual(self.run_tool("--compare", path, self.a).returncode, 0, name)


if __name__ == "__main__":
    unittest.main()
