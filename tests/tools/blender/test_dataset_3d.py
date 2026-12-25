"""Dataset fetch + sweep (#10): SHA-256 check fails closed, the sweep writes one row per GLB, a broken GLB fails."""
import hashlib
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/dataset_3d"))

import fetch as F
from test_mesh_lint import glb

SWEEP = ROOT / "tools/dataset_3d/sweep.py"
LINT = ROOT / "tools/blender/mesh_lint.py"


def broken(path):
    """A GLB whose BIN chunk is cut short: the header parses, the index accessor runs past the data."""
    data = glb(path).read_bytes()
    path.write_bytes(data[:-60])
    return path


class Fetch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = pathlib.Path(tmp.name)
        files = {f"assets/a{i}/output.glb": glb(self.dest / f"a{i}.glb").read_bytes() for i in range(3)}
        self.rows = []
        for rel, data in files.items():
            (self.dest / rel).parent.mkdir(parents=True)
            (self.dest / rel).write_bytes(data)
            self.rows.append({"outputs": [{"format": "glb", "path": rel, "sha256": hashlib.sha256(data).hexdigest()},
                                          {"format": "ply", "path": rel[:-3] + "ply", "sha256": "0"}]})

    def run_fetch(self):
        with mock.patch.object(F, "read_rows", return_value=self.rows):
            return F.main(["--dest", str(self.dest), "--n", "3", "--offline"])

    def test_glb_outputs_only(self):
        self.assertEqual([p for p, _ in F.scenario_glbs(self.rows)],
                         [f"assets/a{i}/output.glb" for i in range(3)])

    def test_sample_is_fixed_by_seed(self):
        items = [(f"x{i}.glb", None) for i in range(100)]
        self.assertEqual(F.sample(items, 10, 0), F.sample(items, 10, 0))
        self.assertEqual(len(F.sample(items, 500, 0)), 100)

    def test_hashes_match_exit_0(self):
        self.assertEqual(self.run_fetch(), 0)
        self.assertEqual(len(json.loads((self.dest / "sample.json").read_text())["files"]), 3)

    def test_corrupted_file_exits_1(self):
        target = self.dest / "assets/a1/output.glb"
        target.write_bytes(target.read_bytes()[:-1] + b"X")
        self.assertEqual(self.run_fetch(), 1)

    def test_missing_file_exits_1(self):
        (self.dest / "assets/a2/output.glb").unlink()
        self.assertEqual(self.run_fetch(), 1)

    def test_no_glb_in_index_fails(self):
        self.rows = [{"outputs": [{"path": "x.ply", "sha256": "0"}]}]
        with self.assertRaises(SystemExit):
            self.run_fetch()


class Sweep(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = pathlib.Path(tmp.name)

    def sweep(self, folder):
        out = self.tmp / "sweep.json"
        run = subprocess.run([sys.executable, str(SWEEP), str(folder), "--json-out", str(out)],
                             capture_output=True, text=True)
        return run, out

    def test_one_row_per_glb_and_broken_flagged(self):
        folder = self.tmp / "sample"
        folder.mkdir()
        glb(folder / "good.glb")
        broken(folder / "bad.glb")
        run, out = self.sweep(folder)
        self.assertEqual(run.returncode, 0, run.stderr)
        rows = {pathlib.Path(r["glb"]).name: r for r in json.loads(out.read_text())}
        self.assertEqual(set(rows), {"good.glb", "bad.glb"})
        self.assertEqual(rows["good.glb"]["tris"], 12)
        self.assertEqual(rows["good.glb"]["flipped"], 0)
        self.assertIn("error", rows["bad.glb"])

    def test_broken_glb_fails_the_gate(self):
        bad = broken(self.tmp / "bad.glb")
        for args in (["--no-sdf"], ["--parts"]):
            run = subprocess.run([sys.executable, str(LINT), str(bad), *args], capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0, f"mesh_lint {args} passed a broken GLB")

    def test_no_glb_exits_1(self):
        empty = self.tmp / "empty"
        empty.mkdir()
        self.assertNotEqual(self.sweep(empty)[0].returncode, 0)
        self.assertNotEqual(self.sweep(self.tmp / "missing")[0].returncode, 0)


if __name__ == "__main__":
    unittest.main()
