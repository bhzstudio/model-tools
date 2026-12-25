"""Every gate fails closed (#18): a missing or an empty input exits non-zero, never PASS by not reading."""
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
BLENDER = ROOT / "tools/blender"
RIG = ROOT / "tools/ai_rig_pipeline"


class FailClosed(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = pathlib.Path(tmp.name)
        self.missing = self.tmp / "missing"
        self.empty_dir = self.tmp / "empty_dir"
        self.empty_dir.mkdir()

    def empty(self, name):
        path = self.tmp / name
        path.write_bytes(b"")
        return path

    def assert_fails(self, *cmd):
        run = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, check=False)
        self.assertNotEqual(run.returncode, 0, f"{cmd} passed:\n{run.stdout}{run.stderr}")

    def py(self, script, *args):
        self.assert_fails(sys.executable, script, *args)

    def test_check_gates(self):
        self.py(BLENDER / "check_gates.py", self.missing)
        self.py(BLENDER / "check_gates.py", self.empty_dir)

    def test_anim_gate(self):
        self.py(RIG / "anim_gate.py", self.missing, "walk")
        self.py(RIG / "anim_gate.py", self.empty_dir, "walk")

    def test_skel_gate(self):
        self.py(RIG / "skel_gate.py", self.missing, self.tmp / "out.png")
        self.py(RIG / "skel_gate.py", self.empty("gate.json"), self.tmp / "out.png")

    def test_bind_gate(self):
        self.py(RIG / "bind_gate.py", self.missing, self.tmp / "out.json", self.tmp / "out.png")
        self.py(RIG / "bind_gate.py", self.empty("rig.glb"), self.tmp / "out.json", self.tmp / "out.png")

    def test_silhouette(self):
        self.py(BLENDER / "silhouette.py", self.missing, self.missing, self.tmp / "out", "--no-render")
        self.py(BLENDER / "silhouette.py", self.empty("sheet.jpg"), self.empty("unit.glb"), self.tmp / "out",
                "--no-render")

    def test_mesh_lint(self):
        self.py(BLENDER / "mesh_lint.py", self.missing, "--no-sdf")
        self.py(BLENDER / "mesh_lint.py", self.empty("unit.glb"), "--no-sdf")
        self.py(BLENDER / "mesh_lint.py", self.missing, "--parts")
        self.py(BLENDER / "mesh_lint.py", self.empty("unit.glb"), "--parts")

    def test_dataset_sweep(self):
        self.py(ROOT / "tools/dataset_3d/sweep.py", self.missing, "--json-out", self.tmp / "sweep.json")
        self.py(ROOT / "tools/dataset_3d/sweep.py", self.empty_dir, "--json-out", self.tmp / "sweep.json")

    def test_building_holes(self):
        self.py(BLENDER / "building_holes.py", self.missing, "--check")
        self.py(BLENDER / "building_holes.py", self.empty_dir, "--check")
        self.py(BLENDER / "building_holes.py", self.empty("b.glb"), "--check")

    @unittest.skipUnless(shutil.which("blender"), "needs blender on PATH")
    def test_attack_gate(self):
        for glb in (self.missing, self.empty("unit.glb")):   # Blender itself exits 0 on a script error
            self.assert_fails("blender", "-b", "--factory-startup", "-P", BLENDER / "attack_gate.py", "--", glb)


if __name__ == "__main__":
    unittest.main()
