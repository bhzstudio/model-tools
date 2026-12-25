"""prop_import (#13): texels -> palette cell in OKLab; the imported prop has 1 material, 1 image, 0 flipped."""
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/blender"))

import eye_fuse
import mesh_lint as L
import prop_import as PI

SCRIPT = ROOT / "tools/blender/prop_import.py"
# a 16x16 texture with a red bottom half and a blue top half; a palette with the hand_unit 8x8 cells
FIXTURE = """
import sys, bpy, numpy as np
glb, tex_png, pal_png = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
def save(name, px, path):
    img = bpy.data.images.new(name, px.shape[1], px.shape[0])
    img.pixels = px.ravel().tolist()
    img.filepath_raw, img.file_format = path, "PNG"
    img.save()
tex = np.ones((16, 16, 4)); tex[:8, :, 1:3] = 0; tex[8:, :, :2] = 0
save("tex", tex, tex_png)
pal = np.ones((64, 64, 4)); pal[:8, :8, 1:3] = 0.1; pal[:8, 8:16, :2] = 0.1
save("pal", pal, pal_png)
bpy.ops.mesh.primitive_cube_add(size=0.5, location=(0, 0, 0.25))
mat = bpy.data.materials.new("m")
mat.use_nodes = True
node = mat.node_tree.nodes.new("ShaderNodeTexImage")
node.image = bpy.data.images.load(tex_png)
mat.node_tree.links.new(node.outputs["Color"], mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
bpy.context.object.data.materials.append(mat)
bpy.ops.export_scene.gltf(filepath=glb, export_format="GLB")
"""


def palette(cells):
    """64x64 RGBA pixels (rows bottom-up) with the cell i = row * 8 + column painted cells[i]."""
    px = np.zeros((64, 64, 4))
    for i, rgb in enumerate(cells):
        px[(i // 8) * 8:(i // 8) * 8 + 8, (i % 8) * 8:(i % 8) * 8 + 8, :3] = rgb
    return px


class Colours(unittest.TestCase):
    def test_palette_cells_in_hand_unit_order(self):
        hexes = PI.palette_hexes(palette([(1, 0, 0), (0, 0, 1), (0, 1, 0)] + [(0, 0, 0)] * 61))
        self.assertEqual(hexes[:3], ["ff0000", "0000ff", "00ff00"])
        self.assertEqual(len(hexes), 64)

    def test_palette_not_64_fails(self):
        with self.assertRaises(SystemExit):
            PI.palette_hexes(np.zeros((32, 32, 4)))

    def test_face_takes_dominant_texel(self):
        tex = np.zeros((16, 16, 3))
        tex[:8, :, 0] = 1          # bottom half red
        tex[8:, :, 2] = 1          # top half blue
        self.assertEqual(PI.face_colour(tex, [(0, 0), (1, 0), (1, 0.45), (0, 0.45)]), "ff0000")
        self.assertEqual(PI.face_colour(tex, [(0, 0.55), (1, 0.55), (1, 1)]), "0000ff")
        self.assertEqual(PI.face_colour(tex, [(0.5, 0.9), (0.51, 0.9), (0.5, 0.91)]), "0000ff")   # no texel centre

    def test_nearest_cell_in_oklab(self):
        labs = [eye_fuse.oklab(h) for h in ("1a1a1a", "c02020", "2030c0")]
        self.assertEqual(PI.nearest("ff0000", labs), 1)
        self.assertEqual(PI.nearest("0000ff", labs), 2)


@unittest.skipUnless(os.environ.get("SLOW") and shutil.which("blender"), "SLOW=1: Blender, ~15 s")
class Import(unittest.TestCase):
    def test_imported_prop_passes_mesh_lint(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            item, out = tmp / "item.glb", tmp / "p.glb"
            subprocess.run(["blender", "-b", "--factory-startup", "--python-exit-code", "1", "--python-expr", FIXTURE,
                            "--", str(item), str(tmp / "tex.png"), str(tmp / "pal.png")], check=True, capture_output=True)
            run = subprocess.run([sys.executable, str(SCRIPT), str(item), "--palette", str(tmp / "pal.png"),
                                  "--out", str(out)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            m = L.lint(out)
            self.assertEqual((m["materials"], m["images"], m["flipped"]), (1, 1, 0))
            self.assertAlmostEqual(m["pivot"]["min_y"], 0, places=3)
            again = subprocess.run([sys.executable, str(SCRIPT), str(item), "--palette", str(tmp / "pal.png"),
                                    "--out", str(out)], capture_output=True, text=True)
            self.assertNotEqual(again.returncode, 0, "overwrote --out without --write")


if __name__ == "__main__":
    unittest.main()
