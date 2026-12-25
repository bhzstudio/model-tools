"""python3.14 -m unittest discover -s tests/tools/blender"""
import json
import pathlib
import struct
import sys
import tempfile
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/blender"))

import building_holes as BH
import ground_skirt as GS
import mesh_lint as ML

CUBE = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], np.float64)
QUADS = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))


def cube(offset=(0.0, 0.0, 0.0)):
    """Closed flat-shaded unit cube with outward winding."""
    pos, tri = [], []
    for quad in QUADS:
        base = len(pos)
        pos.extend(CUBE[list(quad)] + np.array(offset, np.float64))
        tri += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
    return np.array(pos), np.array(tri, np.int64)


def write_glb(path, pos, tri, base_color=None, translation=(0, 0, 0)):
    blob = pos.astype("<f4").tobytes() + tri.astype("<u4").tobytes()
    prim = {"attributes": {"POSITION": 0}, "indices": 1}
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "wall", "mesh": 0, "translation": list(translation)}],
        "meshes": [{"primitives": [prim]}],
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": pos.size * 4},
            {"buffer": 0, "byteOffset": pos.size * 4, "byteLength": tri.size * 4},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3"},
            {"bufferView": 1, "componentType": 5125, "count": tri.size, "type": "SCALAR"},
        ],
    }
    if base_color is not None:
        prim["material"] = 0
        doc["materials"] = [{"pbrMetallicRoughness": {"baseColorFactor": [*base_color, 1.0]}}]
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    body = struct.pack("<II", len(text), 0x4E4F534A) + text + struct.pack("<II", len(blob), 0x004E4942) + blob
    path.write_bytes(struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body)


def skirt_node(doc, blob):
    for node in doc["nodes"]:
        if node.get("name", "").endswith("_skirt"):
            prim = doc["meshes"][node["mesh"]]["primitives"][0]
            mat = doc["materials"][prim["material"]]
            col_acc = doc["accessors"][prim["attributes"]["COLOR_0"]]
            pos = ML.accessor(doc, blob, prim["attributes"]["POSITION"])
            rgba = ML.accessor(doc, blob, prim["attributes"]["COLOR_0"])
            tri = ML.accessor(doc, blob, prim["indices"]).reshape(-1, 3)
            return node["name"], mat, col_acc, pos, rgba, tri
    return None


class GroundSkirt(unittest.TestCase):
    def test_adds_blend_skirt_with_alpha_fade_and_average_base_color(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            src, dst = tmp / "keep.glb", tmp / "keep_out.glb"
            write_glb(src, *cube(), base_color=(0.6, 0.5, 0.4))
            self.assertEqual(GS.main([str(src), "--out", str(dst)]), 0)
            doc, blob = ML.read_glb(dst)
            found = skirt_node(doc, blob)
            self.assertIsNotNone(found)
            name, mat, col_acc, pos, rgba, tri = found
            self.assertEqual(name, "keep_skirt")
            self.assertEqual(mat["alphaMode"], "BLEND")
            self.assertEqual(col_acc["type"], "VEC4")
            self.assertEqual(len(pos), 8)
            # Inner 4 vertices at footprint corners have alpha 1; outer 4 expanded by 0.25 have alpha 0
            np.testing.assert_allclose(rgba[:4, 3], 1.0)
            np.testing.assert_allclose(rgba[4:, 3], 0.0)
            np.testing.assert_allclose(rgba[:, :3], np.broadcast_to([0.6, 0.5, 0.4], (8, 3)), atol=1e-5)
            self.assertAlmostEqual(float(pos[4:, 0].min()), -0.25, places=4)
            self.assertAlmostEqual(float(pos[4:, 0].max()), 1.25, places=4)
            self.assertAlmostEqual(float(pos[4:, 2].min()), -0.25, places=4)
            self.assertAlmostEqual(float(pos[4:, 2].max()), 1.25, places=4)
            # All skirt triangles face +Y so backface culling keeps them visible from above
            normals = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
            self.assertTrue(np.all(normals[:, 1] > 0.0))

    def test_custom_width_and_terrain_color_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            src, dst = tmp / "tower.glb", tmp / "tower_out.glb"
            write_glb(src, *cube(), base_color=(0.2, 0.2, 0.2))
            self.assertEqual(GS.main([str(src), "--out", str(dst), "--width", "0.5", "--color", "#80c040"]), 0)
            doc, blob = ML.read_glb(dst)
            _, _, _, pos, rgba, _ = skirt_node(doc, blob)
            self.assertAlmostEqual(float(pos[4:, 0].min()), -0.5, places=4)
            self.assertAlmostEqual(float(pos[4:, 0].max()), 1.5, places=4)
            np.testing.assert_allclose(rgba[:, :3], np.broadcast_to([0x80 / 255.0, 0xC0 / 255.0, 0x40 / 255.0], (8, 3)), atol=1e-5)

    def test_building_holes_ignores_skirt_node(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            src, dst = tmp / "hall.glb", tmp / "hall_out.glb"
            write_glb(src, *cube(), base_color=(0.5, 0.5, 0.5))
            self.assertEqual(GS.main([str(src), "--out", str(dst)]), 0)
            # The skirt is a single-sided open sheet, yet building_holes must exclude it by name
            self.assertEqual(BH.audit(dst), [])
            self.assertEqual(BH.main([str(dst), "--check"]), 0)

    def test_fails_closed_on_missing_or_floating_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            dst = tmp / "out.glb"
            self.assertEqual(GS.main([str(tmp / "missing.glb"), "--out", str(dst)]), 2)
            floating = tmp / "float.glb"
            write_glb(floating, *cube(offset=(0.0, 2.0, 0.0)))
            self.assertEqual(GS.main([str(floating), "--out", str(dst)]), 2)
            grounded = tmp / "ground.glb"
            write_glb(grounded, *cube())
            self.assertEqual(GS.main([str(grounded), "--out", str(dst), "--width", "0"]), 2)


if __name__ == "__main__":
    unittest.main()
