#!/usr/bin/env python3
"""Import a pixel-atlas prop (codepawl/pixel-atlas-glb, CC0) onto a unit's 64x64 palette (issue #13).

    python3 tools/blender/prop_import.py <item.glb | pixel-atlas id> --palette <unit>/model.palette.png --out p.glb
        [--family biped] [--write]

Outside Blender it re-runs itself in `blender -b`. Every face takes the dominant colour of the 16x16 texels its
UVs cover (the material's base colour when it has no texture), and its UVs collapse onto the palette cell
nearest in OKLab (eye_fuse.oklab): one material, one image (hand_unit._palette, the same 8x8 cells the units
use; it also writes <out>.palette.png). Scale: the longest side becomes a weapon of the family, PROP_LONG
(prop_measure) x the family's height (rig_families.top); the foot stays on the ground at the origin, which the
unit script puts on the hand. An id resolves through $CF_PAPER/datasets/pixel-atlas/metadata.jsonl (fetch.py).
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eye_fuse  # noqa: E402
import mesh_lint as L  # noqa: E402

try:
    import bpy
    from mathutils import Matrix
except ImportError:     # plain python: the colour helpers below (tests), and __main__ re-runs in Blender
    bpy = None

CELLS = 8               # hand_unit.CELLS: the palette is CELLS x CELLS flat cells of 64 / CELLS px


def palette_hexes(px):
    """Hex colour of every palette cell in hand_unit's order (row from the bottom, then column) from the
    image's pixels (rows bottom-up, as Blender stores them, RGB(A) in 0..1)."""
    if px.shape[:2] != (64, 64):
        raise SystemExit(f"palette is {px.shape[1]}x{px.shape[0]}, a unit palette is 64x64")
    cell = 64 // CELLS
    return [hex_of(px[(i // CELLS) * cell + cell // 2, (i % CELLS) * cell + cell // 2, :3]) for i in range(CELLS * CELLS)]


def hex_of(rgb):
    return "".join(f"{int(round(float(c) * 255)):02x}" for c in rgb)


def face_colour(tex, uvs):
    """Dominant colour (hex) of the texels of `tex` (rows bottom-up, 0..1) whose centres fall inside the face
    `uvs` (fan triangulated); the texel under the UV centroid when the face covers no texel centre."""
    h, w = tex.shape[:2]
    uvs = np.asarray(uvs, float)
    gx, gy = np.meshgrid((np.arange(w) + 0.5) / w, (np.arange(h) + 0.5) / h)
    inside = np.zeros((h, w), bool)
    for k in range(1, len(uvs) - 1):
        inside |= L.inside_tri(uvs[[0, k, k + 1]], gx, gy)
    if inside.any():
        texels = tex[inside][:, :3]
    else:
        u, v = np.clip(uvs.mean(0), 0, 1 - 1e-9)
        texels = tex[int(v * h), int(u * w), :3][None]
    colours, counts = np.unique(np.round(texels * 255).astype(int), axis=0, return_counts=True)
    return "".join(f"{c:02x}" for c in colours[counts.argmax()])


def nearest(hexv, labs):
    """Index of the OKLab-nearest of `labs` to the colour `hexv`."""
    lab = np.array(eye_fuse.oklab(hexv))
    return int(np.argmin(((np.asarray(labs) - lab) ** 2).sum(1)))


def item_path(item):
    path = pathlib.Path(item)
    if path.is_file():
        return path
    root = pathlib.Path(os.environ.get("CF_PAPER", "")) / "datasets/pixel-atlas"
    meta = root / "metadata.jsonl"
    if not os.environ.get("CF_PAPER") or not meta.is_file():
        raise SystemExit(f"{item}: no such GLB, and no $CF_PAPER/datasets/pixel-atlas/metadata.jsonl to look it up")
    rows = (json.loads(line) for line in meta.read_text().splitlines() if line.strip())
    engine = next((r["files"]["engine"] for r in rows if str(r.get("id")) == item), None)
    if not engine or not (root / engine).is_file():
        raise SystemExit(f"{item}: not in the metadata or not downloaded (tools/dataset_3d/fetch.py --source pixel-atlas)")
    return root / engine


def socket_length(family):
    import prop_measure
    import rig_families
    return prop_measure.PROP_LONG * rig_families.top(family)


def image_array(img):
    w, h = img.size
    return np.array(img.pixels[:], float).reshape(h, w, 4)


def material_texture(mat):
    """The material's texture as an array; its base colour as a 1x1 one when it has none."""
    nodes = mat.node_tree.nodes if mat and mat.use_nodes else []
    img = next((n.image for n in nodes if n.type == "TEX_IMAGE" and n.image), None)
    if img:
        return image_array(img)
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    rgb = bsdf.inputs["Base Color"].default_value[:3] if bsdf else (mat.diffuse_color[:3] if mat else (0.5,) * 3)
    return np.array([[[eye_fuse.linear_to_srgb(c) for c in rgb]]])


def joined_mesh(glb):
    """The GLB's meshes as one object in world space; nothing else left in the scene."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb))
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise SystemExit(f"{glb}: no mesh")
    for o in meshes:
        world = o.matrix_world.copy()
        o.parent = None
        o.data.transform(world)
        o.matrix_world = Matrix()
    for o in [o for o in bpy.context.scene.objects if o.type != "MESH"]:
        bpy.data.objects.remove(o)
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.join()
    return bpy.context.view_layer.objects.active


def face_hexes(obj):
    """Dominant colour of every face, from its material's texture."""
    me = obj.data
    uv = me.uv_layers.active
    textures = {}
    out = []
    for poly in me.polygons:
        mat = obj.material_slots[poly.material_index].material if obj.material_slots else None
        key = mat.name if mat else None
        if key not in textures:
            textures[key] = material_texture(mat)
        uvs = [uv.data[i].uv[:] for i in poly.loop_indices] if uv else [(0.5, 0.5)] * 3
        out.append(face_colour(textures[key], uvs))
    return out


def repaint(obj, hexes, palette_png, out):
    """One material on the unit's palette; every face's UVs on its nearest cell."""
    import hand_unit as H
    img = bpy.data.images.load(str(palette_png))
    cells = palette_hexes(image_array(img))
    bpy.data.images.remove(img)
    mat, uv_of = H._palette({f"c{i}": int(h, 16) for i, h in enumerate(cells)}, out)
    labs = [eye_fuse.oklab(h) for h in cells]
    me = obj.data
    for attr in list(me.color_attributes):
        me.color_attributes.remove(attr)
    me.materials.clear()
    me.materials.append(mat)
    uv = me.uv_layers.active or me.uv_layers.new(name="UVMap")
    for poly, hexv in zip(me.polygons, hexes):
        poly.material_index = 0
        cell = uv_of[f"c{nearest(hexv, labs)}"]
        for i in poly.loop_indices:
            uv.data[i].uv = cell


def rescale(obj, length):
    """Longest side = `length`, lowest point on the ground (Blender z = glTF y)."""
    co = np.array([v.co[:] for v in obj.data.vertices])
    scale = length / float(np.ptp(co, 0).max())
    obj.data.transform(Matrix.Translation((0, 0, -co[:, 2].min() * scale)) @ Matrix.Scale(scale, 4))


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("item")
    ap.add_argument("--palette", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--family", default="biped")
    ap.add_argument("--write", action="store_true", help="overwrite --out and its .palette.png")
    a = ap.parse_args(argv)
    glb = item_path(a.item)
    if not a.palette.is_file():
        raise SystemExit(f"{a.palette}: no palette")
    taken = [p for p in (a.out, a.out.with_suffix(".palette.png")) if p.exists()]
    if taken and not a.write:
        raise SystemExit(f"{' '.join(map(str, taken))} exists: pass --write to overwrite")
    obj = joined_mesh(glb)
    hexes = face_hexes(obj)
    repaint(obj, hexes, a.palette, a.out)
    rescale(obj, socket_length(a.family))
    bpy.ops.export_scene.gltf(filepath=str(a.out), export_format="GLB")
    print(f"{glb.name} -> {a.out}: {len(hexes)} faces on {len(set(hexes))} colours, {a.family} weapon length")
    return 0


if __name__ == "__main__":
    if bpy is None:
        sys.exit(subprocess.run(["blender", "-b", "--factory-startup", "--python-exit-code", "1", "-P", __file__,
                                 "--", *sys.argv[1:]]).returncode)
    sys.exit(main(sys.argv[sys.argv.index("--") + 1:]))
