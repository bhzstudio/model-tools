#!/usr/bin/env python3
"""Ground skirt for building GLBs: outward ring at y≈0 with vertex COLOR_0 RGBA alpha fade.

    python3.14 tools/blender/ground_skirt.py <building.glb> --out b.glb [--width 0.25] [--color '#7a7568']

Finds the building's base footprint at y≈0, extrudes a single-sided outward strip (default 0.25 grid units),
and appends it as a separate `<stem>_skirt` node/mesh with a BLEND material and COLOR_0 RGBA
(alpha 1 on the inner ring, 0 on the outer ring; RGB = average base color or given --color).
Excluded from building_holes.py by the `_skirt` suffix. Pure numpy, no Blender.
"""
import argparse
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tools"))

import building_holes as BH  # noqa: E402
import inject_clips as IC  # noqa: E402
import mesh_lint as ML  # noqa: E402

DEFAULT_WIDTH = 0.25
DEFAULT_Y_TOL = 0.05
DEFAULT_COLOR = (0.5, 0.5, 0.45)   # neutral warm stone fallback (never black: art-profile A2)
MITER_MIN_COS = 0.25
COMP_FLOAT = 5126
COMP_UINT = 5125
ARRAY_BUFFER = 34962
ELEMENT_ARRAY_BUFFER = 34963
NORM_SCALE = {5121: 255.0, 5123: 65535.0}


def parse_color(raw):
    """Parse '#RRGGBB' or 'r,g,b' (0..1 floats or 0..255 ints) into (r, g, b) floats in [0, 1]."""
    text = raw.strip()
    if text.startswith("#") and len(text) == 7:
        return tuple(int(text[i:i + 2], 16) / 255.0 for i in (1, 3, 5))
    parts = [float(x) for x in text.split(",")]
    if len(parts) != 3:
        raise ValueError(f"invalid color {raw!r}: expected #RRGGBB or r,g,b")
    scale = 255.0 if any(v > 1.0 for v in parts) else 1.0
    rgb = tuple(v / scale for v in parts)
    if any(v < 0.0 or v > 1.0 for v in rgb):
        raise ValueError(f"color out of range: {raw!r}")
    return rgb


def cross2(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _half_hull(pts):
    hull = []
    for p in pts:
        while len(hull) >= 2 and cross2(hull[-2], hull[-1], p) <= 0:
            hull.pop()
        hull.append(p)
    return hull


def convex_hull_xz(pts):
    """Counter-clockwise 2D convex hull of (x, z) points (Andrew's monotone chain)."""
    unique = sorted({(round(float(p[0]), 4), round(float(p[1]), 4)) for p in pts})
    if len(unique) < 3:
        return []
    return _half_hull(unique)[:-1] + _half_hull(reversed(unique))[:-1]


def _plane_crossings(pos, tri, y=0.0):
    """XZ points where triangle edges cross the horizontal plane y."""
    pts = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        a, b = pos[tri[:, i]], pos[tri[:, j]]
        ya, yb = a[:, 1] - y, b[:, 1] - y
        mask = (ya * yb) < 0.0
        if mask.any():
            t = (ya[mask] / (ya[mask] - yb[mask]))[:, None]
            pts.append((a[mask] + t * (b[mask] - a[mask]))[:, [0, 2]])
    return pts


def _non_skirt_nodes(doc, blob):
    """Yield (world_matrix, primitive) for every non-skirt mesh node in the active scene."""
    def walk(idx, parent):
        node = doc["nodes"][idx]
        world = parent @ BH.node_matrix(node)
        name = node.get("name", f"node{idx}")
        if "mesh" in node and not name.endswith(BH.SKIRT_SUFFIX):
            for prim in doc["meshes"][node["mesh"]]["primitives"]:
                yield world, prim
        for child in node.get("children", ()):
            yield from walk(child, world)

    if not doc.get("scenes"):
        return
    for root in doc["scenes"][doc.get("scene", 0)]["nodes"]:
        yield from walk(root, np.eye(4))


def base_points(doc, blob, y_tol=DEFAULT_Y_TOL):
    """Collect (x, z) footprint points where non-skirt geometry meets y≈0."""
    chunks = []
    for world, prim in _non_skirt_nodes(doc, blob):
        p = ML.accessor(doc, blob, prim["attributes"]["POSITION"]).astype(np.float64)
        pos = p @ world[:3, :3].T + world[:3, 3]
        band = np.abs(pos[:, 1]) <= y_tol
        if band.any():
            chunks.append(pos[band][:, [0, 2]])
        if "indices" in prim:
            tri = ML.accessor(doc, blob, prim["indices"]).astype(np.int64).reshape(-1, 3)
            chunks.extend(_plane_crossings(pos, tri, y=0.0))
    return np.vstack(chunks) if chunks else np.empty((0, 2), np.float64)


def _primitive_base_color(doc, blob, prim, world, y_tol):
    """Average RGB of a primitive near y≈0 (vertex COLOR_0 first, then material baseColorFactor)."""
    p = ML.accessor(doc, blob, prim["attributes"]["POSITION"]).astype(np.float64)
    pos = p @ world[:3, :3].T + world[:3, 3]
    band = np.abs(pos[:, 1]) <= y_tol
    if not band.any():
        return None
    if "COLOR_0" in prim["attributes"]:
        acc_idx = prim["attributes"]["COLOR_0"]
        col = ML.accessor(doc, blob, acc_idx).astype(np.float64)[:, :3]
        scale = NORM_SCALE.get(doc["accessors"][acc_idx]["componentType"], 1.0)
        return tuple((col[band] / scale).mean(axis=0))
    mat_idx = prim.get("material")
    if mat_idx is not None:
        factor = doc.get("materials", [])[mat_idx].get("pbrMetallicRoughness", {}).get("baseColorFactor")
        if factor is not None:
            return tuple(float(c) for c in factor[:3])
    return None


def average_base_color(doc, blob, y_tol=DEFAULT_Y_TOL):
    """Mean RGB across primitives touching y≈0, falling back to DEFAULT_COLOR."""
    colors = [c for world, prim in _non_skirt_nodes(doc, blob)
              if (c := _primitive_base_color(doc, blob, prim, world, y_tol)) is not None]
    if not colors:
        return DEFAULT_COLOR
    return tuple(float(v) for v in np.mean(colors, axis=0))


def _edge_normals(pts):
    n = len(pts)
    nxt = np.roll(pts, -1, axis=0)
    d = nxt - pts
    lengths = np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    return np.column_stack([d[:, 1], -d[:, 0]]) / lengths


def extrude_ring(hull, width=DEFAULT_WIDTH, y_base=0.0):
    """Return (positions[2n,3], normals[2n,3], indices[2n,3]) for an upward-facing outward skirt ring."""
    pts = np.asarray(hull, dtype=np.float64)
    n = len(pts)
    en = _edge_normals(pts)
    outer = np.empty_like(pts)
    for i in range(n):
        bis = en[i - 1] + en[i]
        norm = np.linalg.norm(bis)
        direction = en[i] if norm < 1e-12 else bis / norm
        cos_half = max(float(np.dot(direction, en[i])), MITER_MIN_COS)
        outer[i] = pts[i] + direction * (width / cos_half)
    inner_3d = np.column_stack([pts[:, 0], np.full(n, y_base), pts[:, 1]])
    outer_3d = np.column_stack([outer[:, 0], np.full(n, y_base), outer[:, 1]])
    pos = np.vstack([inner_3d, outer_3d]).astype(np.float32)
    nor = np.tile(np.array([0.0, 1.0, 0.0], np.float32), (2 * n, 1))
    tri = np.array([(i, (i + 1) % n, n + (i + 1) % n) for i in range(n)]
                   + [(i, n + (i + 1) % n, n + i) for i in range(n)], np.uint32)
    return pos, nor, tri


def _append_accessor(doc, bin_, array, target, comp_type, acc_type, with_bounds=False):
    bin_.extend(b"\0" * (-len(bin_) % 4))
    offset = len(bin_)
    raw = np.ascontiguousarray(array).tobytes()
    bin_.extend(raw)
    views = doc.setdefault("bufferViews", [])
    view_idx = len(views)
    views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(raw), "target": target})
    acc = {"bufferView": view_idx, "componentType": comp_type, "count": int(len(array)), "type": acc_type}
    if with_bounds:
        acc["min"] = [float(v) for v in array.min(axis=0)]
        acc["max"] = [float(v) for v in array.max(axis=0)]
    accessors = doc.setdefault("accessors", [])
    acc_idx = len(accessors)
    accessors.append(acc)
    return acc_idx


def _append_skirt_node(doc, bin_, name, pos, nor, rgba, tri):
    pos_idx = _append_accessor(doc, bin_, pos, ARRAY_BUFFER, COMP_FLOAT, "VEC3", with_bounds=True)
    nor_idx = _append_accessor(doc, bin_, nor, ARRAY_BUFFER, COMP_FLOAT, "VEC3")
    col_idx = _append_accessor(doc, bin_, rgba, ARRAY_BUFFER, COMP_FLOAT, "VEC4", with_bounds=True)
    ind_idx = _append_accessor(doc, bin_, tri.reshape(-1), ELEMENT_ARRAY_BUFFER, COMP_UINT, "SCALAR")

    buffers = doc.setdefault("buffers", [{"byteLength": 0}])
    buffers[0]["byteLength"] = len(bin_)

    mats = doc.setdefault("materials", [])
    mat_idx = len(mats)
    mats.append({
        "name": f"{name}_mat",
        "alphaMode": "BLEND",
        "doubleSided": False,
        "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 1.0},
    })
    meshes = doc.setdefault("meshes", [])
    mesh_idx = len(meshes)
    meshes.append({
        "name": name,
        "primitives": [{
            "attributes": {"POSITION": pos_idx, "NORMAL": nor_idx, "COLOR_0": col_idx},
            "indices": ind_idx,
            "material": mat_idx,
        }],
    })
    nodes = doc.setdefault("nodes", [])
    node_idx = len(nodes)
    nodes.append({"name": name, "mesh": mesh_idx})
    scene = doc["scenes"][doc.get("scene", 0)]
    scene["nodes"].append(node_idx)


def add_skirt(doc, bin_, stem, width=DEFAULT_WIDTH, color=None, y_tol=DEFAULT_Y_TOL, y_lift=0.0):
    """Append `<stem>_skirt` node/mesh to glTF (doc, bin_) in place. Raises ValueError on empty footprint."""
    pts = base_points(doc, bin_, y_tol=y_tol)
    hull = convex_hull_xz(pts)
    if len(hull) < 3:
        raise ValueError(f"{stem}: fewer than 3 base footprint points near y=0 (tol={y_tol})")
    rgb = average_base_color(doc, bin_, y_tol=y_tol) if color is None else color
    pos, nor, tri = extrude_ring(hull, width=width, y_base=y_lift)
    n = len(hull)
    rgba = np.empty((2 * n, 4), np.float32)
    rgba[:n, :3], rgba[:n, 3] = rgb, 1.0
    rgba[n:, :3], rgba[n:, 3] = rgb, 0.0
    _append_skirt_node(doc, bin_, f"{stem}{BH.SKIRT_SUFFIX}", pos, nor, rgba, tri)
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("input", help="Input building GLB")
    ap.add_argument("--out", required=True, help="Output GLB path")
    ap.add_argument("--width", type=float, default=DEFAULT_WIDTH, help="Skirt ring width (default: %(default)s)")
    ap.add_argument("--color", help="Override RGB as #RRGGBB or r,g,b (default: average base color)")
    ap.add_argument("--y-tol", type=float, default=DEFAULT_Y_TOL, help="Base slice tolerance around y=0")
    ap.add_argument("--y-lift", type=float, default=0.0, help="Vertical offset above y=0")
    args = ap.parse_args(argv)

    src = pathlib.Path(args.input)
    if not src.is_file():
        print(f"ground_skirt: missing input {src}", file=sys.stderr)
        return 2
    try:
        if args.width <= 0:
            raise ValueError("--width must be > 0")
        rgb = parse_color(args.color) if args.color else None
        doc, bin_ = IC.read_glb(src)
        n = add_skirt(doc, bin_, src.stem, width=args.width, color=rgb, y_tol=args.y_tol, y_lift=args.y_lift)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        print(f"ground_skirt: {exc}", file=sys.stderr)
        return 2
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    IC.write_glb(out, doc, bin_)
    print(f"ground_skirt: {out} ({src.stem}{BH.SKIRT_SUFFIX}, {n} contour verts, width={args.width})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
