#!/usr/bin/env python3
"""Sweep the GLB gates over a folder of external GLBs (issue #10): numpy only, no Blender.

    python3 tools/dataset_3d/sweep.py <dir> --json-out sweep.json

One row per GLB under <dir>: tris, flipped, degenerate, components, materials, images, skins, animations, the
mesh_lint gates that fail, the mesh_lint --parts delivery errors and the building_holes problem pieces. A GLB
that does not parse keeps its row with `error` (broken GLBs are what the sweep looks for). Exits 1 when <dir>
has no GLB or none of them parses.
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "tools/blender"))
import building_holes as BH  # noqa: E402
import mesh_lint as L  # noqa: E402

KEYS = ("tris", "flipped", "degenerate", "components", "materials", "images", "skins")


def row(glb):
    """The sweep row of one GLB; {"glb", "error"} when it does not parse."""
    try:
        m = L.lint(glb)
        doc, _ = L.read_glb(glb)
        out = {k: m[k] for k in KEYS}
        out["animations"] = len(doc.get("animations", []))
        out["failing"] = L.failing(m, textured=m["images"] > 0)
        out["parts_errors"] = L.parts(glb)["errors"]
        out["holes"] = len(BH.audit(glb))
    except Exception as e:      # any parse failure is a finding, not a crash of the sweep
        return {"glb": str(glb), "error": f"{type(e).__name__}: {e}"}
    return {"glb": str(glb), **out}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=pathlib.Path)
    ap.add_argument("--json-out", type=pathlib.Path, required=True)
    a = ap.parse_args(argv)
    glbs = sorted(a.dir.rglob("*.glb")) if a.dir.is_dir() else []
    if not glbs:
        sys.exit(f"{a.dir}: no GLB")
    rows = [row(g) for g in glbs]
    a.json_out.write_text(json.dumps(rows, indent=1))
    broken = sum("error" in r for r in rows)
    print(f"{len(rows)} GLB, {broken} do not parse -> {a.json_out}")
    return 1 if broken == len(rows) else 0


if __name__ == "__main__":
    sys.exit(main())
