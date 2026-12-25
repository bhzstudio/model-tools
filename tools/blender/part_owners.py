#!/usr/bin/env python3
"""Character-in-parts ownership manifest, staging metadata and computed socket fitting (issue #4).

Each part of a character has an explicit owner:
  skin    body and tight clothing deformed by skin weights
  socket  rigid piece attached to one bone (helmet, pauldrons, weapon, shield)
  pinned  root-attached secondary motion (skirt, cloak, ropes)

    python3.14 tools/blender/part_owners.py validate <parts.json> <model.glb> [--rig <family>]
    python3.14 tools/blender/part_owners.py fit --grip x,y,z --grip-axis x,y,z \\
        --handle-start x,y,z --handle-tip x,y,z [--grip-offset d] [--target-tip-dir x,y,z]

Exit codes: 0 valid/ok, 1 validation failed, 2 missing or unparseable input (fails closed).
Reuses tools/glb_summary.py for GLB parsing and tools/blender/rig_families.py for rig bone names.
"""
import argparse
import json
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
TOOLS = HERE.parent
for _p in (str(HERE), str(TOOLS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import glb_summary  # noqa: E402
import rig_families  # noqa: E402

OWNERS = ("skin", "socket", "pinned")
STAGE_SOURCES = ("segmented", "per_image")
SCHEMA_VERSION = 1
EPS = 1e-8
TOL = 1e-5


def _vec3(value, label="vector"):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{label}: expected 3 numbers")
    out = []
    for c in value:
        if isinstance(c, bool) or not isinstance(c, (int, float)) or not math.isfinite(c):
            raise ValueError(f"{label}: non-finite or non-numeric coordinate {c!r}")
        out.append(float(c))
    return (out[0], out[1], out[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _scale(v, s):
    return (v[0] * s, v[1] * s, v[2] * s)


def _length(v):
    return math.sqrt(_dot(v, v))


def _norm(v, label="axis"):
    v = _vec3(v, label)
    n = _length(v)
    if n <= EPS:
        raise ValueError(f"{label}: zero-length vector")
    return (v[0] / n, v[1] / n, v[2] / n)


def _matmul_vec(m, v):
    return tuple(_dot(row, v) for row in m)


def _rodrigues(axis, angle):
    x, y, z = axis
    c = math.cos(angle)
    s = math.sin(angle)
    t = 1.0 - c
    return (
        (t * x * x + c, t * x * y - s * z, t * x * z + s * y),
        (t * x * y + s * z, t * y * y + c, t * y * z - s * x),
        (t * x * z - s * y, t * y * z + s * x, t * z * z + c),
    )


def _rotation_between(src, dst):
    """3x3 rotation matrix mapping unit vector `src` onto unit vector `dst`."""
    d = max(-1.0, min(1.0, _dot(src, dst)))
    if d > 1.0 - EPS:
        return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    if d < -1.0 + EPS:
        ref = (1.0, 0.0, 0.0) if abs(src[0]) < 0.9 else (0.0, 1.0, 0.0)
        axis = _norm(_cross(src, ref), "flip_axis")
        return _rodrigues(axis, math.pi)
    axis = _norm(_cross(src, dst), "rot_axis")
    return _rodrigues(axis, math.acos(d))


def compute_socket_fit(grip_point, grip_axis, handle_start, handle_tip, *, target_tip_dir=None, grip_offset=0.0):
    """Compute rigid transform fitting a weapon/prop handle onto a hand socket.

    Aligns the handle axis (handle_start -> handle_tip) to `target_tip_dir` (default: `grip_axis`),
    and places handle_start + handle_axis * grip_offset at `grip_point`.
    """
    grip_p = _vec3(grip_point, "grip_point")
    g_axis = _norm(grip_axis, "grip_axis")
    h_start = _vec3(handle_start, "handle_start")
    h_tip = _vec3(handle_tip, "handle_tip")
    handle_vec = _sub(h_tip, h_start)
    length = _length(handle_vec)
    if length <= EPS:
        raise ValueError("handle_axis: handle_start and handle_tip coincide")
    if isinstance(grip_offset, bool) or not isinstance(grip_offset, (int, float)) or not math.isfinite(grip_offset):
        raise ValueError(f"grip_offset: invalid value {grip_offset!r}")
    h_axis = _scale(handle_vec, 1.0 / length)
    aim = _norm(target_tip_dir, "target_tip_dir") if target_tip_dir is not None else g_axis
    rot = _rotation_between(h_axis, aim)
    anchor_local = _add(h_start, _scale(h_axis, float(grip_offset)))
    translation = _sub(grip_p, _matmul_vec(rot, anchor_local))
    fit = {
        "rotation_matrix": [list(row) for row in rot],
        "translation": list(translation),
        "handle_axis": list(h_axis),
        "grip_axis": list(g_axis),
        "target_tip_dir": list(aim),
        "grip_offset": float(grip_offset),
        "length": length,
    }
    tip_world = apply_socket_transform(h_tip, fit)
    aligned = _norm(_matmul_vec(rot, h_axis), "aligned_axis")
    fit["tip"] = list(tip_world)
    fit["alignment_deg"] = math.degrees(math.acos(max(-1.0, min(1.0, _dot(aligned, aim)))))
    return fit


def apply_socket_transform(point, fit):
    """Apply a socket fit transform (R @ p + t) to a 3D point."""
    p = _vec3(point, "point")
    rot = fit["rotation_matrix"]
    t = _vec3(fit["translation"], "translation")
    return _add(_matmul_vec(rot, p), t)


def _check_scale_origin(scale, origin, label):
    errors = []
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
        errors.append(f"{label}: scale must be a positive finite number, got {scale!r}")
    try:
        _vec3(origin, f"{label}.origin")
    except ValueError as e:
        errors.append(str(e))
    return errors


def _same_vec3(a, b):
    try:
        va, vb = _vec3(a), _vec3(b)
    except ValueError:
        return False
    return all(abs(x - y) <= TOL for x, y in zip(va, vb))


def _check_part_owner(entry, label, bones):
    owner = entry.get("owner")
    if owner not in OWNERS:
        return [f"{label}: owner must be one of {OWNERS}, got {owner!r}"]
    errors = []
    bone = entry.get("bone")
    if owner == "socket":
        if not bone or not isinstance(bone, str):
            errors.append(f"{label}: socket part requires a bone name")
        elif bone not in bones:
            errors.append(f"{label}: socket bone {bone!r} does not exist in skeleton")
    elif owner == "pinned":
        root_bone = bone or entry.get("root_bone")
        if not root_bone or not isinstance(root_bone, str):
            errors.append(f"{label}: pinned part requires a bone/root_bone name")
        elif root_bone not in bones:
            errors.append(f"{label}: pinned bone {root_bone!r} does not exist in skeleton")
    return errors


def _check_part_scale_origin(entry, label, common_scale, common_origin):
    errors = []
    if "scale" in entry and (
        isinstance(entry["scale"], bool)
        or not isinstance(entry["scale"], (int, float))
        or abs(float(entry["scale"]) - float(common_scale)) > TOL
    ):
        errors.append(f"{label}: scale {entry['scale']!r} differs from common scale {common_scale!r}")
    if "origin" in entry and not _same_vec3(entry["origin"], common_origin):
        errors.append(f"{label}: origin {entry['origin']!r} differs from common origin {common_origin!r}")
    return errors


def _check_part_entry(entry, idx, bones, seen_names, seen_meshes, common_scale, common_origin):
    if not isinstance(entry, dict):
        return [f"parts[{idx}]: expected object"]
    name = entry.get("name")
    label = f"parts[{idx}]({name or '?'})"
    errors = []
    if not name or not isinstance(name, str):
        errors.append(f"{label}: missing part name")
    elif name in seen_names:
        errors.append(f"{label}: duplicate part name {name!r}")
    else:
        seen_names.add(name)
    mesh = entry.get("mesh")
    if not mesh or not isinstance(mesh, str):
        errors.append(f"{label}: missing mesh name")
    elif mesh in seen_meshes:
        errors.append(f"{label}: duplicate mesh assignment {mesh!r}")
    else:
        seen_meshes.add(mesh)
    errors += _check_part_owner(entry, label, bones)
    if common_scale is not None and common_origin is not None:
        errors += _check_part_scale_origin(entry, label, common_scale, common_origin)
    return errors


def validate_manifest(doc, meshes, bones):
    """Validate parts.json ownership manifest against GLB mesh names and skeleton bone names.

    Returns a list of error strings (empty list means valid). Fails closed on malformed input.
    """
    if not isinstance(doc, dict):
        return ["manifest: expected JSON object"]
    parts = doc.get("parts")
    if not isinstance(parts, list) or not parts:
        return ["manifest: 'parts' must be a non-empty list"]
    errors = []
    common_scale = doc.get("scale", 1.0)
    common_origin = doc.get("origin", [0.0, 0.0, 0.0])
    if "scale" in doc or "origin" in doc:
        errors += _check_scale_origin(common_scale, common_origin, "manifest")
    bone_set = set(bones or ())
    seen_names, seen_meshes = set(), set()
    for idx, entry in enumerate(parts):
        errors += _check_part_entry(entry, idx, bone_set, seen_names, seen_meshes, common_scale, common_origin)
    glb_meshes = set(meshes or ())
    for m in sorted(glb_meshes - seen_meshes):
        errors.append(f"mesh {m!r}: present in GLB but not assigned to any part")
    for m in sorted(seen_meshes - glb_meshes):
        errors.append(f"mesh {m!r}: listed in parts.json but missing from GLB")
    return errors


def _stage_entry(raw, idx, common_scale, common_origin, seen_names, seen_meshes):
    name, mesh, owner = raw.get("name"), raw.get("mesh"), raw.get("owner")
    if not name or not mesh or owner not in OWNERS:
        raise ValueError(f"parts[{idx}]: name, mesh and valid owner {OWNERS} required")
    if name in seen_names or mesh in seen_meshes:
        raise ValueError(f"parts[{idx}]: duplicate name {name!r} or mesh {mesh!r}")
    seen_names.add(name)
    seen_meshes.add(mesh)
    entry = {
        "name": name,
        "mesh": mesh,
        "owner": owner,
        "scale": common_scale,
        "origin": list(common_origin),
    }
    for key in ("bone", "root_bone", "source_image", "socket_fit", "pin", "role"):
        if key in raw and raw[key] is not None:
            entry[key] = raw[key]
    return entry


def stage_parts(unit, parts, *, source="segmented", scale=1.0, origin=(0.0, 0.0, 0.0), rig=None):
    """Build a normalized parts.json manifest preserving a common scale and origin across all parts."""
    if not unit or not isinstance(unit, str):
        raise ValueError("unit: non-empty string required")
    if source not in STAGE_SOURCES:
        raise ValueError(f"source: must be one of {STAGE_SOURCES}, got {source!r}")
    if not parts:
        raise ValueError("parts: non-empty sequence required")
    scale_errs = _check_scale_origin(scale, origin, "stage")
    if scale_errs:
        raise ValueError("; ".join(scale_errs))
    common_origin = list(_vec3(origin, "origin"))
    common_scale = float(scale)
    seen_names, seen_meshes = set(), set()
    staged = [
        _stage_entry(raw, idx, common_scale, common_origin, seen_names, seen_meshes)
        for idx, raw in enumerate(parts)
    ]
    doc = {
        "schema_version": SCHEMA_VERSION,
        "unit": unit,
        "source": source,
        "scale": common_scale,
        "origin": common_origin,
        "parts": staged,
    }
    if rig is not None:
        doc["rig"] = rig
    return doc


def build_stage_plan(doc):
    """Extract per-part mesh staging records, verifying common scale and origin (fails closed on drift)."""
    if not isinstance(doc, dict) or not isinstance(doc.get("parts"), list) or not doc["parts"]:
        raise ValueError("manifest: non-empty 'parts' list required")
    source = doc.get("source", "segmented")
    if source not in STAGE_SOURCES:
        raise ValueError(f"source: must be one of {STAGE_SOURCES}, got {source!r}")
    scale = doc.get("scale", 1.0)
    origin = doc.get("origin", [0.0, 0.0, 0.0])
    errs = _check_scale_origin(scale, origin, "manifest")
    if errs:
        raise ValueError("; ".join(errs))
    plan = []
    for idx, entry in enumerate(doc["parts"]):
        label = f"parts[{idx}]"
        drift = _check_part_scale_origin(entry, label, scale, origin)
        if drift:
            raise ValueError("; ".join(drift))
        plan.append({
            "name": entry["name"],
            "mesh": entry["mesh"],
            "owner": entry["owner"],
            "source": source,
            "source_image": entry.get("source_image"),
            "scale": float(scale),
            "origin": list(_vec3(origin, "origin")),
        })
    return plan


def _load_json(path):
    p = pathlib.Path(path)
    if not p.exists():
        raise ValueError(f"{path}: file not found")
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"{path}: JSON does not parse: {e}") from None


def validate_glb(parts_path, glb_path, rig=None):
    """Validate parts.json against a .glb/.gltf file via glb_summary."""
    doc = _load_json(parts_path)
    info = glb_summary.summary(glb_summary.read(glb_path))
    meshes = list(info["meshes"].keys())
    bones = sorted({j for joints in info["skins"].values() for j in joints})
    if not bones and rig:
        if rig not in rig_families.FAMILIES:
            raise ValueError(f"unknown rig family {rig!r}")
        bones = rig_families.bones(rig)
    return validate_manifest(doc, meshes, bones)


def _parse_vec3_arg(text):
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(f"expected x,y,z, got {text!r}")
    try:
        return tuple(float(p) for p in parts)
    except ValueError:
        raise argparse.ArgumentTypeError(f"non-numeric coordinate in {text!r}") from None


def _cmd_validate(args):
    errors = validate_glb(args.parts, args.glb, rig=args.rig)
    if errors:
        for e in errors:
            print(f"FAIL: {e}", file=sys.stderr)
        return 1
    print(f"PASS: {args.parts} matches {args.glb}")
    return 0


def _cmd_fit(args):
    fit = compute_socket_fit(
        args.grip,
        args.grip_axis,
        args.handle_start,
        args.handle_tip,
        target_tip_dir=args.target_tip_dir,
        grip_offset=args.grip_offset,
    )
    print(json.dumps(fit, indent=2))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_val = sub.add_parser("validate", help="validate parts.json against a GLB")
    p_val.add_argument("parts")
    p_val.add_argument("glb")
    p_val.add_argument("--rig", default=None, help="fallback rig family if GLB has no skin")
    p_fit = sub.add_parser("fit", help="compute rigid socket transform from grip/handle axes")
    p_fit.add_argument("--grip", type=_parse_vec3_arg, required=True)
    p_fit.add_argument("--grip-axis", type=_parse_vec3_arg, required=True)
    p_fit.add_argument("--handle-start", type=_parse_vec3_arg, required=True)
    p_fit.add_argument("--handle-tip", type=_parse_vec3_arg, required=True)
    p_fit.add_argument("--grip-offset", type=float, default=0.0)
    p_fit.add_argument("--target-tip-dir", type=_parse_vec3_arg, default=None)
    args = ap.parse_args(argv)
    try:
        return _cmd_validate(args) if args.cmd == "validate" else _cmd_fit(args)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
        print(f"part_owners: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
