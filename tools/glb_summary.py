#!/usr/bin/env python3
"""What a glTF 2.0 file holds, from its JSON only (no Blender, no buffers): extensions, meshes (tris),
skins (joints), animations (channels, duration, extras), images, extras and the scale of the scene's root nodes.

    python3.14 tools/glb_summary.py <file.glb|file.gltf>          # the summary, JSON
    python3.14 tools/glb_summary.py --compare a.glb b.glb         # differences matched by name; none = same, exit 0

--compare exits 1 when anything differs (one line per difference, saying which). A file that is not glTF 2.0
or whose JSON does not parse exits 2: fails closed. Reference: bx_export.round_trip / glb_summary of
scenario-labs/skills (MIT).
"""
import json
import pathlib
import struct
import sys

MAGIC, JSON_CHUNK = b"glTF", b"JSON"
DURATION_TOL = 1e-3    # seconds
SCALE_TOL = 1e-4
STRIP_MODES = (5, 6)   # TRIANGLE_STRIP, TRIANGLE_FAN: count - 2 tris


def read(path):
    """The glTF JSON of a .glb or .gltf; ValueError when it is not glTF 2.0."""
    data = pathlib.Path(path).read_bytes()
    if data[:4] == MAGIC:
        if len(data) < 20 or struct.unpack_from("<I", data, 4)[0] != 2:
            raise ValueError(f"{path}: not a glTF 2.0 binary")
        length, kind = struct.unpack_from("<I4s", data, 12)
        if kind != JSON_CHUNK:
            raise ValueError(f"{path}: first chunk is not JSON")
        data = data[20:20 + length]
    try:
        doc = json.loads(data.decode("utf8").rstrip(" \0"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"{path}: JSON does not parse: {e}") from None
    if not isinstance(doc, dict) or not str(doc.get("asset", {}).get("version", "")).startswith("2."):
        raise ValueError(f"{path}: asset.version is not 2.x")
    return doc


def _named(items, value):
    """{name (or #index; repeated names get #index too): value(item)}."""
    out = {}
    for i, item in enumerate(items):
        key = item.get("name") or f"#{i}"
        out[key if key not in out else f"{key}#{i}"] = value(item)
    return out


def _tris(doc, prim):
    acc = doc["accessors"][prim["indices"] if "indices" in prim else prim["attributes"]["POSITION"]]
    mode = prim.get("mode", 4)
    return acc["count"] // 3 if mode == 4 else max(acc["count"] - 2, 0) if mode in STRIP_MODES else 0


def _duration(doc, anim):
    return max((doc["accessors"][s["input"]]["max"][0] for s in anim.get("samplers", [])), default=0.0)


def summary(doc):
    nodes = doc.get("nodes", [])
    roots = doc["scenes"][doc.get("scene", 0)]["nodes"] if doc.get("scenes") else []
    return {
        "extensions": sorted(doc.get("extensionsUsed", [])),
        "meshes": _named(doc.get("meshes", []), lambda m: sum(_tris(doc, p) for p in m["primitives"])),
        "skins": _named(doc.get("skins", []), lambda s: [nodes[j].get("name") or f"#{j}" for j in s["joints"]]),
        "animations": _named(doc.get("animations", []),
                             lambda a: {"channels": len(a.get("channels", [])), "duration": _duration(doc, a),
                                        "extras": a.get("extras", {})}),     # clip markers (attack_gate)
        "images": sorted(im.get("name") or im.get("uri") or f"#{i}" for i, im in enumerate(doc.get("images", []))),
        "extras": doc.get("extras", {}),
        "root_scale": _named([nodes[i] for i in roots], lambda n: n.get("scale", [1, 1, 1])),
    }


def _same(x, y, tol):
    if isinstance(x, (int, float)) and isinstance(y, (int, float)):
        return abs(x - y) <= tol
    if isinstance(x, dict) and isinstance(y, dict):
        return x.keys() == y.keys() and all(_same(x[k], y[k], tol) for k in x)
    if isinstance(x, list) and isinstance(y, list):
        return len(x) == len(y) and all(_same(a, b, tol) for a, b in zip(x, y))
    return x == y


def _value_diff(section, key, x, y):
    if section == "skins":
        lost, new = [j for j in x if j not in y], [j for j in y if j not in x]
        return f"skins {key}: joints {len(x)} -> {len(y)} (missing {lost or '-'}, added {new or '-'})"
    return f"{section} {key}: {json.dumps(x)} -> {json.dumps(y)}"


def compare(a, b):
    """Lines naming what differs between two summaries (empty: same, within the duration/scale tolerance)."""
    out = []
    for section in a:
        x, y = a[section], b[section]
        if isinstance(x, list):
            x, y = dict.fromkeys(x, True), dict.fromkeys(y, True)
        tol = DURATION_TOL if section == "animations" else SCALE_TOL
        out += [f"{section} {k}: only in the first" for k in x if k not in y]
        out += [f"{section} {k}: only in the second" for k in y if k not in x]
        out += [_value_diff(section, k, x[k], y[k]) for k in x if k in y and not _same(x[k], y[k], tol)]
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    paths = argv[1:] if argv[:1] == ["--compare"] else argv
    if len(paths) != (2 if argv[:1] == ["--compare"] else 1):
        sys.exit(__doc__)
    try:
        sums = [summary(read(p)) for p in paths]
    except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
        print(f"glb_summary: {e}", file=sys.stderr)
        sys.exit(2)
    if len(sums) == 1:
        print(json.dumps(sums[0], indent=1))
        return
    diff = compare(*sums)
    if diff:
        print("\n".join(diff))
        sys.exit(1)


if __name__ == "__main__":
    main()
