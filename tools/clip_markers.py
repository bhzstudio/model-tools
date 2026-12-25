#!/usr/bin/env python3
"""Contact markers of a GLB's attack clips (#2): the frame a blow lands, so the game deals the hit there and not at
the clip's start.

    python3.14 tools/clip_markers.py <model.glb> [...]                           # list them; exit 1 if one is missing
    python3.14 tools/clip_markers.py --stamp <attack.json> <model.glb> [--write]  # put attack_gate's markers in it

Every clip whose name matches attack_gate.MARKED (attack, spell, cast, shoot) carries in its glTF animation `extras`
contact_frame (a spell or a shot: release_frame), recover_frame, frames and fps, frames counted from the clip's
first, 0 (attack_gate.marker). A marker holds when 0 < contact < frames - 1 and contact < recover_frame.
A file with no such clip, or a clip without a marker that holds, exits 1; a file that does not read exits 2.
--stamp takes the "markers" of attack_gate's out.json (blender -b -P tools/blender/attack_gate.py -- <glb> <json>)
and lists the result; with --write it rewrites the GLB, only when every marked clip holds.
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/blender"))
sys.path.insert(0, str(ROOT / "tools"))

import attack_gate as AG  # noqa: E402
import glb_summary as G  # noqa: E402
import inject_clips as I  # noqa: E402

HITS = ("contact_frame", "release_frame")
KEYS = (*HITS, "recover_frame", "frames", "fps")


def problem(extras):
    """Why a clip's marker does not hold ('' when it does)."""
    hits = [extras[k] for k in HITS if k in extras]
    if len(hits) != 1 or not set(KEYS[2:]) <= extras.keys():
        return "no marker"
    hit, frames = hits[0], extras["frames"]
    if not 0 < hit < frames - 1:
        return f"hit {hit} not in 1..{frames - 2}"
    return "" if hit < extras["recover_frame"] else f"recover_frame {extras['recover_frame']} <= hit {hit}"


def check(doc):
    """[(clip, extras, problem)] for every marked clip of a glTF document."""
    clips = [(a.get("name", ""), a.get("extras") or {}) for a in doc.get("animations", [])]
    return [(name, extras, problem(extras)) for name, extras in clips if AG.MARKED.search(name)]


def stamp(doc, markers):
    """Write {clip: marker} into the clips' extras (a previous contact or release frame replaced)."""
    for anim in doc.get("animations", []):
        if anim.get("name") in markers:
            extras = anim.setdefault("extras", {})
            for k in HITS:
                extras.pop(k, None)
            extras.update(markers[anim["name"]])


def report(path, rows):
    """Print one line per marked clip; True when there is one and every one holds."""
    for clip, extras, why in rows:
        print(f"{path}\t{clip}\t" + (f"FAIL {why}" if why else " ".join(f"{k}={extras[k]}" for k in KEYS if k in extras)))
    if not rows:
        print(f"{path}\tFAIL no attack, spell, cast or shoot clip")
    return bool(rows) and not any(why for *_, why in rows)


def stamp_file(markers_json, path, write):
    path = pathlib.Path(path)
    G.read(path)                                       # fails closed on a file that is not glTF 2.0
    doc, bin_ = I.read_glb(path)
    stamp(doc, json.loads(pathlib.Path(markers_json).read_text())["markers"])
    ok = report(path, check(doc))
    if ok and write:
        I.write_glb(path, doc, bin_)
    return ok


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    write = "--write" in argv
    args = [a for a in argv if a != "--write"]
    if not args or (args[0] == "--stamp" and len(args) != 3):
        sys.exit(__doc__)
    try:
        ok = stamp_file(args[1], args[2], write) if args[0] == "--stamp" else all(
            [report(p, check(G.read(p))) for p in args])
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"clip_markers: {e!r}", file=sys.stderr)
        sys.exit(2)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
