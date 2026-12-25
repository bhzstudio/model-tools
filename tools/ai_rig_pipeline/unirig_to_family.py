#!/usr/bin/env python3
"""Map a raw UniRig skeleton (gate.json, e.g. 35 bone_0..34 with fingers) onto a rig_families.py family.

Produces:
- mapping: {unirig_bone: family_bone} for every bone (extra fingers/toes/spine segments fold onto their kept ancestor)
- kept: ordered list of family bones present
- ok: True when all required family bones are mapped and len(kept) <= max_bones (e.g. d2z WebGL 2 cap of 32).

Fails closed on missing, empty or unparseable input or unmappable skeleton.
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools" / "blender"))
import rig_families  # noqa: E402

try:
    from model_tools.core.profile import load as load_profile
except ImportError:
    sys.path.insert(0, str(ROOT))
    from model_tools.core.profile import load as load_profile


def _build_tree(bones):
    by_name = {b["name"]: b for b in bones}
    children = {b["name"]: [] for b in bones}
    roots = []
    for b in bones:
        p = b.get("parent")
        if p and p in children:
            children[p].append(b["name"])
        else:
            roots.append(b["name"])
    return by_name, children, roots


def _subtree(node, children):
    out = []
    stack = [node]
    while stack:
        cur = stack.pop()
        out.append(cur)
        stack.extend(children.get(cur, ()))
    return out


def _branch_chain(start, children, by_name, axis=2):
    """Follow the longest child chain from `start` down/up (for arm/leg main segments)."""
    chain = [start]
    cur = start
    while children.get(cur):
        nxt = max(children[cur], key=lambda c: len(_subtree(c, children)))
        chain.append(nxt)
        cur = nxt
    return chain


def _is_leg(node, by_name, root_z):
    """A limb starting below the torso midpoint or going below root_z is a leg."""
    return by_name[node]["head"][2] <= root_z + 0.08 or by_name[node]["tail"][2] < root_z


def _side_pair(nodes, by_name, label):
    if len(nodes) < 2:
        raise ValueError(f"need 2 {label} branches, found {len(nodes)}")
    ordered = sorted(nodes, key=lambda n: by_name[n]["tail"][0], reverse=True)
    return ordered[0], ordered[-1]


def _pick_spine_and_limbs(roots, by_name, children):
    if not roots:
        raise ValueError("skeleton has no root bone")
    root = roots[0]
    root_z = by_name[root]["head"][2]
    arms, legs, torso = [], [], [root]
    cur = root
    while True:
        kids = children.get(cur, [])
        if not kids:
            break
        if len(kids) == 1:
            cur = kids[0]
            torso.append(cur)
            continue
        # Separate centerline continuation (highest tip) from lateral limbs
        center = max(kids, key=lambda c: by_name[c]["tail"][2] - abs(by_name[c]["tail"][0]))
        laterals = [k for k in kids if k != center]
        for lat in laterals:
            (legs if _is_leg(lat, by_name, root_z) else arms).append(lat)
        if by_name[center]["tail"][2] > by_name[cur]["tail"][2]:
            cur = center
            torso.append(cur)
        else:
            break
    return torso, arms, legs


def _map_arm(start, side, children, by_name, mapping):
    chain = _branch_chain(start, children, by_name)
    # Collapse clavicle if 3+ segments before hand; pick upper + forearm
    if len(chain) >= 3:
        mapping[chain[0]] = "spine"
        upper, fore = chain[1], chain[2]
    elif len(chain) == 2:
        upper, fore = chain[0], chain[1]
    else:
        upper = fore = chain[0]
    for b in _subtree(start, children):
        if b in mapping:
            continue
        mapping[b] = f"arm.{side}" if b == upper else f"forearm.{side}"


def _map_leg(start, side, children, by_name, mapping):
    chain = _branch_chain(start, children, by_name)
    thigh = chain[0]
    shin = chain[1] if len(chain) >= 2 else thigh
    foot = chain[2] if len(chain) >= 3 else shin
    for b in _subtree(start, children):
        if b == thigh:
            mapping[b] = f"thigh.{side}"
        elif b == shin:
            mapping[b] = f"shin.{side}"
        else:
            mapping[b] = f"foot.{side}"


def map_biped(bones, max_bones=32):
    if not bones:
        raise ValueError("empty bone list")
    by_name, children, roots = _build_tree(bones)
    torso, arms, legs = _pick_spine_and_limbs(roots, by_name, children)
    # Handle case where legs branch right off pelvis (root) before spine continues
    if len(torso) < 2:
        raise ValueError("spine chain too short")
    mapping = {torso[0]: "pelvis", torso[-1]: "head"}
    for b in torso[1:-1]:
        mapping[b] = "spine"
    arm_l, arm_r = _side_pair(arms, by_name, "arm")
    leg_l, leg_r = _side_pair(legs, by_name, "leg")
    _map_arm(arm_l, "L", children, by_name, mapping)
    _map_arm(arm_r, "R", children, by_name, mapping)
    _map_leg(leg_l, "L", children, by_name, mapping)
    _map_leg(leg_r, "R", children, by_name, mapping)
    # Any remaining unmapped bone folds onto its nearest mapped ancestor (or pelvis)
    for b in bones:
        name = b["name"]
        if name in mapping:
            continue
        cur = b.get("parent")
        while cur and cur not in mapping:
            cur = by_name[cur].get("parent") if cur in by_name else None
        mapping[name] = mapping.get(cur, "pelvis")
    kept = sorted(set(mapping.values()))
    req = {b[0] for b in rig_families.FAMILIES["biped"] if b[0] != "root"}
    missing = sorted(req - set(kept))
    ok = (not missing) and (len(kept) <= max_bones)
    return {
        "family": "biped",
        "source_bones": len(bones),
        "kept_bones": len(kept),
        "max_bones": max_bones,
        "kept": kept,
        "missing": missing,
        "mapping": mapping,
        "ok": ok,
    }


def _profile_max_bones(profile_path):
    if not profile_path:
        return 32
    p = load_profile(Path(profile_path))
    return int(p.gates.get("max_bones", 32))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("gate_json", help="UniRig gate.json with bones list")
    ap.add_argument("--family", default="biped", choices=["biped"])
    ap.add_argument("--profile", help="Optional profile TOML (reads gates.max_bones)")
    ap.add_argument("--max-bones", type=int, help="Override max bone limit")
    ap.add_argument("--json-out")
    args = ap.parse_args(argv)
    try:
        p = Path(args.gate_json)
        if not p.is_file() or p.stat().st_size == 0:
            raise ValueError(f"missing or empty gate.json: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        cap = args.max_bones if args.max_bones is not None else _profile_max_bones(args.profile)
        rep = map_biped(data.get("bones", []), max_bones=cap)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"unirig_to_family: FAIL {exc}", file=sys.stderr)
        return 2
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    status = "PASS" if rep["ok"] else "FAIL"
    print(f"unirig_to_family: {status} {rep['family']} {rep['source_bones']} -> {rep['kept_bones']} bones (max {rep['max_bones']})")
    if rep["missing"]:
        print(f"  missing: {rep['missing']}")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
