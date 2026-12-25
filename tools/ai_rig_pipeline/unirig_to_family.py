#!/usr/bin/env python3
"""Map a raw UniRig skeleton (gate.json, e.g. 35 bone_0..34 with fingers) onto a rig_families.py family.

Supports: biped, quadruped, spider, bird.
Produces:
- mapping: {unirig_bone: family_bone} for every bone (extra fingers/toes/spine segments fold onto their kept ancestor)
- kept: ordered list of family bones present
- ok: True when all required family bones are mapped and len(kept) <= max_bones (e.g. d2z WebGL 2 cap of 32).

Also provides `collapse_weights()` to sum and renormalize skinning weights from raw bones onto family bones.
Fails closed on missing, empty or unparseable input or unmappable skeleton.
"""

import argparse
import json
import math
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

SUPPORTED = ("biped", "quadruped", "spider", "bird")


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
    out, stack = [], [node]
    while stack:
        cur = stack.pop()
        out.append(cur)
        stack.extend(children.get(cur, ()))
    return out


def _branch_chain(start, children):
    chain, cur = [start], start
    while children.get(cur):
        nxt = max(children[cur], key=lambda c: len(_subtree(c, children)))
        chain.append(nxt)
        cur = nxt
    return chain


def _is_leg(node, by_name, root_z):
    return by_name[node]["head"][2] <= root_z + 0.08 or by_name[node]["tail"][2] < root_z


def _side_pair(nodes, by_name, label):
    if len(nodes) < 2:
        raise ValueError(f"need 2 {label} branches, found {len(nodes)}")
    ordered = sorted(nodes, key=lambda n: by_name[n]["tail"][0], reverse=True)
    return ordered[0], ordered[-1]


def _fill_ancestors(bones, by_name, mapping, fallback):
    for b in bones:
        name = b["name"]
        if name in mapping:
            continue
        cur = b.get("parent")
        while cur and cur not in mapping:
            cur = by_name[cur].get("parent") if cur in by_name else None
        mapping[name] = mapping.get(cur, fallback)


def _finalize(family, bones, mapping, max_bones):
    kept = sorted(set(mapping.values()))
    req = {b[0] for b in rig_families.FAMILIES[family] if b[0] != "root"}
    missing = sorted(req - set(kept))
    return {
        "family": family,
        "source_bones": len(bones),
        "kept_bones": len(kept),
        "max_bones": max_bones,
        "kept": kept,
        "missing": missing,
        "mapping": mapping,
        "ok": (not missing) and (len(kept) <= max_bones),
    }


def _pick_spine_and_limbs(roots, by_name, children):
    if not roots:
        raise ValueError("skeleton has no root bone")
    root = roots[0]
    root_z = by_name[root]["head"][2]
    arms, legs, torso, cur = [], [], [root], root
    while children.get(cur):
        kids = children[cur]
        if len(kids) == 1:
            cur = kids[0]
            torso.append(cur)
            continue
        center = max(kids, key=lambda c: by_name[c]["tail"][2] - abs(by_name[c]["tail"][0]))
        for lat in (k for k in kids if k != center):
            (legs if _is_leg(lat, by_name, root_z) else arms).append(lat)
        if by_name[center]["tail"][2] <= by_name[cur]["tail"][2]:
            break
        cur = center
        torso.append(cur)
    return torso, arms, legs


def _map_arm(start, side, children, mapping):
    chain = _branch_chain(start, children)
    if len(chain) >= 3:
        mapping[chain[0]] = "spine"
        upper, fore = chain[1], chain[2]
    elif len(chain) == 2:
        upper, fore = chain[0], chain[1]
    else:
        upper = fore = chain[0]
    for b in _subtree(start, children):
        if b not in mapping:
            mapping[b] = f"arm.{side}" if b == upper else f"forearm.{side}"


def _map_leg(start, side, children, mapping):
    chain = _branch_chain(start, children)
    thigh = chain[0]
    shin = chain[1] if len(chain) >= 2 else thigh
    for b in _subtree(start, children):
        mapping[b] = f"thigh.{side}" if b == thigh else (f"shin.{side}" if b == shin else f"foot.{side}")


def map_biped(bones, max_bones=32):
    if not bones:
        raise ValueError("empty bone list")
    by_name, children, roots = _build_tree(bones)
    torso, arms, legs = _pick_spine_and_limbs(roots, by_name, children)
    if len(torso) < 2:
        raise ValueError("spine chain too short")
    mapping = {torso[0]: "pelvis", torso[-1]: "head"}
    for b in torso[1:-1]:
        mapping[b] = "spine"
    arm_l, arm_r = _side_pair(arms, by_name, "arm")
    leg_l, leg_r = _side_pair(legs, by_name, "leg")
    _map_arm(arm_l, "L", children, mapping)
    _map_arm(arm_r, "R", children, mapping)
    _map_leg(leg_l, "L", children, mapping)
    _map_leg(leg_r, "R", children, mapping)
    _fill_ancestors(bones, by_name, mapping, "pelvis")
    return _finalize("biped", bones, mapping, max_bones)


def _map_two_seg(start, upper_name, lower_name, children, mapping):
    chain = _branch_chain(start, children)
    upper = chain[0]
    for b in _subtree(start, children):
        mapping[b] = upper_name if b == upper else lower_name


def _map_chain(start, names, children, mapping):
    chain = _branch_chain(start, children)
    for i, node in enumerate(chain):
        mapping[node] = names[min(i, len(names) - 1)]
    for b in _subtree(start, children):
        if b not in mapping:
            mapping[b] = names[-1]


def _classify_branches(root, children, by_name):
    """Find all direct limb branches off the centerline (non-X-centered) and center tips."""
    root_x, root_y, root_z = by_name[root]["head"]
    laterals, fore, aft, visited, queue = [], [], [], {root}, [root]
    while queue:
        cur = queue.pop(0)
        for k in children.get(cur, ()):
            if k in visited:
                continue
            tip = by_name[k]["tail"]
            if abs(tip[0] - root_x) > 0.08:
                laterals.append(k)
            else:
                visited.add(k)
                queue.append(k)
                if tip[1] - root_y > 0.08:
                    fore.append(k)
                elif tip[1] - root_y < -0.08:
                    aft.append(k)
    return visited, laterals, fore, aft, root_z


def _quad_legs(laterals, by_name):
    if len(laterals) < 4:
        raise ValueError(f"quadruped needs >=4 leg branches, found {len(laterals)}")
    by_y = sorted(laterals, key=lambda n: by_name[n]["head"][1], reverse=True)
    front_l, front_r = sorted(by_y[:2], key=lambda n: by_name[n]["head"][0], reverse=True)
    back_l, back_r = sorted(by_y[-2:], key=lambda n: by_name[n]["head"][0], reverse=True)
    return [("leg1", front_l), ("leg2", front_r), ("leg3", back_l), ("leg4", back_r)]


def map_quadruped(bones, max_bones=32):
    if not bones:
        raise ValueError("empty bone list")
    by_name, children, roots = _build_tree(bones)
    root = roots[0]
    center, laterals, fore, aft, _ = _classify_branches(root, children, by_name)
    mapping = {root: "spine.1"}
    if fore:
        front = sorted(fore, key=lambda n: by_name[n]["tail"][1])
        mapping[front[-1]] = "head"
        for n in front[:-1]:
            mapping[n] = "spine.2"
    if aft:
        tail_root = max(aft, key=lambda n: by_name[n]["head"][1])
        _map_chain(tail_root, ["tail.1", "tail.2"], children, mapping)
    for prefix, node in _quad_legs(laterals, by_name):
        _map_two_seg(node, f"{prefix}.upper", f"{prefix}.lower", children, mapping)
    for n in center:
        mapping.setdefault(n, "spine.2")
    _fill_ancestors(bones, by_name, mapping, "spine.1")
    return _finalize("quadruped", bones, mapping, max_bones)


def _spider_angle(node, by_name, origin):
    dx = by_name[node]["tail"][0] - origin[0]
    dy = by_name[node]["tail"][1] - origin[1]
    return math.atan2(dy, dx)


def map_spider(bones, max_bones=32):
    if not bones:
        raise ValueError("empty bone list")
    by_name, children, roots = _build_tree(bones)
    root = roots[0]
    origin = by_name[root]["head"]
    center, laterals, fore, aft, _ = _classify_branches(root, children, by_name)
    if len(laterals) < 8:
        raise ValueError(f"spider needs >=8 leg branches, found {len(laterals)}")
    mapping = {root: "body"}
    if fore:
        mapping[max(fore, key=lambda n: by_name[n]["tail"][1])] = "head"
    if aft:
        mapping[min(aft, key=lambda n: by_name[n]["tail"][1])] = "abdomen"
    ordered = sorted(laterals, key=lambda n: _spider_angle(n, by_name, origin))[:8]
    for i, node in enumerate(ordered, 1):
        _map_two_seg(node, f"leg{i}.upper", f"leg{i}.lower", children, mapping)
    for n in center:
        mapping.setdefault(n, "body")
    _fill_ancestors(bones, by_name, mapping, "body")
    return _finalize("spider", bones, mapping, max_bones)


def map_bird(bones, max_bones=32):
    if not bones:
        raise ValueError("empty bone list")
    by_name, children, roots = _build_tree(bones)
    root = roots[0]
    center, laterals, fore, aft, root_z = _classify_branches(root, children, by_name)
    legs = [n for n in laterals if by_name[n]["tail"][2] < root_z]
    wings = [n for n in laterals if n not in legs]
    mapping = {root: "spine.1"}
    if fore:
        neck_root = min(fore, key=lambda n: by_name[n]["tail"][2])
        _map_chain(neck_root, ["spine.2", "neck.1", "neck.2", "head"], children, mapping)
    if aft:
        tail_root = max(aft, key=lambda n: by_name[n]["head"][1])
        _map_chain(tail_root, ["tail.1", "tail.2", "tail.3"], children, mapping)
    wl, wr = _side_pair(wings, by_name, "wing")
    ll, lr = _side_pair(legs, by_name, "leg")
    _map_two_seg(wl, "wing1.upper", "wing1.lower", children, mapping)
    _map_two_seg(wr, "wing2.upper", "wing2.lower", children, mapping)
    _map_two_seg(ll, "leg1.upper", "leg1.lower", children, mapping)
    _map_two_seg(lr, "leg2.upper", "leg2.lower", children, mapping)
    for n in center:
        mapping.setdefault(n, "spine.2")
    _fill_ancestors(bones, by_name, mapping, "spine.1")
    return _finalize("bird", bones, mapping, max_bones)


MAPPERS = {"biped": map_biped, "quadruped": map_quadruped, "spider": map_spider, "bird": map_bird}


def collapse_weights(vertex_weights, mapping):
    """Merge per-vertex {raw_bone: weight} dicts into family bone names, renormalized to 1.0."""
    out = []
    for i, vw in enumerate(vertex_weights):
        merged = {}
        for bone, w in vw.items():
            if bone not in mapping:
                raise ValueError(f"vertex {i}: unmapped bone {bone!r}")
            if w <= 0.0:
                continue
            dst = mapping[bone]
            merged[dst] = merged.get(dst, 0.0) + float(w)
        total = sum(merged.values())
        if total <= 0.0:
            raise ValueError(f"vertex {i}: zero total weight after collapse")
        out.append({k: v / total for k, v in sorted(merged.items())})
    return out


def _profile_max_bones(profile_path):
    if not profile_path:
        return 32
    return int(load_profile(Path(profile_path)).gates.get("max_bones", 32))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("gate_json", help="UniRig gate.json with bones list")
    ap.add_argument("--family", default="biped", choices=SUPPORTED)
    ap.add_argument("--profile", help="Optional profile TOML (reads gates.max_bones)")
    ap.add_argument("--max-bones", type=int, help="Override max bone limit")
    ap.add_argument("--weights-in", help="Optional JSON list of {bone: weight} per vertex")
    ap.add_argument("--weights-out", help="Output path for collapsed family weights JSON")
    ap.add_argument("--json-out")
    args = ap.parse_args(argv)
    try:
        p = Path(args.gate_json)
        if not p.is_file() or p.stat().st_size == 0:
            raise ValueError(f"missing or empty gate.json: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        cap = args.max_bones if args.max_bones is not None else _profile_max_bones(args.profile)
        rep = MAPPERS[args.family](data.get("bones", []), max_bones=cap)
        if args.weights_in:
            raw_w = json.loads(Path(args.weights_in).read_text(encoding="utf-8"))
            collapsed = collapse_weights(raw_w, rep["mapping"])
            if args.weights_out:
                Path(args.weights_out).write_text(json.dumps(collapsed, indent=2) + "\n", encoding="utf-8")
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
