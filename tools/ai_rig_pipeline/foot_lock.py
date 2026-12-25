"""Foot lock (#1): a planted foot does not slide on the ground.

Usage:
  python tools/ai_rig_pipeline/foot_lock.py <anim_3d.json> (-o out.json | --write)

The bind pose is the gate.json beside the clip (retarget_unirig.py GATE_JSON: bind mesh + named bones).
1. Contacts: per leg, the bind vertices nearest its last bone; the sole is the band SOLE_BAND above the FLOOR_K-th
   lowest of them (several samples, so one low ornament does not set the floor); heel / sole / toe = the two ends
   and the middle of the sole along its long horizontal axis, kept as offsets from the ankle (shin tail) that turn
   with the last bone. Without gate.json the contact is the last bone tail.
2. Stance per frame: contact height over floor_z under ENTER_H and vertical speed under ENTER_V enters; height over
   EXIT_H or speed over EXIT_V leaves (EXIT > ENTER, so a noisy contact does not flicker).
3. Treadmill: game clips are in-place, so the ground under a planted foot moves backward. Its velocity is the
   clip's declared "treadmill" [vx, vy] (m/frame), 0 when the pelvis travels (root motion), else the median contact
   velocity over steps inside a stance. Pins and foot_slide_cm live in that moving ground.
4. Lock: the contact xy is stored on stance entry and carried by the treadmill; each stance frame the body drops until every planted leg reaches
   its target (pelvis clamp), then thigh / shin are solved by two-bone IK with the knee on its animated side; bones
   below the shin follow the ankle.
foot_slide_cm (anim_gate.py) is the largest horizontal contact travel inside one stance off the treadmill, in cm.
"""

import argparse
import json
import os
import sys

import numpy as np

LEGS = ("LEG_R", "LEG_L")
FLOOR_K = 5  # a foot's floor is its FLOOR_K-th lowest bind vertex
SOLE_BAND = 0.01  # x game_h: vertices this close above the foot floor are the sole
END_FRAC = 0.2  # heel / toe = sole vertices in the first / last fifth of the foot's long axis
ENTER_H, EXIT_H = 0.006, 0.012  # x game_h: contact height over floor_z to enter / leave stance
ENTER_V, EXIT_V = 0.002, 0.006  # x game_h per frame: vertical contact speed to enter / leave stance
REACH = 0.999  # a planted leg is solved at most this fraction of thigh + shin long
ROOT_TOL = 0.02  # x game_h: pelvis travel under this = in-place clip (the game moves the unit)
LOCK_ITERS = 3  # re-aim after IK turned the last bone (2-bone legs carry the foot on the shin)


def _v(p) -> np.ndarray:
    return np.asarray(p, float)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _perp(v: np.ndarray, u: np.ndarray) -> np.ndarray | None:
    w = v - (v @ u) * u
    n = float(np.linalg.norm(w))
    return w / n if n > 1e-6 else None


def swing_quat(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Shortest rotation (wxyz) taking direction a to direction b."""
    a, b = _unit(a), _unit(b)
    q = np.concatenate(([1.0 + a @ b], np.cross(a, b)))
    return _unit(q) if q[0] > 1e-9 else np.array([1.0, 0.0, 0.0, 0.0])


def quat_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def quat_mul(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    w1, v1, w2, v2 = p[0], p[1:], q[0], q[1:]
    return np.concatenate(([w1 * w2 - v1 @ v2], w1 * v2 + w2 * v1 + np.cross(v1, v2)))


def _seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    t = np.clip((p - a) @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def _sole_points(foot: np.ndarray, game_h: float) -> np.ndarray:
    """(3, 3) heel, sole centre, toe of one foot's bind vertices."""
    floor = np.sort(foot[:, 2])[FLOOR_K - 1]
    sole = foot[(foot[:, 2] >= floor) & (foot[:, 2] <= floor + SOLE_BAND * game_h)]
    xy = sole[:, :2] - sole[:, :2].mean(0)
    t = xy @ np.linalg.svd(xy, full_matrices=False)[2][0]
    lo, hi = np.quantile(t, [END_FRAC, 1 - END_FRAC])
    return np.array([sole[t <= lo].mean(0), sole.mean(0), sole[t >= hi].mean(0)])


def bind_contacts(bind: dict, leg_names: dict, game_h: float) -> dict:
    """leg -> (heel / sole / toe offsets from the bind ankle, bind direction of the leg's last bone)."""
    mesh = _v(bind["mesh"])
    bones = {b["name"]: b for b in bind["bones"]}
    dist = np.stack([_seg_dist(mesh, _v(b["head"]), _v(b["tail"])) for b in bind["bones"]])
    nearest = np.array([b["name"] for b in bind["bones"]])[dist.argmin(0)]
    out = {}
    for leg, names in leg_names.items():
        foot = mesh[nearest == names[-1]]
        if len(foot) < FLOOR_K:
            raise SystemExit(f"foot_lock: {leg}: {len(foot)} bind vertices on {names[-1]}, need >= {FLOOR_K}")
        last = bones[names[-1]]
        out[leg] = (_sole_points(foot, game_h) - _v(bones[names[1]]["tail"]), _v(last["tail"]) - _v(last["head"]))
    return out


def leg_specs(d: dict, bind: dict | None) -> dict:
    """leg -> contact spec for bind_contacts legs, None = last bone tail when there is no bind pose."""
    legs = [k for k in LEGS if len(d["frames"][0].get(k, [])) >= 2]
    if not legs:
        raise SystemExit("foot_lock: no LEG_R / LEG_L chain of >= 2 bones in the clip")
    if bind is None:
        return dict.fromkeys(legs)
    names = {k: [e.get("name") for e in d["frames"][0][k]] for k in legs}
    known = {b["name"] for b in bind["bones"]}
    missing = [n for k in legs for n in names[k] if n not in known]
    if missing:
        raise SystemExit(f"foot_lock: leg bones missing from the bind pose: {missing}")
    return bind_contacts(bind, names, float(d["game_h"]))


def load_json(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"foot_lock: cannot read {path}: {exc}") from exc


def bind_beside(anim_path: str) -> dict | None:
    path = os.path.join(os.path.dirname(os.path.abspath(anim_path)), "gate.json")
    return load_json(path) if os.path.exists(path) else None


def contact_points(leg: list, spec) -> np.ndarray:
    """(P, 3) world contact points of one leg in one frame."""
    if spec is None:
        return _v(leg[-1]["tail"])[None]
    offsets, bind_dir = spec
    turn = quat_mat(swing_quat(bind_dir, _v(leg[-1]["tail"]) - _v(leg[-1]["head"])))
    return _v(leg[1]["tail"]) + offsets @ turn.T


def stance(z: np.ndarray, floor_z: float, game_h: float) -> np.ndarray:
    h = (z - floor_z) / game_h
    v = np.abs(np.gradient(z)) / game_h
    on, out = False, []
    for hi, vi in zip(h, v):
        on = bool(hi < EXIT_H and vi < EXIT_V) if on else bool(hi < ENTER_H and vi < ENTER_V)
        out.append(on)
    return np.array(out)


def contact_track(d: dict, leg: str, spec) -> tuple[np.ndarray, np.ndarray]:
    """(contact xy per frame, stance mask)."""
    pts = [contact_points(f[leg], spec) for f in d["frames"]]
    xy = np.array([p[:, :2].mean(0) for p in pts])
    return xy, stance(np.array([p[:, 2].min() for p in pts]), float(d["floor_z"]), float(d["game_h"]))


def treadmill(d: dict, tracks: dict) -> np.ndarray:
    """Ground velocity (xy per frame) under the feet: the clip's declared "treadmill"; 0 when the pelvis travels
    (root motion, the ground is still); else, for an in-place clip, the median stance contact velocity."""
    if "treadmill" in d:
        return _v(d["treadmill"])
    pelvis = _v([d["frames"][-1]["PELVIS"]["head"][:2], d["frames"][0]["PELVIS"]["head"][:2]])
    if np.linalg.norm(pelvis[0] - pelvis[1]) > ROOT_TOL * float(d["game_h"]):
        return np.zeros(2)
    vel = np.concatenate([np.diff(xy, axis=0)[mask[:-1] & mask[1:]] for xy, mask in tracks.values()])
    return np.median(vel, axis=0) if len(vel) else np.zeros(2)


def pins(xy: np.ndarray, mask: np.ndarray, ground_v: np.ndarray) -> list:
    """Per frame: where the contact belongs (its stance entry point carried by the ground), None in swing."""
    out, ref, start = [], None, 0
    for i, (on, p) in enumerate(zip(mask, xy)):
        if on and ref is None:
            ref, start = p, i
        ref = ref if on else None
        out.append(None if ref is None else ref + ground_v * (i - start))
    return out


def ground(d: dict, bind: dict | None) -> tuple[dict, dict, np.ndarray]:
    """(leg specs, leg -> (contact xy, pins), treadmill velocity)."""
    specs = leg_specs(d, bind)
    tracks = {leg: contact_track(d, leg, spec) for leg, spec in specs.items()}
    v = treadmill(d, tracks)
    return specs, {leg: (xy, pins(xy, mask, v)) for leg, (xy, mask) in tracks.items()}, v


def foot_slide_cm(d: dict, bind: dict | None = None) -> float:
    """Largest horizontal contact travel inside one stance, relative to the treadmill, in cm."""
    worst = 0.0
    for xy, pin in ground(d, bind)[1].values():
        worst = max([worst] + [float(np.linalg.norm(p - q)) for p, q in zip(xy, pin) if q is not None])
    return round(100.0 * worst, 2)


def _set_bone(e: dict, head: np.ndarray, tail: np.ndarray) -> None:
    if "quat" in e:
        turn = swing_quat(_v(e["tail"]) - _v(e["head"]), tail - head)
        e["quat"] = [round(float(c), 6) for c in quat_mul(turn, _v(e["quat"]))]
    e["head"], e["tail"] = head.tolist(), tail.tolist()


def solve_leg(leg: list, target: np.ndarray, bend_hint: np.ndarray) -> None:
    """Two-bone IK: hip fixed, ankle to target (or as far as the leg reaches), knee on its current side."""
    hip, knee0, ankle0 = _v(leg[0]["head"]), _v(leg[0]["tail"]), _v(leg[1]["tail"])
    a, b = np.linalg.norm(knee0 - hip), np.linalg.norm(ankle0 - knee0)
    u = _unit(target - hip)
    dist = float(np.clip(np.linalg.norm(target - hip), abs(a - b) + 1e-6, a + b))
    bend = _perp(knee0 - hip, _unit(ankle0 - hip))  # the knee keeps its animated bend plane
    n = _perp(bend_hint if bend is None else bend, u)
    cos = (a * a + dist * dist - b * b) / (2 * a * dist)
    knee = hip + a * (cos * u + (np.sqrt(max(0.0, 1 - cos * cos)) * n if n is not None else 0.0))
    ankle = hip + dist * u
    _set_bone(leg[0], hip, knee)
    _set_bone(leg[1], knee, ankle)
    for e in leg[2:]:
        e["head"], e["tail"] = (_v(e["head"]) + ankle - ankle0).tolist(), (_v(e["tail"]) + ankle - ankle0).tolist()


def _ankle_target(leg: list, spec, pin: np.ndarray) -> np.ndarray:
    c = contact_points(leg, spec)
    return _v(leg[1]["tail"]) + np.append(pin - c[:, :2].mean(0), 0.0)


def pelvis_drop(leg: list, target: np.ndarray) -> float:
    """How far the hip must come down for the leg to reach target (REACH of thigh + shin)."""
    hip = _v(leg[0]["head"])
    r = REACH * (np.linalg.norm(_v(leg[0]["tail"]) - hip) + np.linalg.norm(_v(leg[1]["tail"]) - _v(leg[1]["head"])))
    dh = float(np.linalg.norm((target - hip)[:2]))
    return max(0.0, float(hip[2] - target[2]) - np.sqrt(max(r * r - dh * dh, 0.0)))


def _shift_z(frame: dict, dz: float) -> None:
    for val in frame.values():
        for e in val if isinstance(val, list) else [val]:
            e["head"] = [e["head"][0], e["head"][1], e["head"][2] + dz]
            e["tail"] = [e["tail"][0], e["tail"][1], e["tail"][2] + dz]


def _mean_bend(frames: list, leg: str) -> np.ndarray:
    """Summed knee offset off the hip-ankle line: the side a straight-legged frame bends to."""
    hips, knees, ankles = (np.array([f[leg][i][k] for f in frames], float)
                           for i, k in ((0, "head"), (0, "tail"), (1, "tail")))
    u = (ankles - hips) / np.linalg.norm(ankles - hips, axis=1, keepdims=True)
    w = knees - hips
    return (w - (w * u).sum(1, keepdims=True) * u).sum(0)


def _drop_pelvis(frame: dict, drop: float, swing_legs: list, bends: dict) -> None:
    """Lowers the body; swing feet stay where they were (re-solved), so the drop never moves a foot."""
    keep = {leg: _v(frame[leg][1]["tail"]) for leg in swing_legs}
    _shift_z(frame, -drop)
    for leg, ankle in keep.items():
        solve_leg(frame[leg], ankle, bends[leg])


def lock(d: dict, bind: dict | None = None) -> int:
    """Pins every stance contact where its stance began; returns the number of pinned leg-frames."""
    frames, (specs, tracks, _) = d["frames"], ground(d, bind)
    pinned = {leg: pin for leg, (_, pin) in tracks.items()}
    bends = {leg: _mean_bend(frames, leg) for leg in specs}
    count = 0
    for i, f in enumerate(frames):
        planted = {leg: p[i] for leg, p in pinned.items() if p[i] is not None}
        if not planted:
            continue
        drop = max(pelvis_drop(f[leg], _ankle_target(f[leg], specs[leg], pin)) for leg, pin in planted.items())
        if drop > 0:
            _drop_pelvis(f, drop, [leg for leg in specs if leg not in planted], bends)
        for leg, pin in planted.items():
            for _ in range(LOCK_ITERS):
                solve_leg(f[leg], _ankle_target(f[leg], specs[leg], pin), bends[leg])
        count += len(planted)
    return count


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("anim_3d")
    out = ap.add_mutually_exclusive_group(required=True)
    out.add_argument("-o", "--out", help="write the locked clip here")
    out.add_argument("--write", action="store_true", help="rewrite anim_3d in place")
    args = ap.parse_args()
    d = load_json(args.anim_3d)
    if not d.get("frames") or len(d["frames"]) < 2:
        raise SystemExit(f"foot_lock: {args.anim_3d}: need >= 2 frames")
    bind = bind_beside(args.anim_3d)
    before = foot_slide_cm(d, bind)
    count = lock(d, bind)
    after = foot_slide_cm(d, bind)
    with open(args.anim_3d if args.write else args.out, "w", encoding="utf-8") as fh:
        json.dump(d, fh)
    print(f"FOOT_LOCK pinned={count} foot_slide_cm {before} -> {after} treadmill={ground(d, bind)[2].round(4).tolist()}"
          f" bind={'gate.json' if bind else 'none'}")
    sys.exit(0)


if __name__ == "__main__":
    main()
