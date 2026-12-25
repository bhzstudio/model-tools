"""Deterministic 2D + 3D biomechanical animation gate for bipedal clips.

Usage:
  python tools/ai_rig_pipeline/anim_gate.py <outdir> <name> [--clip walk|run|idle|attack|die] [--anim-3d path]
      [--max-<metric> N ...] [--fix-flips]

Motion metrics (#15), per bone tail in world space from anim_3d.json, written under metrics.motion:
  rotation_flips  neighbour quaternions (bone "quat", wxyz) with dot < 0; --fix-flips negates them and rewrites the json
  pops            frame step > POP_K x the bone's median moving step, outside its "contacts" {bone: [frame, ...]}
  start_stops     speed drops to ~0 for < MIN_REST_STEPS steps and comes back
  hold_drift      travel inside the declared "holds" {bone: [[first, last], ...]}, in game_h units
  overshoots      gestures (between rests) that pass their end pose and come back
  ballistic_err   "ballistic": {"bone", "frames": [first, last]} + "fps": |2a + g| / g of the parabola fit on height
  foot_slide_cm   largest horizontal foot-contact travel inside one stance (foot_lock.py, #1; --max-slide-cm)
  reversals       turns (neighbour steps with dot < 0) in a run of > 2 within REVERSAL_S, outside contacts: jitter or
                  pop (#12, tools/blender/motion_trace.py paints them); needs "fps", a limit without it fails
Thresholds: LIMITS (None = report only).

Exits 0 on PASS, 1 on FAIL.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
from PIL import Image

from foot_lock import bind_beside, foot_slide_cm

MAX_GROUND_DRIFT_3D = 0.03
MIN_MOTION_RATIO = 0.015

POP_K = 4.0  # a step this many times the bone's median moving step is a pop
REST_FRAC = 0.05  # speed under this fraction of the bone's peak = stopped
MIN_REST_STEPS = 3  # a stop this long (or touching a clip end) is a rest; shorter ones are start_stops
STILL_M = 1e-4  # a bone whose peak step is under this never moves
OVERSHOOT_TOL = 0.10  # passing the gesture's end pose by more than this fraction of its travel
G_GAME = 9.81  # m/s^2; anim_3d positions are metres at game scale (override with top-level "g")
REVERSAL_S = 0.25  # seconds inside which more than 2 turns of one bone are a reversal run
REVERSAL_RUN = 3
LIMITS = {"rotation_flips": 0, "pops": 0, "start_stops": None, "hold_drift": 0.01, "overshoots": None,
          "ballistic_err": 0.15, "foot_slide_cm": None, "reversals": None}
LIMIT_ALIASES = {"foot_slide_cm": ("--max-slide-cm",)}


def load_frames(outdir: str, name: str):
    paths = sorted(glob.glob(os.path.join(outdir, f"{name}_f[0-9][0-9].png")))
    return paths, [np.array(Image.open(p).convert("RGBA")) for p in paths]


def measure_boxes(frames: list[np.ndarray]) -> list[dict | None]:
    boxes = []
    for arr in frames:
        ys, xs = np.where(arr[:, :, 3] > 128)
        if len(xs) == 0:
            boxes.append(None)
            continue
        boxes.append({
            "w": int(xs.max() - xs.min() + 1),
            "h": int(ys.max() - ys.min() + 1),
            "y1": int(ys.max()),
            "area": int(len(xs)),
        })
    return boxes


def max_motion_ratio(frames: list[np.ndarray], boxes: list[dict]) -> float:
    if len(frames) < 2:
        return 0.0
    ref_area = max(b["area"] for b in boxes)
    best = 0.0
    for i in range(len(frames)):
        for j in range(i + 1, len(frames)):
            diff = np.abs(frames[i].astype(np.int16) - frames[j].astype(np.int16)).max(axis=2)
            best = max(best, int((diff > 20).sum()) / max(ref_area, 1))
    return best


def check_2d_stride(boxes: list[dict], has_3d: bool, clip: str) -> list[str]:
    fails = []
    ws = [b["w"] for b in boxes]
    hs = [b["h"] for b in boxes]
    bots = [b["y1"] for b in boxes]
    h_max = max(hs)
    max_w = 1.75 if has_3d else 1.40
    min_h = 0.82 if has_3d else 0.86
    max_g = (0.20 if clip == "run" else 0.17) if has_3d else 0.14
    if max(ws) / max(min(ws), 1) > max_w:
        fails.append(f"2D squat/splay: width ratio > {max_w:.2f}")
    if min(hs) / max(h_max, 1) < min_h:
        fails.append(f"2D height collapse: min/max < {min_h:.2f}")
    if (max(bots) - min(bots)) / max(h_max, 1) > max_g:
        fails.append(f"2D ground drift > {max_g:.2f}H")
    return fails


def _extract_3d_signals(frames: list[dict]) -> dict:
    return {
        "ankle_ry": np.array([f["LEG_R"][1]["tail"][1] for f in frames]),
        "ankle_ly": np.array([f["LEG_L"][1]["tail"][1] for f in frames]),
        "knee_dx": np.array([abs(f["LEG_R"][0]["tail"][0] - f["LEG_L"][0]["tail"][0]) for f in frames]),
        "hip_dx": float(np.mean([abs(f["LEG_R"][0]["head"][0] - f["LEG_L"][0]["head"][0]) for f in frames])),
        "pelvis_z": np.array([f["PELVIS"]["head"][2] for f in frames]),
        "hand_gap": float(np.min([f["ARM_R"][1]["tail"][0] - f["ARM_L"][1]["tail"][0] for f in frames])),
        "low_foot_z": np.array([min(f["LEG_R"][-1]["tail"][2], f["LEG_L"][-1]["tail"][2]) for f in frames]),
        "high_foot_z": np.array([max(f["LEG_R"][-1]["tail"][2], f["LEG_L"][-1]["tail"][2]) for f in frames]),
    }


def _check_stride_3d(sig: dict, game_h: float, floor_z: float, clip: str, frames: list[dict]) -> list[str]:
    fails = []
    sr = float(sig["ankle_ry"].max() - sig["ankle_ry"].min())
    sl = float(sig["ankle_ly"].max() - sig["ankle_ly"].min())
    corr = float(np.corrcoef(sig["ankle_ry"], sig["ankle_ly"])[0, 1]) if sr > 1e-4 and sl > 1e-4 else 0.0
    if sr < 0.08 * game_h or sl < 0.08 * game_h:
        fails.append(f"3D tiny stride: R={sr:.3f}m L={sl:.3f}m")
    if corr > -0.65:
        fails.append(f"3D legs not alternating: corr={corr:.2f}")
    if abs(sr - sl) > 0.05 * game_h:
        fails.append(f"3D uneven stride: R={sr:.3f}m vs L={sl:.3f}m")
    if float(sig["knee_dx"].max()) / max(sig["hip_dx"], 1e-4) > 1.35:
        fails.append("3D knee frog-splay > 1.35x hip width")
    if float(sig["pelvis_z"].max() - sig["pelvis_z"].min()) / game_h > 0.08:
        fails.append("3D pelvis bob > 0.08H")
    if float(floor_z - sig["low_foot_z"].min()) / game_h > MAX_GROUND_DRIFT_3D:
        fails.append("3D foot sinks below floor")
    if clip == "run":
        leg_h = max(float(frames[0]["LEG_R"][0]["head"][2] - floor_z), 0.25)
        if float(sig["high_foot_z"].max() - floor_z) < max(0.025, min(0.050, leg_h * 0.06)):
            fails.append("3D run lacks swing foot lift")
    return fails


def _entries(frame: dict):
    for key, val in frame.items():
        if isinstance(val, list):
            for i, e in enumerate(val):
                yield e.get("name", f"{key}.{i}"), e
        else:
            yield key, val


def bone_tracks(frames: list[dict]) -> tuple[dict, dict]:
    """name -> tail positions (N, 3); name -> quaternions (N, 4) for bones that carry one every frame."""
    pos, quat = {}, {}
    for frame in frames:
        for name, e in _entries(frame):
            pos.setdefault(name, []).append(e["tail"])
            if "quat" in e:
                quat.setdefault(name, []).append(e["quat"])
    return ({n: np.array(p, float) for n, p in pos.items()},
            {n: np.array(q, float) for n, q in quat.items() if len(q) == len(frames)})


def rotation_flips(q: np.ndarray) -> int:
    return int((np.einsum("ij,ij->i", q[:-1], q[1:]) < 0).sum())


def fix_flips(q: np.ndarray) -> np.ndarray:
    q = q.copy()
    for i in range(1, len(q)):
        if np.dot(q[i - 1], q[i]) < 0:
            q[i] = -q[i]
    return q


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.diff(np.concatenate(([0], mask.astype(int), [0])))
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


def stop_runs(steps: np.ndarray, free: np.ndarray) -> tuple[list, list]:
    """(rests, start_stops) as half-open step ranges; a bone that never moves has neither."""
    if steps.max() < STILL_M:
        return [], []
    runs = _runs(steps < REST_FRAC * steps.max())
    rests = [r for r in runs if r[1] - r[0] >= MIN_REST_STEPS or r[0] == 0 or r[1] == len(steps)]
    return rests, [r for r in runs if r not in rests and free[r[0]:r[1]].all()]


def pops(steps: np.ndarray, free: np.ndarray) -> int:
    moving = steps[free & (steps > STILL_M)]
    return int((steps[free] > POP_K * np.median(moving)).sum()) if len(moving) else 0


def overshoots(p: np.ndarray, rests: list) -> int:
    """Gestures run from one rest to the next; the pose where the next rest starts is the target."""
    count, start = 0, 0
    for r0, r1 in rests:
        d = p[r0] - p[start]
        travel = float(d @ d)
        if r0 > start and travel > STILL_M ** 2:
            count += int(((p[start:r0 + 1] - p[start]) @ d / travel).max() > 1 + OVERSHOOT_TOL)
        start = r1
    return count


def reversal_frames(p: np.ndarray, free: np.ndarray, fps: float) -> list[int]:
    """Frames where the path turns back (dot of the steps around it < 0, both moving and free) and that sit in a
    window of REVERSAL_S holding at least REVERSAL_RUN such turns."""
    d = np.diff(p, axis=0)
    ok = (np.linalg.norm(d, axis=1) > STILL_M) & free
    turns = np.flatnonzero((np.einsum("ij,ij->i", d[:-1], d[1:]) < 0) & ok[:-1] & ok[1:]) + 1
    span = REVERSAL_S * fps
    hot = set()
    for t in turns:
        run = turns[(turns >= t) & (turns <= t + span)]
        if len(run) >= REVERSAL_RUN:
            hot.update(run.tolist())
    return sorted(hot)


def hold_drift(p: np.ndarray, holds: list) -> float:
    return max((float(np.linalg.norm(p[a:b + 1] - p[a], axis=1).max()) for a, b in holds), default=0.0)


def bone_motion(p: np.ndarray, contacts: list, holds: list, game_h: float, fps: float | None = None) -> dict:
    steps = np.linalg.norm(np.diff(p, axis=0), axis=1)
    touch = np.isin(np.arange(len(p)), contacts)
    free = ~(touch[:-1] | touch[1:])
    rests, blips = stop_runs(steps, free)
    out = {"pops": pops(steps, free), "start_stops": len(blips), "overshoots": overshoots(p, rests),
           "hold_drift": round(hold_drift(p, holds) / game_h, 4)}
    if fps:
        out["reversals"] = len(reversal_frames(p, free, float(fps)))
    return out


def ballistic_fit(d: dict, pos: dict) -> dict:
    """Parabola z = a t^2 + b t + c on the declared airborne frames; the acceleration is 2a, never a."""
    spec, g = d["ballistic"], float(d.get("g", G_GAME))
    first, last = spec["frames"]
    z = pos[spec["bone"]][first:last + 1, 2]
    a = float(np.polyfit(np.arange(len(z)) / float(d["fps"]), z, 2)[0])
    return {"ballistic_accel": round(2 * a, 3), "ballistic_g": g, "ballistic_err": round(abs(2 * a + g) / g, 4)}


def motion_metrics(d: dict, fix: bool = False) -> dict:
    """Per-bone and per-clip motion metrics; fix=True also repairs quaternion flips inside d."""
    pos, quats = bone_tracks(d["frames"])
    contacts, holds, fps = d.get("contacts", {}), d.get("holds", {}), d.get("fps")
    bones = {n: bone_motion(p, contacts.get(n, []), holds.get(n, []), float(d["game_h"]), fps)
             for n, p in pos.items()}
    fixed = 0
    for n, q in quats.items():
        if fix:
            fixed += rotation_flips(q)
            q = fix_flips(q)
            _store_quats(d["frames"], n, q)
        bones[n]["rotation_flips"] = rotation_flips(q)
    summed = ("rotation_flips", "pops", "start_stops", "overshoots") + (("reversals",) if fps else ())
    clip = {k: sum(b.get(k, 0) for b in bones.values()) for k in summed}
    clip["hold_drift"] = max((b["hold_drift"] for b in bones.values()), default=0.0)
    clip["rotation_flips_fixed"] = fixed
    if "ballistic" in d:
        clip.update(ballistic_fit(d, pos))
    return {"clip": clip, "bones": bones}


def _store_quats(frames: list[dict], name: str, q: np.ndarray) -> None:
    for i, frame in enumerate(frames):
        for n, e in _entries(frame):
            if n == name:
                e["quat"] = [round(float(v), 6) for v in q[i]]


def motion_fails(clip: dict, limits: dict) -> list[str]:
    fails = [f"3D {k}={clip[k]} > max {lim}" for k, lim in limits.items()
             if lim is not None and k in clip and clip[k] > lim]
    if limits.get("reversals") is not None and "reversals" not in clip:
        fails.append("3D reversals: no fps in anim_3d.json to time them")
    return fails


def check_3d_biomechanics(path: str | None, clip: str, limits: dict = LIMITS,
                          fix: bool = False) -> tuple[list[str], dict]:
    if not path or not os.path.exists(path):
        return [], {}
    d = json.load(open(path, encoding="utf-8"))
    game_h, floor_z, frames = float(d["game_h"]), float(d["floor_z"]), d["frames"]
    motion = motion_metrics(d, fix)
    motion["clip"]["foot_slide_cm"] = foot_slide_cm(d, bind_beside(path))
    if fix and motion["clip"]["rotation_flips_fixed"]:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(d, fh)
    sig = _extract_3d_signals(frames)
    fails = _check_stride_3d(sig, game_h, floor_z, clip, frames) if clip in ("walk", "run") else []
    fails.extend(motion_fails(motion["clip"], limits))
    if clip in ("walk", "run", "idle") and sig["hand_gap"] < sig["hip_dx"] * 1.15:
        fails.append(f"3D hands clumping near centerline: {sig['hand_gap']:.3f}m")
    if clip == "die" and frames[-1]["HEAD"]["tail"][2] > floor_z + 0.50 * game_h:
        fails.append("3D die does not reach ground")
    info = {
        "hip_width_m": round(sig["hip_dx"], 3),
        "min_hand_gap_m": round(sig["hand_gap"], 3),
        "planted_foot_z_span_m": round(float(sig["low_foot_z"].max() - sig["low_foot_z"].min()), 4),
        "motion": motion,
    }
    return fails, info


def run_gate(outdir: str, name: str, clip: str = "walk", anim_3d: str | None = None,
             limits: dict = LIMITS, fix_flips: bool = False):
    _, frames = load_frames(outdir, name)
    if len(frames) < 2:
        return False, [f"need >=2 frames matching {outdir}/{name}_fNN.png"], {}
    boxes = measure_boxes(frames)
    if any(b is None for b in boxes):
        return False, ["empty transparent frames detected"], {}
    fails = []
    motion = max_motion_ratio(frames, boxes)
    if clip != "idle" and motion < MIN_MOTION_RATIO:
        fails.append(f"frozen animation: diff={motion:.4f}")
    a3d = anim_3d or os.path.join(outdir, "anim_3d.json")
    has_3d = bool(a3d and os.path.exists(a3d))
    if clip in ("walk", "run"):
        fails.extend(check_2d_stride(boxes, has_3d, clip))
    f3d, info3d = check_3d_biomechanics(a3d, clip, limits, fix_flips)
    fails.extend(f3d)
    return len(fails) == 0, fails, {"clip": clip, "frames": len(frames), "motion_ratio": round(motion, 4), **info3d}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("outdir")
    ap.add_argument("name")
    ap.add_argument("--clip", default="walk", choices=("walk", "run", "idle", "attack", "die"))
    ap.add_argument("--anim-3d", default=None)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--fix-flips", action="store_true", help="negate flipped quaternions and rewrite --anim-3d")
    for key, default in LIMITS.items():
        ap.add_argument(f"--max-{key.replace('_', '-')}", *LIMIT_ALIASES.get(key, ()), type=float, default=default,
                        dest=f"max_{key}")
    args = ap.parse_args()

    limits = {k: getattr(args, f"max_{k}") for k in LIMITS}
    ok, fails, metrics = run_gate(args.outdir, args.name, args.clip, args.anim_3d, limits, args.fix_flips)
    result = {"status": "PASS" if ok else "FAIL", "fails": fails, "metrics": metrics}
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
    print("ANIM_GATE", result["status"])
    for f in fails:
        print("  -", f)
    print("METRICS", json.dumps(metrics))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
