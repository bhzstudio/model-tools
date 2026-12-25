"""blender -b -P anim_check.py -- <glb> <out.json> [actions=walk,attack,death] [family=<rig family>]: p99.5 edge stretch per
clip (walk_check.py of L6-5, per action; PIPELINE 28.L10-8, sdf_batch.py).

family=: also the gait rule of that family (rig_families.GAITS, #7) on the walk clip. Per foot, its stance phases (one
per cycle; stance = foot_lock.stance on the foot bone's tail height) relative to the first foot vs. the declared phase;
for wings, the downstroke share of a beat and the root->tip lag. Exit 1 when the rule fails (or its bones / the walk
are missing); a family without a rule is listed and passes.
"""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parent / "ai_rig_pipeline"))
import foot_lock as FL  # noqa: E402
import rig_families as RF  # noqa: E402

try:
    import bpy
except ImportError:     # the gait measures below run without Blender (tests)
    bpy = None


def _runs(mask):
    """(start, length) of each run of True, the clip read as a loop (a run may wrap the seam)."""
    n = len(mask)
    if mask.all():
        return [(0, n)]
    start = int(np.argmin(mask))        # a False frame: rotated there, no run wraps
    m = np.roll(mask, -start).astype(int)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], m, [0]))))
    return [((s + start) % n, e - s) for s, e in zip(edges[::2], edges[1::2])]


def stance_phases(z, game_h, period):
    """Phase (0-1 of `period` frames) of the middle of each stance of a foot whose height per frame is z."""
    z = np.asarray(z, float)
    if len(z) < 3:
        return []
    mask = FL.stance(z, float(z.min()), game_h)
    return [((s + (n - 1) / 2) % period) / period for s, n in _runs(mask)]


def _circ(phases):
    """Circular mean of phases in cycles."""
    return float(np.angle(np.exp(2j * np.pi * np.asarray(phases)).mean()) / (2 * np.pi)) % 1.0


def _wrap(x):
    return (x + 0.5) % 1.0 - 0.5


def check_feet(feet, tracks, game_h):
    """feet: foot bone -> declared phase; tracks: bone -> tail height per frame. (ok, foot -> phases per cycle, measured
    and declared phase relative to the first foot)."""
    ref = next(iter(feet))
    z_ref = tracks.get(ref, [])
    if len(z_ref) < 3:
        return False, {"error": f"no track for {ref}"}
    period = len(z_ref) / max(len(stance_phases(z_ref, game_h, len(z_ref))), 1)
    phases = {f: stance_phases(tracks.get(f, []), game_h, period) for f in feet}
    ok, report = True, {}
    for f, want in feet.items():
        rel = _wrap(_circ(phases[f]) - _circ(phases[ref])) if phases[f] and phases[ref] else None
        want = _wrap(want - feet[ref])
        good = rel is not None and abs(_wrap(rel - want)) <= RF.GAIT_TOL
        ok = ok and good
        report[f] = {"phases": [round(p, 3) for p in phases[f]], "rel": None if rel is None else round(rel, 3),
                     "want": round(want, 3), "ok": good}
    return ok, report


def check_wings(wings, tracks):
    """Downstroke share of the tip's height (frames it falls) and the tip's lag behind the root, in beats (phase of
    the beat's harmonic). (ok, report)."""
    if not (len(tracks.get(wings["root"], [])) >= 3 and len(tracks.get(wings["tip"], [])) >= 3):
        return False, {"error": f"no track for {wings['root']} / {wings['tip']}"}
    root, tip = (np.asarray(tracks[wings[k]], float) for k in ("root", "tip"))
    ft, fr = np.fft.rfft(tip - tip.mean()), np.fft.rfft(root - root.mean())
    beats = int(np.argmax(np.abs(ft[1:]))) + 1
    lag = _wrap(float(np.angle(fr[beats]) - np.angle(ft[beats])) / (2 * np.pi))
    down = float(np.mean(np.diff(np.append(tip, tip[0])) < 0))
    ok = down <= RF.DOWN_MAX and 0 < lag <= RF.TIP_LAG_MAX
    return ok, {"beats": beats, "down_share": round(down, 3), "tip_lag": round(lag, 3), "ok": ok}


def rule_bones(rule):
    return list(rule.get("feet", {})) + [rule["wings"][k] for k in ("root", "tip") if "wings" in rule]


def check_gait(family, tracks, game_h):
    """(ok, report) of the family's GAITS rule on the walk tracks (bone -> tail height per frame)."""
    rule = RF.GAITS.get(family)
    if rule is None:
        return True, {"family": family, "rule": None}
    ok_f, feet = check_feet(rule["feet"], tracks, game_h) if "feet" in rule else (True, {})
    ok_w, wings = check_wings(rule["wings"], tracks) if "wings" in rule else (True, {})
    return ok_f and ok_w, {"family": family, "feet": feet, "wings": wings, "ok": ok_f and ok_w}


def _gait(arm, family, game_h):
    """Sample the rule's bone tails over the walk clip (world z) and check them."""
    rule = RF.GAITS.get(family)
    act = next((a for a in bpy.data.actions if "walk" in a.name.lower()), None)
    if rule is None:
        return check_gait(family, {}, game_h)
    if act is None:
        return False, {"family": family, "error": "no walk action"}
    arm.animation_data.action = act
    names = [n for n in rule_bones(rule) if n in arm.pose.bones]
    tracks = {n: [] for n in names}
    for f in range(int(round(act.frame_range[0])), int(round(act.frame_range[1]))):
        bpy.context.scene.frame_set(f)
        for n in names:
            tracks[n].append((arm.matrix_world @ arm.pose.bones[n].tail).z)
    return check_gait(family, tracks, game_h)


def _verts(mesh):
    ev = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
    m = ev.to_mesh()
    p = np.array([v.co[:] for v in m.vertices])
    ed = np.array([e.vertices[:] for e in m.edges])
    ev.to_mesh_clear()
    return p, ed


def _stretch(arm, mesh, act):
    arm.animation_data.action = act
    f0, f1 = int(act.frame_range[0]), int(act.frame_range[1])
    bpy.context.scene.frame_set(f0)
    rest, edges = _verts(mesh)
    rl = np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1) + 1e-9
    key = {}
    for i, p in enumerate(np.round(rest / 1e-4).astype(np.int64)):
        key.setdefault(tuple(p), []).append(i)
    groups = [g for g in key.values() if len(g) > 1]
    worst, split = 0.0, 0.0
    for f in np.linspace(f0, f1, 12).astype(int):
        bpy.context.scene.frame_set(int(f))
        p, _ = _verts(mesh)
        r = np.linalg.norm(p[edges[:, 0]] - p[edges[:, 1]], axis=1) / rl
        worst = max(worst, float(np.percentile(r, 99.5)))
        for g in groups:
            split = max(split, float(np.ptp(p[g], axis=0).max()))
    return {"action": act.name, "edges": len(edges), "p99.5_stretch": round(worst, 3), "max_dup_split": round(split, 5)}


def main():
    rest_args = sys.argv[sys.argv.index("--") + 1:]
    glb, out = rest_args[0], rest_args[1]
    want = next((a[8:].split(",") for a in rest_args if a.startswith("actions=")), ["walk", "attack", "death"])
    family = next((a[7:] for a in rest_args if a.startswith("family=")), None)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    meshes = [o for o in bpy.data.objects if o.type == "MESH" and not o.name.startswith(("Icosphere", "outline", "face"))]
    assert len(meshes) == 1, [m.name for m in meshes]
    mesh = meshes[0]
    arm.animation_data_create()
    arm.data.pose_position = "POSE"
    res = {}
    for w in want:
        act = next((a for a in bpy.data.actions if w in a.name.lower()), None)
        res[w] = None if act is None else _stretch(arm, mesh, act)
    ok = True
    if family:
        ok, res["gait"] = _gait(arm, family, mesh.dimensions.z)
    open(out, "w").write(json.dumps(res))
    print("ANIMCHECK", json.dumps(res))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
