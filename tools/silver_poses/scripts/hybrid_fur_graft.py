"""Hybrid fur graft: chunky tapered fur tufts on a rigged mesh, plus wind/lag bones.

Standalone Blender 5.2 module. Does not import unirig_*.py (those run at import time).

API
  graft_fur(mesh_obj, arm_obj, rig_dict, preset="wolf", seed=42) -> FurGraft object
  pose_wind(arm_obj, phase, strength=1.0)

rig_dict maps role -> bone name. Used keys (first present wins):
  forward/up: HEAD and TAIL (forward = horizontal(HEAD tip - TAIL base), up = +Z)
  mane anchor: CHEST, SPINE, ROOT
  tail anchor: TAIL, PELVIS, ROOT

Colour: the image on Principled Base Color is sampled at each root UV. Tufts are binned into
16 colour columns; rows 0..15 run dark (root) to light (tip). FurGraft uses one 16x16 packed
palette image, so Workbench TEXTURE shows real colours.

Smoke test (exits non-zero on failure):
  /opt/homebrew/bin/blender -b --python-exit-code 1 -P scripts/hybrid_fur_graft.py
"""

import math
import os
import random
from types import SimpleNamespace

import bpy
import numpy as np
from mathutils import Matrix, Vector

FUR_BONES = ("fur_mane_a", "fur_mane_b", "fur_tail_a", "fur_tail_b")
MANE = ("fur_mane_a", "fur_mane_b")
TAIL = ("fur_tail_a", "fur_tail_b")
PALETTE_N = 16
SEGMENTS = 3
SIDES = 3
ARC = [2 * math.pi * i / SIDES for i in range(SIDES)]
BONE_LEN = 0.12
FALLOFF_M = 0.35
ROOT_SINK = 0.015  # tuft root sits this far inside the skin: no tuft floats off the body under pose
HEADING_DEFAULT = (0.12, -0.85, -0.22)  # (normal, fwd, up) weights; low normal weight = sleek, hugs the body
DARK = np.array([0.16, 0.13, 0.11])
LUMA = np.array([0.2126, 0.7152, 0.0722])
SHADE_LO, SHADE_HI = 0.45, 1.25


def _cheek(c):
    return (np.abs(c.nlat) > 0.45) & (c.hf > 0.8) & (c.h > 0.3) & (c.h < 0.7)


def _dorsal(c):
    return (c.nup > 0.4) & (c.hf > 0.2) & (c.hf < 0.8) & (c.h > 0.55)


def _tail_plume(c):
    return (c.hf < 0.15) & (c.h > 0.25)


def _not_face(c):
    """False on the front face / snout / eyes / front chest. Applied to every zone."""
    if c.biped:
        front = (c.h > 0.62) & (c.hf > 0.55) & (c.nfwd > -0.15)
    else:
        front = (c.hf > 0.86) & (c.nfwd > 0.10)
    return ~front


WOLF_ZONES = [
    ("dorsal_hackles", 0.55, lambda c: (c.nup > 0.25) & (c.hf > 0.18) & (c.hf < 0.72) & (c.h > 0.50),
     (0.055, 0.095), (0.011, 0.017), MANE),
    ("cheek_ruff", 0.15, lambda c: (np.abs(c.nlat) > 0.50) & (c.hf > 0.68) & (c.hf < 0.84) & (c.h > 0.38) & (c.h < 0.72) & (c.nfwd < 0.05),
     (0.045, 0.070), (0.010, 0.015), None),  # strictly behind muzzle, never pokes over face!
    ("tail_plume", 0.30, lambda c: (c.hf < 0.18) & (c.h > 0.22),
     (0.085, 0.130), (0.012, 0.018), TAIL),
]

# preset -> (total tufts, zones). Zone = (name, share, predicate, length m, width m, bones or None).
# Predicates take the SimpleNamespace from _coords(): hf 0 tail..1 head, h 0 feet..1 top,
# nup/nlat/nfwd = outward normal components on up/lat/fwd.
PRESETS = {
    "beast": (240, [  # hunched biped: nape, upper back, outer arms, rear tail. Never the face.
        ("shoulder_crest", 0.45, lambda c: (c.h > 0.55) & (c.h < 0.90) & (c.nfwd < 0.05) & (c.hf < 0.60),
         (0.11, 0.16), (0.028, 0.042), MANE),
        ("forearm_fringe", 0.20, lambda c: (c.h > 0.28) & (c.h < 0.55) & (c.nfwd < 0.10) & (np.abs(c.nlat) > 0.35),
         (0.08, 0.12), (0.022, 0.032), None),
        ("tail_plume", 0.35, lambda c: (c.hf < 0.25) & (c.h > 0.18) & (c.h < 0.52) & (c.nfwd < 0.05),
         (0.13, 0.18), (0.030, 0.042), TAIL),
    ]),
    # Werewolf (bipede, hunched): cohesive horror mane. No arm fins (read as wings/spikes), no front throat tufts.
    # Tail plume uses bones=None so each tuft follows its exact nearest tail-chain bone (no flat paddle pull).
    "beast_shaggy": (520, [
        ("shoulder_mane", 0.62, lambda c: (c.h > 0.60) & (c.h < 0.89) & (c.nfwd < -0.10) & (c.hf < 0.58),
         (0.11, 0.17), (0.014, 0.022), MANE),
        ("dorsal_flow", 0.28, lambda c: (c.nup > 0.20) & (c.h > 0.44) & (c.hf > 0.16) & (c.hf < 0.58) & (c.nfwd < -0.05),
         (0.06, 0.095), (0.012, 0.018), MANE),
        ("tail_plume", 0.10, _tail_plume,
         (0.055, 0.085), (0.011, 0.016), None),
    ]),
    # Full 10-zone beast_fur.py port for colossal 3.05m monster werewolf (~5,200 curved strands!).
    # lat_frac (0=spine centerline .. 1=fingertips) keeps mane/back/guard strictly on trunk/shoulders (ZERO bird-wings!).
    "beast_monster": (5200, [
        # Belly/chest stays LEAN dark charcoal (strictly nfwd < -0.15 on mane/back/guard = ZERO fluffy beer-belly!)
        ("coat", 0.210, lambda c: (c.h > 0.24) & (c.h < 0.82) & (c.lat_frac < 0.34) & (c.nfwd < 0.10),
         (0.12, 0.20), (0.018, 0.026), None),
        ("mane", 0.230, lambda c: (c.h > 0.60) & (c.h < 0.90) & (c.lat_frac < 0.36) & (c.nfwd < -0.22) & (c.hf < 0.68),
         (0.24, 0.40), (0.022, 0.032), MANE),
        ("back", 0.130, lambda c: (c.nup > 0.12) & (c.h > 0.36) & (c.h < 0.85) & (c.lat_frac < 0.32) & (c.nfwd < -0.18),
         (0.22, 0.34), (0.020, 0.028), MANE),
        ("guard", 0.070, lambda c: (c.h > 0.50) & (c.h < 0.89) & (c.lat_frac < 0.36) & (c.nfwd < -0.25) & (c.hf < 0.66),
         (0.32, 0.48), (0.011, 0.016), MANE),
        ("head", 0.045, lambda c: (c.h > 0.83) & (c.lat_frac < 0.26) & (c.nfwd < -0.20),
         (0.09, 0.15), (0.014, 0.020), None),
        ("cheek", 0.045, lambda c: (c.h > 0.855) & (c.h < 0.93) & (c.lat_frac < 0.24) & (np.abs(c.nlat) > 0.58) & (c.nfwd < -0.05),
         (0.11, 0.17), (0.013, 0.019), None),
        ("tail", 0.115, lambda c: (c.hf < 0.36) & (c.h > 0.12) & (c.h < 0.54) & (c.lat_frac < 0.22),
         (0.20, 0.32), (0.020, 0.030), None),
        ("upper", 0.065, lambda c: (c.h > 0.20) & (c.h < 0.74) & (c.lat_frac >= 0.22) & (c.lat_frac < 0.62) & (c.nfwd < 0.15),
         (0.12, 0.19), (0.015, 0.022), None),
        ("elbow", 0.040, lambda c: (c.h > 0.20) & (c.h < 0.64) & (c.lat_frac >= 0.36) & (c.lat_frac < 0.72) & (c.nfwd < -0.22),
         (0.13, 0.20), (0.014, 0.020), None),
        ("lower", 0.050, lambda c: (c.h > 0.08) & (c.h < 0.52) & (c.lat_frac >= 0.22) & (c.lat_frac < 0.82) & (c.nfwd < 0.10),
         (0.08, 0.13), (0.012, 0.018), None),
    ]),
    "oberon": (650, [
        ("shoulder_ridge", 0.55, lambda c: (c.nup > 0.25) & (c.hf > 0.35) & (c.hf < 0.75) & (c.h > 0.55),
         (0.09, 0.14), (0.014, 0.021), MANE),
        ("cheek_ruff", 0.25, lambda c: (c.hf > 0.68) & (c.hf < 0.84) & (np.abs(c.nlat) > 0.50) & (c.nfwd < 0.05),
         (0.07, 0.11), (0.012, 0.018), None),
        ("leg_fringe", 0.20, lambda c: (c.h < 0.35) & (c.nfwd < 0.15), (0.06, 0.09), (0.012, 0.017), None),
    ]),
    "wolf": (520, WOLF_ZONES),
    # Same zones as wolf, longer hair. No collar zone on purpose.
    "giant_wolf": (760, [(n, s, p, (lo * 1.25, hi * 1.25), w, b) for n, s, p, (lo, hi), w, b in WOLF_ZONES]),
    "boar": (360, [
        ("mohawk", 1.0, lambda c: (c.nup > 0.45) & (c.hf > 0.25) & (c.hf < 0.82) & (c.h > 0.55),
         (0.055, 0.085), (0.010, 0.015), MANE),
    ]),
    "cloak": (200, [
        ("rear_cape", 1.0, lambda c: (c.nup > 0.15) & (c.hf > 0.3) & (c.hf < 0.55) & (c.h > 0.45),
         (0.15, 0.22), (0.03, 0.04), MANE),
    ]),
}


# Per-preset overrides, so the shared globals stay as they were for wolf/boar/oberon.
#   root_sink: how far inside the skin a tuft root sits (m).
#   headings: zone -> (normal, fwd, up) heading weights. Zones not listed use HEADING_DEFAULT.
#   charcoal: blend toward CHARCOAL, ramped linearly from 0 at the root row to this at the tip row.
#   interp: palette texture interpolation. "Linear" shades smoothly root-to-tip.
#   segments / taper / droop / jitter_deg: lock shape. Taper values are spread evenly over the length
#     (root -> tip); droop bends the tip down by droop * length * f^2; jitter is per-tuft yaw/pitch (+-deg).
#   floor: (root rgb, tip rgb) per-channel minimum for the palette, so fur never goes below the coat.
#   Defaults (any preset not listed) keep the original shape: SEGMENTS rings, linear taper to 0.15, no droop.
STYLE = {
    "beast_shaggy": {
        "root_sink": 0.022, "charcoal": 0.16, "interp": "Linear",
        "segments": 6, "taper": (1.0, 0.80, 0.58, 0.36, 0.18, 0.06), "droop": 0.45, "jitter_deg": 11.0,
        "floor": ((0.11, 0.12, 0.14), (0.20, 0.22, 0.26)),
        "headings": {
            "shoulder_mane": (0.01, -0.76, -0.64),
            "dorsal_flow": (0.01, -0.94, -0.32),
            "tail_plume": (0.10, -0.95, -0.22),
        },
    },
    "beast_monster": {
        "root_sink": 0.025, "charcoal": 0.0, "interp": "Linear",
        "segments": 4, "taper": (1.0, 0.76, 0.44, 0.16, 0.04), "droop": 0.24, "jitter_deg": 8.0,
        "icy_zones": ("mane", "back", "guard", "tail"),
        "bone_flow_zones": {
            # (normal, bone_dir, fwd, up, droop_override) — flows sleekly along limbs & tail!
            "upper": (0.11, 0.88, -0.14, -0.14, 0.10),
            "elbow": (0.10, 0.80, -0.30, -0.16, 0.12),
            "lower": (0.09, 0.90, -0.08, -0.08, 0.06),
            "tail":  (0.16, 0.90, -0.10, -0.12, 0.14),
        },
        # Rest pose is upright (0 deg); spine hunches 44-62 deg forward in play!
        # Hanging 88-96% down (-up) in rest pose rotates into PERFECT tangent sweep along the hunched back!
        "headings": {
            "coat":  (0.08, -0.22, -0.96),
            "mane":  (0.12, -0.34, -0.92),
            "back":  (0.10, -0.28, -0.95),
            "guard": (0.15, -0.38, -0.90),
            "head":  (0.08, -0.45, -0.88),
            "cheek": (0.12, -0.42, -0.88),
            "tail":  (0.16, -0.88, -0.22),
            "upper": (0.11, -0.30, -0.92),
            "elbow": (0.10, -0.45, -0.86),
            "lower": (0.09, -0.25, -0.94),
        },
    },
    "wolf": {
        "root_sink": 0.018, "interp": "Linear",
        "segments": 4, "taper": (1.0, 0.72, 0.38, 0.12, 0.03), "droop": 0.22, "jitter_deg": 8.0,
        "headings": {
            "dorsal_hackles": (0.14, -0.88, -0.36),
            "cheek_ruff":     (0.12, -0.86, -0.45),
            "tail_plume":     (0.18, -0.92, -0.25),
        },
    },
    "giant_wolf": {
        "root_sink": 0.020, "interp": "Linear",
        "segments": 4, "taper": (1.0, 0.72, 0.38, 0.12, 0.03), "droop": 0.24, "jitter_deg": 9.0,
        "headings": {
            "dorsal_hackles": (0.16, -0.88, -0.34),
            "cheek_ruff":     (0.14, -0.86, -0.44),
            "tail_plume":     (0.18, -0.92, -0.24),
        },
    },
    "oberon": {
        "root_sink": 0.020, "interp": "Linear",
        "segments": 4, "taper": (1.0, 0.75, 0.42, 0.15, 0.04), "droop": 0.26, "jitter_deg": 8.0,
        "headings": {
            "shoulder_ridge": (0.15, -0.86, -0.42),
            "cheek_ruff":     (0.14, -0.84, -0.46),
            "leg_fringe":     (0.10, -0.60, -0.78),
        },
    },
    "boar": {
        "root_sink": 0.015, "interp": "Linear",
        "segments": 4, "taper": (1.0, 0.70, 0.35, 0.10, 0.03), "droop": 0.12, "jitter_deg": 6.0,
        "headings": {"mohawk": (0.35, -0.88, 0.12)},
    },
}
CHARCOAL = np.array([0.26, 0.28, 0.32])  # dark cool iron, never bright grey


def _pick(rig, *keys):
    for k in keys:
        if k in rig:
            return rig[k]
    raise KeyError(f"rig_dict needs one of {keys}")


def _bone_world(arm, name, end="head"):
    return arm.matrix_world @ getattr(arm.data.bones[name], f"{end}_local")


BIPED_FRONT = Vector((0.0, -1.0, 0.0))  # unirig_walk.py humanoids always face -Y


def _quadruped_fwd(arm, rig):
    head = _bone_world(arm, _pick(rig, "HEAD", "CHEST", "SPINE", "ROOT"), "tail")
    tail = _bone_world(arm, _pick(rig, "TAIL"), "head")
    return Vector((head.x - tail.x, head.y - tail.y, 0.0)).normalized()


def _biped_fwd(arm, rig):
    head = _bone_world(arm, _pick(rig, "HEAD", "CHEST", "SPINE", "ROOT"), "tail")
    pelvis = _bone_world(arm, _pick(rig, "PELVIS", "SPINE", "ROOT"), "head")
    v = Vector((head.x - pelvis.x, head.y - pelvis.y, 0.0))
    if v.length > 0.08 and v.normalized().dot(BIPED_FRONT) > 0.3:
        return v.normalized()
    return BIPED_FRONT.copy()


def _is_biped(rig):
    return "ARM_R" in rig or "ARM_L" in rig or "TAIL" not in rig


def _body_frame(arm, rig):
    """(up, fwd, lat) as Vectors. up = +Z. fwd points to the face/snout/chest."""
    up = Vector((0.0, 0.0, 1.0))
    fwd = _biped_fwd(arm, rig) if _is_biped(rig) else _quadruped_fwd(arm, rig)
    return up, fwd, up.cross(fwd).normalized()


def _wind_specs(arm, rig):
    """[(bone, parent, head_world, tail_world)] with names as str (safe across mode switches)."""
    up, fwd, _ = _body_frame(arm, rig)
    mane_dir = (up * 0.9 + fwd * 0.45).normalized()
    tail_dir = (up * 0.5 - fwd * 0.7).normalized()
    mane_parent = _pick(rig, "CHEST", "SPINE", "ROOT")
    tail_parent = _pick(rig, "TAIL", "PELVIS", "ROOT")
    chest = _bone_world(arm, mane_parent)
    tail = _bone_world(arm, tail_parent)
    ma_t = chest + mane_dir * BONE_LEN
    ta_t = tail + tail_dir * BONE_LEN
    return [
        ("fur_mane_a", mane_parent, chest, ma_t),
        ("fur_mane_b", "fur_mane_a", ma_t, ma_t + mane_dir * BONE_LEN),
        ("fur_tail_a", tail_parent, tail, ta_t),
        ("fur_tail_b", "fur_tail_a", ta_t, ta_t + tail_dir * BONE_LEN),
    ]


def _ensure_wind_bones(arm, rig):
    specs = _wind_specs(arm, rig)  # computed before the mode switch
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        ebs = arm.data.edit_bones
        inv = arm.matrix_world.inverted()
        for name in reversed(FUR_BONES):
            if name in ebs:
                ebs.remove(ebs[name])
        for name, parent, head_w, tail_w in specs:
            eb = ebs.new(name)
            eb.head = inv @ head_w
            eb.tail = inv @ tail_w
            eb.parent = ebs[parent]
            eb.use_deform = True
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")


def _remove_previous(arm):
    old = bpy.data.objects.get("FurGraft")
    if old is not None:
        mesh = old.data
        bpy.data.objects.remove(old, do_unlink=True)
        if mesh is not None and mesh.users == 0:
            bpy.data.meshes.remove(mesh)
    for collection, name in ((bpy.data.materials, "FurGraft"), (bpy.data.images, "FurPalette")):
        datablock = collection.get(name)
        if datablock is not None and datablock.users == 0:
            collection.remove(datablock)


def _mesh_arrays(mesh_obj):
    """World-space vertex positions, normals and per-vertex UV."""
    me = mesh_obj.data
    n = len(me.vertices)
    co = np.empty(n * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    no = np.empty(n * 3, dtype=np.float32)
    me.vertex_normals.foreach_get("vector", no)
    rot = np.array(mesh_obj.matrix_world.to_3x3())
    pts = co.reshape(-1, 3) @ rot.T + np.array(mesh_obj.matrix_world.translation)
    nrm = no.reshape(-1, 3) @ rot.T
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    return pts, nrm, _vertex_uv(me)


def _vertex_uv(me):
    n_loops = len(me.loops)
    loop_vert = np.empty(n_loops, dtype=np.int32)
    me.loops.foreach_get("vertex_index", loop_vert)
    uv = np.empty(n_loops * 2, dtype=np.float32)
    me.uv_layers.active.data.foreach_get("uv", uv)
    out = np.zeros((len(me.vertices), 2))
    out[loop_vert] = uv.reshape(-1, 2)
    return out


def _base_image(mesh_obj):
    """Image feeding Principled Base Color, or None."""
    for slot in mesh_obj.material_slots:
        mat = slot.material
        if mat is None or not mat.use_nodes:
            continue
        for link in mat.node_tree.links:
            if (link.to_socket.name == "Base Color" and link.from_node.bl_idname == "ShaderNodeTexImage"
                    and link.from_node.image):
                return link.from_node.image
    return None


def _sample_colors(img, uv):
    if img is None:
        return np.tile(DARK, (len(uv), 1))
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)
    x = np.clip((uv[:, 0] % 1.0 * w).astype(int), 0, w - 1)
    y = np.clip((uv[:, 1] % 1.0 * h).astype(int), 0, h - 1)
    return px[y, x, :3]


def _coords(pts, nrm, frame, biped):
    up, fwd, lat = (np.array(tuple(v)) for v in frame)
    along = pts @ fwd
    height = pts @ up
    across = pts @ lat
    lat_mid = 0.5 * (across.min() + across.max())
    lat_hw = max(0.5 * (across.max() - across.min()), 1e-9)
    return SimpleNamespace(
        hf=(along - along.min()) / max(np.ptp(along), 1e-9),
        h=(height - height.min()) / max(np.ptp(height), 1e-9),
        lat_frac=np.abs(across - lat_mid) / lat_hw,
        nup=nrm @ up, nlat=nrm @ lat, nfwd=nrm @ fwd, biped=biped,
    )


def _bone_segments(arm):
    m = arm.matrix_world
    return [(b.name, m @ b.head_local, m @ b.tail_local)
            for b in arm.data.bones if b.name not in FUR_BONES]


def _closest_on_segment(p, a, b):
    ab = b - a
    t = max(0.0, min(1.0, (p - a).dot(ab) / max(ab.length_squared, 1e-12)))
    return a + ab * t


def _nearest_bone(segs, p):
    name, a, b = min(segs, key=lambda s: (p - _closest_on_segment(p, s[1], s[2])).length)
    bdir = b - a
    bdir = bdir.normalized() if bdir.length > 1e-6 else Vector((0.0, 0.0, -1.0))
    return name, _closest_on_segment(p, a, b), bdir


def _falloff(p, arm, name):
    m = arm.matrix_world
    bone = arm.data.bones[name]
    a, b = m @ bone.head_local, m @ bone.tail_local
    return max(0.0, 1.0 - (p - _closest_on_segment(p, a, b)).length / FALLOFF_M)


def _tuft(vi, zone, ctx, rng, jitter_surf=False):
    _, _, _, length, width, bones = zone
    surf = Vector(ctx.pts[vi])
    normal = Vector(ctx.nrm[vi])
    base, bone_pt, bone_dir = _nearest_bone(ctx.segs, surf)
    if normal.dot(bone_pt - surf) > 0.0:
        normal = -normal
    up, fwd, lat = ctx.frame
    if jitter_surf:
        t1 = normal.cross(up)
        t1 = t1.normalized() if t1.length > 1e-4 else lat.copy()
        t2 = normal.cross(t1).normalized()
        surf = surf + t1 * rng.uniform(-0.014, 0.014) + t2 * rng.uniform(-0.014, 0.014)
    root = surf - normal * ctx.root_sink
    bf = ctx.bone_flow_zones.get(zone[0])
    shape = ctx.shape
    if bf is not None:
        wn, wb, wf, wu, droop_ov = bf
        heading = (normal * wn + bone_dir * wb + fwd * wf + up * wu).normalized()
        shape = dict(ctx.shape, droop=droop_ov, jitter=ctx.shape["jitter"] * 0.6)
    else:
        wn, wf, wu = ctx.headings.get(zone[0], HEADING_DEFAULT)
        heading = (normal * wn + fwd * wf + up * wu).normalized()  # default: swept back, not porcupine
    if shape["jitter"]:  # per-tuft yaw (spin about the normal) and pitch, so locks never line up into a comb
        yaw, pitch = rng.uniform(-shape["jitter"], shape["jitter"]), rng.uniform(-shape["jitter"], shape["jitter"])
        heading = Matrix.Rotation(yaw, 3, normal) @ heading
        heading = (Matrix.Rotation(pitch, 3, heading.cross(normal)) @ heading).normalized()
    side = heading.cross(normal)
    side = side.normalized() if side.length > 1e-6 else lat.copy()
    return {
        "root": root, "normal": normal, "heading": heading, "side": side, "up": up, "shape": shape,
        "other": heading.cross(side),
        "length": rng.uniform(*length) * ctx.len_scale,
        "width": rng.uniform(*width) * ctx.width_scale,
        "phase": rng.uniform(0.0, math.tau), "base": base, "bones": bones, "zone": zone[0],
        "fo": _falloff(root, ctx.arm, bones[0]) if bones else 0.0,
        "colour": ctx.cols[vi],
    }


def _make_tufts(preset, ctx, rng):
    total, zones = PRESETS[preset]
    if ctx.count_override is not None:
        total = int(ctx.count_override)
    tufts = []
    for zone in zones:
        idx = np.flatnonzero(zone[2](ctx.coords) & _not_face(ctx.coords)).tolist()
        want = round(total * zone[1])
        if not idx or want <= 0:
            continue
        if want <= len(idx):
            picked = [(vi, False) for vi in rng.sample(idx, want)]
        else:
            picked = [(vi, False) for vi in idx] + [(vi, True) for vi in rng.choices(idx, k=want - len(idx))]
        print(f"FUR_ZONE {zone[0]} candidates={len(idx)} wanted={want} placed={len(picked)}", flush=True)
        tufts.extend(_tuft(vi, zone, ctx, rng, jitter_surf=jit) for vi, jit in picked)
    return tufts


def _assign_columns(tufts, icy_zones=(), icy_blend=1.0):
    """Bin tufts by luminance into PALETTE_N colour columns (or split dark/icy for beast_monster)."""
    if icy_zones:
        icy_set = set(icy_zones)
        means = np.zeros((PALETTE_N, 3), dtype=np.float32)
        b = float(np.clip(icy_blend, 0.0, 1.0))
        pal = os.environ.get("WOLF_PALETTE", "obsidian_moon")
        if pal == "old_beast_frost":
            # Tributa o OLD Beast: corpo cinza-ferro escuro, juba/costas prata-osso bem clara e legivel!
            for c in range(8):
                f = c / 7.0
                means[c] = np.array([0.13 + 0.14 * f, 0.14 + 0.15 * f, 0.16 + 0.16 * f])
            for c in range(8, PALETTE_N):
                f = (c - 8) / 7.0
                dark_c = np.array([0.18 + 0.15 * f, 0.19 + 0.16 * f, 0.22 + 0.17 * f])
                icy_c = np.array([0.52 + 0.28 * f, 0.53 + 0.27 * f, 0.55 + 0.25 * f])
                means[c] = dark_c * (1.0 - b) + icy_c * b
        elif pal == "carpathian_timber":
            # Lobo selvagem dos Carpatos: pardo-carvao escuro + juba cinza-osso quente
            for c in range(8):
                f = c / 7.0
                means[c] = np.array([0.14 + 0.13 * f, 0.12 + 0.11 * f, 0.10 + 0.09 * f])
            for c in range(8, PALETTE_N):
                f = (c - 8) / 7.0
                dark_c = np.array([0.19 + 0.14 * f, 0.16 + 0.12 * f, 0.14 + 0.10 * f])
                icy_c = np.array([0.46 + 0.25 * f, 0.44 + 0.24 * f, 0.40 + 0.22 * f])
                means[c] = dark_c * (1.0 - b) + icy_c * b
        elif pal == "legacy":
            for c in range(8):
                f = c / 7.0
                means[c] = np.array([0.13 + 0.11 * f, 0.14 + 0.12 * f, 0.17 + 0.14 * f])
            for c in range(8, PALETTE_N):
                f = (c - 8) / 7.0
                dark_c = np.array([0.16 + 0.12 * f, 0.17 + 0.12 * f, 0.20 + 0.14 * f])
                icy_c = np.array([0.36 + 0.26 * f, 0.39 + 0.27 * f, 0.44 + 0.28 * f])
                means[c] = dark_c * (1.0 - b) + icy_c * b
        else:
            # obsidian_moon: corpo carvao-obsidiana legivel a noite + juba luar prata-fumaca natural
            for c in range(8):
                f = c / 7.0
                means[c] = np.array([0.14 + 0.14 * f, 0.15 + 0.14 * f, 0.18 + 0.16 * f])
            for c in range(8, PALETTE_N):
                f = (c - 8) / 7.0
                dark_c = np.array([0.18 + 0.13 * f, 0.19 + 0.14 * f, 0.22 + 0.15 * f])
                icy_c = np.array([0.36 + 0.24 * f, 0.38 + 0.25 * f, 0.42 + 0.26 * f])
                means[c] = dark_c * (1.0 - b) + icy_c * b
        for i, t in enumerate(tufts):
            base = 8 if t["zone"] in icy_set else 0
            t["col"] = base + (i * 2654435761) % 8
        return means
    rgb = np.array([t["colour"] for t in tufts])
    rank = np.empty(len(tufts), dtype=int)
    rank[np.argsort(rgb @ LUMA)] = np.arange(len(tufts))
    cols = rank * PALETTE_N // len(tufts)
    means = np.tile(DARK, (PALETTE_N, 1))
    for c in range(PALETTE_N):
        sel = rgb[cols == c]
        if len(sel):
            means[c] = sel.mean(axis=0)
    for t, c in zip(tufts, cols):
        t["col"] = int(c)
    return means


def _ring_weights(t, f):
    base = t["base"]
    if not t["bones"]:
        return {base: 1.0}
    fur = f * t["fo"]
    a, b = t["bones"]
    weights = {base: 1.0 - fur, a: fur * (1.0 - f), b: fur * f}
    return {k: v for k, v in weights.items() if v > 1e-6}


def _emit(t, columns, acc):
    """Append one tapered prism (SEGMENTS rings of SIDES verts) to the accumulator."""
    off = len(acc.pos)
    col = t["col"]
    shape = t["shape"]
    segments, taper = shape["segments"], shape["taper"]
    taper_at = np.linspace(0.0, 1.0, len(taper))
    for k in range(segments + 1):
        f = k / segments
        centre = (t["root"] + t["heading"] * (t["length"] * f) + t["normal"] * (0.05 * t["length"] * f * f)
                  + t["side"] * (0.08 * t["length"] * math.sin(t["phase"]) * f * f)
                  - t["up"] * (shape["droop"] * t["length"] * f * f))
        w = t["width"] * float(np.interp(f, taper_at, taper))
        shade = SHADE_LO + (SHADE_HI - SHADE_LO) * f
        rgb = np.clip(columns[col] * shade, 0.0, 1.0)
        for a in ARC:
            acc.pos.append(centre + (t["side"] * math.cos(a) + t["other"] * math.sin(a)) * w)
            acc.uv.append(((col + 0.5) / PALETTE_N, (0.5 + f * (PALETTE_N - 1)) / PALETTE_N))
            acc.col.append(rgb)
            acc.wt.append(_ring_weights(t, f))
    for k in range(segments):
        for j in range(SIDES):
            j2 = (j + 1) % SIDES
            a0, a1 = off + k * SIDES + j, off + k * SIDES + j2
            b0, b1 = a0 + SIDES, a1 + SIDES
            acc.faces.append((a0, a1, b1, b0))


def _palette_image(columns, src, charcoal=0.0, floor=None, icy_split=False):
    n = PALETTE_N
    img = bpy.data.images.new("FurPalette", n, n, alpha=True)
    # Colourspace must be set before the pixel write: changing it afterwards wipes the buffer.
    img.colorspace_settings.name = src.colorspace_settings.name if src else "sRGB"
    px = np.ones((n, n, 4), dtype=np.float32)
    if icy_split:
        # Dark soot root -> rich midtone -> dramatic moonlit/frost tips
        ramp = (np.linspace(0.0, 1.0, n) ** 1.15)[:, None, None]
        pal = os.environ.get("WOLF_PALETTE", "obsidian_moon")
        soot = (np.array([0.07, 0.06, 0.05], dtype=np.float32) if pal == "carpathian_timber"
                else np.array([0.055, 0.058, 0.072], dtype=np.float32))[None, None, :]
        px[:, :, :3] = np.clip(soot * (1.0 - ramp) + columns[None, :, :] * ramp, 0.0, 1.0)
    else:
        shades = np.linspace(SHADE_LO, SHADE_HI, n)
        px[:, :, :3] = np.clip(columns[None, :, :] * shades[:, None, None], 0.0, 1.0)  # rows bottom->top
        if charcoal:  # smooth linear ramp: 0 at root row, `charcoal` at tip row. No hard chips.
            ramp = (charcoal * np.arange(n) / (n - 1))[:, None, None]
            px[:, :, :3] = px[:, :, :3] * (1.0 - ramp) + CHARCOAL * ramp
        if floor:  # per-channel minimum, root row -> tip row: fur stays inside the lifted coat value
            root_rgb, tip_rgb = (np.array(c, dtype=np.float32) for c in floor)
            ramp = np.linspace(0.0, 1.0, n)[:, None, None]
            px[:, :, :3] = np.maximum(px[:, :, :3], root_rgb * (1.0 - ramp) + tip_rgb * ramp)
    img.pixels.foreach_set(px.ravel())
    img.pack()
    return img


def _fur_material(img, interp="Closest"):
    mat = bpy.data.materials.new("FurGraft")
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.interpolation = interp
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.85
    out = nodes.new("ShaderNodeOutputMaterial")
    links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    nodes.active = tex
    return mat


def _set_corner_attrs(me, acc):
    """Fast vectorized per-corner UV and 'Col' (handles 5,700+ strands in <0.1s!)."""
    n_loops = len(me.loops)
    loop_vi = np.empty(n_loops, dtype=np.int32)
    me.loops.foreach_get("vertex_index", loop_vi)
    uv_arr = np.asarray(acc.uv, dtype=np.float32)[loop_vi]
    uv_layer = me.uv_layers.new(name="UVMap")
    uv_layer.data.foreach_set("uv", uv_arr.ravel())
    col_rgb = np.asarray(acc.col, dtype=np.float32)[loop_vi]
    col_rgba = np.ones((n_loops, 4), dtype=np.float32)
    col_rgba[:, :3] = col_rgb
    col_layer = me.color_attributes.new("Col", "BYTE_COLOR", "CORNER")
    col_layer.data.foreach_set("color", col_rgba.ravel())


def _assign_groups(obj, weights):
    by_bone = {}
    for vi, per_vertex in enumerate(weights):
        for name, w in per_vertex.items():
            by_bone.setdefault(name, []).append((vi, w))
    for name in sorted(by_bone):
        vg = obj.vertex_groups.new(name=name)
        for vi, w in by_bone[name]:
            vg.add([vi], w, "REPLACE")


def _build_object(arm, tufts, columns, img, interp="Closest"):
    acc = SimpleNamespace(pos=[], faces=[], uv=[], col=[], wt=[])
    for t in tufts:
        _emit(t, columns, acc)
    me = bpy.data.meshes.new("FurGraft")
    me.from_pydata([tuple(p) for p in acc.pos], [], acc.faces)
    me.update()
    _set_corner_attrs(me, acc)
    obj = bpy.data.objects.new("FurGraft", me)
    for coll in arm.users_collection:
        coll.objects.link(obj)
    obj.parent = arm
    obj.matrix_parent_inverse = arm.matrix_world.inverted()  # tuft coords are world space
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm
    _assign_groups(obj, acc.wt)
    me.materials.append(_fur_material(img, interp))
    return obj


def graft_fur(mesh_obj, arm_obj, rig_dict, preset="wolf", seed=42,
              count_override=None, len_scale=1.0, width_scale=1.0, icy_blend=1.0):
    """Grow fur tufts on mesh_obj's surface, weighted to arm_obj. Returns the FurGraft object."""
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    _remove_previous(arm_obj)
    _ensure_wind_bones(arm_obj, rig_dict)
    style = STYLE.get(preset, {})
    frame = _body_frame(arm_obj, rig_dict)
    pts, nrm, uv = _mesh_arrays(mesh_obj)
    src = _base_image(mesh_obj)
    ctx = SimpleNamespace(
        pts=pts, nrm=nrm, frame=frame, arm=arm_obj, segs=_bone_segments(arm_obj),
        coords=_coords(pts, nrm, frame, biped=_is_biped(rig_dict)), cols=_sample_colors(src, uv),
        root_sink=style.get("root_sink", ROOT_SINK), headings=style.get("headings", {}),
        bone_flow_zones=style.get("bone_flow_zones", {}),
        shape=dict(segments=style.get("segments", SEGMENTS), taper=style.get("taper", (1.0, 0.15)),
                   droop=style.get("droop", 0.0), jitter=math.radians(style.get("jitter_deg", 0.0))),
        count_override=count_override if count_override is not None else (
            int(os.environ["FUR_COUNT"]) if os.environ.get("FUR_COUNT") else None),
        len_scale=float(os.environ.get("FUR_LEN_SCALE", len_scale)),
        width_scale=float(os.environ.get("FUR_WIDTH_SCALE", width_scale)),
    )
    icy_zones = style.get("icy_zones", ())
    icy_b = float(os.environ.get("FUR_ICY_BLEND", icy_blend))
    tufts = _make_tufts(preset, ctx, random.Random(seed))
    columns = _assign_columns(tufts, icy_zones=icy_zones, icy_blend=icy_b)
    img = _palette_image(columns, src, charcoal=style.get("charcoal", 0.0), floor=style.get("floor"),
                         icy_split=bool(icy_zones))
    obj = _build_object(arm_obj, tufts, columns, img, interp=style.get("interp", "Closest"))
    obj["fur_tufts"] = len(tufts)
    return obj


def pose_wind(arm_obj, phase, strength=1.0):
    """Wind + inertia lag on the fur bones. Phase is in radians; a full 2*pi cycle loops."""
    pb = arm_obj.pose.bones
    for name in FUR_BONES:
        p = pb[name]
        p.rotation_mode = "QUATERNION"
        p.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        p.location = (0.0, 0.0, 0.0)
    bpy.context.view_layer.update()
    m3 = arm_obj.matrix_world.to_3x3()
    inv3 = m3.inverted()
    axis = Vector((0.0, 1.0, 0.0))
    # (bone, amplitude rad, lag rad). Tips lag the base, so the ripple travels out along the hair.
    for name, amp, lag in (("fur_mane_a", 0.20, 0.0), ("fur_mane_b", 0.28, 0.8),
                           ("fur_tail_a", 0.26, 0.3), ("fur_tail_b", 0.34, 1.1)):
        x = phase - lag
        angle = strength * amp * (math.sin(x) + 0.25 * math.sin(2.0 * x))
        p = pb[name]
        local = (inv3 @ Matrix.Rotation(angle, 3, axis) @ m3).to_4x4()
        t = Matrix.Translation(p.head)
        p.matrix = t @ local @ t.inverted() @ p.matrix
        bpy.context.view_layer.update()


# ---------------------------------------------------------------- smoke test (CLI only)

def _span(pts, i):
    return float(pts[:, i].min()), float(pts[:, i].max())


def _fit_fbx_to_mesh(mesh_obj, arm_obj, char_obj):
    """Scale and move the FBX armature onto the GLB mesh by bounding box (same as unirig fit)."""
    mb = np.array([tuple(mesh_obj.matrix_world @ Vector(c)) for c in mesh_obj.bound_box])
    cb = np.array([tuple(char_obj.matrix_world @ Vector(c)) for c in char_obj.bound_box])
    scale = [(_span(mb, i)[1] - _span(mb, i)[0]) / max(_span(cb, i)[1] - _span(cb, i)[0], 1e-9) for i in range(3)]
    c_mesh = [(_span(mb, i)[0] + _span(mb, i)[1]) / 2 for i in range(3)]
    c_char = [(_span(cb, i)[0] + _span(cb, i)[1]) / 2 for i in range(3)]
    arm_obj.scale = tuple(scale)
    arm_obj.location = tuple(c_mesh[i] - scale[i] * c_char[i] for i in range(3))
    bpy.context.view_layer.update()


def _detect_rig(mesh_obj, arm_obj):
    """Smoke-only rig guess from geometry. Head side = side where the top of the body sits."""
    pts, _, _ = _mesh_arrays(mesh_obj)
    spans = np.ptp(pts, axis=0)
    ax = 0 if spans[0] >= spans[1] else 1
    mid = (pts[:, ax].min() + pts[:, ax].max()) / 2
    half = (pts[:, ax].max() - pts[:, ax].min()) / 2
    sign = 1.0 if pts[pts[:, 2] >= np.percentile(pts[:, 2], 60), ax].mean() > mid else -1.0
    mid_z = (pts[:, 2].min() + pts[:, 2].max()) / 2
    m = arm_obj.matrix_world
    bones = [(b.name, m @ b.head_local, m @ b.tail_local, b.parent is None) for b in arm_obj.data.bones]
    upper = [b for b in bones if b[1].z > mid_z]

    def nearest(target):
        return min(upper, key=lambda b: abs(b[1][ax] - target))[0]

    rig = {
        "HEAD": max(bones, key=lambda b: sign * b[2][ax])[0],
        "TAIL": min(bones, key=lambda b: sign * b[2][ax])[0],
        "ROOT": next(b[0] for b in bones if b[3]),
        "CHEST": nearest(mid + sign * 0.3 * half),
        "PELVIS": nearest(mid - sign * 0.3 * half),
        "SPINE": nearest(mid),
    }
    print("SMOKE_RIG", rig, flush=True)
    return rig


def _render(sc, path):
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)


def _render_frames(mesh_obj, arm_obj, out):
    os.makedirs(out, exist_ok=True)
    sc = bpy.context.scene
    pts, _, _ = _mesh_arrays(mesh_obj)
    centre = (pts.min(axis=0) + pts.max(axis=0)) / 2
    cam_data = bpy.data.cameras.new("FurSmokeCam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 2])) * 1.3)
    cam = bpy.data.objects.new("FurSmokeCam", cam_data)
    bpy.context.collection.objects.link(cam)
    cam.location = (float(centre[0]), float(centre[1]) - 5.0, float(centre[2]))
    cam.rotation_euler = (math.pi / 2, 0.0, 0.0)  # side view, looking +Y
    sc.camera = cam
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.display.shading.light = "FLAT"
    sc.display.shading.color_type = "TEXTURE"
    sc.render.resolution_x = sc.render.resolution_y = 512
    sc.render.film_transparent = True
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"

    fur_only = os.path.join(out, "fur_only.png")
    mesh_obj.hide_render = True
    _render(sc, fur_only)
    mesh_obj.hide_render = False
    frames = []
    for f in range(4):
        pose_wind(arm_obj, 2 * math.pi * f / 4)
        path = os.path.join(out, f"f{f:02d}.png")
        _render(sc, path)
        frames.append(path)
    return fur_only, frames


def _read_png(path):
    img = bpy.data.images.load(path, check_existing=False)
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(h, w, 4)


def _check_structure(obj, arm_obj):
    assert 180 <= obj["fur_tufts"] <= 520, f"tuft count {obj['fur_tufts']} outside 180-520"
    assert all(n in arm_obj.data.bones for n in FUR_BONES), "fur bones missing"
    assert arm_obj.mode == "OBJECT", f"armature left in {arm_obj.mode}"
    assert "Col" in obj.data.color_attributes, "Col attribute missing"


def _check_render(fur_only, frames):
    fur = _read_png(fur_only)
    opaque = fur[..., 3] > 0.5
    magenta = opaque & (fur[..., 0] > 0.8) & (fur[..., 1] < 0.3) & (fur[..., 2] > 0.8)
    assert opaque.sum() > 5000, f"fur-only render has {opaque.sum()} opaque px"
    assert magenta.sum() < 0.01 * opaque.sum(), "fur renders magenta: texture not bound"
    for p in frames:
        assert os.path.getsize(p) > 0, f"empty {p}"
    diff = np.abs(_read_png(frames[0]) - _read_png(frames[2])).mean()
    assert diff > 1e-3, "f00 and f02 identical: wind not moving"
    print(f"SMOKE_CHECKS fur_px={int(opaque.sum())} magenta_px={int(magenta.sum())} "
          f"f00_vs_f02_diff={diff:.4f}", flush=True)


def _check(obj, arm_obj, fur_only, frames):
    _check_structure(obj, arm_obj)
    _check_render(fur_only, frames)


def _smoke():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    trellis = os.path.join(root, "mesh", "trellis")
    out = "/tmp/fur_smoke"
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=os.path.join(trellis, "p2_wolf_v2_832.glb"))
    mesh = next(o for o in bpy.context.scene.objects if o.type == "MESH")
    bpy.ops.import_scene.fbx(filepath=os.path.join(trellis, "p2_wolf_v2_832_skel_s1.fbx"),
                             ignore_leaf_bones=True)
    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    char = next(o for o in bpy.context.scene.objects if o.type == "MESH" and o is not mesh)
    _fit_fbx_to_mesh(mesh, arm, char)
    bpy.data.objects.remove(char, do_unlink=True)
    rig = _detect_rig(mesh, arm)
    obj = graft_fur(mesh, arm, rig, preset="wolf", seed=42)
    fur_only, frames = _render_frames(mesh, arm, out)
    _check(obj, arm, fur_only, frames)
    print("SMOKE_OK", frames, flush=True)


if __name__ == "__main__":
    _smoke()
