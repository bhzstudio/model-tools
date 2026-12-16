"""Quadruped UniRig + distance skinning + procedural animal gaits (world-space) + normal/height passes.

Uso:
  blender -b --python-exit-code 1 -P unirig_quadruped.py -- <mesh.glb> <skel.fbx> <outdir> <name> [frames=8] [px=256] [yaw=45] [game_h=1.1] [clip=walk]

Env vars opcionais:
  GATE_JSON=<path>     despeja malha + esqueleto em repouso para skel_gate.py
  ANIM_3D_JSON=<path>  despeja juntas 3D por frame
  OVERLAY=1            despeja projeção 2D das juntas por frame
  BAKE_PASSES=1        renderiza passes camera-space normal (com facetas 3D) e height
  FUR_PRESET=<nome>    enxerta fur (hybrid_fur_graft) + vento; passes de bake trocam tambem o material da fur
  ORTHO_WORLD_SCALE=<f> trava ortho_scale (escala relativa real do animal)
"""

import json
import math
import os
import sys

import bpy
from mathutils import Matrix, Vector

FUR_PRESET = os.environ.get("FUR_PRESET", "")
if FUR_PRESET:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from hybrid_fur_graft import graft_fur, pose_wind

argv = sys.argv[sys.argv.index("--") + 1:]
MESH, SKEL, OUTDIR, NAME = argv[0], argv[1], os.path.abspath(argv[2]), argv[3]
FRAMES = int(argv[4]) if len(argv) > 4 else 8
PX = int(argv[5]) if len(argv) > 5 else 256
YAW_DEG = float(argv[6]) if len(argv) > 6 else 45.0
GAME_H = float(argv[7]) if len(argv) > 7 else 1.1
CLIP = argv[8] if len(argv) > 8 else os.environ.get("CLIP", "walk")
os.makedirs(OUTDIR, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=MESH)
mesh = next(o for o in bpy.context.scene.objects if o.type == "MESH")
bpy.ops.import_scene.fbx(filepath=SKEL, ignore_leaf_bones=True)
arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")

_char = [o for o in bpy.context.scene.objects if o.type == "MESH" and o is not mesh]
if not _char:
    print("FIT_FAIL no character mesh in FBX", flush=True)
    sys.exit(3)
CHAR_BOX = [_char[0].matrix_world @ Vector(c) for c in _char[0].bound_box]
for o in list(bpy.context.scene.objects):
    if o.type == "MESH" and o is not mesh:
        bpy.data.objects.remove(o, do_unlink=True)
bpy.context.view_layer.update()


def world_pts_mesh():
    return [mesh.matrix_world @ Vector(c) for c in mesh.bound_box]


def span(pts, i):
    vals = [p[i] for p in pts]
    return min(vals), max(vals)


# 1. Fit armature via FBX embedded character mesh bbox
_mb = world_pts_mesh()
_cb = CHAR_BOX
S = [(span(_mb, i)[1] - span(_mb, i)[0]) / max(span(_cb, i)[1] - span(_cb, i)[0], 1e-6) for i in range(3)]
C_char = [(span(_cb, i)[0] + span(_cb, i)[1]) / 2 for i in range(3)]
C_mesh = [(span(_mb, i)[0] + span(_mb, i)[1]) / 2 for i in range(3)]
arm.scale = tuple(S)
arm.location = tuple(C_mesh[i] - S[i] * C_char[i] for i in range(3))
bpy.context.view_layer.update()

# 2. Scale to GAME_H and orient longitudinal body axis along -Y (nose=-Y, tail=+Y)
bpy.ops.object.select_all(action="DESELECT")
mesh.select_set(True)
arm.select_set(True)
bpy.context.view_layer.objects.active = arm
_f = GAME_H / max(span(world_pts_mesh(), 2)[1] - span(world_pts_mesh(), 2)[0], 1e-6)
arm.scale = tuple(v * _f for v in arm.scale)
arm.location = tuple(v * _f for v in arm.location)
mesh.scale = (_f,) * 3
bpy.context.view_layer.update()
bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
bpy.ops.object.select_all(action="DESELECT")


def rotate_z_baked(angle):
    """Gira malha (vértices) e esqueleto em torno de Z. Não usa transform_apply:
    em -b ele não altera os vértices (bbox fica igual), então a rotação nunca entrava."""
    m = Matrix.Rotation(angle, 4, "Z")
    mesh.data.transform(m)
    mesh.data.update()
    arm.matrix_world = m @ arm.matrix_world
    bpy.context.view_layer.update()


def align_nose_minus_y():
    """Alinha o eixo longitudinal (PCA XY) do quadrúpede exatamente em -Y (funciona mesmo para conceitos 3/4 em 45°)."""
    verts = [mesh.matrix_world @ v.co for v in mesh.data.vertices]
    xs = [v.x for v in verts]
    ys = [v.y for v in verts]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    cxx = sum((x - mx) * (x - mx) for x in xs)
    cyy = sum((y - my) * (y - my) for y in ys)
    cxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    # Principal axis angle in XY; align major axis onto Y (angle pi/2 -> rot_z = pi/2 - phi)
    phi = 0.5 * math.atan2(2.0 * cxy, cxx - cyy)
    rot_z = (math.pi / 2.0) - phi
    # Normalize to [-pi/2, pi/2]
    while rot_z > math.pi / 2.0:
        rot_z -= math.pi
    while rot_z < -math.pi / 2.0:
        rot_z += math.pi
    if abs(rot_z) > 0.02:
        rotate_z_baked(rot_z)

    # Cabeça vs cauda: compara largura X do extremo (cabeça/focinho+orelhas é mais largo que ponta da cauda)
    # e densidade de ossos faciais (cabeça/orelhas/mandíbula tem mais ossos que cauda fina); fallback para centroide alto.
    verts = [mesh.matrix_world @ v.co for v in mesh.data.vertices]
    ys = [v.y for v in verts]
    y_lo, y_hi = min(ys), max(ys)
    y_span = max(y_hi - y_lo, 1e-6)
    mid_y = (y_lo + y_hi) / 2.0
    neg_xs = [v.x for v in verts if v.y <= y_lo + 0.25 * y_span]
    pos_xs = [v.x for v in verts if v.y >= y_hi - 0.25 * y_span]
    w_neg = (max(neg_xs) - min(neg_xs)) if neg_xs else 0.0
    w_pos = (max(pos_xs) - min(pos_xs)) if pos_xs else 0.0
    z_lo = min(v.z for v in verts)
    z_span = max(max(v.z for v in verts) - z_lo, 1e-6)
    btips = [arm.matrix_world @ b.tail_local for b in arm.data.bones]
    # Extremos 20% de Y (só cabeça/focinho/orelhas vs ponta da cauda — sem joelhos!):
    b_neg = sum(1 for p in btips if p.y <= y_lo + 0.20 * y_span and p.z > z_lo + 0.15 * z_span)
    b_pos = sum(1 for p in btips if p.y >= y_hi - 0.20 * y_span and p.z > z_lo + 0.15 * z_span)
    z_cut = z_lo + 0.6 * z_span
    top_y = [v.y for v in verts if v.z >= z_cut]
    centroid_rel = sum(top_y) / len(top_y) - mid_y
    if b_neg != b_pos:
        flip = b_pos > b_neg
    elif abs(w_pos - w_neg) > 0.08 * y_span:
        flip = w_pos > w_neg
    else:
        flip = centroid_rel > 0.0
    print(f"ALIGN_HEAD rot_z={rot_z:.3f} b_neg={b_neg} b_pos={b_pos} w_neg={w_neg:.2f} w_pos={w_pos:.2f} flip={flip}", flush=True)
    if flip:
        rotate_z_baked(math.pi)


align_nose_minus_y()


def strip_floating_islands(obj, min_ratio=0.03):
    import bmesh
    from mathutils.kdtree import KDTree

    bm_w = bmesh.new()
    bm_w.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm_w, verts=bm_w.verts, dist=0.004)
    bm_w.verts.ensure_lookup_table()
    visited, islands = set(), []
    for v in bm_w.verts:
        if v.index in visited:
            continue
        stack, comp = [v], []
        visited.add(v.index)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for e in cur.link_edges:
                o = e.other_vert(cur)
                if o.index not in visited:
                    visited.add(o.index)
                    stack.append(o)
        islands.append(comp)
    if len(islands) <= 1:
        bm_w.free()
        return
    islands.sort(key=len, reverse=True)
    main_n = len(islands[0])
    inv_m = obj.matrix_world.inverted()
    bone_pts = []
    for b in arm.data.bones:
        bh = arm.matrix_world @ b.head_local
        bt = arm.matrix_world @ b.tail_local
        for k in range(5):
            bone_pts.append(inv_m @ bh.lerp(bt, k / 4.0))
    kd_b = KDTree(len(bone_pts))
    for i, p in enumerate(bone_pts):
        kd_b.insert(p, i)
    kd_b.balance()

    kept_coords = []
    for idx, comp in enumerate(islands):
        if idx == 0 or len(comp) >= main_n * min_ratio:
            kept_coords.extend(v.co.copy() for v in comp)
            continue
        min_d = min(kd_b.find(v.co)[2] for v in comp[:: max(1, len(comp) // 40)])
        if min_d < 0.08:
            kept_coords.extend(v.co.copy() for v in comp)
    bm_w.free()
    if len(kept_coords) == sum(len(c) for c in islands):
        return
    kd = KDTree(len(kept_coords))
    for i, co in enumerate(kept_coords):
        kd.insert(co, i)
    kd.balance()
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    drop = [v for v in bm.verts if kd.find(v.co)[2] > 0.015]
    if drop and len(drop) < len(bm.verts) * 0.5:
        bmesh.ops.delete(bm, geom=drop, context="VERTS")
        bm.to_mesh(obj.data)
        obj.data.update()
        print(f"SANITIZE_MESH kept_welded={len(kept_coords)} dropped={len(drop)} islands={len(islands)}", flush=True)
    bm.free()


strip_floating_islands(mesh)
bpy.context.view_layer.update()
_mp_a = world_pts_mesh()
_wx = span(_mp_a, 0)[1] - span(_mp_a, 0)[0]
_ly = span(_mp_a, 1)[1] - span(_mp_a, 1)[0]
print(f"QUAD_ASPECT width_x={_wx:.3f} len_y={_ly:.3f} ratio={_wx/max(_ly,1e-6):.3f}", flush=True)

if os.environ.get("GATE_JSON"):
    _mv = [m.co for m in mesh.data.vertices][:: max(1, len(mesh.data.vertices) // 12000)]
    _mv = [list(mesh.matrix_world @ v) for v in _mv]
    _bones = [{
        "name": b.name,
        "parent": b.parent.name if b.parent else None,
        "head": list(arm.matrix_world @ b.head_local),
        "tail": list(arm.matrix_world @ b.tail_local),
    } for b in arm.data.bones]
    with open(os.environ["GATE_JSON"], "w") as fh:
        json.dump({"mesh": _mv, "bones": _bones, "game_h": GAME_H}, fh)


def detect_quadruped():
    """Detecta 4 pernas (FL, FR, HL, HR), tronco, pescoço/cabeça e cauda pela geometria."""
    bones = arm.data.bones
    pos = lambda b: arm.matrix_world @ b.head_local
    tip = lambda b: arm.matrix_world @ b.tail_local
    mp = world_pts_mesh()
    lo_z, hi_z = span(mp, 2)
    cx = (span(mp, 0)[0] + span(mp, 0)[1]) / 2.0
    mid_y = (span(mp, 1)[0] + span(mp, 1)[1]) / 2.0

    # Acha cadeias terminais (folhas) cujas pontas chegam perto do chão -> 4 pernas
    leaves = [b for b in bones if not b.children]
    paw_leaves = sorted(leaves, key=lambda b: tip(b).z)
    leg_chains = []
    used = set()
    for z_frac in (0.30, 0.52):
        for leaf in paw_leaves:
            if len(leg_chains) == 4:
                break
            if tip(leaf).z > lo_z + z_frac * GAME_H or pos(leaf).z > lo_z + 0.65 * GAME_H:
                continue
            # Sobe até bifurcação de tronco (pelve/peito acima de 35% H — ignora bifurcação de dedos na pata perto do chão!)
            chain = [leaf]
            cur = leaf
            while cur.parent and pos(cur).z < lo_z + 0.62 * GAME_H:
                if cur.parent.parent is None:
                    break
                if len(cur.parent.children) >= 2 and pos(cur.parent).z > lo_z + 0.35 * GAME_H:
                    break
                cur = cur.parent
                chain.append(cur)
            chain.reverse()
            if any(b.name in used for b in chain) or len(chain) < 2:
                continue
            used.update(b.name for b in chain)
            leg_chains.append(chain)

    if len(leg_chains) < 4:
        print(f"QUAD_MAP_FAIL found_legs={len(leg_chains)}", flush=True)
        sys.exit(2)

    # Classifica FL, FR, HL, HR por Y (frente < mid_y, trás >= mid_y) e X (L < cx, R >= cx)
    leg_chains.sort(key=lambda ch: pos(ch[0]).y)
    front = sorted(leg_chains[:2], key=lambda ch: pos(ch[0]).x)
    hind = sorted(leg_chains[2:], key=lambda ch: pos(ch[0]).x)

    root = next((b for b in bones if b.parent is None), bones[0]).name
    body_bones = [b for b in bones if b.name not in used]
    head_b = min(body_bones, key=lambda b: tip(b).y).name
    tail_b = max(body_bones, key=lambda b: tip(b).y).name
    spine_b = next((b.name for b in body_bones if b.name not in (root, head_b, tail_b)), root)

    rig = {
        "ROOT": root,
        "SPINE": spine_b,
        "HEAD": head_b,
        "TAIL": tail_b,
        "FL": tuple(b.name for b in front[0][:3]),
        "FR": tuple(b.name for b in front[1][:3]),
        "HL": tuple(b.name for b in hind[0][:3]),
        "HR": tuple(b.name for b in hind[1][:3]),
    }
    print("QUAD_MAP", rig, flush=True)
    return rig


RIG = detect_quadruped()

SIGMA, KEEP = 0.085, 3


def seg_dist(p, a, b):
    ab = b - a
    t = max(0.0, min(1.0, (p - a).dot(ab) / max(ab.length_squared, 1e-9)))
    return (p - (a + ab * t)).length


def bind_by_distance():
    segs = [(arm.matrix_world @ b.head_local, arm.matrix_world @ b.tail_local, b.name) for b in arm.data.bones]
    groups = {name: mesh.vertex_groups.new(name=name) for _, _, name in segs}
    for v in mesh.data.vertices:
        p = mesh.matrix_world @ v.co
        best = sorted((seg_dist(p, a, b), name) for a, b, name in segs)[:KEEP]
        w = [math.exp(-(d * d) / (2 * SIGMA * SIGMA)) for d, _ in best]
        s = max(sum(w), 1e-12)
        for (_, name), wi in zip(best, w):
            groups[name].add([v.index], wi / s, "REPLACE")
    mod = mesh.modifiers.new("Armature", "ARMATURE")
    mod.object = arm
    mesh.parent = arm
    mesh.matrix_parent_inverse = arm.matrix_world.inverted()


bind_by_distance()
fur_obj = graft_fur(mesh, arm, RIG, preset=FUR_PRESET) if FUR_PRESET else None

pb = arm.pose.bones
FLOOR_Z = span(world_pts_mesh(), 2)[0]
ARM_INV_3 = arm.matrix_world.to_3x3().inverted()
REST_PAW_Z = min((arm.matrix_world @ arm.data.bones[RIG[k][-1]].tail_local).z for k in ("FL", "FR", "HL", "HR"))


def reset_pose():
    for b in pb:
        b.location = (0.0, 0.0, 0.0)
        b.rotation_mode = "QUATERNION"
        b.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        b.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()


def world_turn(name, world_rot3):
    b = pb[name]
    local_rot = (ARM_INV_3 @ world_rot3 @ arm.matrix_world.to_3x3()).to_4x4()
    T = Matrix.Translation(b.head)
    b.matrix = T @ local_rot @ T.inverted() @ b.matrix
    bpy.context.view_layer.update()


def pin_paws(target_z):
    low_z = min((arm.matrix_world @ pb[RIG[k][-1]].tail).z for k in ("FL", "FR", "HL", "HR"))
    dz = target_z - low_z
    b = pb[RIG["ROOT"]]
    local_delta = b.bone.matrix_local.to_3x3().inverted() @ (ARM_INV_3 @ Vector((0.0, 0.0, dz)))
    b.location = b.location + local_delta
    bpy.context.view_layer.update()


def pose_qleg(key, hip_x, knee_x):
    ch = RIG[key]
    world_turn(ch[0], Matrix.Rotation(hip_x, 3, "X"))
    if len(ch) >= 2:
        world_turn(ch[1], Matrix.Rotation(knee_x, 3, "X"))


def pose_walk(phase):
    # Trote diagonal natural: (FR + HL) em fase, (FL + HR) em contrafase
    s = math.sin(phase)
    c = math.cos(phase)
    stride = 0.19
    pose_qleg("FR", stride * s, 0.34 * max(0.0, c))
    pose_qleg("HL", stride * s, -0.30 * max(0.0, c))
    pose_qleg("FL", -stride * s, 0.34 * max(0.0, -c))
    pose_qleg("HR", -stride * s, -0.30 * max(0.0, -c))
    world_turn(RIG["HEAD"], Matrix.Rotation(0.06 * math.cos(2 * phase), 3, "X"))
    if RIG["TAIL"] != RIG["ROOT"]:
        world_turn(RIG["TAIL"], Matrix.Rotation(0.22 * s, 3, "Z"))
    pin_paws(REST_PAW_Z)


def pose_run(phase):
    # Galope: par frontal contra par traseiro + flexão de coluna
    s = math.sin(phase)
    c = math.cos(phase)
    world_turn(RIG["SPINE"], Matrix.Rotation(0.14 * s, 3, "X"))
    pose_qleg("FL", -0.36 * s, 0.45 * max(0.0, c))
    pose_qleg("FR", -0.32 * math.sin(phase - 0.35), 0.45 * max(0.0, math.cos(phase - 0.35)))
    pose_qleg("HL", 0.36 * s, -0.40 * max(0.0, -c))
    pose_qleg("HR", 0.32 * math.sin(phase - 0.35), -0.40 * max(0.0, -math.cos(phase - 0.35)))
    world_turn(RIG["HEAD"], Matrix.Rotation(-0.10 * s, 3, "X"))
    if RIG["TAIL"] != RIG["ROOT"]:
        world_turn(RIG["TAIL"], Matrix.Rotation(-0.18 * s, 3, "X"))
    pin_paws(REST_PAW_Z)


def pose_idle(phase):
    w = math.sin(phase)
    world_turn(RIG["HEAD"], Matrix.Rotation(0.08 * w, 3, "Z"))
    if RIG["TAIL"] != RIG["ROOT"]:
        world_turn(RIG["TAIL"], Matrix.Rotation(0.18 * math.sin(phase * 2), 3, "Z"))
    pin_paws(REST_PAW_Z)


def pose_attack(phase):
    t = phase / (2 * math.pi)
    lunge = math.sin(t * math.pi)
    world_turn(RIG["SPINE"], Matrix.Rotation(0.24 * lunge, 3, "X"))
    world_turn(RIG["HEAD"], Matrix.Rotation(-0.22 * lunge, 3, "X"))
    pose_qleg("FL", -0.35 * lunge, 0.35 * lunge)
    pose_qleg("FR", -0.35 * lunge, 0.35 * lunge)
    pose_qleg("HL", 0.28 * lunge, -0.20 * lunge)
    pose_qleg("HR", 0.28 * lunge, -0.20 * lunge)
    pin_paws(REST_PAW_Z)


def pose_die(phase):
    t = min(1.0, phase / (2 * math.pi * max(FRAMES - 1, 1) / max(FRAMES, 1)))
    eased = t * t * (3 - 2 * t)
    world_turn(RIG["ROOT"], Matrix.Rotation(1.42 * eased, 3, "Y"))
    b = pb[RIG["ROOT"]]
    dz = -0.38 * GAME_H * eased
    b.location = b.bone.matrix_local.to_3x3().inverted() @ (ARM_INV_3 @ Vector((0.0, 0.0, dz)))
    bpy.context.view_layer.update()


CLIPS = {"walk": pose_walk, "run": pose_run, "idle": pose_idle, "attack": pose_attack, "die": pose_die}


def set_pose(phase):
    reset_pose()
    CLIPS[CLIP](phase)
    if FUR_PRESET:
        pose_wind(arm, phase, strength=1.0)
    bpy.context.view_layer.update()


sc = bpy.context.scene
YAW = math.radians(YAW_DEG)
PITCH = math.radians(55)
D = 6.0
_pts = world_pts_mesh()
FX, FY, FZ = [(min(p[i] for p in _pts) + max(p[i] for p in _pts)) / 2 for i in range(3)]
ext = max(span(_pts, 0)[1] - span(_pts, 0)[0], span(_pts, 1)[1] - span(_pts, 1)[0], GAME_H)
bpy.ops.object.camera_add(
    location=(FX + D * math.sin(YAW) * math.cos(PITCH), FY - D * math.cos(YAW) * math.cos(PITCH), FZ + D * math.sin(PITCH)),
    rotation=(math.pi / 2 - PITCH, 0, YAW),
)
cam = bpy.context.object
cam.data.type = "ORTHO"
cam.data.ortho_scale = float(os.environ["ORTHO_WORLD_SCALE"]) if os.environ.get("ORTHO_WORLD_SCALE") else ext * 1.45
sc.camera = cam
sc.render.engine = "BLENDER_WORKBENCH"
sc.display.shading.light = "FLAT"
sc.display.shading.color_type = "TEXTURE"
sc.render.resolution_x = sc.render.resolution_y = PX
sc.render.film_transparent = True
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGBA"

for f in range(FRAMES):
    set_pose(2 * math.pi * f / FRAMES)
    bpy.context.evaluated_depsgraph_get().update()
    sc.render.filepath = os.path.join(OUTDIR, f"{NAME}_f{f:02d}.png")
    bpy.ops.render.render(write_still=True)

def set_materials(obj, mats):
    obj.data.materials.clear()
    for m in mats:
        obj.data.materials.append(m)


if os.environ.get("BAKE_PASSES"):
    bake_objs = [mesh] + ([fur_obj] if fur_obj else [])
    orig_mats = {ob.name: list(ob.data.materials) for ob in bake_objs}
    sc.render.engine = "BLENDER_EEVEE"
    sc.eevee.taa_render_samples = 1
    sc.display_settings.display_device = "sRGB"
    sc.view_settings.view_transform = "Standard"

    # Normal map + painterly fur facets
    mat_n = bpy.data.materials.new("bake_normal")
    mat_n.use_nodes = True
    nodes, links = mat_n.node_tree.nodes, mat_n.node_tree.links
    nodes.clear()
    tc = nodes.new("ShaderNodeTexCoord")
    mp_n = nodes.new("ShaderNodeMapping")
    mp_n.vector_type = "TEXTURE"
    mp_n.inputs["Scale"].default_value = (4.0, 12.0, 5.0)
    links.new(tc.outputs["Object"], mp_n.inputs["Vector"])
    ns = nodes.new("ShaderNodeTexNoise")
    ns.inputs["Scale"].default_value = 3.5
    ns.inputs["Detail"].default_value = 4.0
    links.new(mp_n.outputs["Vector"], ns.inputs["Vector"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.25
    bump.inputs["Distance"].default_value = 0.025
    links.new(ns.outputs["Fac" if "Fac" in ns.outputs else "Factor"], bump.inputs["Height"])
    cam_r = cam.matrix_world.to_3x3() @ Vector((1, 0, 0))
    cam_u = cam.matrix_world.to_3x3() @ Vector((0, 1, 0))
    cam_f = cam.matrix_world.to_3x3() @ Vector((0, 0, 1))
    comb = nodes.new("ShaderNodeCombineXYZ")
    for sock, axis in zip(comb.inputs, (cam_r, cam_u, cam_f)):
        dot = nodes.new("ShaderNodeVectorMath")
        dot.operation = "DOT_PRODUCT"
        dot.inputs[1].default_value = (axis.x, axis.y, axis.z)
        links.new(bump.outputs["Normal"], dot.inputs[0])
        mr = nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = -1.0
        mr.inputs["From Max"].default_value = 1.0
        links.new(dot.outputs["Value"], mr.inputs["Value"])
        links.new(mr.outputs["Result"], sock)
    emit = nodes.new("ShaderNodeEmission")
    links.new(comb.outputs["Vector"], emit.inputs["Color"])
    out = nodes.new("ShaderNodeOutputMaterial")
    links.new(emit.outputs["Emission"], out.inputs["Surface"])

    for ob in bake_objs:
        set_materials(ob, [mat_n])
    for f in range(FRAMES):
        set_pose(2 * math.pi * f / FRAMES)
        bpy.context.evaluated_depsgraph_get().update()
        sc.render.filepath = os.path.join(OUTDIR, f"{NAME}_normal_f{f:02d}.png")
        bpy.ops.render.render(write_still=True)

    # Height map matching Silvermoon stage.py HEIGHT_MAX=8.0
    mat_h = bpy.data.materials.new("bake_height")
    mat_h.use_nodes = True
    hn, hl = mat_h.node_tree.nodes, mat_h.node_tree.links
    hn.clear()
    g_n = hn.new("ShaderNodeNewGeometry")
    sep = hn.new("ShaderNodeSeparateXYZ")
    hl.new(g_n.outputs["Position"], sep.inputs["Vector"])
    mrh = hn.new("ShaderNodeMapRange")
    mrh.inputs["From Min"].default_value = FLOOR_Z
    mrh.inputs["From Max"].default_value = FLOOR_Z + 8.0
    mrh.inputs["To Min"].default_value = 0.0
    mrh.inputs["To Max"].default_value = 1.0
    hl.new(sep.outputs["Z"], mrh.inputs["Value"])
    em_h = hn.new("ShaderNodeEmission")
    hl.new(mrh.outputs["Result"], em_h.inputs["Color"])
    out_h = hn.new("ShaderNodeOutputMaterial")
    hl.new(em_h.outputs["Emission"], out_h.inputs["Surface"])

    for ob in bake_objs:
        set_materials(ob, [mat_h])
    for f in range(FRAMES):
        set_pose(2 * math.pi * f / FRAMES)
        bpy.context.evaluated_depsgraph_get().update()
        sc.render.filepath = os.path.join(OUTDIR, f"{NAME}_height_f{f:02d}.png")
        bpy.ops.render.render(write_still=True)

    for ob in bake_objs:
        set_materials(ob, orig_mats[ob.name])

reset_pose()
bpy.ops.export_scene.gltf(
    filepath=os.path.join(OUTDIR, f"{NAME}_rigged.glb"),
    export_format="GLB", use_active_scene=True, export_skins=True,
)
print("QUAD_DONE", FRAMES, "clip=%s" % CLIP, flush=True)
