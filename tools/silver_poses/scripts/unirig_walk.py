"""Piloto 2: esqueleto UniRig + pesos por distância + animações procedurais (world-space) + export.

Uso:
  blender -b -P unirig_walk.py -- <mesh.glb> <skel.fbx> <outdir> <name> [frames=8] [px=256] [yaw_graus=45] [item=-] [clip=walk]

Env vars opcionais:
  GATE_JSON=<path>     despeja malha + esqueleto em repouso para skel_gate.py
  ANIM_3D_JSON=<path>  despeja juntas 3D por frame para anim_gate.py
  OVERLAY=1            despeja projeção 2D das juntas por frame
  CLIP=walk|run|idle|attack|die  sobrescreve o clipe (se não passado no argv[8])
  GAME_H_OVERRIDE=<m>  altura de jogo (padrão 1.8; ex.: 2.40 besta, 1.45 ancião, 1.15 criança)
  FUR_PRESET=<nome>    enxerta fur (hybrid_fur_graft) + vento; passes de bake trocam tambem o material da fur
  ARCHETYPE_MODE=      ""|biped|werewolf|pillar|floating|gargoyle. Os tres ultimos toleram pernas/bracos
                       ausentes e usam clipes proprios (sem perna). werewolf = bipede encurvado (idle/walk/attack/die)
                       e run em quatro apoios (maos e pes no chao); chao = ponto mais baixo da malha (FLOOR_Z).

Convenção de eixos após encaixe (UniRig / TRELLIS):
  +X = direita do observador (lado direito do corpo), -Y = frente, +Z = cima.
  Rotação +theta em torno de +X:
    - osso apontando +Z (tronco): inclina para FRENTE (-Y)
    - osso apontando -Z (coxa/canela/braço): balança para TRÁS (+Y)
    - joelho dobra anatomicamente com +theta; cotovelo dobra para frente com -theta.
"""

import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

FUR_PRESET = os.environ.get("FUR_PRESET", "")
ARCHETYPE_MODE = os.environ.get("ARCHETYPE_MODE", "")
LOOSE_ARCHETYPES = ("pillar", "floating", "gargoyle")
if ARCHETYPE_MODE not in ("", "biped", "werewolf", *LOOSE_ARCHETYPES):
    sys.exit(f"ARCHETYPE_MODE invalido: {ARCHETYPE_MODE!r}")
if FUR_PRESET:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from hybrid_fur_graft import graft_fur, pose_wind

argv = sys.argv[sys.argv.index("--") + 1:]
MESH, SKEL, OUTDIR, NAME = argv[0], argv[1], os.path.abspath(argv[2]), argv[3]
FRAMES = int(argv[4]) if len(argv) > 4 else 8
PX = int(argv[5]) if len(argv) > 5 else 256
YAW_DEG = float(argv[6]) if len(argv) > 6 else 45.0
ITEM = argv[7] if len(argv) > 7 and argv[7] != "-" else None
CLIP = argv[8] if len(argv) > 8 else os.environ.get("CLIP", "walk")
GAME_H = float(os.environ.get("GAME_H_OVERRIDE", 1.8))
HOOD_BAND = 0.15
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


def world_pts_skel():
    pts = []
    for b in arm.data.bones:
        pts.append(arm.matrix_world @ b.head_local)
        pts.append(arm.matrix_world @ b.tail_local)
    return pts


def span(pts, i):
    vals = [p[i] for p in pts]
    return min(vals), max(vals)


# 1. Encaixe pela caixa da malha "character" do FBX UniRig
_mb = world_pts_mesh()
_cb = CHAR_BOX
S = [(span(_mb, i)[1] - span(_mb, i)[0]) / max(span(_cb, i)[1] - span(_cb, i)[0], 1e-6) for i in range(3)]
C_char = [(span(_cb, i)[0] + span(_cb, i)[1]) / 2 for i in range(3)]
C_mesh = [(span(_mb, i)[0] + span(_mb, i)[1]) / 2 for i in range(3)]
arm.scale = tuple(S)
arm.location = tuple(C_mesh[i] - S[i] * C_char[i] for i in range(3))
bpy.context.view_layer.update()
print("FIT_CHAR scale", [round(v, 4) for v in S], flush=True)

# 2. Escala de jogo (GAME_H = 1.8 m) e aplica escala/rotação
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


def strip_floating_islands(obj, min_ratio=0.03):
    """Remove apenas ilhas soltas pequenas LONGE dos ossos (ex.: arma flutuante do TRELLIS), preservando 100% das pernas/botas sob mantos e costuras UV."""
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
                other = e.other_vert(cur)
                if other.index not in visited:
                    visited.add(other.index)
                    stack.append(other)
        islands.append(comp)
    if len(islands) <= 1:
        bm_w.free()
        return
    islands.sort(key=len, reverse=True)
    main_n = len(islands[0])
    # Amostra pontos ao longo de todos os ossos (em espaço local da malha) para nunca apagar botas/pernas ligadas a ossos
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
        # Ilha pequena (<3%): mantém se estiver próxima de algum osso (ex.: bota, acessório preso ao corpo)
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
        print(f"SANITIZE_MESH kept_welded={len(kept_coords)} dropped_verts={len(drop)} islands={len(islands)}", flush=True)
    bm.free()


strip_floating_islands(mesh)
bpy.context.view_layer.update()


def sync_skeleton_floor(tol=0.025, max_over=0.04):
    """Após strip de ilhas (malha pode perder um pico/arma), alinha o piso do esqueleto ao piso da malha
    e comprime o topo do esqueleto se ele passar do topo da malha. Sem nome de osso nem de unidade."""
    mesh_lo, mesh_hi = span(world_pts_mesh(), 2)
    skel_lo, skel_hi = span(world_pts_skel(), 2)
    if abs(skel_lo - mesh_lo) > tol:
        dz = mesh_lo - skel_lo
        arm.location.z += dz
        bpy.context.view_layer.update()
        skel_lo, skel_hi = skel_lo + dz, skel_hi + dz
        print(f"FLOOR_SYNC dz={dz:+.3f}", flush=True)
    if skel_hi > mesh_hi + max_over:
        k = max(0.9, (mesh_hi - mesh_lo) / max(skel_hi - mesh_lo, 1e-6))
        arm.scale.z *= k
        arm.location.z = mesh_lo + (arm.location.z - mesh_lo) * k
        bpy.context.view_layer.update()
        print(f"TOP_SQUASH k={k:.3f}", flush=True)


def clamp_centerline_bones_to_slice(sample_n=12000, slice_frac=0.03, min_verts=5):
    """Pontas de ossos centrais fora da faixa Y da fatia Z local da malha (ex.: osso protuberante
    para trás) são trazidas para dentro. Faixa Y = extensão real do corpo naquela altura, não o bbox global."""
    mp = world_pts_mesh()
    cx = (span(mp, 0)[0] + span(mp, 0)[1]) / 2
    hw = (span(mp, 0)[1] - span(mp, 0)[0]) / 2
    step = max(1, len(mesh.data.vertices) // sample_n)
    verts = [mesh.matrix_world @ v.co for v in list(mesh.data.vertices)[::step]]
    slice_h = slice_frac * GAME_H
    moves, checked = [], 0  # (bone name, "head_local"|"tail_local", world point after clamp)
    for b in arm.data.bones:
        for attr in ("head_local", "tail_local"):
            p = arm.matrix_world @ getattr(b, attr)
            if abs(p.x - cx) >= 0.10 * hw:
                continue
            band = [v.y for v in verts if abs(v.z - p.z) <= slice_h]
            if len(band) < min_verts:
                continue
            y_lo, y_hi = min(band), max(band)
            checked += 1
            if y_lo + 0.015 <= p.y <= y_hi - 0.015:
                continue
            moves.append((b.name, attr, Vector((p.x, min(max(p.y, y_lo + 0.02), y_hi - 0.02), p.z))))
    if not moves:
        return
    inv = arm.matrix_world.inverted()
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        for name, attr, world_pt in moves:
            eb = arm.data.edit_bones[name]  # refs de Bone não sobrevivem ao mode_set: só nomes
            setattr(eb, "head" if attr == "head_local" else "tail", inv @ world_pt)
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()
    print("Y_CLAMP", [(n, a.split("_")[0], round(p.y, 3)) for n, a, p in moves], flush=True)


sync_skeleton_floor()
clamp_centerline_bones_to_slice()
bpy.context.view_layer.update()

for i, ax in enumerate("XYZ"):
    print("FIT", ax, "mesh=%.3f..%.3f" % span(world_pts_mesh(), i),
          "skel=%.3f..%.3f" % span(world_pts_skel(), i))


def _spine_chain(bones, central_names):
    """Coluna por topologia: da raiz central segue sempre o filho central de maior subárvore.
    Cauda (ramo central do pelve) fica de fora. Ordenar por Z não serve: a cauda cai abaixo do pelve."""
    roots = [b for b in bones if b.name in central_names and (not b.parent or b.parent.name not in central_names)]
    node = max(roots, key=lambda b: len(b.children_recursive), default=None)
    chain = []
    while node is not None:
        chain.append(node)
        kids = [c for c in node.children if c.name in central_names]
        node = max(kids, key=lambda c: len(c.children_recursive), default=None)
    return chain


def adjust_head_bone_geometrically():
    """Detecta o osso do topo da coluna (cabeça) sem nome hardcoded; estica até o crânio se ficar baixo."""
    mp = world_pts_mesh()
    lo_z, hi_z = span(mp, 2)
    cx = (span(mp, 0)[0] + span(mp, 0)[1]) / 2
    hw = (span(mp, 0)[1] - span(mp, 0)[0]) / 2
    central = [
        b for b in arm.data.bones
        if abs((arm.matrix_world @ b.head_local).x - cx) < 0.08 * hw
        and abs((arm.matrix_world @ b.tail_local).x - cx) < 0.08 * hw
    ]
    spine = _spine_chain(arm.data.bones, {b.name for b in central})
    if not spine:
        return None
    head_b = spine[-1]
    head_name = str(head_b.name)
    top_z = (arm.matrix_world @ head_b.tail_local).z
    target_z = hi_z - 0.105 * GAME_H  # crânio (~10.5% abaixo do topo de capuz/cabelo)
    if top_z < hi_z - 0.13 * GAME_H:
        bpy.context.view_layer.objects.active = arm
        bpy.ops.object.mode_set(mode="EDIT")
        eb = arm.data.edit_bones[head_name]
        inv = arm.matrix_world.inverted()
        top = arm.matrix_world @ eb.tail
        eb.tail = inv @ Vector((top.x, top.y, target_z))
        bpy.ops.object.mode_set(mode="OBJECT")
        bpy.context.view_layer.update()
        print("HEAD_TAIL", head_name, [round(v, 3) for v in arm.matrix_world @ arm.data.bones[head_name].tail_local], flush=True)
    return head_name


HEAD_BONE = adjust_head_bone_geometrically()

# Gate visual estático
if os.environ.get("GATE_JSON"):
    bpy.context.view_layer.update()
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


def _walk_limb(root, tip, pos, hw):
    """Cadeia de ossos a partir da raiz; para no primeiro ramo largo (dedos) e devolve os dedos."""
    chain, f_list = [root], []
    while chain[-1].children:
        last = chain[-1]
        if len(last.children) >= 2 and abs(tip(last).x - pos(root).x) > 0.35 * hw:
            f_list = [c.name for c in last.children_recursive]
            break
        chain.append(max(last.children, key=lambda c: len(c.children_recursive)))
    return chain, f_list


def _limb_kind(chain, pos, tip, mid_z):
    """Braço = raiz acima do meio do tronco. Perna = raiz abaixo do meio e ponta abaixo da raiz.
    Largura lateral não decide: perna de besta em compasso largo (|x|~0.66) continua perna."""
    h, t = pos(chain[0]), tip(chain[-1])
    if h.z >= mid_z:
        return "arm"
    if t.z < h.z:
        return "leg"
    return None


def _find_tail_chain(spine, central, pos, tip):
    """Cadeia central de ossos da cauda a partir da pelve apontando para trás (+Y). Lista vazia se não houver."""
    names = {b.name for b in spine}
    root = next((c for c in spine[0].children
                 if c.name in central and c.name not in names and (tip(c) - pos(c)).y > 0.05), None)
    if root is None:
        return []
    chain, cur = [root.name], root
    while cur.children:
        cands = [ch for ch in cur.children if ch.name not in names]
        if not cands:
            break
        cur = max(cands, key=lambda ch: (tip(ch) - pos(ch)).length)
        chain.append(cur.name)
    return chain


def detect_skeleton():
    """Detecta coluna (topológica), cauda, pernas e braços pela geometria (sem Z-sort, sem nome fixo)."""
    bones = arm.data.bones
    pos = lambda b: arm.matrix_world @ b.head_local
    tip = lambda b: arm.matrix_world @ b.tail_local
    mp = world_pts_mesh()
    hw = (span(mp, 0)[1] - span(mp, 0)[0]) / 2
    root_b = next((b for b in bones if b.parent is None), bones[0])
    cx = pos(root_b).x
    central = {b.name for b in bones if abs(pos(b).x - cx) < 0.14 * hw and abs(tip(b).x - cx) < 0.14 * hw}

    spine = _spine_chain(bones, central) or [bones[0]]
    pelvis = spine[0].name
    spine_mid = spine[min(1, len(spine) - 1)].name
    chest_b = spine[-2] if len(spine) >= 2 else spine[-1]
    chest = chest_b.name
    head = HEAD_BONE or spine[-1].name
    mid_z = (pos(spine[0]).z + pos(chest_b).z) * 0.5
    tail_chain = _find_tail_chain(spine, central, pos, tip)

    legs, arms = [], []
    arm_fingers = {"R": [], "L": []}
    for b in bones:
        if not b.parent or b.parent.name not in central or b.name in central:
            continue
        chain, f_list = _walk_limb(b, tip, pos, hw)
        if len(chain) < 2:
            continue
        kind = _limb_kind(chain, pos, tip, mid_z)
        if kind == "arm":
            arms.append((chain, f_list))
        elif kind == "leg":
            legs.append(chain)

    if len(legs) != 2 or len(arms) != 2:
        print("MAP_FAIL legs=%d arms=%d" % (len(legs), len(arms)), flush=True)
        if ARCHETYPE_MODE not in LOOSE_ARCHETYPES:
            sys.exit(2)

    def side(chain):
        return "R" if (tip(chain[0]).x - cx) > 0 else "L"

    rig = {
        "PELVIS": pelvis, "SPINE": spine_mid, "CHEST": chest, "HEAD": head,
    }
    if tail_chain:
        rig["TAIL"] = tail_chain[0]
        rig["TAIL_CHAIN"] = tuple(tail_chain)
    for chain in legs:
        s = side(chain)
        rig[f"LEG_{s}"] = tuple(c.name for c in chain[:3])  # (thigh, shin, metatarsus/foot)
        rig[f"TOE_{s}"] = chain[-1].name  # ponta real da perna (contato com o chão; digitígrado = 4 ossos)
    for chain, f_list in arms:
        s = side(chain)
        arm_fingers[s] = f_list
        if len(chain) >= 4:
            rig[f"CLAV_{s}"] = chain[0].name
            rig[f"ARM_{s}"] = (chain[1].name, chain[2].name)
            rig[f"HAND_{s}"] = chain[3].name
        elif len(chain) == 3:
            rig[f"CLAV_{s}"] = chain[0].name
            rig[f"ARM_{s}"] = (chain[1].name, chain[2].name)
        else:
            rig[f"ARM_{s}"] = (chain[0].name, chain[1].name)
    rig["FINGERS_R"] = arm_fingers["R"]
    rig["FINGERS_L"] = arm_fingers["L"]
    rig["FINGERS"] = set(arm_fingers["R"] + arm_fingers["L"])

    printable = {k: v for k, v in sorted(rig.items()) if not k.startswith("FINGERS") and not k.startswith("TOE_")}
    print("MAP", printable, f"fingers={len(rig['FINGERS'])}", flush=True)
    return rig


def synthesize_missing_tail(rig):
    """Cria cadeia real tail_0..tail_2 se UniRig omitiu a cauda num lobisomem com geometria traseira (+Y)."""
    if ARCHETYPE_MODE != "werewolf" or "TAIL" in rig:
        return
    pelvis = arm.matrix_world @ arm.data.bones[rig["PELVIS"]].head_local
    chest_z = (arm.matrix_world @ arm.data.bones[rig["CHEST"]].tail_local).z
    mp = world_pts_mesh()
    h = span(mp, 2)[1] - span(mp, 2)[0]
    pts = np.array([tuple(mesh.matrix_world @ v.co) for v in mesh.data.vertices], dtype=np.float32)
    mask = (pts[:, 1] > pelvis.y + 0.12 * h) & (pts[:, 2] < chest_z) & (np.abs(pts[:, 0] - pelvis.x) < 0.08 * h)
    tpts = pts[mask]
    if len(tpts) < 40 or (tpts[:, 1].max() - pelvis.y) < 0.15 * h:
        return
    ys = np.quantile(tpts[:, 1], [0.12, 0.45, 0.78, 0.98])
    nodes = [Vector((pelvis.x, pelvis.y + 0.05 * h, pelvis.z - 0.04 * h))]
    for q0, q1 in zip([tpts[:, 1].min(), ys[0], ys[1], ys[2]], [ys[0], ys[1], ys[2], tpts[:, 1].max() + 1e-4]):
        sl = tpts[(tpts[:, 1] >= q0) & (tpts[:, 1] <= q1)]
        if len(sl):
            nodes.append(Vector(sl.mean(axis=0).tolist()))
    if len(nodes) < 4:
        return
    # Garante 3 ossos encadeados (4 nós: base -> mid1 -> mid2 -> tip)
    nodes = [nodes[0], nodes[1], nodes[2], nodes[-1]]
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        ebs = arm.data.edit_bones
        inv = arm.matrix_world.inverted()
        parent_eb = ebs[rig["PELVIS"]]
        names = []
        for i in range(3):
            bn = f"tail_{i}"
            eb = ebs.new(bn)
            eb.head = inv @ nodes[i]
            eb.tail = inv @ nodes[i + 1]
            eb.parent = parent_eb
            eb.use_deform = True
            parent_eb = eb
            names.append(bn)
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
    rig["TAIL"] = names[0]
    rig["TAIL_CHAIN"] = tuple(names)
    print("SYNTH_TAIL", names, [[round(c, 3) for c in p] for p in nodes], flush=True)


RIG = detect_skeleton()
synthesize_missing_tail(RIG)

# 3. Skinning por distância (dedos só competem localmente perto da mão, nunca puxam manto/tronco)
SIGMA, KEEP = 0.06, 3


def seg_dist(p, a, b):
    ab = b - a
    t = max(0.0, min(1.0, (p - a).dot(ab) / max(ab.length_squared, 1e-9)))
    return (p - (a + ab * t)).length


def shoulder_frame():
    """(cx, half-width, z) of the shoulder line. Without both arms: mesh centre, narrow band, chest height."""
    if "ARM_R" in RIG and "ARM_L" in RIG:
        sh_r = arm.matrix_world @ arm.data.bones[RIG["ARM_R"][0]].head_local
        sh_l = arm.matrix_world @ arm.data.bones[RIG["ARM_L"][0]].head_local
        return (sh_r.x + sh_l.x) * 0.5, max(abs(sh_r.x - sh_l.x) * 0.5, 0.08), (sh_r.z + sh_l.z) * 0.5
    mp = world_pts_mesh()
    chest = arm.matrix_world @ arm.data.bones[RIG["CHEST"]].head_local
    return (span(mp, 0)[0] + span(mp, 0)[1]) / 2.0, 0.08, chest.z


def bind_by_distance():
    finger_set = RIG["FINGERS"]
    arm_r_set = set(RIG.get("ARM_R", ())) | ({RIG["HAND_R"]} if "HAND_R" in RIG else set()) | set(RIG.get("FINGERS_R", ()))
    arm_l_set = set(RIG.get("ARM_L", ())) | ({RIG["HAND_L"]} if "HAND_L" in RIG else set()) | set(RIG.get("FINGERS_L", ()))
    arm_all = arm_r_set | arm_l_set
    clav_set = {RIG[k] for k in ("CLAV_R", "CLAV_L") if k in RIG}
    tail_set = set(RIG.get("TAIL_CHAIN", ()))
    leg_set = set(RIG.get("LEG_R", ())) | set(RIG.get("LEG_L", ())) | {RIG[k] for k in ("TOE_R", "TOE_L") if k in RIG}

    cx, sh_hw, shoulder_z = shoulder_frame()
    pelvis_pt = arm.matrix_world @ arm.data.bones[RIG["PELVIS"]].head_local
    pelvis_y, pelvis_z = pelvis_pt.y, pelvis_pt.z
    sleeve_z_min = pelvis_z - 0.12

    body_segs = [
        (arm.matrix_world @ b.head_local, arm.matrix_world @ b.tail_local, b.name)
        for b in arm.data.bones if b.name not in finger_set
    ]
    arm_r_segs = [(a, b) for a, b, n in body_segs if n in arm_r_set]
    arm_l_segs = [(a, b) for a, b, n in body_segs if n in arm_l_set]
    tail_segs = [(a, b) for a, b, n in body_segs if n in tail_set]
    finger_segs = [
        (arm.matrix_world @ b.head_local, arm.matrix_world @ b.tail_local, b.name)
        for b in arm.data.bones if b.name in finger_set
    ]
    groups = {b.name: mesh.vertex_groups.new(name=b.name) for b in arm.data.bones}
    for v in mesh.data.vertices:
        p = mesh.matrix_world @ v.co
        dx = p.x - cx
        # Isola mangas largas (ex.: necromancer) fora do tronco sem capturar faixas/bolsas longe do braço
        is_sleeve_r = dx > sh_hw * 1.08 and p.z > sleeve_z_min and any(seg_dist(p, a, b) < 0.22 for a, b in arm_r_segs)
        is_sleeve_l = dx < -sh_hw * 1.08 and p.z > sleeve_z_min and any(seg_dist(p, a, b) < 0.22 for a, b in arm_l_segs)
        is_torso_core = abs(dx) < sh_hw * 0.88 and p.z < shoulder_z - 0.06
        is_tail = bool(tail_segs) and (p.y > pelvis_y + 0.28) and (p.z < shoulder_z) and (abs(dx) < 0.12)

        cands = []
        for a, b, name in body_segs:
            d = seg_dist(p, a, b)
            if is_tail:
                if name in leg_set or name in arm_all:
                    d += 0.65
            elif name in tail_set:
                d += 0.65
            if is_sleeve_r and name not in arm_r_set and name not in clav_set:
                d += 0.38
            elif is_sleeve_l and name not in arm_l_set and name not in clav_set:
                d += 0.38
            elif is_torso_core and name in arm_all:
                d += 0.38
            cands.append((d, name))
        for a, b, name in finger_segs:
            d = seg_dist(p, a, b)
            if d < 0.14 and not is_torso_core:
                cands.append((d, name))
        best = sorted(cands)[:KEEP]
        # Pesos relativos ao vizinho mais próximo: o mesmo resultado normalizado, mas sem underflow.
        # (Antes, verts a >0.45 m de qualquer osso davam sum(w) < 1e-12 e peso zero: pontas de orelha, focinho, garras.)
        d0 = best[0][0]
        w = [math.exp(-(d * d - d0 * d0) / (2 * SIGMA * SIGMA)) for d, _ in best]
        s = sum(w)
        for (_, name), wi in zip(best, w):
            groups[name].add([v.index], wi / s, "REPLACE")
    mod = mesh.modifiers.new("Armature", "ARMATURE")
    mod.object = arm
    mesh.parent = arm
    mesh.matrix_parent_inverse = arm.matrix_world.inverted()


def _smoothstep(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def fix_unweighted_and_skull_weights(mesh, arm, rig, min_total=0.05):
    """Limpeza determinística pós-bind (antes do enxerto de fur, que cria ossos de deform próprios).
    1) Vértice com soma de peso < min_total recebe 1.0 no osso de corpo mais próximo.
    2) Vértice cujo osso mais próximo é HEAD e que fica acima do pescoço (CHEST.tail) vai inteiro para HEAD:
       crânio, focinho e orelhas viram um bloco rígido. Faixa de transição de 0.04*GAME_H no pescoço.
    Afirma zero vértices sem peso ao final."""
    vg = mesh.vertex_groups
    segs_all = [(b.name, arm.matrix_world @ b.head_local, arm.matrix_world @ b.tail_local) for b in arm.data.bones]
    segs_body = [s for s in segs_all if s[0] not in rig["FINGERS"]]
    neck_z = (arm.matrix_world @ arm.data.bones[rig["CHEST"]].tail_local).z
    band = 0.04 * GAME_H
    head = rig["HEAD"]
    n_fix = n_head = 0
    for v in mesh.data.vertices:
        p = mesh.matrix_world @ v.co
        if sum(e.weight for e in v.groups) < min_total:
            nearest = min(segs_all, key=lambda s: seg_dist(p, s[1], s[2]))[0]
            for e in list(v.groups):
                vg[e.group].remove([v.index])
            vg[nearest].add([v.index], 1.0, "REPLACE")
            n_fix += 1
        if p.z < neck_z - band:
            continue
        if min(segs_body, key=lambda s: seg_dist(p, s[1], s[2]))[0] != head:
            continue
        t = _smoothstep((p.z - (neck_z - band)) / (2 * band))
        weights = {vg[e.group].name: e.weight for e in v.groups}
        for e in list(v.groups):
            vg[e.group].remove([v.index])
        for n, w in weights.items():
            if n != head and w * (1 - t) > 1e-6:
                vg[n].add([v.index], w * (1 - t), "REPLACE")
        vg[head].add([v.index], weights.get(head, 0.0) * (1 - t) + t, "REPLACE")
        n_head += 1
    unweighted = sum(1 for v in mesh.data.vertices if sum(e.weight for e in v.groups) < min_total)
    print(f"UNWEIGHTED_FIXED {n_fix} HEAD_RIGID {n_head}", flush=True)
    assert unweighted == 0, f"UNWEIGHTED_VERTS {unweighted} after cleanup"
    print("UNWEIGHTED_VERTS 0", flush=True)


bind_by_distance()
fix_unweighted_and_skull_weights(mesh, arm, RIG)
bound = sum(1 for v in mesh.data.vertices if any(e.weight > 0.01 for e in v.groups))
print("SKIN_DONE groups=%d bound_verts=%d/%d" % (len(mesh.vertex_groups), bound, len(mesh.data.vertices)))
LUMA_W = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def lift_coat_albedo(mesh_obj):
    """werewolf: grades Base Color coat to match WOLF_PALETTE (deep charcoal/slate/umber, never flat clay-grey)."""
    img = next((n.image for m in mesh_obj.data.materials if m and m.use_nodes for n in m.node_tree.nodes
                if n.bl_idname == "ShaderNodeTexImage" and n.image), None)
    if img is None:
        return
    pal = os.environ.get("WOLF_PALETTE", "obsidian_moon")
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)
    rgb = px[..., :3]
    lum = rgb @ LUMA_W
    chroma = rgb.max(axis=-1) - rgb.min(axis=-1)
    coat = 1.0 - _smooth01((chroma - 0.12) / 0.12)
    if pal == "legacy":
        lift_w = (1.0 - _smooth01(lum / 0.30)) * coat
        rgb_graded = rgb + lift_w[..., None] * np.array([0.110, 0.130, 0.165], dtype=np.float32)
    else:
        # Deep rich werewolf fur-skin coat: preserves muscle darks + creases, kills flat pale putty-grey!
        # Map coat through contrast S-curve + palette tint so bare arms/legs fuse seamlessly with dark fur roots!
        pal_cfg = {
            "obsidian_moon":    (0.74, 1.24, np.array([0.90, 0.94, 1.04]), np.array([0.048, 0.052, 0.064])),
            "old_beast_frost":  (0.76, 1.24, np.array([0.92, 0.95, 1.03]), np.array([0.048, 0.052, 0.064])),
            "carpathian_timber":(0.66, 1.30, np.array([1.04, 0.92, 0.80]), np.array([0.042, 0.034, 0.028])),
        }
        gain, gamma, tint, lift = pal_cfg.get(pal, pal_cfg["obsidian_moon"])
        dark_coat = np.clip((np.clip(rgb, 0.0, 1.0) ** gamma) * gain * tint[None, None, :] + lift[None, None, :], 0.0, 1.0)
        rgb_graded = rgb * (1.0 - coat[..., None]) + dark_coat * coat[..., None]
    # Preserve & pop golden eyes / bloody mouth details
    detail = _smooth01((chroma - 0.12) / 0.12) * _smooth01((lum - 0.03) / 0.09)
    mean_c = rgb_graded.mean(axis=-1, keepdims=True)
    rgb_pop = mean_c + (rgb_graded - mean_c) * (1.0 + 0.55 * detail[..., None])
    warm_glow = _smooth01(((rgb[..., 0] - rgb[..., 2]) - 0.08) / 0.14) * _smooth01((rgb[..., 0] - 0.14) / 0.16)
    amber_boost = np.array([1.55, 1.35, 0.82], dtype=np.float32)
    rgb_pop = rgb_pop * (1.0 + warm_glow[..., None] * (amber_boost - 1.0))
    px[..., :3] = np.clip(rgb_pop, 0.0, 1.0)
    img.pixels.foreach_set(px.ravel())
    img.update()
    opaque = px[..., 3] > 0.5
    print(f"COAT_LIFT pal={pal} median_lum {np.median(lum[opaque]):.3f} -> {np.median((px[..., :3] @ LUMA_W)[opaque]):.3f}",
          flush=True)


def _smooth01(x):
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def graft_monster_claws():
    """Enxerta garras-foice procedurais (~0.38m em 3.05m) nos ossos HAND_R/L e TOE_R/L do lobisomem."""
    if ARCHETYPE_MODE != "werewolf":
        return None
    claw_mult = float(os.environ.get("CLAW_SCALE", "1.0"))
    scale = (GAME_H / 3.05) * claw_mult
    pos, faces, uvs, wt = [], [], [], []
    segs, sides = 4, 4
    arc = [math.tau * i / sides for i in range(sides)]

    def add_talon(root, fwd, curve_dir, side_v, length, r_base, bone_name):
        off = len(pos)
        other = fwd.cross(side_v).normalized()
        for k in range(segs + 1):
            f = k / segs
            c = root + fwd * (length * f) + curve_dir * (length * 0.42 * f * f)
            r = max(0.003 * scale, r_base * ((1.0 - f) ** 0.82))
            for a in arc:
                pos.append(c + (side_v * math.cos(a) + other * math.sin(a)) * r)
                uvs.append((0.5, min(0.98, max(0.02, f))))
                wt.append(bone_name)
        for k in range(segs):
            for j in range(sides):
                j2 = (j + 1) % sides
                a0, a1 = off + k * sides + j, off + k * sides + j2
                faces.append((a0, a1, a1 + sides, a0 + sides))

    for side_ch, side_sign in (("R", 1), ("L", -1)):
        hbn = RIG.get(f"HAND_{side_ch}")
        if hbn:
            hb = arm.data.bones[hbn]
            h0, h1 = arm.matrix_world @ hb.head_local, arm.matrix_world @ hb.tail_local
            fwd = (h1 - h0).normalized()
            inward = Vector((-side_sign * 0.7, -0.7, -0.15)).normalized()
            across = fwd.cross(inward)
            across = across.normalized() if across.length > 1e-4 else Vector((0.0, 1.0, 0.0))
            curl = across.cross(fwd).normalized()
            if curl.dot(inward) < 0:
                curl = -curl
            # 4 garras-foice curvas saindo exatamente das pontas dos dedos (sem polegar espetado de lado)
            for idx, sp in enumerate((-1.5, -0.5, 0.5, 1.5)):
                base = h1 + across * (sp * 0.046 * scale) + fwd * (0.04 * scale)
                dir_i = (fwd + across * (sp * 0.16)).normalized()
                talon_len = (0.36 if idx in (1, 2) else 0.29) * scale
                add_talon(base, dir_i, curl, across, talon_len, 0.025 * scale, hbn)
        tbn = RIG.get(f"TOE_{side_ch}")
        if tbn:
            tb = arm.data.bones[tbn]
            t0, t1 = arm.matrix_world @ tb.head_local, arm.matrix_world @ tb.tail_local
            tfwd = Vector((t1.x - t0.x, t1.y - t0.y, 0.0))
            tfwd = tfwd.normalized() if tfwd.length > 1e-4 else Vector((0.0, -1.0, 0.0))
            tside = Vector((1.0, 0.0, 0.0))
            for sp in (-1.0, 0.0, 1.0):
                base = t1 + tside * (sp * 0.045 * scale) - tfwd * (0.03 * scale) + Vector((0.0, 0.0, 0.02 * scale))
                add_talon(base, (tfwd + tside * (sp * 0.12)).normalized(), Vector((0.0, 0.0, -0.35)),
                          tside, 0.17 * scale, 0.020 * scale, tbn)

    if not pos:
        return None
    me = bpy.data.meshes.new("MonsterClaws")
    me.from_pydata([tuple(p) for p in pos], [], faces)
    me.update()
    uv_layer = me.uv_layers.new(name="UVMap")
    loop_vi = np.empty(len(me.loops), dtype=np.int32)
    me.loops.foreach_get("vertex_index", loop_vi)
    uv_layer.data.foreach_set("uv", np.asarray(uvs, dtype=np.float32)[loop_vi].ravel())
    # Textura 4x8 das garras conforme WOLF_PALETTE (obsidiana -> osso/sangue seco escuro, zero vermelho-ketchup!)
    pal = os.environ.get("WOLF_PALETTE", "obsidian_moon")
    img = bpy.data.images.new("ClawTex", 4, 8, alpha=True)
    img.colorspace_settings.name = "sRGB"
    px = np.ones((8, 4, 4), dtype=np.float32)
    for row in range(8):
        f = row / 7.0
        if pal == "old_beast_frost":
            # Garras de ferro/obsidiana escuras com ponta osso-acinzentado igual OLD beast
            px[row, :, :3] = (0.06 + 0.18 * f, 0.06 + 0.17 * f, 0.07 + 0.16 * f)
        elif pal == "carpathian_timber":
            # Chifre escuro -> ponta sangue seco escuro
            px[row, :, :3] = (0.10 + 0.14 * f, 0.08 + 0.06 * f, 0.07 + 0.03 * f) if f < 0.65 else (
                0.24 + 0.20 * (f - 0.65) / 0.35, 0.07, 0.05)
        elif pal == "legacy":
            px[row, :, :3] = (0.07, 0.06, 0.07) if f < 0.55 else (0.14 + 0.56 * (f - 0.55) / 0.45, 0.06, 0.05)
        else:
            # obsidian_moon: raiz obsidiana preta -> lamina osso-chumbo -> ponta carmesim seco sutil
            if f < 0.55:
                px[row, :, :3] = (0.06 + 0.16 * (f / 0.55), 0.06 + 0.15 * (f / 0.55), 0.07 + 0.15 * (f / 0.55))
            else:
                k = (f - 0.55) / 0.45
                px[row, :, :3] = (0.22 + 0.24 * k, 0.21 * (1.0 - 0.72 * k), 0.22 * (1.0 - 0.76 * k))
    img.pixels.foreach_set(px.ravel())
    img.pack()
    mat = bpy.data.materials.new("MonsterClaws")
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = img
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.45
    out = nodes.new("ShaderNodeOutputMaterial")
    links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    nodes.active = tex
    me.materials.append(mat)
    obj = bpy.data.objects.new("MonsterClaws", me)
    bpy.context.collection.objects.link(obj)
    obj.parent = arm
    obj.matrix_parent_inverse = arm.matrix_world.inverted()
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm
    by_bone = {}
    for vi, bn in enumerate(wt):
        by_bone.setdefault(bn, []).append(vi)
    for bn, idxs in by_bone.items():
        vg = obj.vertex_groups.new(name=bn)
        vg.add(idxs, 1.0, "REPLACE")
    print(f"MONSTER_CLAWS verts={len(pos)} faces={len(faces)}", flush=True)
    return obj


def graft_monster_eyes():
    """Enxerta 2 globos oculares brilhantes amarelo-ouro (#FFE828) exatamente nas órbitas da cabeça do lobisomem."""
    if ARCHETYPE_MODE != "werewolf" or "HEAD" not in RIG:
        return None
    img = next((n.image for m in mesh.data.materials if m and m.use_nodes for n in m.node_tree.nodes
                if n.bl_idname == "ShaderNodeTexImage" and n.image), None)
    if img is None:
        return None
    w, h_im = img.size
    px = np.empty(w * h_im * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(h_im, w, 4)
    me = mesh.data
    n = len(me.vertices)
    pts = np.array([tuple(mesh.matrix_world @ v.co) for v in me.vertices], dtype=np.float32)
    lv = np.empty(len(me.loops), dtype=np.int32)
    me.loops.foreach_get("vertex_index", lv)
    uv = np.empty(len(me.loops) * 2, dtype=np.float32)
    me.uv_layers.active.data.foreach_get("uv", uv)
    vuv = np.zeros((n, 2), dtype=np.float32)
    vuv[lv] = uv.reshape(-1, 2)
    xi = np.clip((vuv[:, 0] % 1.0 * w).astype(int), 0, w - 1)
    yi = np.clip((vuv[:, 1] % 1.0 * h_im).astype(int), 0, h_im - 1)
    rgb = px[yi, xi, :3]
    z_min, z_max = float(pts[:, 2].min()), float(pts[:, 2].max())
    hf = (pts[:, 2] - z_min) / max(z_max - z_min, 1e-6)
    cx = float(0.5 * (pts[:, 0].min() + pts[:, 0].max()))
    # Estritamente acima da boca (hf > 0.878): amostra APENAS os olhos ambar reais, zero labios/presas!
    warm = (rgb[:, 0] - rgb[:, 2] > 0.12) & (rgb[:, 0] > 0.18) & (hf > 0.878) & (hf < 0.945) & (pts[:, 1] < -0.10 * GAME_H)
    eye_mult = float(os.environ.get("EYE_SCALE", "1.0"))
    scale = GAME_H / 3.05
    centers = []
    for s in (1.0, -1.0):
        sel = pts[warm & ((pts[:, 0] - cx) * s > 0.015 * GAME_H)]
        if len(sel) >= 4:
            c = np.median(sel, axis=0)
            centers.append(Vector((float(c[0]), float(c[1]) - 0.018 * scale, float(c[2]) + 0.004 * scale)))
    if not centers:
        return None
    import bmesh
    bm = bmesh.new()
    for c in centers:
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.036 * scale * eye_mult, matrix=Matrix.Translation(c))
    me_eye = bpy.data.meshes.new("MonsterEyes")
    bm.to_mesh(me_eye)
    bm.free()
    uv_l = me_eye.uv_layers.new(name="UVMap")
    uv_l.data.foreach_set("uv", np.full(len(me_eye.loops) * 2, 0.5, dtype=np.float32))
    eimg = bpy.data.images.new("EyeGlowTex", 4, 4, alpha=True)
    eimg.colorspace_settings.name = "sRGB"
    epx = np.ones((4, 4, 4), dtype=np.float32)
    epx[:, :, :3] = (1.0, 0.92, 0.14)  # ouro-brilhante igual OLD beast!
    eimg.pixels.foreach_set(epx.ravel())
    eimg.pack()
    mat = bpy.data.materials.new("MonsterEyes")
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = eimg
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    if "Emission Color" in bsdf.inputs:
        links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = 3.0
    out = nodes.new("ShaderNodeOutputMaterial")
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    nodes.active = tex
    me_eye.materials.append(mat)
    obj = bpy.data.objects.new("MonsterEyes", me_eye)
    bpy.context.collection.objects.link(obj)
    obj.parent = arm
    obj.matrix_parent_inverse = arm.matrix_world.inverted()
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm
    vg = obj.vertex_groups.new(name=RIG["HEAD"])
    vg.add(list(range(len(me_eye.vertices))), 1.0, "REPLACE")
    print("MONSTER_EYES", [[round(v, 3) for v in c] for c in centers], flush=True)
    return obj


if ARCHETYPE_MODE == "werewolf":
    lift_coat_albedo(mesh)
fur_obj = graft_fur(mesh, arm, RIG, preset=FUR_PRESET) if FUR_PRESET else None
claw_obj = graft_monster_claws()
eye_obj = graft_monster_eyes()

# 4. Utilitários de pose em espaço do mundo (imune a roll/espelhamento de ossos UniRig)
pb = arm.pose.bones
FLOOR_Z = span(world_pts_mesh(), 2)[0]
ARM_INV_3 = arm.matrix_world.to_3x3().inverted()


def reset_pose():
    for b in pb:
        b.location = (0.0, 0.0, 0.0)
        b.rotation_mode = "QUATERNION"
        b.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        b.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()


def world_turn(name, world_rot3):
    """Aplica rotação 3x3 em espaço do mundo em torno da cabeça do pose bone."""
    b = pb[name]
    local_rot = (ARM_INV_3 @ world_rot3 @ arm.matrix_world.to_3x3()).to_4x4()
    T = Matrix.Translation(b.head)
    b.matrix = T @ local_rot @ T.inverted() @ b.matrix
    bpy.context.view_layer.update()


def aim_bone_world(name, target_dir):
    """Alinha direção atual do osso (head->tail no mundo) à direção target_dir no mundo."""
    b = pb[name]
    h = arm.matrix_world @ b.head
    t = arm.matrix_world @ b.tail
    cur = (t - h).normalized()
    tgt = target_dir.normalized()
    q = cur.rotation_difference(tgt)
    world_turn(name, q.to_matrix())


def compute_arm_min_out():
    """Calcula abertura lateral mínima do braço para nunca clipar dentro do tronco/túnica em corpos estreitos ou largos."""
    if "ARM_R" not in RIG or "ARM_L" not in RIG:
        return 0.05
    pelvis_z = (arm.matrix_world @ arm.data.bones[RIG["PELVIS"]].head_local).z
    chest_z = (arm.matrix_world @ arm.data.bones[RIG["CHEST"]].head_local).z
    z_lo, z_hi = min(pelvis_z, chest_z), max(pelvis_z, chest_z)
    # Estima meia-largura real do tronco (excluindo braços em A-pose na altura do peito)
    sh_r = arm.matrix_world @ arm.data.bones[RIG["ARM_R"][0]].head_local
    sh_l = arm.matrix_world @ arm.data.bones[RIG["ARM_L"][0]].head_local
    cx = (sh_r.x + sh_l.x) / 2.0
    sh_hw = abs(sh_r.x - sh_l.x) / 2.0
    # Só tronco verdadeiro: descarta vértices de braço em A-pose (muito além dos ombros)
    waist_xs = [
        abs((mesh.matrix_world @ v.co).x - cx)
        for v in mesh.data.vertices
        if z_lo <= (mesh.matrix_world @ v.co).z <= (z_lo + 0.45 * (z_hi - z_lo))
        and abs((mesh.matrix_world @ v.co).x - cx) <= sh_hw * 1.15
    ]
    torso_hw = sorted(waist_xs)[int(len(waist_xs) * 0.85)] if waist_xs else sh_hw
    arm_len = max((arm.data.bones[RIG["ARM_R"][0]].length + arm.data.bones[RIG["ARM_R"][1]].length) * 0.65, 0.20)
    needed_dx = max(0.0, (torso_hw + 0.045) - sh_hw)
    out_min = min(0.14, max(0.05, needed_dx / arm_len))
    print(f"ARM_CLEARANCE sh_hw={sh_hw:.3f} torso_hw={torso_hw:.3f} min_out={out_min:.3f}", flush=True)
    return out_min


ARM_MIN_OUT = compute_arm_min_out()


def pose_arm(side_key, side_sign, swing_x, elbow_bend=-0.28, out_ratio=0.06, lift_y=0.0, fist_curl=0.55, fore_inward=0.0):
    """Posiciona braço (upper + forearm + mão relaxada, clavícula intacta!) com folga dinâmica fora do tronco."""
    if side_key not in RIG:  # archetype sem esse braço
        return
    up, lo = RIG[side_key]
    side_ch = "R" if side_sign > 0 else "L"
    eff_out = max(out_ratio, ARM_MIN_OUT)
    # 0. Clavícula sobe naturalmente quando o braço levanta acima do ombro (evita vinco na axila no ataque!)
    clav = RIG.get(f"CLAV_{side_ch}")
    if clav and swing_x < -0.9:
        lift_frac = min(1.0, (-swing_x - 0.9) / 1.3)
        world_turn(clav, Matrix.Rotation(-side_sign * 0.22 * lift_frac, 3, "Y"))
    # 1. Braço superior desce rente ao tronco mas SEMPRE fora da caixa da túnica/peito
    target_up = Vector((side_sign * eff_out, lift_y, -1.0)).normalized()
    aim_bone_world(up, target_up)
    # 2. Balanço sagital puro frente/trás no eixo X do mundo
    if abs(swing_x) > 1e-5:
        world_turn(up, Matrix.Rotation(swing_x, 3, "X"))
    # 3. Antebraço segue o braço, pronação PARA DENTRO (+side_sign gira palma p/ coxa!) e dobra cotovelo (-Y)
    h_u = arm.matrix_world @ pb[up].head
    t_u = arm.matrix_world @ pb[up].tail
    upper_dir = (t_u - h_u).normalized()
    aim_bone_world(lo, upper_dir)
    world_turn(lo, Matrix.Rotation(side_sign * 1.45, 3, upper_dir))
    if abs(elbow_bend) > 1e-5:
        world_turn(lo, Matrix.Rotation(elbow_bend, 3, "X"))
    if abs(fore_inward) > 1e-5:
        # Traz antebraço dobrado levemente para dentro (punho de corredor sem sair lateralmente na câmera 45°)
        world_turn(lo, Matrix.Rotation(-side_sign * fore_inward, 3, "Z"))
    # 4. Relaxa mão e fecha dedos em torno do eixo ortogonal (fore_dir x palma_interna) — funciona em qualquer ângulo!
    h_l = arm.matrix_world @ pb[lo].head
    t_l = arm.matrix_world @ pb[lo].tail
    fore_dir = (t_l - h_l).normalized()
    inward = Vector((-side_sign, 0.0, 0.0))
    curl_axis = fore_dir.cross(inward)
    if curl_axis.length < 1e-4:
        curl_axis = Vector((0.0, side_sign, 0.0))
    else:
        curl_axis.normalize()
    hand_bn = RIG.get(f"HAND_{side_ch}")
    if hand_bn:
        aim_bone_world(hand_bn, fore_dir)
        world_turn(hand_bn, Matrix.Rotation(0.18, 3, curl_axis))
    for fbn in RIG.get(f"FINGERS_{side_ch}", ()):
        world_turn(fbn, Matrix.Rotation(fist_curl, 3, curl_axis))


def pose_leg(side_key, thigh_x, knee_x, foot_comp=True):
    """Posiciona perna (thigh, shin, [foot]) em espaço do mundo: +X = trás, -X = frente."""
    if side_key not in RIG:  # archetype sem essa perna
        return
    chain = RIG[side_key]
    thigh, shin = chain[0], chain[1]
    if abs(thigh_x) > 1e-5:
        world_turn(thigh, Matrix.Rotation(thigh_x, 3, "X"))
    if abs(knee_x) > 1e-5:
        world_turn(shin, Matrix.Rotation(knee_x, 3, "X"))
    if foot_comp and len(chain) >= 3:
        world_turn(chain[2], Matrix.Rotation(-(thigh_x + knee_x) * 0.90, 3, "X"))


def set_pelvis_z(dz):
    b = pb[RIG["PELVIS"]]
    local_delta = (b.bone.matrix_local.to_3x3().inverted() @ (ARM_INV_3 @ Vector((0.0, 0.0, dz))))
    b.location = local_delta
    bpy.context.view_layer.update()


FEET = [RIG[k] for k in ("TOE_R", "TOE_L") if k in RIG]  # pés presentes (vazio em pillar/floating)


def pin_feet_to_floor(target_z):
    """Desloca pelve em Z para que o ponto mais baixo dos pés encoste exatamente no chão."""
    if not FEET:
        return
    low_z = min(min((arm.matrix_world @ pb[f].tail).z, (arm.matrix_world @ pb[f].head).z) for f in FEET)
    dz = target_z - low_z
    b = pb[RIG["PELVIS"]]
    local_delta = (b.bone.matrix_local.to_3x3().inverted() @ (ARM_INV_3 @ Vector((0.0, 0.0, dz))))
    b.location = b.location + local_delta
    bpy.context.view_layer.update()


REST_FOOT_Z = (
    min((arm.matrix_world @ arm.data.bones[f].tail_local).z for f in FEET)
    if FEET else span(world_pts_mesh(), 2)[0]
)
# Pernas curtas balançam mais (ângulo maior) para manter passada 3D ~0.18-0.23 m; pernas longas ficam em 0.18 rad
_leg = RIG.get("LEG_R") or RIG.get("LEG_L") or ()
LEG_LEN = sum(arm.data.bones[n].length for n in _leg[:2])
WALK_STRIDE = max(0.18, min(0.29, 0.125 / max(LEG_LEN, 0.25)))
print(f"WALK_STRIDE leg_len={LEG_LEN:.3f} stride={WALK_STRIDE:.3f}", flush=True)


def pose_walk(phase):
    # phase em [0, 2*pi): passo alternado frente/trás em world X, joelho dobra na passagem
    s = math.sin(phase)
    c = math.cos(phase)
    world_turn(RIG["SPINE"], Matrix.Rotation(0.04, 3, "X"))
    world_turn(RIG["CHEST"], Matrix.Rotation(-0.07 * s, 3, "Z"))
    world_turn(RIG["HEAD"], Matrix.Rotation(0.07 * s, 3, "Z"))
    # Passada normalizada pelo comprimento da perna; pés nivelados e ancorados no chão
    stride = WALK_STRIDE
    knee_r = 0.26 * max(0.0, c) + 0.06
    knee_l = 0.26 * max(0.0, -c) + 0.06
    pose_leg("LEG_R", stride * s, knee_r)
    pose_leg("LEG_L", -stride * s, knee_l)
    pin_feet_to_floor(REST_FOOT_Z)
    # Braços rentes ao tronco (out_ratio=0.04), palma e dedos relaxados p/ dentro, balanço sagital oposto às pernas
    pose_arm("ARM_R", 1, -0.16 * s, elbow_bend=-0.20 - 0.12 * max(0.0, s), out_ratio=0.04)
    pose_arm("ARM_L", -1, 0.16 * s, elbow_bend=-0.20 - 0.12 * max(0.0, -s), out_ratio=0.04)


def pose_run(phase):
    s = math.sin(phase)
    c = math.cos(phase)
    # Corrida inclinada atlética: tronco ~15° à frente, cabeça nivelada, zero drift 2D isométrico
    world_turn(RIG["SPINE"], Matrix.Rotation(0.26, 3, "X"))
    world_turn(RIG["CHEST"], Matrix.Rotation(-0.16 * s, 3, "Z"))
    world_turn(RIG["HEAD"], Matrix.Rotation(-0.19, 3, "X"))
    # Passada normalizada pelo comprimento da perna (cultista ~0.207 evita drift 2D > 0.17H; perna curta ~0.27)
    stride = max(0.20, min(0.28, WALK_STRIDE * 1.08))
    knee_r = 0.74 * max(0.0, c) + 0.12
    knee_l = 0.74 * max(0.0, -c) + 0.12
    pose_leg("LEG_R", stride * s, knee_r)
    pose_leg("LEG_L", -stride * s, knee_l)
    pin_feet_to_floor(REST_FOOT_Z)
    # Braços bombeando com cotovelos bem dobrados (~72°, nunca esticados) e folga lateral limpa das bolsas de cinto
    swing = 0.28
    pose_arm("ARM_R", 1, 0.34 - swing * s, elbow_bend=-1.25, out_ratio=0.09, fist_curl=1.25, fore_inward=0.0)
    pose_arm("ARM_L", -1, 0.34 + swing * s, elbow_bend=-1.25, out_ratio=0.09, fist_curl=1.25, fore_inward=0.0)


def pose_idle(phase):
    w = math.sin(phase)
    world_turn(RIG["SPINE"], Matrix.Rotation(0.03 + 0.02 * w, 3, "X"))
    world_turn(RIG["CHEST"], Matrix.Rotation(0.05, 3, "Z"))
    world_turn(RIG["HEAD"], Matrix.Rotation(-0.04 + 0.03 * math.sin(phase + 0.8), 3, "Z"))
    pose_leg("LEG_R", -0.04, 0.06)
    pose_leg("LEG_L", 0.04, 0.06)
    pin_feet_to_floor(REST_FOOT_Z)
    pose_arm("ARM_R", 1, -0.04 + 0.04 * w, elbow_bend=-0.30 - 0.04 * w, out_ratio=0.05)
    pose_arm("ARM_L", -1, 0.04 - 0.04 * w, elbow_bend=-0.26 + 0.04 * w, out_ratio=0.05)


def pose_attack(phase):
    # 5-frame silhouette-clear combat arc: f00 guard -> f01 high windup -> f02 strike -> f03 follow -> f04 recover
    t = phase / (2 * math.pi)
    keys = [
        # (t,   twist,  lean,  arm_r,  elbow_r, arm_l)  (+X=trás/windup, -X=frente/golpe!)
        (0.00,  0.10,   0.04, -0.25,  -0.55,    0.15),   # f00 combat guard
        (0.20,  0.52,  -0.08,  1.25,  -0.80,   -0.45),   # f01 peak windup (striking arm cocked back/up, off-hand guarding forward)
        (0.40, -0.42,   0.14, -1.72,  -0.12,    0.40),   # f02 chest-height forward strike clearly breaking silhouette
        (0.60, -0.62,   0.18, -1.10,  -0.35,    0.25),   # f03 distinct follow-through across torso
        (0.80, -0.10,   0.06, -0.40,  -0.50,    0.10),   # f04 recovery
        (1.00,  0.10,   0.04, -0.25,  -0.55,    0.15),
    ]
    k0, k1 = keys[0], keys[-1]
    for i in range(len(keys) - 1):
        if keys[i][0] <= t <= keys[i + 1][0]:
            k0, k1 = keys[i], keys[i + 1]
            break
    u = (t - k0[0]) / max(k1[0] - k0[0], 1e-6)
    twist = k0[1] + (k1[1] - k0[1]) * u
    lean = k0[2] + (k1[2] - k0[2]) * u
    arm_r = k0[3] + (k1[3] - k0[3]) * u
    elbow_r = k0[4] + (k1[4] - k0[4]) * u
    arm_l = k0[5] + (k1[5] - k0[5]) * u
    world_turn(RIG["SPINE"], Matrix.Rotation(lean, 3, "X"))
    world_turn(RIG["CHEST"], Matrix.Rotation(twist, 3, "Z"))
    world_turn(RIG["HEAD"], Matrix.Rotation(-twist * 0.45, 3, "Z"))
    pose_leg("LEG_R", 0.16, 0.16)
    pose_leg("LEG_L", -0.20, 0.16)
    pin_feet_to_floor(REST_FOOT_Z)
    pose_arm("ARM_R", 1, arm_r, elbow_bend=elbow_r, out_ratio=0.26, fist_curl=1.15)
    pose_arm("ARM_L", -1, arm_l, elbow_bend=-0.55, out_ratio=0.14, fist_curl=0.90)


def pose_die(phase):
    t = min(1.0, phase / (2 * math.pi * max(FRAMES - 1, 1) / max(FRAMES, 1)))
    eased = t * t * (3 - 2 * t)
    world_turn(RIG["PELVIS"], Matrix.Rotation(-1.42 * eased, 3, "X"))
    set_pelvis_z(-0.70 * eased)
    pose_leg("LEG_R", -0.12 * eased, 0.30 * eased, foot_comp=False)
    pose_leg("LEG_L", -0.08 * eased, 0.22 * eased, foot_comp=False)
    pose_arm("ARM_R", 1, -0.30 * eased, elbow_bend=-0.20, out_ratio=0.16 + 0.20 * eased)
    pose_arm("ARM_L", -1, -0.25 * eased, elbow_bend=-0.20, out_ratio=0.16 + 0.20 * eased)


# Verbos de trabalho do aldeão (silvermoon: clipes chop, mine, dig, build, carry, pick_up, down, flinch, work).
# Cada verbo é uma tabela de quadros-chave (t em [0,1], torso, braços), interpolada linear; o último quadro = o primeiro (laço).
def keyed(keys, phase):
    t = phase / (2 * math.pi)
    for k0, k1 in zip(keys, keys[1:]):
        if k0[0] <= t <= k1[0]:
            u = (t - k0[0]) / max(k1[0] - k0[0], 1e-6)
            return tuple(a + (b - a) * u for a, b in zip(k0[1:], k1[1:]))
    return keys[-1][1:]


def pose_legs_stance():
    pose_leg("LEG_R", 0.16, 0.16)
    pose_leg("LEG_L", -0.20, 0.16)
    pin_feet_to_floor(REST_FOOT_Z)


def strike_pose(phase, keys):
    twist, lean, arm_r, elbow_r, arm_l = keyed(keys, phase)
    world_turn(RIG["SPINE"], Matrix.Rotation(lean, 3, "X"))
    world_turn(RIG["CHEST"], Matrix.Rotation(twist, 3, "Z"))
    world_turn(RIG["HEAD"], Matrix.Rotation(-twist * 0.45, 3, "Z"))
    pose_legs_stance()
    pose_arm("ARM_R", 1, arm_r, elbow_bend=elbow_r, out_ratio=0.26, fist_curl=1.15)
    pose_arm("ARM_L", -1, arm_l, elbow_bend=-0.55, out_ratio=0.14, fist_curl=0.90)


# (t, twist, lean, arm_r, elbow_r, arm_l): machado por cima e golpe para baixo
CHOP_KEYS = [
    (0.00, 0.30, 0.02, -0.25, -0.55, 0.15),
    (0.30, 0.55, -0.05, 1.45, -0.90, -0.30),
    (0.55, -0.45, 0.22, -1.60, -0.25, 0.30),
    (0.75, -0.55, 0.20, -1.10, -0.40, 0.25),
    (1.00, 0.30, 0.02, -0.25, -0.55, 0.15),
]
# picareta: golpe mais curto e baixo, tronco inclinado
MINE_KEYS = [
    (0.00, 0.20, 0.10, -0.20, -0.70, 0.10),
    (0.30, 0.35, 0.02, 1.00, -0.95, -0.20),
    (0.55, -0.30, 0.26, -1.35, -0.40, 0.25),
    (0.75, -0.35, 0.24, -0.90, -0.50, 0.20),
    (1.00, 0.20, 0.10, -0.20, -0.70, 0.10),
]
# pá: empurrão para frente com as duas mãos
DIG_KEYS = [
    (0.00, 0.00, 0.30, -0.60, -0.60, -0.60),
    (0.40, 0.00, 0.45, -1.10, -0.30, -1.10),
    (0.60, 0.00, 0.50, -1.30, -0.20, -1.30),
    (1.00, 0.00, 0.30, -0.60, -0.60, -0.60),
]
# martelo: golpe curto na altura da cintura
BUILD_KEYS = [
    (0.00, 0.10, 0.08, -0.15, -0.70, 0.20),
    (0.30, 0.20, 0.06, 0.90, -1.00, 0.30),
    (0.55, -0.20, 0.16, -1.00, -0.50, 0.30),
    (0.75, -0.20, 0.14, -0.60, -0.60, 0.20),
    (1.00, 0.10, 0.08, -0.15, -0.70, 0.20),
]
# apanhar do chão: tronco dobra até o chão e volta
PICK_KEYS = [
    (0.00, 0.00, 0.05, 0.05, -0.30, 0.05),
    (0.50, 0.00, 0.75, -0.35, -0.10, -0.35),
    (1.00, 0.00, 0.05, 0.05, -0.30, 0.05),
]
# recuo de golpe: o tronco vai para trás e volta
FLINCH_KEYS = [
    (0.00, 0.00, 0.02, -0.20, -0.50, 0.20),
    (0.30, 0.10, -0.20, -0.50, -0.90, -0.40),
    (0.60, -0.10, -0.10, -0.20, -0.60, -0.10),
    (1.00, 0.00, 0.02, -0.20, -0.50, 0.20),
]


def pose_chop(phase):
    strike_pose(phase, CHOP_KEYS)


def pose_mine(phase):
    strike_pose(phase, MINE_KEYS)


def pose_dig(phase):
    strike_pose(phase, DIG_KEYS)


def pose_build(phase):
    strike_pose(phase, BUILD_KEYS)


def pose_pick_up(phase):
    strike_pose(phase, PICK_KEYS)


def pose_flinch(phase):
    strike_pose(phase, FLINCH_KEYS)


def pose_carry(phase):
    # passada curta com o fardo nos dois braços, à frente do peito
    s = math.sin(phase)
    world_turn(RIG["SPINE"], Matrix.Rotation(0.10, 3, "X"))
    pose_leg("LEG_R", WALK_STRIDE * 0.7 * s, 0.10 + 0.14 * max(0.0, math.cos(phase)))
    pose_leg("LEG_L", -WALK_STRIDE * 0.7 * s, 0.10 + 0.14 * max(0.0, -math.cos(phase)))
    pin_feet_to_floor(REST_FOOT_Z)
    pose_arm("ARM_R", 1, -0.85 + 0.02 * s, elbow_bend=-1.20, out_ratio=0.10)
    pose_arm("ARM_L", -1, -0.85 - 0.02 * s, elbow_bend=-1.20, out_ratio=0.10)


def pose_work(phase):
    # trabalho de ofício em pé (entalhar, mexer, costurar): braços alternando na altura da cintura
    s = math.sin(phase)
    world_turn(RIG["SPINE"], Matrix.Rotation(0.15, 3, "X"))
    pose_legs_stance()
    pose_arm("ARM_R", 1, -0.40 + 0.20 * s, elbow_bend=-1.00, out_ratio=0.12)
    pose_arm("ARM_L", -1, -0.40 - 0.20 * s, elbow_bend=-1.00, out_ratio=0.12)


def pose_down(phase):
    # preso no chão (rede, armadilha): deitado, debatendo-se devagar
    w = math.sin(phase)
    world_turn(RIG["PELVIS"], Matrix.Rotation(-1.42, 3, "X"))
    set_pelvis_z(-0.70)
    pose_leg("LEG_R", -0.12, 0.30, foot_comp=False)
    pose_leg("LEG_L", -0.08, 0.22, foot_comp=False)
    pose_arm("ARM_R", 1, -0.30 + 0.08 * w, elbow_bend=-0.20, out_ratio=0.36)
    pose_arm("ARM_L", -1, -0.25 - 0.08 * w, elbow_bend=-0.20, out_ratio=0.36)


CLIP_FNS = {
    "walk": pose_walk,
    "run": pose_run,
    "idle": pose_idle,
    "attack": pose_attack,
    "die": pose_die,
    "chop": pose_chop,
    "mine": pose_mine,
    "dig": pose_dig,
    "build": pose_build,
    "pick_up": pose_pick_up,
    "flinch": pose_flinch,
    "carry": pose_carry,
    "work": pose_work,
    "down": pose_down,
}


# Arquétipos (ARCHETYPE_MODE): clipes próprios, tolerantes a pernas/braços ausentes (pose_* ignoram chaves ausentes).
def die_ease(phase):
    t = min(1.0, phase / (2 * math.pi * max(FRAMES - 1, 1) / max(FRAMES, 1)))
    return t * t * (3 - 2 * t)


def strike_k(phase):
    return math.sin(phase / 2.0)  # 0 -> 1 -> 0 ao longo do loop


def strike_arms(k):
    """Braço direito cocado (k=0) -> golpe à frente (k=1); esquerdo acompanha."""
    pose_arm("ARM_R", 1, 1.2 - 2.6 * k, elbow_bend=-0.5, out_ratio=0.22, fist_curl=1.0)
    pose_arm("ARM_L", -1, 0.3 * k, elbow_bend=-0.4, out_ratio=0.14)


def hover_z(phase):
    return 0.16 + 0.05 * math.sin(phase)


def pose_float_idle(phase):
    set_pelvis_z(hover_z(phase))
    world_turn(RIG["CHEST"], Matrix.Rotation(0.04 * math.sin(phase), 3, "Z"))
    world_turn(RIG["HEAD"], Matrix.Rotation(0.05 * math.sin(phase + 0.8), 3, "Z"))
    pose_arm("ARM_R", 1, -0.04, out_ratio=0.05)
    pose_arm("ARM_L", -1, 0.04, out_ratio=0.05)


def pose_float_walk(phase):
    s = math.sin(phase)
    set_pelvis_z(hover_z(phase))
    world_turn(RIG["CHEST"], Matrix.Rotation(-0.05 * s, 3, "Z"))
    pose_arm("ARM_R", 1, -0.16 * s, out_ratio=0.05)
    pose_arm("ARM_L", -1, 0.16 * s, out_ratio=0.05)


def pose_float_run(phase):
    s = math.sin(phase)
    set_pelvis_z(hover_z(phase))
    world_turn(RIG["SPINE"], Matrix.Rotation(0.18, 3, "X"))
    pose_arm("ARM_R", 1, 0.34 - 0.28 * s, elbow_bend=-1.25, out_ratio=0.09, fist_curl=1.25)
    pose_arm("ARM_L", -1, 0.34 + 0.28 * s, elbow_bend=-1.25, out_ratio=0.09, fist_curl=1.25)


def pose_float_attack(phase):
    k = strike_k(phase)
    set_pelvis_z(hover_z(phase))
    world_turn(RIG["SPINE"], Matrix.Rotation(0.15 * k, 3, "X"))
    strike_arms(k)


def pose_float_die(phase):
    e = die_ease(phase)
    world_turn(RIG["PELVIS"], Matrix.Rotation(-1.0 * e, 3, "X"))
    set_pelvis_z(0.16 * (1.0 - e))  # desce do hover ao chão
    strike_arms(0.0)


def glide(lean, sway, hem):
    """Capa/túnica que desliza: barra (pelve) oscila de lado, tronco inclina, peito balança."""
    def clip(phase):
        s = math.sin(phase)
        world_turn(RIG["PELVIS"], Matrix.Rotation(hem * math.sin(phase + 0.6), 3, "Z"))
        world_turn(RIG["SPINE"], Matrix.Rotation(lean, 3, "X"))
        world_turn(RIG["CHEST"], Matrix.Rotation(sway * s, 3, "Z"))
    return clip


def pose_pillar_attack(phase):
    k = strike_k(phase)
    world_turn(RIG["SPINE"], Matrix.Rotation(0.25 * k, 3, "X"))
    strike_arms(k)


def pose_pillar_die(phase):
    world_turn(RIG["SPINE"], Matrix.Rotation(1.0 * die_ease(phase), 3, "X"))  # capa tomba pra frente


CROUCH_HIP, CROUCH_KNEE = -0.30, 0.45  # coxa à frente, joelho dobrado: postura agachada


def pose_gargoyle_idle(phase):
    world_turn(RIG["SPINE"], Matrix.Rotation(0.35 + 0.01 * math.sin(phase), 3, "X"))  # corcunda + respiração
    pose_leg("LEG_R", CROUCH_HIP, CROUCH_KNEE)
    pose_leg("LEG_L", CROUCH_HIP, CROUCH_KNEE)
    pin_feet_to_floor(REST_FOOT_Z)
    pose_arm("ARM_R", 1, 0.1, elbow_bend=-0.6, out_ratio=0.12)
    pose_arm("ARM_L", -1, 0.1, elbow_bend=-0.6, out_ratio=0.12)


def prowl(stride, hunch):
    """Andar predatório: corcunda fixa, passada alternada agachada."""
    def clip(phase):
        s, c = math.sin(phase), math.cos(phase)
        world_turn(RIG["SPINE"], Matrix.Rotation(hunch, 3, "X"))
        pose_leg("LEG_R", CROUCH_HIP + stride * s, 0.2 + 0.3 * max(0.0, c))
        pose_leg("LEG_L", CROUCH_HIP - stride * s, 0.2 + 0.3 * max(0.0, -c))
        pin_feet_to_floor(REST_FOOT_Z)
        pose_arm("ARM_R", 1, -0.2 * s, elbow_bend=-0.6, out_ratio=0.12)
        pose_arm("ARM_L", -1, 0.2 * s, elbow_bend=-0.6, out_ratio=0.12)
    return clip


def pose_gargoyle_attack(phase):
    k = strike_k(phase)
    world_turn(RIG["SPINE"], Matrix.Rotation(0.3 + 0.25 * k, 3, "X"))  # avança sobre as patas
    pose_leg("LEG_R", CROUCH_HIP - 0.2 * k, CROUCH_KNEE)
    pose_leg("LEG_L", CROUCH_HIP - 0.2 * k, CROUCH_KNEE)
    pin_feet_to_floor(REST_FOOT_Z)
    strike_arms(k)


def pose_gargoyle_die(phase):
    e = die_ease(phase)
    world_turn(RIG["PELVIS"], Matrix.Rotation(-1.1 * e, 3, "X"))  # tomba
    set_pelvis_z(-0.35 * e)
    pose_leg("LEG_R", CROUCH_HIP, CROUCH_KNEE + 0.6 * e)  # joelhos cedem
    pose_leg("LEG_L", CROUCH_HIP, CROUCH_KNEE + 0.6 * e)


def lowest_mesh_z():
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()  # sem update a avaliacao fica com a pose anterior
    ev = mesh.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        return min((ev.matrix_world @ v.co).z for v in me.vertices)
    finally:
        ev.to_mesh_clear()


def lift_to_floor():
    """Werewolf: ponto mais baixo da malha (pe, mao ou garra) encosta em FLOOR_Z. Roda por ultimo em cada pose.
    Itera: sob pelve inclinada o deslocamento nao e exato, entao repete ate o residuo ficar abaixo de 0.1 mm."""
    b = pb[RIG["PELVIS"]]
    for _ in range(8):
        dz = FLOOR_Z - lowest_mesh_z()
        if abs(dz) < 1e-4:
            return
        b.location = b.location + (b.bone.matrix_local.to_3x3().inverted() @ (ARM_INV_3 @ Vector((0.0, 0.0, dz))))
        bpy.context.view_layer.update()


def paw_down(side_key, side_sign, swing, reach=0.0):
    """Braco de quatro apoios: ombro -> cotovelo a frente, antebraco e mao apontando para o chao.
    reach: antebraco mais a frente (-Y), em unidades de y sobre z=-1 (0 = sem extensao)."""
    if side_key not in RIG:
        return
    up, lo = RIG[side_key]
    aim_bone_world(up, Vector((side_sign * 0.10, -0.45, -1.0)))
    world_turn(up, Matrix.Rotation(swing, 3, "X"))  # swing < 0 = frente
    aim_bone_world(lo, Vector((side_sign * 0.05, -0.30 - reach, -1.0)))
    hand = RIG.get(f"HAND_{'R' if side_sign > 0 else 'L'}")
    if hand:
        aim_bone_world(hand, Vector((0.0, -0.20, -1.0)))


def chord_deg():
    """Inclinacao da corda PELVIS->CHEST a partir da vertical, + = frente. Mesma formula do beast_hi_res_audit."""
    a = arm.matrix_world @ pb[RIG["PELVIS"]].head
    b = arm.matrix_world @ pb[RIG["CHEST"]].head
    return math.degrees(math.atan2(-(b.y - a.y), b.z - a.z))


REST_SPINE_DEG = chord_deg()  # pose de repouso: o gerador de malha ja vem inclinado (~45 graus em v2)
print(f"REST_SPINE_DEG {REST_SPINE_DEG:.2f}", flush=True)


def hunch_rad(target_deg):
    """Delta em rad (sobre o repouso) para a corda PELVIS->CHEST ler target_deg. Vale para qualquer malha."""
    return math.radians(target_deg - REST_SPINE_DEG)


def wolf_hunch(total):
    """Inclinacao para frente: metade na pelve (origem da corda medida), metade na coluna.
    Devolve a parcela da pelve: as coxas descontam, pernas ficam no lugar."""
    pelvis = total * 0.5
    world_turn(RIG["PELVIS"], Matrix.Rotation(pelvis, 3, "X"))
    world_turn(RIG["SPINE"], Matrix.Rotation(total - pelvis, 3, "X"))
    return pelvis


def apply_wolf_mass():
    """Amplifica massa muscular de monstro (peito/trapezio/bracos/maos) em pose-space sem quebrar skinning."""
    m = float(os.environ.get("MASS_SCALE", "1.0"))
    if m <= 0.0:
        return
    if "CHEST" in RIG:
        pb[RIG["CHEST"]].scale = (1.0 + 0.26 * m, 1.0 + 0.24 * m, 1.0 + 0.12 * m)
    for side_ch in ("R", "L"):
        if f"ARM_{side_ch}" in RIG:
            up, lo = RIG[f"ARM_{side_ch}"]
            pb[up].scale = (1.0 + 0.22 * m, 1.0 + 0.22 * m, 1.0 + 0.12 * m)
            pb[lo].scale = (1.0 + 0.18 * m, 1.0 + 0.18 * m, 1.0 + 0.16 * m)
        if f"HAND_{side_ch}" in RIG:
            s_h = 1.0 + 0.32 * m
            pb[RIG[f"HAND_{side_ch}"]].scale = (s_h, s_h, s_h)
    bpy.context.view_layer.update()


def pose_wolf_tail(z_start, z_end, sway=0.0):
    """Alinha a cadeia da cauda em espaço do mundo (+Y = trás) sem dobra em Z/V."""
    chain = RIG.get("TAIL_CHAIN") or ((RIG["TAIL"],) if "TAIL" in RIG else ())
    n = max(1, len(chain) - 1)
    for i, bn in enumerate(chain):
        t = i / n
        aim_bone_world(bn, Vector((sway * (0.4 + 0.6 * t), 1.0, z_start + (z_end - z_start) * t)).normalized())


# Idle semi-quadrupede: base agachada com nos dos dedos quase no chao (58 deg) -> ergue pra farejar (14 deg) -> volta pros 4 apoios!
IDLE_SPINE_DEG = [(0.00, 58), (0.20, 58), (0.38, 14), (0.58, 14), (0.78, 58), (1.00, 58)]
IDLE_HEAD_X = [(0.00, -0.34), (0.20, -0.34), (0.38, -0.06), (0.58, -0.06), (0.78, -0.34), (1.00, -0.34)]
IDLE_HEAD_YAW = [(0.00, 0.0), (0.32, 0.0), (0.44, 0.24), (0.56, -0.22), (0.72, 0.0), (1.00, 0.0)]
IDLE_KNEE = [(0.00, 0.92), (0.20, 0.92), (0.38, 0.28), (0.58, 0.28), (0.78, 0.92), (1.00, 0.92)]
IDLE_ARM_SWING = [(0.00, -0.24), (0.20, -0.24), (0.38, -0.74), (0.58, -0.74), (0.78, -0.24), (1.00, -0.24)]


def pose_wolf_idle(phase):
    t = phase / math.tau
    w = math.sin(phase)
    apply_wolf_mass()
    spine_deg = _keyed(t, IDLE_SPINE_DEG) + 2.0 * w
    p = wolf_hunch(hunch_rad(spine_deg))
    world_turn(RIG["HEAD"], Matrix.Rotation(_keyed(t, IDLE_HEAD_X), 3, "X"))
    world_turn(RIG["HEAD"], Matrix.Rotation(_keyed(t, IDLE_HEAD_YAW), 3, "Z"))
    knee = _keyed(t, IDLE_KNEE)
    pose_leg("LEG_R", -0.28 - p, knee)
    pose_leg("LEG_L", -0.22 - p, knee)
    if spine_deg > 46.0:
        # Base semi-quadrupede: patas dianteiras apoiadas/roçando o chao!
        paw_down("ARM_R", 1, -0.30 + 0.04 * w, reach=0.14)
        paw_down("ARM_L", -1, -0.26 - 0.04 * w, reach=0.10)
    else:
        asw = _keyed(t, IDLE_ARM_SWING)
        pose_arm("ARM_R", 1, asw + 0.05 * w, elbow_bend=-0.46, out_ratio=0.22, fist_curl=0.16)
        pose_arm("ARM_L", -1, asw - 0.05 * w, elbow_bend=-0.46, out_ratio=0.22, fist_curl=0.16)
    pose_wolf_tail(-0.24 if spine_deg > 46.0 else -0.44, -0.08 if spine_deg > 46.0 else -0.20, sway=0.12 * w)
    lift_to_floor()


def pose_wolf_walk(phase):
    """Espreita semi-quadrupede (56 graus): maos apoiam no chao alternadas como predador de 4 patas!"""
    s, c = math.sin(phase), math.cos(phase)
    apply_wolf_mass()
    p = wolf_hunch(hunch_rad(56 + 4 * abs(s)))
    world_turn(RIG["HEAD"], Matrix.Rotation(-0.34, 3, "X"))
    stride = WALK_STRIDE * 1.18
    pose_leg("LEG_R", -0.26 - p + stride * s, 0.72 + 0.36 * max(0.0, c))
    pose_leg("LEG_L", -0.26 - p - stride * s, 0.72 + 0.36 * max(0.0, -c))
    paw_down("ARM_R", 1, -0.28 - 0.24 * s, reach=0.22 * max(0.0, -s))
    paw_down("ARM_L", -1, -0.28 + 0.24 * s, reach=0.22 * max(0.0, s))
    pose_wolf_tail(-0.20, -0.06, sway=0.14 * s)
    lift_to_floor()


RUN_FORE_REACH = 0.37  # tan(33.7) - tan(16.7): forearm 17 deg more forward than the stance aim at peak reach


def pose_wolf_run(phase):
    """Galope explosivo em quatro apoios (nos dos dedos no chao, garras-foice visiveis, rabo-escova reto atras)."""
    s = math.sin(phase)
    s_l = math.sin(phase - 0.32)
    apply_wolf_mass()
    p = wolf_hunch(hunch_rad(62 + 6 * s))
    world_turn(RIG["HEAD"], Matrix.Rotation(math.radians(-28), 3, "X"))
    pose_leg("LEG_R", -0.25 - p + 0.38 * s, 1.05 + 0.34 * max(0.0, -s))
    pose_leg("LEG_L", -0.25 - p + 0.38 * s_l, 1.05 + 0.34 * max(0.0, -s_l))
    reach_r = RUN_FORE_REACH * max(0.0, s)
    reach_l = RUN_FORE_REACH * max(0.0, s_l)
    paw_down("ARM_R", 1, -0.34 - 0.28 * s, reach=reach_r)
    paw_down("ARM_L", -1, -0.34 - 0.28 * s_l, reach=reach_l)
    pose_wolf_tail(-0.14, -0.02, sway=0.06 * s)
    lift_to_floor()


# Ataque 2 MAOS (desenho direito do Arthur — gigante erguido 3.05m atras do aldeao com AS DUAS MAOS no alto -> rasgo duplo!)
# Quadros 4-5 mantêm braços e garras FORA DA JUBA (a frente e abertos na camera iso 55 deg — zero "bola de pelo"!)
ATTACK_SPINE_DEG = [(0.00, 44), (0.17, 16), (0.33, 4), (0.50, 40), (0.67, 36), (0.83, 28), (1.00, 44)]
ATTACK_ARM_R = [(0.00, -0.38), (0.17, -1.65), (0.33, -2.28), (0.50, -0.58), (0.67, -0.32), (0.83, -0.78), (1.00, -0.38)]
ATTACK_ARM_L = [(0.00, -0.34), (0.17, -1.55), (0.33, -2.18), (0.50, -0.64), (0.67, -0.36), (0.83, -0.70), (1.00, -0.34)]
ATTACK_OUT_R = [(0.00, 0.22), (0.17, 0.30), (0.33, 0.36), (0.50, 0.32), (0.67, 0.30), (0.83, 0.24), (1.00, 0.22)]
ATTACK_OUT_L = [(0.00, 0.22), (0.17, 0.30), (0.33, 0.34), (0.50, 0.32), (0.67, 0.30), (0.83, 0.24), (1.00, 0.22)]
ATTACK_ELBOW_R = [(0.00, -0.45), (0.17, -0.62), (0.33, -0.42), (0.50, -0.14), (0.67, -0.24), (0.83, -0.55), (1.00, -0.45)]
ATTACK_ELBOW_L = [(0.00, -0.45), (0.17, -0.62), (0.33, -0.45), (0.50, -0.16), (0.67, -0.26), (0.83, -0.52), (1.00, -0.45)]
ATTACK_INWARD_R = [(0.00, 0.02), (0.17, 0.00), (0.33, 0.00), (0.50, 0.22), (0.67, 0.14), (0.83, 0.04), (1.00, 0.02)]
ATTACK_TWIST_DEG = [(0.00, 0.0), (0.17, -10.0), (0.33, -16.0), (0.50, 18.0), (0.67, 10.0), (0.83, -4.0), (1.00, 0.0)]
ATTACK_KNEE = [(0.00, 0.66), (0.17, 0.34), (0.33, 0.18), (0.50, 0.58), (0.67, 0.52), (0.83, 0.46), (1.00, 0.66)]
ATTACK_HEAD = [(0.00, -0.08), (0.17, -0.16), (0.33, -0.26), (0.50, 0.18), (0.67, 0.10), (0.83, -0.06), (1.00, -0.08)]

# Ataque 1 MAO (desenho esquerdo do Arthur — bote horizontal explosivo chutando lama + 1 braco gigantesco em arco de foice!)
A1H_SPINE_DEG = [(0.00, 42), (0.17, 36), (0.33, 56), (0.50, 62), (0.67, 48), (0.83, 38), (1.00, 42)]
A1H_ARM_R = [(0.00, -0.45), (0.17, -2.42), (0.33, -1.45), (0.50, 0.65), (0.67, 0.25), (0.83, -0.40), (1.00, -0.45)]
A1H_ARM_L = [(0.00, -0.40), (0.17, -0.95), (0.33, -1.10), (0.50, -0.82), (0.67, -0.55), (0.83, -0.42), (1.00, -0.40)]
A1H_TWIST_DEG = [(0.00, -6.0), (0.17, -28.0), (0.33, -8.0), (0.50, 34.0), (0.67, 16.0), (0.83, 0.0), (1.00, -6.0)]
A1H_LEG_R = [(0.00, -0.25), (0.17, -0.52), (0.33, -0.68), (0.50, -0.58), (0.67, -0.35), (0.83, -0.22), (1.00, -0.25)]
A1H_LEG_L = [(0.00, -0.28), (0.17, 0.15), (0.33, 0.58), (0.50, 0.45), (0.67, 0.10), (0.83, -0.18), (1.00, -0.28)]


def _keyed(t, keys):
    """Interpola (t, valor) com smoothstep. Chaves em ordem crescente, t em [0, 1]."""
    for (t0, v0), (t1, v1) in zip(keys, keys[1:]):
        if t <= t1:
            return v0 + (v1 - v0) * _smoothstep((t - t0) / (t1 - t0))
    return keys[-1][1]


def pose_wolf_attack(phase):
    t = phase / math.tau
    apply_wolf_mass()
    p = wolf_hunch(hunch_rad(_keyed(t, ATTACK_SPINE_DEG)))
    twist = math.radians(_keyed(t, ATTACK_TWIST_DEG))
    world_turn(RIG["SPINE"], Matrix.Rotation(twist, 3, "Z"))
    world_turn(RIG["HEAD"], Matrix.Rotation(_keyed(t, ATTACK_HEAD), 3, "X"))
    world_turn(RIG["HEAD"], Matrix.Rotation(-twist * 0.65, 3, "Z"))
    knee = _keyed(t, ATTACK_KNEE)
    lunge = 0.22 * max(0.0, math.sin((t - 0.33) * math.pi / 0.34)) if 0.33 <= t <= 0.67 else 0.0
    pose_leg("LEG_R", -0.18 - p - lunge, knee)
    pose_leg("LEG_L", -0.36 - p + lunge * 0.6, knee + 0.10)
    pose_arm("ARM_R", 1, _keyed(t, ATTACK_ARM_R), elbow_bend=_keyed(t, ATTACK_ELBOW_R),
             out_ratio=_keyed(t, ATTACK_OUT_R), fore_inward=_keyed(t, ATTACK_INWARD_R), fist_curl=0.16)
    pose_arm("ARM_L", -1, _keyed(t, ATTACK_ARM_L), elbow_bend=_keyed(t, ATTACK_ELBOW_L),
             out_ratio=_keyed(t, ATTACK_OUT_L), fore_inward=0.18, fist_curl=0.16)
    pose_wolf_tail(-0.42, -0.18, sway=0.14 * math.sin(phase))
    lift_to_floor()


def pose_wolf_attack_1h(phase):
    t = phase / math.tau
    apply_wolf_mass()
    p = wolf_hunch(hunch_rad(_keyed(t, A1H_SPINE_DEG)))
    twist = math.radians(_keyed(t, A1H_TWIST_DEG))
    world_turn(RIG["SPINE"], Matrix.Rotation(twist, 3, "Z"))
    world_turn(RIG["HEAD"], Matrix.Rotation(-0.32, 3, "X"))
    world_turn(RIG["HEAD"], Matrix.Rotation(-twist * 0.6, 3, "Z"))
    pose_leg("LEG_R", _keyed(t, A1H_LEG_R) - p, 0.52)
    pose_leg("LEG_L", _keyed(t, A1H_LEG_L) - p, 0.38)
    pose_arm("ARM_R", 1, _keyed(t, A1H_ARM_R), elbow_bend=-0.28, out_ratio=0.22,
             fore_inward=0.45 if 0.42 <= t <= 0.68 else 0.0, fist_curl=0.12)
    pose_arm("ARM_L", -1, _keyed(t, A1H_ARM_L), elbow_bend=-0.16, out_ratio=0.16, fist_curl=0.14)
    pose_wolf_tail(-0.10, 0.04, sway=0.10 * math.sin(phase))
    lift_to_floor()


def pose_wolf_die(phase):
    e = die_ease(phase)
    apply_wolf_mass()
    world_turn(RIG["PELVIS"], Matrix.Rotation(0.35 * e, 3, "X"))  # quadril cede, depois tronco cai a frente
    world_turn(RIG["SPINE"], Matrix.Rotation(0.90 * e, 3, "X"))
    world_turn(RIG["HEAD"], Matrix.Rotation(0.30 * e, 3, "X"))
    pose_leg("LEG_R", -0.50 * e, 1.20 * e, foot_comp=False)  # joelhos no chao
    pose_leg("LEG_L", -0.50 * e, 1.20 * e, foot_comp=False)
    pose_arm("ARM_R", 1, -0.90 * e, elbow_bend=-0.20, out_ratio=0.12 + 0.10 * e)  # bracos a frente no chao
    pose_arm("ARM_L", -1, -0.90 * e, elbow_bend=-0.20, out_ratio=0.12 + 0.10 * e)
    lift_to_floor()


ARCHETYPE_CLIPS = {
    "floating": {"idle": pose_float_idle, "walk": pose_float_walk, "run": pose_float_run,
                 "attack": pose_float_attack, "die": pose_float_die},
    "pillar": {"idle": glide(0.06, 0.03, 0.03), "walk": glide(0.12, 0.05, 0.07),
               "run": glide(0.22, 0.08, 0.12), "attack": pose_pillar_attack, "die": pose_pillar_die},
    "gargoyle": {"idle": pose_gargoyle_idle, "walk": prowl(0.18, 0.30), "run": prowl(0.28, 0.40),
                 "attack": pose_gargoyle_attack, "die": pose_gargoyle_die},
    "werewolf": {"idle": pose_wolf_idle, "walk": pose_wolf_walk, "run": pose_wolf_run,
                 "attack": pose_wolf_attack, "attack_1h": pose_wolf_attack_1h, "die": pose_wolf_die},
}


def set_pose(phase, clip_name=None):
    reset_pose()
    cn = clip_name or CLIP
    (ARCHETYPE_CLIPS.get(ARCHETYPE_MODE) or CLIP_FNS)[cn](phase)
    if FUR_PRESET:
        pose_wind(arm, phase, strength=1.0)
    bpy.context.view_layer.update()


def aim_ortho_cam(cam_obj, yaw_deg, fx, fy, fz, dist=6.0, pitch_rad=math.radians(55)):
    yaw = math.radians(yaw_deg)
    cam_obj.location = (
        fx + dist * math.sin(yaw) * math.cos(pitch_rad),
        fy - dist * math.cos(yaw) * math.cos(pitch_rad),
        fz + dist * math.sin(pitch_rad),
    )
    cam_obj.rotation_euler = (math.pi / 2 - pitch_rad, 0.0, yaw)
    bpy.context.view_layer.update()


# 5. Câmera ortográfica no ângulo do jogo (camera.zig: yaw 45°, pitch 55°)
sc = bpy.context.scene
YAW = math.radians(YAW_DEG)
PITCH = math.radians(55)
D = 6.0
_pts = world_pts_mesh()
FX, FY, FZ = [(min(p[i] for p in _pts) + max(p[i] for p in _pts)) / 2 for i in range(3)]
bpy.ops.object.camera_add(
    location=(FX + D * math.sin(YAW) * math.cos(PITCH), FY - D * math.cos(YAW) * math.cos(PITCH), FZ + D * math.sin(PITCH)),
    rotation=(math.pi / 2 - PITCH, 0, YAW),
)
cam = bpy.context.object
cam.data.type = "ORTHO"
# Se ORTHO_WORLD_SCALE estiver definido (ex.: 2.65), trava a escala de mundo para preservar contraste real de altura!
cam.data.ortho_scale = float(os.environ.get("ORTHO_WORLD_SCALE", GAME_H * 1.35))
sc.camera = cam
sc.render.engine = "BLENDER_WORKBENCH"
sc.display.shading.light = "FLAT"
sc.display.shading.color_type = "TEXTURE"
sc.render.resolution_x = sc.render.resolution_y = PX
sc.render.film_transparent = True
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGBA"

MULTI_CLIPS_RAW = os.environ.get("MULTI_EXPORT_CLIPS", "").strip()
if MULTI_CLIPS_RAW:
    yaws_raw = os.environ.get("MULTI_EXPORT_YAWS", "315,0,45,90,135,180,225,270")
    multi_yaws = [float(y.strip()) for y in yaws_raw.split(",") if y.strip()]
    multi_clips = []
    for item in MULTI_CLIPS_RAW.split(","):
        if not item.strip():
            continue
        cn, nf = item.strip().split(":")
        multi_clips.append((cn.strip(), int(nf.strip())))

    # 1) Albedo pass (Workbench FLAT TEXTURE)
    for cn, nf in multi_clips:
        for f in range(nf):
            set_pose(2 * math.pi * f / nf, cn)
            bpy.context.evaluated_depsgraph_get().update()
            for di, ydeg in enumerate(multi_yaws):
                aim_ortho_cam(cam, ydeg, FX, FY, FZ, D, PITCH)
                sc.render.filepath = os.path.join(OUTDIR, f"{cn}_d{di}_f{f:02d}.png")
                bpy.ops.render.render(write_still=True)
        print(f"MULTI_ALBEDO_DONE {cn} {nf}x{len(multi_yaws)}", flush=True)

    # 2) Normal + Height passes (EEVEE 1-sample) when BAKE_PASSES=1
    if os.environ.get("BAKE_PASSES"):
        bake_objs = [o for o in (mesh, fur_obj, claw_obj, eye_obj) if o is not None]
        orig_mats = {ob.name: list(ob.data.materials) for ob in bake_objs}
        sc.render.engine = "BLENDER_EEVEE"
        sc.eevee.taa_render_samples = 1
        sc.display_settings.display_device = "sRGB"
        sc.view_settings.view_transform = "Standard"
        sc.view_settings.exposure = 0.0
        sc.view_settings.gamma = 1.0

        # Normal material with live-updatable camera basis dot nodes
        mat_n = bpy.data.materials.new("bake_normal_multi")
        mat_n.use_nodes = True
        nodes, links = mat_n.node_tree.nodes, mat_n.node_tree.links
        nodes.clear()
        tex_coord = nodes.new("ShaderNodeTexCoord")
        mapping = nodes.new("ShaderNodeMapping")
        mapping.vector_type = "TEXTURE"
        mapping.inputs["Rotation"].default_value = (0.35, -0.25, 0.65)
        mapping.inputs["Scale"].default_value = (3.5, 11.0, 4.5)
        links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 3.2
        noise.inputs["Detail"].default_value = 4.0
        noise.inputs["Roughness"].default_value = 0.65
        links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.22
        bump.inputs["Distance"].default_value = 0.025
        links.new(noise.outputs["Fac" if "Fac" in noise.outputs else "Factor"], bump.inputs["Height"])
        comb = nodes.new("ShaderNodeCombineXYZ")
        dot_nodes = []
        for sock in comb.inputs:
            dot = nodes.new("ShaderNodeVectorMath")
            dot.operation = "DOT_PRODUCT"
            links.new(bump.outputs["Normal"], dot.inputs[0])
            mr = nodes.new("ShaderNodeMapRange")
            mr.inputs["From Min"].default_value = -1.0
            mr.inputs["From Max"].default_value = 1.0
            mr.inputs["To Min"].default_value = 0.0
            mr.inputs["To Max"].default_value = 1.0
            links.new(dot.outputs["Value"], mr.inputs["Value"])
            links.new(mr.outputs["Result"], sock)
            dot_nodes.append(dot)
        emit = nodes.new("ShaderNodeEmission")
        links.new(comb.outputs["Vector"], emit.inputs["Color"])
        out_n = nodes.new("ShaderNodeOutputMaterial")
        links.new(emit.outputs["Emission"], out_n.inputs["Surface"])

        for ob in bake_objs:
            ob.data.materials.clear()
            ob.data.materials.append(mat_n)
        for cn, nf in multi_clips:
            for f in range(nf):
                set_pose(2 * math.pi * f / nf, cn)
                bpy.context.evaluated_depsgraph_get().update()
                for di, ydeg in enumerate(multi_yaws):
                    aim_ortho_cam(cam, ydeg, FX, FY, FZ, D, PITCH)
                    m3 = cam.matrix_world.to_3x3()
                    for dot, bv in zip(dot_nodes, (Vector((1.0, 0.0, 0.0)), Vector((0.0, 1.0, 0.0)), Vector((0.0, 0.0, 1.0)))):
                        ax = m3 @ bv
                        dot.inputs[1].default_value = (ax.x, ax.y, ax.z)
                    sc.render.filepath = os.path.join(OUTDIR, f"{cn}_normal_d{di}_f{f:02d}.png")
                    bpy.ops.render.render(write_still=True)
            print(f"MULTI_NORMAL_DONE {cn} {nf}x{len(multi_yaws)}", flush=True)

        # Height material (yaw-independent)
        mat_h = bpy.data.materials.new("bake_height_multi")
        mat_h.use_nodes = True
        nodes, links = mat_h.node_tree.nodes, mat_h.node_tree.links
        nodes.clear()
        geom = nodes.new("ShaderNodeNewGeometry")
        sep = nodes.new("ShaderNodeSeparateXYZ")
        links.new(geom.outputs["Position"], sep.inputs["Vector"])
        mr = nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = FLOOR_Z
        mr.inputs["From Max"].default_value = FLOOR_Z + 8.0
        mr.inputs["To Min"].default_value = 0.0
        mr.inputs["To Max"].default_value = 1.0
        links.new(sep.outputs["Z"], mr.inputs["Value"])
        emit = nodes.new("ShaderNodeEmission")
        links.new(mr.outputs["Result"], emit.inputs["Color"])
        out_h = nodes.new("ShaderNodeOutputMaterial")
        links.new(emit.outputs["Emission"], out_h.inputs["Surface"])

        for ob in bake_objs:
            ob.data.materials.clear()
            ob.data.materials.append(mat_h)
        for cn, nf in multi_clips:
            for f in range(nf):
                set_pose(2 * math.pi * f / nf, cn)
                bpy.context.evaluated_depsgraph_get().update()
                for di, ydeg in enumerate(multi_yaws):
                    aim_ortho_cam(cam, ydeg, FX, FY, FZ, D, PITCH)
                    sc.render.filepath = os.path.join(OUTDIR, f"{cn}_height_d{di}_f{f:02d}.png")
                    bpy.ops.render.render(write_still=True)
            print(f"MULTI_HEIGHT_DONE {cn} {nf}x{len(multi_yaws)}", flush=True)

        for ob in bake_objs:
            ob.data.materials.clear()
            for m_orig in orig_mats[ob.name]:
                ob.data.materials.append(m_orig)

    print("MULTI_EXPORT_ALL_DONE", len(multi_clips), flush=True)
    sys.exit(0)

anim_3d_frames = []
for f in range(FRAMES):
    set_pose(2 * math.pi * f / FRAMES)
    bpy.context.evaluated_depsgraph_get().update()
    sc.render.filepath = os.path.join(OUTDIR, f"{NAME}_f{f:02d}.png")
    bpy.ops.render.render(write_still=True)

    if os.environ.get("ANIM_3D_JSON"):
        frame_bones = {}
        for k in ("PELVIS", "CHEST", "HEAD"):
            bn = RIG[k]
            frame_bones[k] = {
                "head": [round(v, 4) for v in (arm.matrix_world @ pb[bn].head)],
                "tail": [round(v, 4) for v in (arm.matrix_world @ pb[bn].tail)],
            }
        for k in ("LEG_R", "LEG_L", "ARM_R", "ARM_L"):
            frame_bones[k] = [
                {
                    "name": bn,
                    "head": [round(v, 4) for v in (arm.matrix_world @ pb[bn].head)],
                    "tail": [round(v, 4) for v in (arm.matrix_world @ pb[bn].tail)],
                }
                for bn in RIG[k]
            ]
        anim_3d_frames.append(frame_bones)

    if os.environ.get("OVERLAY"):
        from bpy_extras.object_utils import world_to_camera_view
        joints = []
        for pbone in arm.pose.bones:
            for p in (arm.matrix_world @ pbone.head, arm.matrix_world @ pbone.tail):
                u = world_to_camera_view(sc, cam, p)
                joints.append([round(u.x * PX, 2), round((1 - u.y) * PX, 2)])
        bones = [[b.name, b.parent.name if b.parent else None] for b in arm.data.bones]
        with open(os.path.join(OUTDIR, f"{NAME}_f{f:02d}_joints.json"), "w") as fh:
            json.dump({"bones": bones, "pts": joints}, fh)

if os.environ.get("ANIM_3D_JSON"):
    with open(os.environ["ANIM_3D_JSON"], "w") as fh:
        json.dump({
            "clip": CLIP, "game_h": GAME_H, "floor_z": round(FLOOR_Z, 4),
            "frames": anim_3d_frames,
        }, fh)


def build_dagger(parent_arm, bone_name):
    R, W, ANG, N = 0.5, 0.04, 0.55, 12
    verts = []
    for i in range(N + 1):
        a = ANG * i / N
        verts.append((R * math.sin(a), 0.0, -R * math.cos(a) + R))
    for i in range(N, -1, -1):
        a = ANG * i / N
        verts.append(((R - W) * math.sin(a), 0.0, -(R - W) * math.cos(a) + R))
    me = bpy.data.meshes.new("dagger_blade")
    me.from_pydata(verts, [], [list(range(len(verts)))])
    me.update()
    blade = bpy.data.objects.new("dagger_blade", me)
    bpy.context.collection.objects.link(blade)
    sol = blade.modifiers.new("solid", "SOLIDIFY")
    sol.thickness = 0.008
    sol.offset = 0.0
    m_blade = bpy.data.materials.new("steel")
    m_blade.diffuse_color = (0.75, 0.76, 0.8, 1.0)
    blade.data.materials.append(m_blade)

    bpy.ops.mesh.primitive_cylinder_add(radius=0.012, depth=0.12, location=(0.0, 0.0, -0.06))
    handle = bpy.context.object
    m_handle = bpy.data.materials.new("handle")
    m_handle.diffuse_color = (0.35, 0.22, 0.12, 1.0)
    handle.data.materials.append(m_handle)

    for ob in (blade, handle):
        ob.parent = parent_arm
        ob.parent_type = "BONE"
        ob.parent_bone = bone_name
        ob.location = (0.0, arm.data.bones[bone_name].length, 0.0)
    return [blade, handle]


if ITEM == "dagger" and "ARM_L" in RIG:
    build_dagger(arm, RIG["ARM_L"][1])
    mesh.hide_render = True
    for f in range(FRAMES):
        set_pose(2 * math.pi * f / FRAMES)
        bpy.context.evaluated_depsgraph_get().update()
        sc.render.filepath = os.path.join(OUTDIR, f"{NAME}_dagger_f{f:02d}.png")
        bpy.ops.render.render(write_still=True)
    mesh.hide_render = False
    print("LAYER_DONE dagger", FRAMES, flush=True)


def make_normal_material(cam_obj):
    """Camera-space normal map material matching Silvermoon stage.py _normal() + subtle 3D painterly facets."""
    mat = bpy.data.materials.new("bake_normal")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    # Subtle 3D object-space painterly brush bump so stepped lighting breaks into coherent facets
    tex_coord = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.vector_type = "TEXTURE"
    mapping.inputs["Rotation"].default_value = (0.35, -0.25, 0.65)
    mapping.inputs["Scale"].default_value = (3.5, 11.0, 4.5)
    links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])

    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.2
    noise.inputs["Detail"].default_value = 4.0
    noise.inputs["Roughness"].default_value = 0.65
    links.new(mapping.outputs["Vector"], noise.inputs["Vector"])

    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.22
    bump.inputs["Distance"].default_value = 0.025
    links.new(noise.outputs["Fac" if "Fac" in noise.outputs else "Factor"], bump.inputs["Height"])

    cam_r = cam_obj.matrix_world.to_3x3() @ Vector((1.0, 0.0, 0.0))
    cam_u = cam_obj.matrix_world.to_3x3() @ Vector((0.0, 1.0, 0.0))
    cam_f = cam_obj.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0))

    comb = nodes.new("ShaderNodeCombineXYZ")
    for sock, axis in zip(comb.inputs, (cam_r, cam_u, cam_f)):
        dot = nodes.new("ShaderNodeVectorMath")
        dot.operation = "DOT_PRODUCT"
        dot.inputs[1].default_value = (axis.x, axis.y, axis.z)
        links.new(bump.outputs["Normal"], dot.inputs[0])
        mr = nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = -1.0
        mr.inputs["From Max"].default_value = 1.0
        mr.inputs["To Min"].default_value = 0.0
        mr.inputs["To Max"].default_value = 1.0
        links.new(dot.outputs["Value"], mr.inputs["Value"])
        links.new(mr.outputs["Result"], sock)

    emit = nodes.new("ShaderNodeEmission")
    links.new(comb.outputs["Vector"], emit.inputs["Color"])
    out = nodes.new("ShaderNodeOutputMaterial")
    links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_height_material(floor_z, height_max=8.0):
    """Shadeless world-Z height map matching Silvermoon stage.py HEIGHT_MAX=8.0 (0..8m -> 0..1)."""
    mat = bpy.data.materials.new("bake_height")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    geom = nodes.new("ShaderNodeNewGeometry")
    sep = nodes.new("ShaderNodeSeparateXYZ")
    links.new(geom.outputs["Position"], sep.inputs["Vector"])

    mr = nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = floor_z
    mr.inputs["From Max"].default_value = floor_z + height_max
    mr.inputs["To Min"].default_value = 0.0
    mr.inputs["To Max"].default_value = 1.0
    links.new(sep.outputs["Z"], mr.inputs["Value"])

    emit = nodes.new("ShaderNodeEmission")
    links.new(mr.outputs["Result"], emit.inputs["Color"])
    out = nodes.new("ShaderNodeOutputMaterial")
    links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def set_materials(obj, mats):
    obj.data.materials.clear()
    for m in mats:
        obj.data.materials.append(m)


if os.environ.get("BAKE_PASSES"):
    bake_objs = [o for o in (mesh, fur_obj, claw_obj, eye_obj) if o is not None]
    orig_mats = {ob.name: list(ob.data.materials) for ob in bake_objs}
    sc.render.engine = "BLENDER_EEVEE"
    sc.eevee.taa_render_samples = 1
    sc.display_settings.display_device = "sRGB"
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.exposure = 0.0
    sc.view_settings.gamma = 1.0

    for pass_name, mat in (
        ("normal", make_normal_material(cam)),
        ("height", make_height_material(FLOOR_Z)),
    ):
        for ob in bake_objs:
            set_materials(ob, [mat])
        for f in range(FRAMES):
            set_pose(2 * math.pi * f / FRAMES)
            bpy.context.evaluated_depsgraph_get().update()
            sc.render.filepath = os.path.join(OUTDIR, f"{NAME}_{pass_name}_f{f:02d}.png")
            bpy.ops.render.render(write_still=True)
        print("PASS_DONE", pass_name, FRAMES, flush=True)

    for ob in bake_objs:
        set_materials(ob, orig_mats[ob.name])

reset_pose()
bpy.ops.export_scene.gltf(
    filepath=os.path.join(OUTDIR, f"{NAME}_rigged.glb"),
    export_format="GLB", use_active_scene=True, export_skins=True,
)
print("WALK_DONE", FRAMES, "frames clip=%s" % CLIP, flush=True)
