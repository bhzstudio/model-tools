#!/usr/bin/env python3
"""Fixed frames of one clip from five fixed cameras (#6): the Blender half of tools/ai_rig_pipeline/motion_preview.py.

    blender -b --factory-startup -P tools/blender/motion_frames.py -- <model.glb> <clip> <outdir> <px> <contact> <recover>

Cycles on the CPU (no GPU, no display), fixed seed, no denoiser, no adaptive sampling, no stamp metadata in the PNGs,
unlit (views.make_unlit): the same GLB gives the same bytes. Every camera is ortho and framed once on the union of the
rest pose and every frame of the clip, so travel between frames reads the same in every image.
Frames, counted from the clip's first frame (0), like tools/clip_markers.py:
  neutral  the rest pose
  widest   the frame whose ground footprint (x span + y span of the posed mesh) is largest
  contact  <contact> (the clip's contact_frame or release_frame extra); -1: the frame whose top is lowest (weight down)
  recover  <recover> (the clip's recover_frame extra); -1: the frame whose top is highest
Writes <outdir>/<camera>_<key>.png for CAMERAS x KEYS and <outdir>/frames.json (cameras, keys, frames, source).
Exits 1 when the GLB has no armature, no mesh or no clip named <clip>.
"""
import json
import pathlib
import sys

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from views import GAME_ELEV, make_unlit, rts_offset  # noqa: E402

KEYS = ("neutral", "widest", "contact", "recover")
# (name, elevation, azimuth from the front toward +x, framing); front is -y. "low" sits at foot height, framed on the
# lowest FEET of the body (sliding and sinking feet); "game" is the match camera of render_gamecam's view "g".
CAMERAS = (("threequarter", 30.0, 45.0, "body"), ("side", 0.0, 90.0, "body"), ("back", 10.0, 180.0, "body"),
           ("low", 0.0, 30.0, "feet"), ("game", GAME_ELEV, -90.0, "body"))
FEET = 0.3
SAMPLES = 8


def posed(meshes):
    """World positions of every vertex of `meshes` as evaluated now."""
    dg = bpy.context.evaluated_depsgraph_get()
    out = []
    for o in meshes:
        ev = o.evaluated_get(dg)
        m = ev.to_mesh()
        out.append(np.array([(ev.matrix_world @ v.co)[:] for v in m.vertices]).reshape(-1, 3))
        ev.to_mesh_clear()
    return np.concatenate(out)


def pose(arm, act, f):
    arm.animation_data_create()
    arm.animation_data.action = act
    if getattr(act, "slots", None):
        arm.animation_data.action_slot = act.slots[0]
    for pb in arm.pose.bones:
        pb.matrix_basis.identity()
    bpy.context.scene.frame_set(f)


def pick(clouds, contact, recover):
    """({key: clip frame, None for the rest pose}, where contact and recover came from)."""
    tops = [c[:, 2].max() for c in clouds]
    spans = [np.ptp(c[:, 0]) + np.ptp(c[:, 1]) for c in clouds]
    last = len(clouds) - 1
    marked = contact >= 0 and recover >= 0
    frames = {"neutral": None, "widest": int(np.argmax(spans)),
              "contact": min(contact, last) if marked else int(np.argmin(tops)),
              "recover": min(recover, last) if marked else int(np.argmax(tops))}
    return frames, "marker" if marked else "body height"


def aim(cam, elev, azim, pts):
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    centre = Vector(((lo + hi) / 2).tolist())
    offset = Vector(rts_offset(elev, azim, 10.0 * float((hi - lo).max()) + 1.0))
    cam.location = centre + offset
    cam.rotation_euler = (-offset).to_track_quat("-Z", "Y").to_euler()
    m = cam.rotation_euler.to_matrix()
    rel = pts - np.array(centre)
    right, up = np.array(m @ Vector((1, 0, 0))), np.array(m @ Vector((0, 1, 0)))
    cam.data.ortho_scale = 2.1 * max(np.abs(rel @ right).max(), np.abs(rel @ up).max())
    cam.data.clip_end = 4.0 * offset.length


def cameras(pts):
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    feet = pts[pts[:, 2] <= lo[2] + FEET * (hi[2] - lo[2])]
    out = []
    for name, elev, azim, framing in CAMERAS:
        data = bpy.data.cameras.new(name)
        data.type = "ORTHO"
        cam = bpy.data.objects.new(name, data)
        bpy.context.collection.objects.link(cam)
        aim(cam, elev, azim, feet if framing == "feet" else pts)
        out.append((name, cam))
    return out


def scene(px):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = SAMPLES
    sc.cycles.seed = 0
    sc.cycles.use_animated_seed = False
    sc.cycles.use_adaptive_sampling = False
    sc.cycles.use_denoising = False
    sc.render.resolution_x = sc.render.resolution_y = px
    sc.render.resolution_percentage = 100
    sc.view_settings.view_transform = "Standard"
    for k in dir(sc.render):                 # the date and render time go into the PNG otherwise
        if k.startswith("use_stamp") and isinstance(getattr(sc.render, k), bool):
            setattr(sc.render, k, False)
    sc.world = bpy.data.worlds.new("w")
    sc.world.use_nodes = True
    sc.world.node_tree.nodes["Background"].inputs[0].default_value = (0.8, 0.8, 0.8, 1)
    make_unlit()
    return sc


def find(clip):
    acts = sorted(bpy.data.actions, key=lambda a: a.name)
    return next((a for a in acts if a.name == clip), None) or next((a for a in acts if a.name.startswith(clip)), None)


def load(glb, clip):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb)
    for o in [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("Icosphere")]:
        bpy.data.objects.remove(o, do_unlink=True)      # the importer's bone-shape helper, not the model
    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    act, meshes = find(clip), [o for o in bpy.data.objects if o.type == "MESH"]
    if not (arm and act and meshes):
        sys.exit(f"motion_frames: {glb}: armature {bool(arm)}, clip {clip} {bool(act)}, meshes {len(meshes)}")
    if arm.animation_data:
        for t in list(arm.animation_data.nla_tracks):
            arm.animation_data.nla_tracks.remove(t)
    return arm, act, meshes


def main():
    a = sys.argv[sys.argv.index("--") + 1:]
    glb, clip, out = a[0], a[1], pathlib.Path(a[2])
    px, contact, recover = int(a[3]), int(a[4]), int(a[5])
    arm, act, meshes = load(glb, clip)
    start, end = (int(round(v)) for v in act.frame_range)
    clouds = []
    for f in range(start, end + 1):
        pose(arm, act, f)
        clouds.append(posed(meshes))
    frames, source = pick(clouds, contact, recover)
    arm.data.pose_position = "REST"
    bpy.context.view_layer.update()
    rest = posed(meshes)
    sc = scene(px)
    cams = cameras(np.concatenate([rest, *clouds]))
    out.mkdir(parents=True, exist_ok=True)
    for key in KEYS:
        arm.data.pose_position = "REST" if frames[key] is None else "POSE"
        pose(arm, act, start + (frames[key] or 0))
        for name, cam in cams:
            sc.camera = cam
            sc.render.filepath = str(out / f"{name}_{key}.png")
            bpy.ops.render.render(write_still=True)
    meta = {"clip": act.name, "cameras": [c[0] for c in CAMERAS], "keys": list(KEYS), "frames": frames,
            "source": source}
    (out / "frames.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    print(f"MOTION_FRAMES {act.name} {frames} ({source}) -> {out}", flush=True)


if __name__ == "__main__":
    main()
