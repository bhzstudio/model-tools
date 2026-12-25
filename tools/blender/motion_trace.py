#!/usr/bin/env python3
"""Long exposure + skeleton trails of one clip in one still (#12): the whole motion for a reviewer who cannot watch it.

    python3.14 tools/blender/motion_trace.py <model.glb> <clip> [--out trace.png] [--json-out t.json]
        [--window 0.8] [--px 256]

Blender (this file again, `blender -b -P motion_trace.py -- <glb> <clip> <workdir> <px> <window>`) samples the clip at
FPS in world space: every bone's tail and every weapon tip (tools/blender/attack_gate.py effectors armed past ARMED
body heights). It renders the samples of the first <window> seconds from the match camera (views.GAME_ELEV) and from
the side (tools/blender/motion_frames.py cameras, framed on the whole clip). Then, per view, one row:
  exposure  those renders averaged on a dark ground: a blurred part that should stay sharp is drift, a sharp part
            that should move is a locked limb
  trails    every track over the whole clip on the dark ground: body blue, weapon yellow, reversal runs red
A caption under the rows: clip, fps, exposure window, reversals per bone. A reversal run is anim_gate.reversal_frames
(more than 2 turns in REVERSAL_S, the steps around the clip's marked contact excepted): jitter or a pop.
--json-out writes per track: role, reversals, reversal_frames, trail_length and max_step (largest step between two
samples, world units); anim_gate.py --max-reversals gates the same count on anim_3d.json.
Exits 1 when the GLB is not glTF, has no clip <clip>, no armature or mesh, or Blender fails.
"""
import argparse
import json
import pathlib
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (HERE, ROOT, ROOT / "tools", ROOT / "tools/ai_rig_pipeline"):
    sys.path.insert(0, str(p))
IN_BLENDER = "bpy" in sys.modules
if not IN_BLENDER:          # Blender's Python has no PIL; the bake needs none of these
    from PIL import Image, ImageDraw

    import anim_gate as AG
    import glb_summary as G
    import motion_preview as MP
    import review_pack as RP
    from model_tools.core import blender as B

FPS = 30                    # samples per second of clip time
WINDOW_S = 0.8              # default long-exposure window, from the clip's start
VIEWS = ("game", "side")    # motion_frames.CAMERAS names
DARK = (16, 18, 24)
ROLES = {"body": (70, 130, 255), "weapon": (255, 210, 40)}
RED = (240, 50, 40)
CAPTION = (230, 230, 230)
PER_LINE = 6                # bones per caption line


# ---------------------------------------------------------------- Blender half
def weapons(arm, meshes):
    """{tip name: (bone, rest point)} of the armed effectors."""
    import attack_gate as AT
    skinned = [m for m in meshes if m.vertex_groups]
    if not skinned:
        return {}
    points, height = AT.effectors(arm, skinned)
    return {n: (bone, rest) for n, (bone, _, rest) in points.items()
            if n.endswith(":tip") and (rest - arm.data.bones[bone].tail_local).length > AT.ARMED * height}


def sample(arm, act, meshes, tips, times, scene_fps):
    """({track: {"role", "world": [xyz per time]}}, posed vertex clouds per time)."""
    import bpy
    import motion_frames as MF
    sc, start = bpy.context.scene, act.frame_range[0]
    MF.pose(arm, act, int(start))
    tracks = {pb.name: {"role": "body", "world": []} for pb in arm.pose.bones}
    tracks.update({n: {"role": "weapon", "world": []} for n in tips})
    clouds = []
    for t in times:
        f = start + t * scene_fps
        sc.frame_set(int(f), subframe=f - int(f))
        for pb in arm.pose.bones:
            tracks[pb.name]["world"].append(list(arm.matrix_world @ pb.tail))
        for n, (bone, rest) in tips.items():
            pb = arm.pose.bones[bone]
            tracks[n]["world"].append(list(arm.matrix_world @ pb.matrix @ pb.bone.matrix_local.inverted() @ rest))
        clouds.append(MF.posed(meshes))
    return tracks, clouds


def project(tracks, cams, px):
    import bpy
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    sc = bpy.context.scene
    for t in tracks.values():
        for view in VIEWS:
            uv = (world_to_camera_view(sc, cams[view], Vector(p)) for p in t["world"])
            t[view] = [[round(c.x * px, 2), round((1 - c.y) * px, 2)] for c in uv]


def bake(argv):
    import bpy
    import motion_frames as MF
    glb, clip, work, px, window = argv[0], argv[1], pathlib.Path(argv[2]), int(argv[3]), float(argv[4])
    arm, act, meshes = MF.load(glb, clip)
    sc = bpy.context.scene
    scene_fps = sc.render.fps / sc.render.fps_base
    start, end = act.frame_range
    times = np.arange(0.0, (end - start) / scene_fps + 1e-9, 1.0 / FPS)
    tracks, clouds = sample(arm, act, meshes, weapons(arm, meshes), times, scene_fps)
    sc = MF.scene(px)
    sc.render.film_transparent = True
    cams = dict(MF.cameras(np.concatenate(clouds)))
    project(tracks, cams, px)
    shots = [i for i, t in enumerate(times) if t <= window + 1e-9]
    work.mkdir(parents=True, exist_ok=True)
    for k, i in enumerate(shots):
        f = start + times[i] * scene_fps
        sc.frame_set(int(f), subframe=f - int(f))
        for view in VIEWS:
            sc.camera = cams[view]
            sc.render.filepath = str(work / f"{view}_e{k:02d}.png")
            bpy.ops.render.render(write_still=True)
    meta = {"clip": act.name, "fps": FPS, "scene_fps": scene_fps, "window_s": round(float(times[shots[-1]]), 3),
            "exposures": len(shots), "views": list(VIEWS), "tracks": tracks}
    (work / "samples.json").write_text(json.dumps(meta))
    print(f"MOTION_TRACE {act.name}: {len(times)} samples, {len(shots)} exposures -> {work}", flush=True)


# ---------------------------------------------------------------- plain half
def measure(samples, contact=None):
    """Per track: role, reversal runs, trail length and largest step; `contact` (sample index): a marked contact,
    the steps touching it never count."""
    out = {}
    for name, t in samples["tracks"].items():
        p = np.array(t["world"], float)
        steps = np.linalg.norm(np.diff(p, axis=0), axis=1)
        free = np.ones(len(steps), bool)
        if contact is not None:
            free[max(contact - 1, 0):contact + 1] = False
        hot = AG.reversal_frames(p, free, samples["fps"])
        out[name] = {"role": t["role"], "reversals": len(hot), "reversal_frames": hot,
                     "trail_length": round(float(steps.sum()), 4), "max_step": round(float(steps.max(initial=0.0)), 4)}
    return out


def exposure(work, view, n):
    """The n renders of one view averaged on the dark ground."""
    if n < 1:
        raise ValueError(f"{work}: no exposure frames")
    acc = None
    for k in range(n):
        shot = Image.open(work / f"{view}_e{k:02d}.png").convert("RGBA")
        ground = Image.new("RGBA", shot.size, (*DARK, 255))
        ground.alpha_composite(shot)
        rgb = np.asarray(ground.convert("RGB"), float)
        acc = rgb if acc is None else acc + rgb
    return Image.fromarray(np.round(acc / n).astype(np.uint8))


def trails(tracks, bones, view, size):
    """Every track's path in one view; segments next to a reversal run drawn last, in red."""
    img = Image.new("RGB", size, DARK)
    segments = []
    for name, t in tracks.items():
        hot, uv = set(bones[name]["reversal_frames"]), t[view]
        for i in range(len(uv) - 1):
            red = i in hot or i + 1 in hot
            segments.append((red, [tuple(uv[i]), tuple(uv[i + 1])], RED if red else ROLES[t["role"]]))
    draw = ImageDraw.Draw(img)
    for _, line, colour in sorted(segments, key=lambda s: s[0]):
        draw.line(line, fill=colour, width=2)
    return img


def caption(samples, bones, width):
    flagged = [f"{n}={b['reversals']}" for n, b in sorted(bones.items()) if b["reversals"]]
    lines = [f"{samples['clip']}  {samples['fps']} fps  exposure {samples['window_s']:.2f} s "
             f"({samples['exposures']} frames)"]
    lines += [("reversals: " if i == 0 else "  ") + ", ".join(flagged[i:i + PER_LINE])
              for i in range(0, len(flagged), PER_LINE)] or ["reversals: 0 in every bone"]
    img = Image.new("RGB", (width, 8 + 14 * len(lines)), DARK)
    draw = ImageDraw.Draw(img)
    for i, text in enumerate(lines):
        draw.text((6, 4 + 14 * i), text, fill=CAPTION)
    return img


def compose(work, out, contact_frame=-1):
    """Write the trace image from Blender's samples; the report (per-track measures)."""
    samples = json.loads((work / "samples.json").read_text())
    if not samples.get("tracks"):
        raise ValueError(f"{work / 'samples.json'}: no tracks")
    contact = round(contact_frame / samples["scene_fps"] * samples["fps"]) if contact_frame >= 0 else None
    bones = measure(samples, contact)
    rows = []
    for view in samples["views"]:
        shot = exposure(work, view, samples["exposures"])
        rows.append(RP.row([RP.labelled(shot, f"{view} exposure"),
                            RP.labelled(trails(samples["tracks"], bones, view, shot.size), f"{view} trails")]))
    width = max(r.width for r in rows)
    RP.column([*rows, caption(samples, bones, width)]).save(out)
    return {"clip": samples["clip"], "fps": samples["fps"], "window_s": samples["window_s"],
            "reversals": sum(b["reversals"] for b in bones.values()), "bones": bones}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("glb")
    ap.add_argument("clip")
    ap.add_argument("--out", default="trace.png")
    ap.add_argument("--json-out")
    ap.add_argument("--window", type=float, default=WINDOW_S, help=f"exposure seconds (default {WINDOW_S})")
    ap.add_argument("--px", type=int, default=256, help="pixels per view (default 256)")
    args = ap.parse_args(argv)
    try:
        contact, _ = MP.markers(G.read(args.glb), args.clip)
        with tempfile.TemporaryDirectory() as work:
            if B.run(pathlib.Path(__file__), [args.glb, args.clip, work, args.px, args.window]):
                raise RuntimeError(f"Blender failed on {args.glb}")
            report = compose(pathlib.Path(work), pathlib.Path(args.out), contact)
    except (OSError, ValueError, KeyError, RuntimeError) as e:
        print(f"motion_trace: {e}", file=sys.stderr)
        sys.exit(1)
    if args.json_out:
        pathlib.Path(args.json_out).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(f"MOTION_TRACE {report['clip']}: reversals {report['reversals']} -> {args.out}")


if __name__ == "__main__":
    if IN_BLENDER:
        bake(sys.argv[sys.argv.index("--") + 1:])
    else:
        main()
