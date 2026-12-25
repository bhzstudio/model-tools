#!/usr/bin/env python3
"""Motion preview (#6): the same rig, cameras and frames every run, to compare a clip before and after a change.

    python3.14 tools/ai_rig_pipeline/motion_preview.py <model.glb> <clip> <outdir> [--before <dir>] [--px 256]

Blender (tools/blender/motion_frames.py: CPU Cycles, no GPU, no display) renders four fixed frames of <clip> (neutral,
widest silhouette, contact, recover; contact and recover from the clip's glTF extras, tools/clip_markers.py, when it
carries a marker that holds) from five fixed cameras (three-quarter, side, back, low at foot height, game framing)
into <outdir>/frames/. Then:
  <outdir>/strip_<camera>.png         one strip per camera, the four frames left to right
  <outdir>/mosaic.png                 the five strips stacked
  --before <dir> (an earlier run's <outdir>):
  <outdir>/before_after_<camera>.png  the earlier strip left, this one right
  <outdir>/before_after.png           those pairs stacked
Two runs on the same GLB write the same bytes (cmp -s). Exits 1 when the file is not glTF, has no clip named <clip>,
Blender fails, or a frame or an earlier strip is missing.
"""
import argparse
import json
import pathlib
import sys

from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import clip_markers as CM  # noqa: E402
import glb_summary as G  # noqa: E402
import review_pack as RP  # noqa: E402
from model_tools.core import blender as B  # noqa: E402

SCRIPT = ROOT / "tools/blender/motion_frames.py"


def markers(doc, clip):
    """(contact, recover) clip frames from the clip's extras; (-1, -1) when it has no marker that holds."""
    anims = {a.get("name"): a.get("extras") or {} for a in doc.get("animations", [])}
    if clip not in anims:
        raise ValueError(f"no clip {clip!r}; clips: {sorted(map(str, anims))}")
    extras = anims[clip]
    if CM.problem(extras):
        return -1, -1
    return next(extras[k] for k in CM.HITS if k in extras), extras["recover_frame"]


def strip(frames_dir, cam, meta):
    """The four frames of one camera, left to right, each labelled with its key and clip frame."""
    cells = []
    for key in meta["keys"]:
        f = meta["frames"][key]
        img = Image.open(frames_dir / f"{cam}_{key}.png").convert("RGB")
        cells.append(RP.labelled(img, f"{key} " + ("rest" if f is None else f"f{f}")))
    return RP.row(cells)


def compare(before, out, strips):
    """Earlier strip left, this one right, per camera, and all of them stacked."""
    pairs, written = [], []
    for cam, after in strips.items():
        old = Image.open(before / f"strip_{cam}.png").convert("RGB")
        pair = RP.labelled(RP.row([RP.labelled(old, "before"), RP.labelled(after, "after")]), cam)
        written.append(out / f"before_after_{cam}.png")
        pair.save(written[-1])
        pairs.append(pair)
    RP.column(pairs).save(out / "before_after.png")
    return [*written, out / "before_after.png"]


def compose(frames_dir, out, before=None):
    """Write the strips and the mosaic (and the before/after pairs) from Blender's frames; the paths written."""
    meta = json.loads((frames_dir / "frames.json").read_text())
    if not meta["cameras"] or not meta["keys"]:
        raise ValueError(f"{frames_dir / 'frames.json'}: no cameras or no frames")
    strips, written = {}, []
    for cam in meta["cameras"]:
        strips[cam] = strip(frames_dir, cam, meta)
        written.append(out / f"strip_{cam}.png")
        strips[cam].save(written[-1])
    RP.column([RP.labelled(s, c) for c, s in strips.items()]).save(out / "mosaic.png")
    written.append(out / "mosaic.png")
    return written + (compare(pathlib.Path(before), out, strips) if before else [])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("glb")
    ap.add_argument("clip")
    ap.add_argument("outdir")
    ap.add_argument("--before", help="an earlier run's outdir: its strips go left of this run's")
    ap.add_argument("--px", type=int, default=256, help="pixels per frame (default 256)")
    args = ap.parse_args(argv)
    out = pathlib.Path(args.outdir)
    frames_dir = out / "frames"
    try:
        contact, recover = markers(G.read(args.glb), args.clip)
        frames_dir.mkdir(parents=True, exist_ok=True)
        if B.run(SCRIPT, [args.glb, args.clip, frames_dir, args.px, contact, recover]):
            raise RuntimeError(f"Blender failed on {args.glb}")
        written = compose(frames_dir, out, args.before)
    except (OSError, ValueError, KeyError, RuntimeError) as e:
        print(f"motion_preview: {e}", file=sys.stderr)
        sys.exit(1)
    for p in written:
        print(p)


if __name__ == "__main__":
    main()
