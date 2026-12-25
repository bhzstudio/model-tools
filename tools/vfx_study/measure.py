#!/usr/bin/env python3
"""Measure VFX timing & spatial milestones from a reference clip -> study.json (issue #5).

    python3.14 tools/vfx_study/measure.py <video_or_frames.json> [--out study.json] [--write]
        [--fps 24] [--threshold 0.25] [--start-frame N] [--end-frame N]
        [--body-type human_biped]

Capture rules (scenario-video-to-motion, issue #5 comment 8066696245):
1. Good footage: single person, full body visible the whole clip, feet visible,
   static camera, no occlusion, tight clothing. This script rejects bad clips
   (feet out of frame, >1 person, moving camera, occlusion, incomplete body) and
   warns on loose clothing.
2. Without real footage, generate a reference video with 1 character, plain
   background, locked camera, and beat-by-beat action.
3. Motion only on a known skeleton, then retarget (rig_retarget.py / rig_remap.py);
   never redo the rig of a unit that already has a family.
4. Capture is human-only. Quadruped, 8-leg, winged and legless creatures are
   rejected with a clear error (frame-by-frame review, see issue #7).
5. Trim the clip to the strike window (--start-frame / --end-frame) before measuring.
6. Sideways or upside-down pose output: check axes before calling it a failure.
"""
import argparse
import json
import math
import pathlib
import shutil
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from vfx_study.common import SUPPORTED_BODY_TYPE, evaluate_capture, trim_sequence, validate_body_type  # noqa: E402

ONSET_RATIO = 0.05
FLASH_RATIO = 0.15
HALF_RATIO = 0.50
DEFAULT_THRESHOLD = 0.25


def _pixel_luma(px):
    if isinstance(px, (int, float)):
        return float(px)
    r, g, b = float(px[0]), float(px[1]), float(px[2])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _normalize_frame(frame):
    if not frame or not frame[0]:
        raise ValueError("frame must be a non-empty 2D grid")
    rows = [[_pixel_luma(px) for px in row] for row in frame]
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("frame rows have inconsistent widths")
    return rows


def _frame_dims(frames):
    return len(frames[0]), len(frames[0][0])


def _pixel_spread(lit_pts, cx, cy, scale):
    if not lit_pts:
        return 0.0
    return max(math.hypot(x - cx, y - cy) for x, y in lit_pts) / scale


def frame_metrics(frame, threshold=DEFAULT_THRESHOLD):
    """Compute brightness, active area, normalized centroid and max spread for one frame."""
    h, w = len(frame), len(frame[0])
    total_px = float(w * h)
    total_b = 0.0
    peak_b = 0.0
    lit_pts = []
    sum_x = 0.0
    sum_y = 0.0
    for y, row in enumerate(frame):
        for x, val in enumerate(row):
            if val > peak_b:
                peak_b = val
            if val >= threshold:
                excess = val
                total_b += excess
                sum_x += (x + 0.5) * excess
                sum_y += (y + 0.5) * excess
                lit_pts.append((x + 0.5, y + 0.5))
    if not lit_pts or total_b <= 0.0:
        return {"total_brightness": 0.0, "peak_brightness": peak_b, "area": 0.0, "centroid": None, "spread": 0.0}
    cx, cy = sum_x / total_b, sum_y / total_b
    spread = _pixel_spread(lit_pts, cx, cy, float(min(w, h)))
    return {
        "total_brightness": total_b,
        "peak_brightness": peak_b,
        "area": len(lit_pts) / total_px,
        "centroid": [round(cx / w, 4), round(cy / h, 4)],
        "spread": round(spread, 4),
    }


def _subtract_baseline(frames, baseline):
    if baseline is None:
        return frames
    h, w = _frame_dims(frames)
    out = []
    for frame in frames:
        out.append([[max(0.0, frame[y][x] - baseline[y][x]) for x in range(w)] for y in range(h)])
    return out


def _first_at_or_above(series, value, start=0):
    for i in range(start, len(series)):
        if series[i] >= value:
            return i
    return None


def _first_at_or_below(series, value, start=0):
    for i in range(start, len(series)):
        if series[i] <= value:
            return i
    return None


def _origin_offset(metrics, hand):
    if hand is None:
        return None
    for m in metrics:
        if m["centroid"] is not None:
            return [round(m["centroid"][0] - hand[0], 4), round(m["centroid"][1] - hand[1], 4)]
    return None


def _trajectory(metrics, hand, target, offset):
    points = []
    has_span = hand is not None and target is not None
    dist = math.hypot(target[0] - hand[0], target[1] - hand[1]) if has_span else 0.0
    anchor = hand if has_span else next((m["centroid"] for m in metrics if m["centroid"] is not None), None)
    denom = dist if dist > 0.0 else 1.0
    if anchor is None:
        return points
    for idx, m in enumerate(metrics):
        if m["centroid"] is not None:
            dx = (m["centroid"][0] - anchor[0]) / denom
            dy = (m["centroid"][1] - anchor[1]) / denom
            points.append({"frame": offset + idx, "pos": [round(dx, 4), round(dy, 4)]})
    return points


def _final_residue(metrics):
    for m in reversed(metrics):
        if m["centroid"] is not None:
            return m["centroid"]
    return None


def _build_envelopes(start, peak, half, fps):
    if half is not None:
        light_dur = round((half - start) / fps, 4)
        mist_dur = round(((half - start) * 1.6) / fps, 4)
        particle_dur = round(((half - start) * 1.3) / fps, 4)
    else:
        light_dur = mist_dur = particle_dur = 0.0
    return {
        "light": {"start_frame": start, "peak_frame": peak, "half_frame": half, "duration_s": light_dur, "curve": "fast_attack_exp_decay"},
        "mist": {"start_frame": start, "peak_frame": peak, "half_frame": half, "duration_s": mist_dur, "curve": "ease_in_slow_fade"},
        "particle": {"start_frame": start, "peak_frame": peak, "half_frame": half, "duration_s": particle_dur, "curve": "burst_drag_decay"},
    }


def _milestone_rows(summary, fps):
    return [
        {
            "milestone": "origin_offset_vs_hand",
            "measured": summary["origin_offset_vs_hand"],
            "effect_param": "socket_offset",
            "value": summary["origin_offset_vs_hand"],
            "unit": "frame_norm_xy",
        },
        {
            "milestone": "trajectory_normalized",
            "measured": f"{len(summary['trajectory_normalized'])} points",
            "effect_param": "curve",
            "value": summary["trajectory_normalized"],
            "unit": "hand_target_norm_xy",
        },
        {
            "milestone": "first_flash",
            "measured": {"frame": summary["first_flash_frame"], "area": summary["first_flash_area"]},
            "effect_param": "light.onset",
            "value": {"frame": summary["first_flash_frame"], "time_s": round(summary["first_flash_frame"] / fps, 4), "area": summary["first_flash_area"]},
            "unit": "frame_and_area_fraction",
        },
        {
            "milestone": "max_spread",
            "measured": summary["max_spread"],
            "effect_param": "radius",
            "value": summary["max_spread"],
            "unit": "min_dim_fraction",
        },
        {
            "milestone": "half_brightness",
            "measured": {"frame": summary["half_brightness_frame"], "half_life_frames": summary["half_life_frames"]},
            "effect_param": "duration",
            "value": summary["half_life_s"],
            "unit": "seconds",
        },
        {
            "milestone": "final_residue_position",
            "measured": summary["final_residue_position"],
            "effect_param": "residue_anchor",
            "value": summary["final_residue_position"],
            "unit": "frame_norm_xy",
        },
    ]


def measure_frames(frames, fps=24.0, meta=None, threshold=DEFAULT_THRESHOLD, start_frame=None, end_frame=None, subtract_first=False):
    """Measure milestones from normalized frame luminance grids and return a study dict."""
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    info = meta or {}
    validate_body_type(info.get("body_type", SUPPORTED_BODY_TYPE))
    capture = evaluate_capture(info)
    trimmed, offset = trim_sequence(frames, start_frame, end_frame)
    grid_frames = [_normalize_frame(f) for f in trimmed]
    baseline = grid_frames[0] if subtract_first and len(grid_frames) > 1 else None
    working = _subtract_baseline(grid_frames, baseline)
    metrics = [frame_metrics(f, threshold=threshold) for f in working]
    totals = [m["total_brightness"] for m in metrics]
    peak_total = max(totals)
    if peak_total <= 0.0:
        raise ValueError("no active VFX brightness detected above threshold")
    peak_local = totals.index(peak_total)
    start_local = _first_at_or_above(totals, ONSET_RATIO * peak_total)
    flash_local = _first_at_or_above(totals, FLASH_RATIO * peak_total)
    half_local = _first_at_or_below(totals, HALF_RATIO * peak_total, start=peak_local + 1)
    start_f = offset + start_local
    flash_f = offset + flash_local
    peak_f = offset + peak_local
    half_f = None if half_local is None else offset + half_local
    half_life_frames = None if half_local is None else half_local - peak_local
    summary = {
        "start_frame": start_f,
        "first_flash_frame": flash_f,
        "first_flash_area": round(metrics[flash_local]["area"], 4),
        "peak_frame": peak_f,
        "half_brightness_frame": half_f,
        "half_life_frames": half_life_frames,
        "half_life_s": None if half_life_frames is None else round(half_life_frames / fps, 4),
        "max_spread": max(m["spread"] for m in metrics),
        "origin_offset_vs_hand": _origin_offset(metrics, info.get("hand")),
        "trajectory_normalized": _trajectory(metrics, info.get("hand"), info.get("target"), offset),
        "final_residue_position": _final_residue(metrics),
    }
    return {
        "schema": "vfx_study/1",
        "fps": fps,
        "frame_count": len(grid_frames),
        "trim": [offset, offset + len(grid_frames)],
        "capture": capture,
        "milestones": _milestone_rows(summary, fps),
        "envelopes": _build_envelopes(start_f, peak_f, half_f, fps),
        "summary": summary,
    }


def _load_json_input(path):
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"empty input file: {path}")
    doc = json.loads(text)
    if not isinstance(doc, dict) or not doc.get("frames"):
        raise ValueError(f"input JSON must be an object with non-empty 'frames': {path}")
    return doc["frames"], float(doc.get("fps", 24.0)), doc.get("meta") or {}


def _probe_video(path):
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("ffprobe not found on PATH; install ffmpeg or pass a frames JSON")
    cmd = [
        ffprobe, "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate",
        "-of", "json", str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path}: {res.stderr.strip()}")
    streams = json.loads(res.stdout).get("streams") or []
    if not streams:
        raise ValueError(f"no video stream found in {path}")
    st = streams[0]
    num, den = (st["r_frame_rate"].split("/") + ["1"])[:2]
    fps = float(num) / float(den) if float(den) else 24.0
    return int(st["width"]), int(st["height"]), fps


def _decode_video_frames(path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH; install ffmpeg or pass a frames JSON")
    width, height, fps = _probe_video(path)
    cmd = [ffmpeg, "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    res = subprocess.run(cmd, capture_output=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg decode failed on {path}: {res.stderr.decode(errors='replace').strip()}")
    raw = res.stdout
    frame_size = width * height
    count = len(raw) // frame_size
    if count == 0:
        raise ValueError(f"decoded 0 frames from {path}")
    frames = []
    for i in range(count):
        chunk = raw[i * frame_size:(i + 1) * frame_size]
        frames.append([[chunk[y * width + x] / 255.0 for x in range(width)] for y in range(height)])
    return frames, fps, {}


def load_input(path):
    """Load frames from either a JSON frame dump or a video file via ffmpeg."""
    p = pathlib.Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"input not found: {p}")
    if p.stat().st_size == 0:
        raise ValueError(f"empty input file: {p}")
    if p.suffix.lower() == ".json":
        return _load_json_input(p)
    return _decode_video_frames(p)


def _parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", help="video file or frames JSON")
    ap.add_argument("--out", help="write study JSON to this path (default: stdout)")
    ap.add_argument("--write", action="store_true", help="allow overwriting an existing --out file")
    ap.add_argument("--fps", type=float, help="override input fps")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="brightness threshold [0..1]")
    ap.add_argument("--start-frame", type=int, help="trim start frame (inclusive)")
    ap.add_argument("--end-frame", type=int, help="trim end frame (exclusive)")
    ap.add_argument("--body-type", help="override body type (must be human_biped)")
    ap.add_argument("--subtract-first", action="store_true", help="subtract frame 0 as static background")
    return ap.parse_args(argv)


def _write_output(out_path, payload, allow_overwrite):
    if not out_path:
        print(json.dumps(payload, indent=2))
        return
    dest = pathlib.Path(out_path)
    if dest.exists() and not allow_overwrite:
        raise FileExistsError(f"refusing to overwrite existing file {dest} without --write")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    args = _parse_args(argv)
    try:
        frames, fps, meta = load_input(args.input)
        if args.fps is not None:
            fps = args.fps
        if args.body_type is not None:
            meta = {**meta, "body_type": args.body_type}
        study = measure_frames(
            frames,
            fps=fps,
            meta=meta,
            threshold=args.threshold,
            start_frame=args.start_frame,
            end_frame=args.end_frame,
            subtract_first=args.subtract_first,
        )
        if not study["capture"]["ok"]:
            for err in study["capture"]["errors"]:
                print(f"CAPTURE REJECT: {err}", file=sys.stderr)
            return 1
        for warn in study["capture"]["warnings"]:
            print(f"CAPTURE WARN: {warn}", file=sys.stderr)
        _write_output(args.out, study, args.write)
        return 0
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
