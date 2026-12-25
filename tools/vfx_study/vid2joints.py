#!/usr/bin/env python3
"""Extract human-biped pose per frame -> artifacts/anim-ref joints.json (issue #5).

    python3.14 tools/vfx_study/vid2joints.py <video_or_poses.json> --clip <name>
        [--out joints.json] [--write] [--fps 24] [--model video_ref]
        [--body-type human_biped] [--axes identity] [--start-frame N] [--end-frame N]

Supports two inputs:
- A poses JSON ({"fps": 24, "body_type": "human_biped", "frames": [{joint: [x,y,z]}]})
  for deterministic conversion and offline testing without MediaPipe/OpenCV.
- A video file decoded with optional `cv2` + `mediapipe` (human biped only).

Emits the exact bone layout consumed by tools/blender/rig_retarget.py's
`kaykit_biped` map and artifacts/anim-ref/*/joints.json.
"""
import argparse
import json
import pathlib
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from vfx_study.common import (  # noqa: E402
    AXIS_REMAPS,
    SUPPORTED_BODY_TYPE,
    apply_axis_remap,
    check_axes,
    evaluate_capture,
    trim_sequence,
    validate_body_type,
)

# MediaPipe Pose 33-landmark indices mapped to our canonical joint names.
MEDIAPIPE_MAP = {
    "head": 0,
    "upperarm.l": 11,
    "upperarm.r": 12,
    "lowerarm.l": 13,
    "lowerarm.r": 14,
    "wrist.l": 15,
    "wrist.r": 16,
    "hand.l": 19,
    "hand.r": 20,
    "upperleg.l": 23,
    "upperleg.r": 24,
    "lowerleg.l": 25,
    "lowerleg.r": 26,
    "foot.l": 27,
    "foot.r": 28,
    "toes.l": 31,
    "toes.r": 32,
}

REQUIRED_LANDMARKS = (
    "upperarm.l",
    "upperarm.r",
    "lowerarm.l",
    "lowerarm.r",
    "hand.l",
    "hand.r",
    "upperleg.l",
    "upperleg.r",
    "lowerleg.l",
    "lowerleg.r",
    "foot.l",
    "foot.r",
    "toes.l",
    "toes.r",
    "head",
)


def _mid(a, b):
    return [(a[i] + b[i]) * 0.5 for i in range(3)]


def _round_pair(head, tail):
    return [[round(float(c), 4) for c in head], [round(float(c), 4) for c in tail]]


def _add(a, b):
    return [a[i] + b[i] for i in range(3)]


def _sub(a, b):
    return [a[i] - b[i] for i in range(3)]


def _validate_landmarks(landmarks):
    missing = [name for name in REQUIRED_LANDMARKS if name not in landmarks]
    if missing:
        raise ValueError(f"missing required human-biped landmarks: {', '.join(missing)}")


def pose_to_joints_frame(landmarks):
    """Convert one landmark dict {name: [x, y, z]} into {bone: [head, tail]}."""
    _validate_landmarks(landmarks)
    hips = landmarks.get("hips") or _mid(landmarks["upperleg.l"], landmarks["upperleg.r"])
    shoulders = _mid(landmarks["upperarm.l"], landmarks["upperarm.r"])
    spine = landmarks.get("spine") or _mid(hips, shoulders)
    chest = landmarks.get("chest") or _mid(spine, shoulders)
    head = landmarks["head"]
    head_tail = _add(head, [0.0, 0.0, 0.25])
    root_head = [hips[0], hips[1], 0.0]
    bones = {
        "root": _round_pair(root_head, hips),
        "hips": _round_pair(hips, spine),
        "spine": _round_pair(spine, chest),
        "chest": _round_pair(chest, head),
        "head": _round_pair(head, head_tail),
    }
    for side in ("l", "r"):
        bones.update(_side_bones(landmarks, side))
    return bones


def _side_bones(landmarks, side):
    wrist = landmarks.get(f"wrist.{side}") or landmarks[f"hand.{side}"]
    hand_tip = _add(landmarks[f"hand.{side}"], _sub(landmarks[f"hand.{side}"], wrist))
    toes_dir = _sub(landmarks[f"toes.{side}"], landmarks[f"foot.{side}"])
    toes_tail = _add(landmarks[f"toes.{side}"], [toes_dir[0], toes_dir[1], 0.0])
    return {
        f"upperarm.{side}": _round_pair(landmarks[f"upperarm.{side}"], landmarks[f"lowerarm.{side}"]),
        f"lowerarm.{side}": _round_pair(landmarks[f"lowerarm.{side}"], wrist),
        f"wrist.{side}": _round_pair(wrist, landmarks[f"hand.{side}"]),
        f"hand.{side}": _round_pair(landmarks[f"hand.{side}"], hand_tip),
        f"upperleg.{side}": _round_pair(landmarks[f"upperleg.{side}"], landmarks[f"lowerleg.{side}"]),
        f"lowerleg.{side}": _round_pair(landmarks[f"lowerleg.{side}"], landmarks[f"foot.{side}"]),
        f"foot.{side}": _round_pair(landmarks[f"foot.{side}"], landmarks[f"toes.{side}"]),
        f"toes.{side}": _round_pair(landmarks[f"toes.{side}"], toes_tail),
    }


def build_joints_doc(
    clip_name,
    frames_landmarks,
    fps=24.0,
    body_type=SUPPORTED_BODY_TYPE,
    axes="identity",
    start_frame=None,
    end_frame=None,
    model_name="video_ref",
    meta=None,
):
    """Build an artifacts/anim-ref joints.json dict compatible with rig_retarget.py."""
    if not clip_name or not clip_name.strip():
        raise ValueError("clip name must be non-empty")
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    validate_body_type(body_type)
    capture = evaluate_capture(meta)
    trimmed, offset = trim_sequence(frames_landmarks, start_frame, end_frame)
    converted = [pose_to_joints_frame(lm) for lm in trimmed]
    remapped = apply_axis_remap(converted, axes)
    axis_info = check_axes(remapped)
    return {
        "model": model_name,
        "fps": fps,
        "rest": remapped[0],
        "clips": {clip_name: remapped},
        "frames": {clip_name: [offset, offset + len(remapped) - 1]},
        "capture": capture,
        "axis_check": axis_info,
    }


def _load_poses_json(path):
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"empty input file: {path}")
    doc = json.loads(text)
    if not isinstance(doc, dict) or not doc.get("frames"):
        raise ValueError(f"poses JSON must be an object with non-empty 'frames': {path}")
    return doc["frames"], float(doc.get("fps", 24.0)), doc.get("body_type", SUPPORTED_BODY_TYPE), doc.get("meta") or {}


def _extract_landmarks_from_video(video_path):
    try:
        import cv2
        import mediapipe as mp
    except ImportError as exc:
        raise RuntimeError(
            "Video pose extraction requires 'opencv-python' and 'mediapipe'. "
            "Install them or pass a pre-extracted poses JSON."
        ) from exc
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"failed to open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    frames = []
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1)
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            res = pose.process(rgb)
            if not res.pose_world_landmarks:
                raise ValueError("human pose lost during clip (occlusion or full body left frame)")
            wl = res.pose_world_landmarks.landmark
            frames.append({name: [float(wl[idx].x), float(wl[idx].z), float(-wl[idx].y)] for name, idx in MEDIAPIPE_MAP.items()})
    finally:
        pose.close()
        cap.release()
    if not frames:
        raise ValueError(f"decoded 0 frames from {video_path}")
    return frames, fps, SUPPORTED_BODY_TYPE, {}


def load_poses(path):
    """Load human-biped pose frames from a poses JSON or video file."""
    p = pathlib.Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"input not found: {p}")
    if p.stat().st_size == 0:
        raise ValueError(f"empty input file: {p}")
    if p.suffix.lower() == ".json":
        return _load_poses_json(p)
    return _extract_landmarks_from_video(p)


def _parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", help="video file or poses JSON")
    ap.add_argument("--clip", required=True, help="clip name in output joints.json")
    ap.add_argument("--out", help="write joints.json to this path (default: stdout)")
    ap.add_argument("--write", action="store_true", help="allow overwriting an existing --out file")
    ap.add_argument("--fps", type=float, help="override input fps")
    ap.add_argument("--model", default="video_ref", help="model name recorded in joints.json")
    ap.add_argument("--body-type", help="override body type (must be human_biped)")
    ap.add_argument("--axes", choices=AXIS_REMAPS, default="identity", help="axis remap applied before axis check")
    ap.add_argument("--start-frame", type=int, help="trim start frame (inclusive)")
    ap.add_argument("--end-frame", type=int, help="trim end frame (exclusive)")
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
        frames, fps, body_type, meta = load_poses(args.input)
        if args.fps is not None:
            fps = args.fps
        if args.body_type is not None:
            body_type = args.body_type
        doc = build_joints_doc(
            args.clip,
            frames,
            fps=fps,
            body_type=body_type,
            axes=args.axes,
            start_frame=args.start_frame,
            end_frame=args.end_frame,
            model_name=args.model,
            meta=meta,
        )
        if not doc["capture"]["ok"]:
            for err in doc["capture"]["errors"]:
                print(f"CAPTURE REJECT: {err}", file=sys.stderr)
            return 1
        if not doc["axis_check"]["ok"]:
            ac = doc["axis_check"]
            print(
                f"AXIS WARN: detected {ac['orientation']} ({ac['up_axis']}); "
                f"try --axes {ac['suggested_remap']} before treating capture as failed",
                file=sys.stderr,
            )
        _write_output(args.out, doc, args.write)
        return 0
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
