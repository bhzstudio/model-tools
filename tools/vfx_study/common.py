"""Shared rules, validators and axis checks for tools/vfx_study (issue #5).

Capture rules come from scenario-video-to-motion (scenario-labs/skills), cited in
issue #5 comment 8066696245.
"""

SUPPORTED_BODY_TYPE = "human_biped"

UNSUPPORTED_BODY_TYPES = {
    "quadruped",
    "quad",
    "spider",
    "eight_leg",
    "eight_legs",
    "arachnid",
    "winged",
    "bird",
    "dragon",
    "legless",
    "no_legs",
    "serpent",
    "snake",
}

CAPTURE_RULES = {
    "max_people": 1,
    "max_camera_motion": 0.02,
    "require_full_body": True,
    "require_feet_visible": True,
    "require_no_occlusion": True,
    "warn_loose_clothing": True,
}

AXIS_REMAPS = ("identity", "y_up_to_z_up", "flip_z", "swap_xz", "swap_yz")


def validate_body_type(body_type):
    """Allow human bipeds only; reject quadruped, 8-leg, winged and legless rigs."""
    norm = (body_type or "").strip().lower().replace("-", "_").replace(" ", "_")
    if norm == SUPPORTED_BODY_TYPE or norm in ("human", "biped"):
        return SUPPORTED_BODY_TYPE
    if norm in UNSUPPORTED_BODY_TYPES or not norm:
        raise ValueError(
            f"Unsupported body_type {body_type!r}: video capture supports human_biped only. "
            "Quadruped, 8-leg, winged and legless creatures require frame-by-frame review (see issue #7)."
        )
    raise ValueError(
        f"Unknown body_type {body_type!r}: expected {SUPPORTED_BODY_TYPE!r} "
        "(quadruped/8-leg/winged/legless are rejected; see issue #7)."
    )


def evaluate_capture(meta):
    """Check the 6 capture rules from issue #5 comment 8066696245.

    Returns {"ok": bool, "errors": list[str], "warnings": list[str]}.
    """
    info = meta or {}
    errors = []
    warnings = []
    people = info.get("people_count")
    if people is not None and people > CAPTURE_RULES["max_people"]:
        errors.append(f"multiple people detected: {people} (max {CAPTURE_RULES['max_people']})")
    if info.get("full_body_visible") is False:
        errors.append("full body is not visible across the clip")
    if info.get("feet_visible") is False:
        errors.append("feet leave the frame during the clip")
    cam_motion = info.get("camera_motion")
    if cam_motion is not None and cam_motion > CAPTURE_RULES["max_camera_motion"]:
        errors.append(f"camera motion {cam_motion:.4f} exceeds max {CAPTURE_RULES['max_camera_motion']:.4f}")
    if info.get("occluded") is True:
        errors.append("subject is occluded during the clip")
    if info.get("loose_clothing") is True:
        warnings.append("loose clothing detected: joint accuracy may degrade (prefer tight clothing)")
    return {"ok": not errors, "errors": errors, "warnings": warnings}


def trim_sequence(items, start_frame=None, end_frame=None):
    """Slice a frame sequence to the strike window [start_frame, end_frame)."""
    total = len(items)
    if total == 0:
        raise ValueError("empty frame sequence")
    start = 0 if start_frame is None else int(start_frame)
    end = total if end_frame is None else int(end_frame)
    if start < 0 or end > total or start >= end:
        raise ValueError(f"invalid trim window [{start}, {end}) for {total} frames")
    return list(items[start:end]), start


def _remap_point(pt, mode):
    x, y, z = pt
    if mode == "identity":
        return [x, y, z]
    if mode == "y_up_to_z_up":
        return [x, -z, y]
    if mode == "flip_z":
        return [x, y, -z]
    if mode == "swap_xz":
        return [z, y, x]
    if mode == "swap_yz":
        return [x, z, y]
    raise ValueError(f"unknown axis remap {mode!r}; expected one of {AXIS_REMAPS}")


def apply_axis_remap(joints_frames, mode="identity"):
    """Apply an explicit axis remap to a list of {bone: [head, tail]} frames."""
    if mode not in AXIS_REMAPS:
        raise ValueError(f"unknown axis remap {mode!r}; expected one of {AXIS_REMAPS}")
    if mode == "identity":
        return joints_frames
    out = []
    for frame in joints_frames:
        out.append({bone: [_remap_point(h, mode), _remap_point(t, mode)] for bone, (h, t) in frame.items()})
    return out


def check_axes(joints_frames):
    """Inspect hips->head up vector before blaming capture for sideways/upside-down results."""
    if not joints_frames:
        return {"ok": False, "orientation": "empty", "up_axis": None, "suggested_remap": None}
    sample = joints_frames[0]
    if "hips" not in sample or "head" not in sample:
        return {"ok": False, "orientation": "missing_hips_or_head", "up_axis": None, "suggested_remap": None}
    hips, head = sample["hips"][0], sample["head"][0]
    vec = [head[i] - hips[i] for i in range(3)]
    mags = [abs(c) for c in vec]
    axis = mags.index(max(mags))
    sign = 1 if vec[axis] >= 0 else -1
    if axis == 2 and sign > 0:
        return {"ok": True, "orientation": "upright_z", "up_axis": "+z", "suggested_remap": "identity"}
    if axis == 2 and sign < 0:
        return {"ok": False, "orientation": "upside_down", "up_axis": "-z", "suggested_remap": "flip_z"}
    if axis == 1:
        label = "+y" if sign > 0 else "-y"
        return {"ok": False, "orientation": "sideways_y_up", "up_axis": label, "suggested_remap": "y_up_to_z_up"}
    label = "+x" if sign > 0 else "-x"
    return {"ok": False, "orientation": "sideways_x", "up_axis": label, "suggested_remap": "swap_xz"}
