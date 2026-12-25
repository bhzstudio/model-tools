#!/usr/bin/env python3
"""Procedural grayscale stroke tiles for building materials (issue #11).

Separates hue (flat material palette) from value (seamless grayscale tile in [0, 1]
with mean 0.5 +/- 0.02 and R=G=B). Units keep A3 flat palettes; this tool is for
buildings and scenery only.

Caminho A (default): bake `base_color * tile` into the building atlas with neutral
gray 0.5 -> multiplier 1.0, so the game engine needs no shader change.

Usage:
    python3 tools/blender/tile_textures.py --check
    python3 tools/blender/tile_textures.py --recipes tools/blender/tile_recipes.json --check
    python3 tools/blender/tile_textures.py --out <dir> [--race human] [--size 128]
"""

import argparse
import json
import math
import os
import pathlib
import random
import struct
import sys
import zlib

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import eye_fuse  # noqa: E402

DEFAULT_RECIPES = pathlib.Path(__file__).with_name("tile_recipes.json")
PATTERNS = ("bond", "rows", "strands", "plates", "weave", "scatter")
REQUIRED_FIELDS = ("pattern", "dir", "length", "density", "jitter", "contrast", "px_per_m", "seed")
MEAN_TARGET = 0.5
MEAN_TOL = 0.02
SEAM_MAX_DIFF = 1
OKLAB_MAX_DE = 0.02
MIN_SIZE = 16
MIN_STROKE_PX = 2
MAX_CONTRAST = 0.45
SAMPLE_HEX = "8E7458"


def clean_hex(value):
    """Normalize '#rrggbb' or 'rrggbb' to uppercase 6-digit hex; fail closed on bad input."""
    text = str(value).strip().lstrip("#").upper()
    if len(text) != 6 or any(ch not in "0123456789ABCDEF" for ch in text):
        raise ValueError(f"invalid hex color: {value!r}")
    return text


def rgb_to_hex(rgb):
    """Convert an (r, g, b) integer triple in 0..255 to uppercase 6-digit hex."""
    return "".join(f"{max(0, min(255, int(round(c)))):02X}" for c in rgb)


def hex_to_rgb(hexv):
    """Convert a 6-digit hex color to an (r, g, b) integer tuple."""
    h = clean_hex(hexv)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def oklab_delta_e(hex_a, hex_b):
    """OKLab Euclidean distance between two hex colors, reusing eye_fuse.oklab."""
    return eye_fuse.dist(eye_fuse.oklab(clean_hex(hex_a)), eye_fuse.oklab(clean_hex(hex_b)))


def triplanar_uv_scale(px_per_m, tile_size):
    """Repeats per meter for world-space box/triplanar projection."""
    if px_per_m <= 0 or tile_size <= 0:
        raise ValueError("px_per_m and tile_size must be positive")
    return float(px_per_m) / float(tile_size)


def load_recipes(path=DEFAULT_RECIPES):
    """Load and validate tile_recipes.json; fail closed on missing or invalid data."""
    p = pathlib.Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"recipes file not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    errors = validate_recipes(data)
    if errors:
        raise ValueError("; ".join(errors))
    return data


def _validate_one_recipe(name, recipe):
    errs = []
    if not isinstance(recipe, dict):
        return [f"{name}: recipe must be an object"]
    missing = [k for k in REQUIRED_FIELDS if k not in recipe]
    if missing:
        errs.append(f"{name}: missing fields {missing}")
    if recipe.get("pattern") not in PATTERNS:
        errs.append(f"{name}: unknown pattern {recipe.get('pattern')!r}")
    contrast = recipe.get("contrast", -1)
    if not isinstance(contrast, (int, float)) or not (0.0 < contrast <= MAX_CONTRAST):
        errs.append(f"{name}: contrast must be in (0, {MAX_CONTRAST}]")
    if not isinstance(recipe.get("px_per_m", 0), (int, float)) or recipe.get("px_per_m", 0) <= 0:
        errs.append(f"{name}: px_per_m must be > 0")
    return errs


def validate_recipes(data):
    """Return list of validation errors for a parsed tile recipes dict."""
    if not isinstance(data, dict):
        return ["recipes root must be an object"]
    families = data.get("families")
    if not isinstance(families, dict) or not families:
        return ["families must be a non-empty object"]
    errors = []
    for name, recipe in families.items():
        errors.extend(_validate_one_recipe(name, recipe))
    return errors


def resolve_family(material_name, recipes_data):
    """Match material name by longest prefix to a family name, or None (stays flat)."""
    low = str(material_name).strip().lower()
    best_family, best_len = None, 0
    for family, recipe in recipes_data.get("families", {}).items():
        for prefix in recipe.get("prefixes", ()):
            pref = prefix.lower()
            if low.startswith(pref) and len(pref) > best_len:
                best_family, best_len = family, len(pref)
    return best_family


def recipe_for(family, recipes_data, race=None):
    """Return effective recipe dict for family, applying race_strokes override if present."""
    families = recipes_data.get("families", {})
    if family not in families:
        raise KeyError(f"unknown tile family: {family!r}")
    merged = dict(families[family])
    if race:
        override = recipes_data.get("race_strokes", {}).get(race.lower(), {}).get(family, {})
        merged.update(override)
    return merged


# ---------------------------------------------------------------- toroidal drawing
def _add_px(buf, size, x, y, delta):
    ix = int(round(x)) % size
    iy = int(round(y)) % size
    buf[iy * size + ix] += delta


def _stroke_angle(base_dir, x, y, size, jitter, rng):
    if base_dir == "flow":
        ang = 0.65 * math.sin(2.0 * math.pi * y / size) + 0.35 * math.cos(2.0 * math.pi * x / size)
    else:
        ang = math.radians(float(base_dir))
    return ang + (rng.random() - 0.5) * jitter * 1.1


def _draw_stroke(buf, size, x0, y0, length, angle, delta, width=MIN_STROKE_PX):
    steps = max(2, int(round(length)))
    dx, dy = math.cos(angle), math.sin(angle)
    half = width // 2
    for s in range(steps):
        cx = x0 + dx * s
        cy = y0 + dy * s
        for w in range(-half, half + 1):
            _add_px(buf, size, cx - dy * w, cy + dx * w, delta)


def _draw_rect(buf, size, x0, y0, w, h, delta):
    for dy in range(int(h)):
        iy = (int(y0) + dy) % size
        row = iy * size
        for dx in range(int(w)):
            ix = (int(x0) + dx) % size
            buf[row + ix] += delta


# ---------------------------------------------------------------- pattern generators
def _pattern_bond(buf, size, r, rng):
    cols = max(2, int(round(size / max(8.0, float(r["length"])))))
    rows = max(2, int(round(math.sqrt(max(4, r["density"])))))
    bw = size / cols
    bh = size / rows
    mortar = max(MIN_STROKE_PX, int(round(min(bw, bh) * 0.1)))
    jitter = float(r["jitter"])
    for row in range(rows):
        offset = (0.5 * bw) if (row % 2) else 0.0
        for col in range(cols):
            jx = (rng.random() - 0.5) * jitter * bw * 0.25
            x0 = col * bw + offset + jx
            y0 = row * bh
            shade = (rng.random() - 0.5) * 0.18 * (0.4 + jitter)
            _draw_rect(buf, size, x0, y0, max(2, bw - mortar), max(2, bh - mortar), shade)
            _draw_rect(buf, size, x0, y0, max(2, bw), mortar, -0.22)
            _draw_rect(buf, size, x0, y0, mortar, max(2, bh), -0.22)


def _pattern_rows(buf, size, r, rng):
    rows = max(3, int(round(math.sqrt(max(4, r["density"])))))
    cols = max(3, int(round(size / max(8.0, float(r["length"])))))
    rh = size / rows
    cw = size / cols
    jitter = float(r["jitter"])
    for row in range(rows):
        shift = (0.5 * cw) if (row % 2) else 0.0
        for col in range(cols):
            x0 = col * cw + shift
            jy = (rng.random() - 0.5) * jitter * rh * 0.2
            y0 = row * rh + jy
            shade = (rng.random() - 0.5) * 0.16
            _draw_rect(buf, size, x0, y0, max(2, cw - 2), max(2, rh - 2), shade)
            _draw_rect(buf, size, x0, y0 + rh - MIN_STROKE_PX, cw, MIN_STROKE_PX, -0.24)
            _draw_rect(buf, size, x0, y0, cw, MIN_STROKE_PX, 0.08)


def _pattern_strands(buf, size, r, rng):
    count = max(12, int(round(r["density"])))
    base_len = max(MIN_STROKE_PX * 2, float(r["length"]) * size / 128.0)
    jitter = float(r["jitter"])
    for _ in range(count):
        x0 = rng.random() * size
        y0 = rng.random() * size
        ang = _stroke_angle(r["dir"], x0, y0, size, jitter, rng)
        length = base_len * (0.7 + 0.6 * rng.random())
        delta = (rng.random() - 0.5) * 0.18
        _draw_stroke(buf, size, x0, y0, length, ang, delta, width=MIN_STROKE_PX)


def _pattern_plates(buf, size, r, rng):
    grid = max(2, int(round(math.sqrt(max(4, r["density"])))))
    cell = size / grid
    seam = MIN_STROKE_PX
    jitter = float(r["jitter"])
    for gy in range(grid):
        for gx in range(grid):
            x0 = gx * cell + (rng.random() - 0.5) * jitter * cell * 0.15
            y0 = gy * cell + (rng.random() - 0.5) * jitter * cell * 0.15
            shade = (rng.random() - 0.5) * 0.16
            _draw_rect(buf, size, x0, y0, max(2, cell - seam), max(2, cell - seam), shade)
            _draw_rect(buf, size, x0, y0, cell, seam, -0.2)
            _draw_rect(buf, size, x0, y0, seam, cell, 0.09)


def _pattern_weave(buf, size, r, rng):
    pitch = max(MIN_STROKE_PX * 2, int(round(size / max(4.0, float(r["density"]) * 0.5))))
    jitter = float(r["jitter"])
    for y in range(0, size, pitch):
        row_idx = y // pitch
        for x in range(0, size, pitch):
            col_idx = x // pitch
            sign = 1.0 if ((row_idx + col_idx) % 2 == 0) else -1.0
            noise = (rng.random() - 0.5) * jitter * 0.15
            _draw_rect(buf, size, x, y, pitch, pitch, sign * 0.1 + noise)


def _pattern_scatter(buf, size, r, rng):
    count = max(20, int(round(r["density"])))
    base_len = max(MIN_STROKE_PX * 2, float(r["length"]) * size / 128.0)
    jitter = float(r["jitter"])
    for _ in range(count):
        x0 = rng.random() * size
        y0 = rng.random() * size
        ang = _stroke_angle(r["dir"], x0, y0, size, jitter, rng)
        length = base_len * (0.5 + rng.random())
        delta = (rng.random() - 0.5) * 0.22
        _draw_stroke(buf, size, x0, y0, length, ang, delta, width=MIN_STROKE_PX)


PATTERN_FUNCS = {
    "bond": _pattern_bond,
    "rows": _pattern_rows,
    "strands": _pattern_strands,
    "plates": _pattern_plates,
    "weave": _pattern_weave,
    "scatter": _pattern_scatter,
}


# ---------------------------------------------------------------- finalize & quantize
def _reconcile_seams(buf, size):
    """Ensure opposing tile borders match exactly before mean normalization."""
    for y in range(size):
        left = y * size
        right = left + size - 1
        avg = 0.5 * (buf[left] + buf[right])
        buf[left] = avg
        buf[right] = avg
    last_row = (size - 1) * size
    for x in range(size):
        avg = 0.5 * (buf[x] + buf[last_row + x])
        buf[x] = avg
        buf[last_row + x] = avg


def _normalize_buffer(buf, target=MEAN_TARGET, contrast=0.15):
    """Center buffer around target and scale peak deviation to <= contrast."""
    n = len(buf)
    mean = sum(buf) / n
    centered = [v - mean for v in buf]
    peak = max((abs(v) for v in centered), default=0.0)
    scale = (contrast / peak) if peak > 1e-9 else 0.0
    out = [min(1.0, max(0.0, target + v * scale)) for v in centered]
    # Re-center slightly if clamping shifted the mean
    drift = (sum(out) / n) - target
    if abs(drift) > 1e-4:
        out = [min(1.0, max(0.0, v - drift)) for v in out]
    return out


def generate_tile(recipe, size=128):
    """Generate deterministic grayscale tile levels (0..255, length size*size) from a recipe."""
    if size < MIN_SIZE:
        raise ValueError(f"tile size must be >= {MIN_SIZE}, got {size}")
    pattern = recipe.get("pattern")
    if pattern not in PATTERN_FUNCS:
        raise ValueError(f"unknown pattern: {pattern!r}")
    contrast = min(MAX_CONTRAST, max(0.01, float(recipe["contrast"])))
    rng = random.Random(int(recipe["seed"]))
    buf = [MEAN_TARGET] * (size * size)
    PATTERN_FUNCS[pattern](buf, size, recipe, rng)
    _reconcile_seams(buf, size)
    norm = _normalize_buffer(buf, target=MEAN_TARGET, contrast=contrast)
    return [max(0, min(255, int(round(v * 255.0)))) for v in norm]


def levels_to_rgb_bytes(levels):
    """Expand 8-bit grayscale levels to packed RGB bytes with R == G == B."""
    out = bytearray(len(levels) * 3)
    for i, lv in enumerate(levels):
        out[i * 3] = lv
        out[i * 3 + 1] = lv
        out[i * 3 + 2] = lv
    return bytes(out)


# ---------------------------------------------------------------- Caminho A bake
def multiply_tile_rgb(base_hex, levels):
    """Multiply flat base color by grayscale tile (neutral 0.5 -> 1.0 multiplier).

    Returns (rgb_bytes, mean_hex, delta_e_oklab).
    """
    if not levels:
        raise ValueError("tile levels cannot be empty")
    br, bg, bb = hex_to_rgb(base_hex)
    n = len(levels)
    out = bytearray(n * 3)
    sr = sg = sb = 0
    for i, lv in enumerate(levels):
        factor = (2.0 * lv) / 255.0
        r = max(0, min(255, int(round(br * factor))))
        g = max(0, min(255, int(round(bg * factor))))
        b = max(0, min(255, int(round(bb * factor))))
        out[i * 3] = r
        out[i * 3 + 1] = g
        out[i * 3 + 2] = b
        sr += r
        sg += g
        sb += b
    mean_hex = rgb_to_hex((sr / n, sg / n, sb / n))
    return bytes(out), mean_hex, oklab_delta_e(base_hex, mean_hex)


def bake_material_tile(base_hex, recipe, size=128):
    """Generate a recipe tile and bake it onto base_hex (Caminho A)."""
    levels = generate_tile(recipe, size=size)
    return multiply_tile_rgb(base_hex, levels)


def _blit_tile(atlas, atlas_w, tile_rgb, size, gx, gy):
    x0, y0 = gx * size, gy * size
    row_bytes = size * 3
    for y in range(size):
        src = y * row_bytes
        dst = ((y0 + y) * atlas_w + x0) * 3
        atlas[dst:dst + row_bytes] = tile_rgb[src:src + row_bytes]


def bake_atlas(materials, recipes_data, race=None, size=128):
    """Bake a dict of {mat_name: hex_color} into one RGB atlas (Caminho A).

    Matched materials receive color * tile; unmatched materials stay flat.
    Returns (atlas_w, atlas_h, rgb_bytes, manifest_list).
    """
    if not materials:
        raise ValueError("materials mapping cannot be empty")
    names = sorted(materials)
    cols = max(1, int(math.ceil(math.sqrt(len(names)))))
    rows = max(1, int(math.ceil(len(names) / cols)))
    atlas_w, atlas_h = cols * size, rows * size
    atlas = bytearray(atlas_w * atlas_h * 3)
    manifest = []
    for idx, name in enumerate(names):
        base_hex = clean_hex(materials[name])
        family = resolve_family(name, recipes_data)
        if family is None:
            rgb = bytes(hex_to_rgb(base_hex)) * (size * size)
            mean_hex, de = base_hex, 0.0
        else:
            recipe = recipe_for(family, recipes_data, race=race)
            rgb, mean_hex, de = bake_material_tile(base_hex, recipe, size=size)
        gx, gy = idx % cols, idx // cols
        _blit_tile(atlas, atlas_w, rgb, size, gx, gy)
        manifest.append({"material": name, "family": family, "base_hex": base_hex,
                         "mean_hex": mean_hex, "delta_e": round(de, 5), "cell": [gx, gy]})
    return atlas_w, atlas_h, bytes(atlas), manifest


# ---------------------------------------------------------------- PNG I/O (pure python)
def _png_chunk(tag, payload):
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def write_png_rgb(width, height, rgb_bytes):
    """Encode packed 8-bit RGB bytes as a standard PNG file (bytes)."""
    expected = width * height * 3
    if width <= 0 or height <= 0 or len(rgb_bytes) != expected:
        raise ValueError(f"bad RGB buffer size: expected {expected}, got {len(rgb_bytes)}")
    stride = width * 3
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        raw.extend(rgb_bytes[y * stride:(y + 1) * stride])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n"
            + _png_chunk(b"IHDR", ihdr)
            + _png_chunk(b"IDAT", zlib.compress(bytes(raw), 9))
            + _png_chunk(b"IEND", b""))


# ---------------------------------------------------------------- checks (fail closed)
def _check_seam_diffs(rgb_bytes, width, height):
    stride = width * 3
    lr = max(abs(rgb_bytes[y * stride] - rgb_bytes[y * stride + (width - 1) * 3])
             for y in range(height))
    tb = max(abs(rgb_bytes[x * 3] - rgb_bytes[(height - 1) * stride + x * 3])
             for x in range(width))
    return lr, tb


def check_tile(rgb_bytes, width, height, mean_target=MEAN_TARGET, mean_tol=MEAN_TOL,
               seam_max_diff=SEAM_MAX_DIFF):
    """Validate RGB tile buffer: non-empty, R=G=B, mean in range, seam diff <= tolerance."""
    if width <= 0 or height <= 0 or len(rgb_bytes) != width * height * 3:
        return [f"invalid buffer dimensions {width}x{height} ({len(rgb_bytes)} bytes)"]
    total = 0
    for i in range(0, len(rgb_bytes), 3):
        r, g, b = rgb_bytes[i], rgb_bytes[i + 1], rgb_bytes[i + 2]
        if not (r == g == b):
            return [f"pixel {i // 3} is not grayscale: ({r}, {g}, {b})"]
        total += r
    mean = (total / (width * height)) / 255.0
    errs = []
    if abs(mean - mean_target) > mean_tol:
        errs.append(f"mean {mean:.4f} outside {mean_target:.2f} +/- {mean_tol:.2f}")
    lr, tb = _check_seam_diffs(rgb_bytes, width, height)
    if lr > seam_max_diff:
        errs.append(f"left/right seam diff {lr} > {seam_max_diff}")
    if tb > seam_max_diff:
        errs.append(f"top/bottom seam diff {tb} > {seam_max_diff}")
    return errs


def _check_one_family(family, data, size, race, out_dir):
    recipe = recipe_for(family, data, race=race)
    levels_a = generate_tile(recipe, size=size)
    levels_b = generate_tile(recipe, size=size)
    rgb = levels_to_rgb_bytes(levels_a)
    errs = check_tile(rgb, size, size,
                      mean_target=float(data.get("mean_target", MEAN_TARGET)),
                      mean_tol=float(data.get("mean_tol", MEAN_TOL)),
                      seam_max_diff=int(data.get("seam_max_diff", SEAM_MAX_DIFF)))
    if levels_a != levels_b:
        errs.append("non-deterministic output for identical recipe and seed")
    _, mean_hex, de = multiply_tile_rgb(SAMPLE_HEX, levels_a)
    max_de = float(data.get("oklab_max_de", OKLAB_MAX_DE))
    if de > max_de:
        errs.append(f"OKLab delta E {de:.4f} > {max_de:.2f} (mean {mean_hex} vs {SAMPLE_HEX})")
    if out_dir is not None:
        png = write_png_rgb(size, size, rgb)
        (out_dir / f"{family}.png").write_bytes(png)
    return errs, de


def _parse_args(argv):
    p = argparse.ArgumentParser(description="Generate and check grayscale stroke tiles for buildings.")
    p.add_argument("--recipes", default=str(DEFAULT_RECIPES), help="Path to tile_recipes.json")
    p.add_argument("--race", default=None, help="Optional race key for race_strokes overrides")
    p.add_argument("--size", type=int, default=0, help="Tile size in px (default: recipes 'size')")
    p.add_argument("--out", default="", help="Output directory to write <family>.png tiles")
    p.add_argument("--check", action="store_true", help="Run all tile gates and exit non-zero on failure")
    return p.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    try:
        data = load_recipes(args.recipes)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    size = args.size or int(data.get("size", 128))
    out_dir = pathlib.Path(args.out) if args.out else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    failures = 0
    for family in sorted(data["families"]):
        errs, de = _check_one_family(family, data, size, args.race, out_dir)
        status = "PASS" if not errs else f"FAIL ({'; '.join(errs)})"
        print(f"{family:10s} {size}x{size} dE={de:.4f} {status}")
        failures += int(bool(errs))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
