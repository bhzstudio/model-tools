#!/usr/bin/env python3
"""3D .cube LUT generator, validator and applier with PQ (SMPTE ST 2084) encoding.

Workflow companion for d2z Act color grading (inspired by D2R / DaVinci Resolve GDC 2022):
- generate: builds an identity or graded 33^3 (WebGL 2) / 65^3 (desktop) .cube file.
- validate: fails closed on missing files, bad headers, wrong size or truncated tables.
- apply: trilinearly applies a .cube LUT to a PNG image and optionally reports mean OKLab dE.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "blender"))
import eye_fuse  # noqa: E402

# SMPTE ST 2084 (PQ) constants
_M1 = 2610.0 / 16384.0
_M2 = (2523.0 / 4096.0) * 128.0
_C1 = 3424.0 / 4096.0
_C2 = (2413.0 / 4096.0) * 32.0
_C3 = (2392.0 / 4096.0) * 32.0


def pq_encode(lin, peak_nits=10000.0):
    """Map linear scene luminance (normalized so 1.0 = peak_nits) to PQ [0, 1]."""
    y = np.clip(np.asarray(lin, dtype=np.float64) * (peak_nits / 10000.0), 0.0, 1.0)
    ym = np.power(y, _M1)
    return np.power((_C1 + _C2 * ym) / (1.0 + _C3 * ym), _M2)


def pq_decode(pq, peak_nits=10000.0):
    """Inverse SMPTE ST 2084: map PQ [0, 1] back to normalized linear luminance."""
    e = np.power(np.clip(np.asarray(pq, dtype=np.float64), 0.0, 1.0), 1.0 / _M2)
    num = np.maximum(e - _C1, 0.0)
    den = np.maximum(_C2 - _C3 * e, 1e-12)
    return np.power(num / den, 1.0 / _M1) * (10000.0 / peak_nits)


def filmic_tonemap(x):
    """Nearly linear shoulder tonemap (inspired by D2R / CoD curve) for HDR >= 0."""
    v = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    return np.clip((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14), 0.0, 1.0)


def _grade(rgb, exposure=0.0, contrast=1.0, sat=1.0, shadow_tint=(0.0, 0.0, 0.0), high_tint=(0.0, 0.0, 0.0)):
    out = rgb * (2.0 ** exposure)
    out = (out - 0.5) * contrast + 0.5
    luma = 0.2126 * out[..., 0:1] + 0.7152 * out[..., 1:2] + 0.0722 * out[..., 2:3]
    out = luma + (out - luma) * sat
    w_sh = np.clip(1.0 - luma, 0.0, 1.0)
    w_hi = np.clip(luma, 0.0, 1.0)
    out = out + w_sh * np.asarray(shadow_tint) + w_hi * np.asarray(high_tint)
    return np.clip(out, 0.0, 1.0)


def build_lut(size=33, pq=False, **grade_kw):
    """Return a (size, size, size, 3) float32 LUT indexed [b, g, r]."""
    if size < 2 or size > 129:
        raise ValueError(f"LUT size must be in 2..129, got {size}")
    axis = np.linspace(0.0, 1.0, size, dtype=np.float64)
    b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")
    grid = np.stack([r, g, b], axis=-1)
    if pq:
        lin = pq_decode(grid)
        graded = pq_encode(_grade(lin, **grade_kw))
    else:
        graded = _grade(grid, **grade_kw)
    return np.clip(graded, 0.0, 1.0).astype(np.float32)


def write_cube(lut, path, title="d2z_lut"):
    """Write a (N, N, N, 3) LUT to standard .cube format (red fastest)."""
    size = lut.shape[0]
    lines = [f'TITLE "{title}"', f"LUT_3D_SIZE {size}", "DOMAIN_MIN 0.0 0.0 0.0", "DOMAIN_MAX 1.0 1.0 1.0"]
    flat = lut.reshape(-1, 3)
    lines.extend(f"{row[0]:.6f} {row[1]:.6f} {row[2]:.6f}" for row in flat)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_header_line(line, state):
    parts = line.split()
    key = parts[0]
    if key == "LUT_3D_SIZE":
        if len(parts) != 2:
            raise ValueError("bad LUT_3D_SIZE line")
        state["size"] = int(parts[1])
    elif key in ("DOMAIN_MIN", "DOMAIN_MAX"):
        if len(parts) != 4:
            raise ValueError(f"bad {key} line")
        vals = tuple(float(x) for x in parts[1:])
        state[key.lower()] = vals
    elif key == "TITLE":
        return
    else:
        state["rows"].append(tuple(float(x) for x in parts))


def parse_cube(path):
    """Parse and strictly validate a .cube file. Raises ValueError on any defect."""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"missing file: {p}")
    state = {"size": None, "rows": [], "domain_min": (0.0, 0.0, 0.0), "domain_max": (1.0, 1.0, 1.0)}
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        _parse_header_line(line, state)
    size = state["size"]
    if size is None or size < 2:
        raise ValueError("missing or invalid LUT_3D_SIZE")
    expected = size ** 3
    if len(state["rows"]) != expected:
        raise ValueError(f"expected {expected} rows for size {size}, got {len(state['rows'])}")
    if any(len(r) != 3 for r in state["rows"]):
        raise ValueError("each LUT row must have exactly 3 floats")
    arr = np.asarray(state["rows"], dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise ValueError("LUT contains NaN or Inf")
    return arr.reshape(size, size, size, 3)


def apply_lut(img_rgb, lut):
    """Trilinearly apply a (N, N, N, 3) [b, g, r] LUT to an (H, W, 3) float image in [0, 1]."""
    n = lut.shape[0]
    src = np.clip(np.asarray(img_rgb, dtype=np.float64), 0.0, 1.0) * (n - 1)
    i0 = np.floor(src).astype(np.int32)
    i1 = np.minimum(i0 + 1, n - 1)
    f = src - i0
    r0, g0, b0 = i0[..., 0], i0[..., 1], i0[..., 2]
    r1, g1, b1 = i1[..., 0], i1[..., 1], i1[..., 2]
    fr, fg, fb = f[..., 0:1], f[..., 1:2], f[..., 2:3]
    c000, c100 = lut[b0, g0, r0], lut[b0, g0, r1]
    c010, c110 = lut[b0, g1, r0], lut[b0, g1, r1]
    c001, c101 = lut[b1, g0, r0], lut[b1, g0, r1]
    c011, c111 = lut[b1, g1, r0], lut[b1, g1, r1]
    c00 = c000 * (1.0 - fr) + c100 * fr
    c10 = c010 * (1.0 - fr) + c110 * fr
    c01 = c001 * (1.0 - fr) + c101 * fr
    c11 = c011 * (1.0 - fr) + c111 * fr
    c0 = c00 * (1.0 - fg) + c10 * fg
    c1 = c01 * (1.0 - fg) + c11 * fg
    return np.clip(c0 * (1.0 - fb) + c1 * fb, 0.0, 1.0)


def mean_oklab_de(a_rgb, b_rgb):
    """Mean OKLab distance between two (H, W, 3) float RGB images in [0, 1]."""
    pa = np.clip(np.round(a_rgb * 255.0), 0, 255).astype(np.uint8).reshape(-1, 3)
    pb = np.clip(np.round(b_rgb * 255.0), 0, 255).astype(np.uint8).reshape(-1, 3)
    if pa.shape != pb.shape or len(pa) == 0:
        raise ValueError("images must have identical non-empty shape")
    total = 0.0
    for ca, cb in zip(pa, pb):
        ha = f"{int(ca[0]):02x}{int(ca[1]):02x}{int(ca[2]):02x}"
        hb = f"{int(cb[0]):02x}{int(cb[1]):02x}{int(cb[2]):02x}"
        total += eye_fuse.dist(eye_fuse.oklab(ha), eye_fuse.oklab(hb))
    return total / len(pa)


def _cmd_generate(args):
    lut = build_lut(size=args.size, pq=args.pq, exposure=args.exposure, contrast=args.contrast, sat=args.sat)
    write_cube(lut, args.out, title=args.title)
    print(f"lut_cube: wrote {args.out} ({args.size}^3, pq={args.pq})")
    return 0


def _cmd_validate(args):
    lut = parse_cube(args.path)
    print(f"lut_cube: PASS {args.path} ({lut.shape[0]}^3)")
    return 0


def _cmd_apply(args):
    lut = parse_cube(args.lut)
    src = np.asarray(Image.open(args.input).convert("RGB"), dtype=np.float64) / 255.0
    out = apply_lut(src, lut)
    if args.out:
        Image.fromarray(np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)).save(args.out)
    de = mean_oklab_de(src, out)
    print(f"lut_cube: applied {args.lut} mean_oklab_de={de:.6f}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--size", type=int, default=33)
    gen.add_argument("--pq", action="store_true")
    gen.add_argument("--exposure", type=float, default=0.0)
    gen.add_argument("--contrast", type=float, default=1.0)
    gen.add_argument("--sat", type=float, default=1.0)
    gen.add_argument("--title", default="d2z_lut")
    gen.add_argument("--out", required=True)
    val = sub.add_parser("validate")
    val.add_argument("path")
    app = sub.add_parser("apply")
    app.add_argument("lut")
    app.add_argument("input")
    app.add_argument("--out")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "generate":
            return _cmd_generate(args)
        if args.cmd == "validate":
            return _cmd_validate(args)
        return _cmd_apply(args)
    except (ValueError, OSError) as exc:
        print(f"lut_cube: FAIL {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
