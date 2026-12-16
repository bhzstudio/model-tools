"""Painterly splat simplification for unit albedo + normal pairs (Silvermoon art direction).

Turns photoreal TRELLIS texture clutter into bold flat brush facets. Silhouettes stay sharp.
Port of the alpha-weighted 4-quadrant Kuwahara from silvermoon/tools/art_pipeline/silver_art/painterly.py
(summed-area tables, pure NumPy). Python 3.9 compatible.

Public API:
  kuwahara_rgba(rgb, alpha, r=3)                       -> float32 (h, w, 3)
  simplify_albedo_normal(albedo_pil, normal_pil, target_px=None, kuwahara_r=3, palette_boost=True)
                                                        -> (float32 RGBA albedo, float32 RGBA normal)
  simplify_pil_pair(albedo_pil, normal_pil, **same_kwargs) -> (PIL RGBA albedo, PIL RGBA normal)
"""

import numpy as np
from PIL import Image

LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float64)
SAT_BOOST = 1.14
POSTER_STEPS = 9          # 10 tonal levels: 0, 1/9, ..., 1
POSTER_BLEND = 0.28
CUTOUT = 0.44
FLAT_NORMAL = np.array([0.0, 0.0, 1.0])


def _sat(arr):
    """Summed-area table with a leading zero row/col so any box sum is four lookups."""
    out = np.zeros((arr.shape[0] + 1, arr.shape[1] + 1) + arr.shape[2:], dtype=np.float64)
    out[1:, 1:] = np.cumsum(np.cumsum(arr, axis=0), axis=1)
    return out


def _features(rgb, alpha):
    """Alpha-weighted per-pixel features: rgb, luma, luma^2, alpha (last channel = total weight)."""
    lum = rgb @ LUMA
    return np.concatenate(
        [rgb * alpha[..., None], (lum * alpha)[..., None], (lum * lum * alpha)[..., None], alpha[..., None]],
        axis=-1,
    ).astype(np.float64)


def _quadrant_window(sat, dy, dx, h, w, span):
    """Sum over the span x span window for each output pixel, offset by (dy, dx) in padded space."""
    return (
        sat[dy + span: dy + span + h, dx + span: dx + span + w]
        - sat[dy: dy + h, dx + span: dx + span + w]
        - sat[dy + span: dy + span + h, dx: dx + w]
        + sat[dy: dy + h, dx: dx + w]
    )


def _quadrant_stats(sat, dy, dx, h, w, span):
    """Weighted mean colour, luma variance and validity of one Kuwahara quadrant."""
    s = _quadrant_window(sat, dy, dx, h, w, span)
    inv = 1.0 / np.maximum(s[..., 5], 1e-5)
    mean_l = s[..., 3] * inv
    var = np.maximum(s[..., 4] * inv - mean_l * mean_l, 0.0)
    return var, s[..., :3] * inv[..., None], s[..., 5] > 0.25


def kuwahara_rgba(rgb, alpha, r=3):
    """Alpha-weighted 4-quadrant Kuwahara: each pixel takes the mean of its least-varying quadrant."""
    rgb = np.asarray(rgb, dtype=np.float64)[..., :3]
    alpha = np.asarray(alpha, dtype=np.float64)
    h, w = alpha.shape
    r = int(r)
    padded = np.pad(_features(rgb, alpha), ((r, r), (r, r), (0, 0)), mode="edge")
    sat = _sat(padded)
    best_var = np.full((h, w), np.inf)
    best = rgb.copy()
    for dy, dx in ((0, 0), (0, r), (r, 0), (r, r)):
        var, mean, valid = _quadrant_stats(sat, dy, dx, h, w, r + 1)
        take = valid & (var < best_var)
        best_var = np.where(take, var, best_var)
        best = np.where(take[..., None], mean, best)
    return np.clip(best, 0.0, 1.0).astype(np.float32)


def _boost_and_posterize(rgb):
    """Gentle chroma lift around luma, then a light blend toward 10 tonal steps (flat blocks, no banding)."""
    lum = (rgb @ LUMA)[..., None]
    chroma = np.clip(lum + (rgb - lum) * SAT_BOOST, 0.0, 1.0)
    steps = np.round(chroma * POSTER_STEPS) / POSTER_STEPS
    return np.clip(chroma * (1.0 - POSTER_BLEND) + steps * POSTER_BLEND, 0.0, 1.0)


def _renorm_encoded(enc):
    """Decode [0,1] -> unit vectors, renormalise (zero vectors fall back to flat +Z), re-encode."""
    n = enc.astype(np.float64) * 2.0 - 1.0
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    n = np.where(norm > 1e-5, n / np.maximum(norm, 1e-5), FLAT_NORMAL)
    return (n * 0.5 + 0.5).astype(np.float32)


def _resize_u8(arr, new_w, new_h):
    """BOX-resample a float (h, w, c) array in [0, 1] (c <= 4) via 8-bit PIL, returned as float."""
    u8 = np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)
    mode = "RGBA" if u8.shape[-1] == 4 else "RGB"
    out = Image.fromarray(u8, mode).resize((new_w, new_h), Image.Resampling.BOX)
    return np.asarray(out, dtype=np.float32) / 255.0


def _box_premult(rgb, alpha, target_h):
    """Alpha-premultiplied BOX downscale: transparent neighbours never bleed colour into the edge."""
    h, w = alpha.shape
    new_w = max(1, round(w * target_h / h))
    prem = np.concatenate([rgb * alpha[..., None], alpha[..., None]], axis=-1)
    small = _resize_u8(prem, new_w, target_h)
    a_s = small[..., 3]
    rgb_s = small[..., :3] / np.maximum(a_s[..., None], 1e-5)
    return np.clip(rgb_s, 0.0, 1.0), a_s


def _to_rgba_float(img):
    return np.asarray(img.convert("RGBA"), dtype=np.float32) / 255.0


def _downscale_pair(alb, nrm, target_px):
    """BOX-downscale albedo and normal to target height, renormalise normals, then one crisp alpha cutout."""
    rgb, a_s = _box_premult(alb[..., :3], alb[..., 3], target_px)
    n_rgb, _ = _box_premult(nrm[..., :3], alb[..., 3], target_px)
    n_rgb = _renorm_encoded(n_rgb)
    mask = (a_s > CUTOUT).astype(np.float32)
    return (
        np.concatenate([rgb, mask[..., None]], axis=-1),
        np.concatenate([n_rgb, mask[..., None]], axis=-1),
    )


def simplify_albedo_normal(albedo_pil, normal_pil, target_px=None, kuwahara_r=3, palette_boost=True):
    """Painterly-simplify an albedo/normal pair. Returns float32 RGBA (albedo, normal) arrays in [0, 1]."""
    alb = _to_rgba_float(albedo_pil)
    nrm = _to_rgba_float(normal_pil)
    alpha = alb[..., 3]
    rgb = kuwahara_rgba(alb[..., :3], alpha, kuwahara_r)
    if palette_boost:
        rgb = _boost_and_posterize(rgb)
    n_rgb = _renorm_encoded(kuwahara_rgba(nrm[..., :3], alpha, max(2, int(kuwahara_r) - 1)))
    out_alb = np.concatenate([rgb, alpha[..., None]], axis=-1)
    out_nrm = np.concatenate([n_rgb, alpha[..., None]], axis=-1)
    if target_px is not None and target_px != alpha.shape[0]:
        out_alb, out_nrm = _downscale_pair(out_alb, out_nrm, int(target_px))
    return out_alb.astype(np.float32), out_nrm.astype(np.float32)


def _to_pil(arr):
    return Image.fromarray(np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGBA")


def simplify_pil_pair(albedo_pil, normal_pil, **kwargs):
    """Same as simplify_albedo_normal but returns PIL RGBA images (for atlas packing)."""
    alb, nrm = simplify_albedo_normal(albedo_pil, normal_pil, **kwargs)
    return _to_pil(alb), _to_pil(nrm)
