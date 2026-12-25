#!/usr/bin/env python3
"""70/30 fidelity gate (D2R GDC 2022 art philosophy): keep >= 70% faithful silhouette/footprint/palette
and <= 30% detail/variation budget relative to a reference.

Pure Python (no Blender). Fails closed on missing, empty or malformed inputs.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eye_fuse  # noqa: E402

MIN_IOU = 0.70
MAX_DETAIL = 0.30
PALETTE_TOL = 0.08


def load_mask(path):
    """Load a binary mask from a PNG image (alpha if present, else luminance > 0)."""
    p = Path(path)
    if not p.is_file() or p.stat().st_size == 0:
        raise ValueError(f"missing or empty mask: {p}")
    img = Image.open(p)
    arr = np.asarray(img.convert("RGBA"))
    if np.any(arr[..., 3] < 255):
        mask = arr[..., 3] > 127
    else:
        mask = (arr[..., 0] > 0) | (arr[..., 1] > 0) | (arr[..., 2] > 0)
    if not np.any(mask):
        raise ValueError(f"mask is empty (no foreground pixels): {p}")
    return mask


def mask_iou(ref_mask, cand_mask):
    if ref_mask.shape != cand_mask.shape:
        raise ValueError(f"mask shape mismatch: {ref_mask.shape} vs {cand_mask.shape}")
    inter = int(np.logical_and(ref_mask, cand_mask).sum())
    union = int(np.logical_or(ref_mask, cand_mask).sum())
    if union == 0:
        raise ValueError("union of masks is empty")
    return inter / union


def _extract_palette(img_path, max_colors=64):
    p = Path(img_path)
    if not p.is_file() or p.stat().st_size == 0:
        raise ValueError(f"missing or empty image: {p}")
    rgba = np.asarray(Image.open(p).convert("RGBA"))
    fg = rgba[rgba[..., 3] > 127][:, :3]
    if len(fg) == 0:
        raise ValueError(f"image has no opaque pixels: {p}")
    uniq = np.unique(fg, axis=0)
    if len(uniq) > max_colors:
        idx = np.linspace(0, len(uniq) - 1, max_colors).astype(int)
        uniq = uniq[idx]
    return [eye_fuse.oklab(f"{int(c[0]):02x}{int(c[1]):02x}{int(c[2]):02x}") for c in uniq], fg


def palette_match(ref_img_path, cand_img_path, tol=PALETTE_TOL):
    """Fraction of candidate foreground pixels within OKLab `tol` of the reference palette."""
    ref_labs, _ = _extract_palette(ref_img_path)
    _, cand_fg = _extract_palette(cand_img_path, max_colors=4096)
    hits = 0
    for c in cand_fg:
        lab = eye_fuse.oklab(f"{int(c[0]):02x}{int(c[1]):02x}{int(c[2]):02x}")
        if min(eye_fuse.dist(lab, rl) for rl in ref_labs) <= tol:
            hits += 1
    return hits / len(cand_fg)


def evaluate(ref_sil, cand_sil, ref_foot=None, cand_foot=None, ref_img=None, cand_img=None,
             min_iou=MIN_IOU, max_detail=MAX_DETAIL, palette_tol=PALETTE_TOL):
    sil_iou = mask_iou(load_mask(ref_sil), load_mask(cand_sil))
    detail = 1.0 - sil_iou
    failures = []
    if sil_iou < min_iou:
        failures.append(f"silhouette_iou {sil_iou:.3f} < {min_iou:.2f}")
    if detail > max_detail + 1e-9:
        failures.append(f"detail_budget {detail:.3f} > {max_detail:.2f}")
    report = {"silhouette_iou": round(sil_iou, 6), "detail_budget": round(detail, 6)}
    if ref_foot or cand_foot:
        if not (ref_foot and cand_foot):
            raise ValueError("provide both --ref-footprint and --cand-footprint")
        fiou = mask_iou(load_mask(ref_foot), load_mask(cand_foot))
        report["footprint_iou"] = round(fiou, 6)
        if fiou < min_iou:
            failures.append(f"footprint_iou {fiou:.3f} < {min_iou:.2f}")
    if ref_img or cand_img:
        if not (ref_img and cand_img):
            raise ValueError("provide both --ref-image and --cand-image")
        pm = palette_match(ref_img, cand_img, tol=palette_tol)
        report["palette_match"] = round(pm, 6)
        if pm < min_iou:
            failures.append(f"palette_match {pm:.3f} < {min_iou:.2f}")
    report["ok"] = len(failures) == 0
    report["failures"] = failures
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ref_silhouette")
    ap.add_argument("cand_silhouette")
    ap.add_argument("--ref-footprint")
    ap.add_argument("--cand-footprint")
    ap.add_argument("--ref-image")
    ap.add_argument("--cand-image")
    ap.add_argument("--min-iou", type=float, default=MIN_IOU)
    ap.add_argument("--max-detail", type=float, default=MAX_DETAIL)
    ap.add_argument("--palette-tol", type=float, default=PALETTE_TOL)
    ap.add_argument("--json-out")
    args = ap.parse_args(argv)
    try:
        rep = evaluate(
            args.ref_silhouette, args.cand_silhouette,
            args.ref_footprint, args.cand_footprint,
            args.ref_image, args.cand_image,
            min_iou=args.min_iou, max_detail=args.max_detail, palette_tol=args.palette_tol,
        )
    except (ValueError, OSError) as exc:
        print(f"fidelity_7030: FAIL {exc}", file=sys.stderr)
        return 2
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    status = "PASS" if rep["ok"] else "FAIL"
    print(f"fidelity_7030: {status} silhouette_iou={rep['silhouette_iou']:.3f} detail_budget={rep['detail_budget']:.3f}")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
