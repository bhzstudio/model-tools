"""Exporta uma unidade para o formato de sprite sheet do Silvermoon (albedo + normal + height).

Uso:
  python scripts/export_silvermoon_sheet.py --mesh <glb> --skel <fbx> --unit <name> --outdir <dir> \
      [--clips idle,walk,run,attack,die] [--px 164]

Renderiza 8 direções isométricas (0..315 graus, passo 45) por clipe via scripts/unirig_walk.py
(somente leitura, BAKE_PASSES=1) e empacota 3 atlas do mesmo tamanho:
  <outdir>/<unit>.png            albedo
  <outdir>/<unit>.normal.png     normal de câmera (irmão exigido por src/render/atlas.zig)
  <outdir>/<unit>.height.png     altura (irmão exigido por src/render/atlas.zig)
  <outdir>/<unit>_manifest_entry.json   entrada do manifest.json

Grade: coluna = frame, linha = indice_do_clipe*8 + direcao. Cada célula é px x px.
Alpha dos três atlas vem do albedo, então as máscaras coincidem.
Âncora: centro horizontal e mediana da linha dos pés (base do alpha dos frames).
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile

from PIL import Image

from painterly_splat import simplify_pil_pair

ROOT =os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLENDER = os.environ.get("BLENDER_BIN", "/opt/homebrew/bin/blender")
UNIRIG_WALK = os.path.join(ROOT, "scripts", "unirig_walk.py")
UNIRIG_QUAD = os.path.join(ROOT, "scripts", "unirig_quadruped.py")
# Exato para src/render/atlas.zig (direction = round(atan2(y,x)/(pi/4)) mod 8) + bake.py (dir 0 = +X East = down-right)
YAWS = (315, 0, 45, 90, 135, 180, 225, 270)
CLIP_FRAMES = {"idle": 8, "walk": 8, "run": 8, "attack": 6, "attack_1h": 6, "die": 6,
               "chop": 6, "mine": 6, "dig": 6, "build": 6, "pick_up": 6, "flinch": 4, "carry": 8, "work": 6, "down": 6}
CLIP_FPS = {"idle": 6, "walk": 12, "run": 16, "attack": 14, "attack_1h": 14, "die": 8,
            "chop": 12, "mine": 12, "dig": 12, "build": 12, "pick_up": 10, "flinch": 12, "carry": 12, "work": 10, "down": 4}
DEFAULT_CLIPS = "idle,walk,run,attack,die"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mesh", required=True, help="GLB da malha")
    ap.add_argument("--skel", required=True, help="FBX com esqueleto UniRig")
    ap.add_argument("--unit", required=True, help="nome da unidade (id e nome dos arquivos)")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--clips", default=DEFAULT_CLIPS)
    ap.add_argument("--px", type=int, default=164, help="lado de cada célula em px")
    ap.add_argument("--quadruped", action="store_true", help="usa unirig_quadruped.py")
    ap.add_argument("--game-h", default=None, help="altura de jogo em metros (quadruped padrão 1.1; humanoid padrão 1.8)")
    ap.add_argument("--fur-preset", default=None, help="FUR_PRESET do hybrid_fur_graft (ex.: wolf, beast, cloak)")
    ap.add_argument("--archetype", default=None, choices=("", "biped", "werewolf", "pillar", "floating", "gargoyle"),
                    help="ARCHETYPE_MODE (só humanoid)")
    ap.add_argument("--ortho-scale", default=None, help="ORTHO_WORLD_SCALE: escala ortho fixa para escala relativa real")
    ap.add_argument("--no-painterly", dest="painterly", action="store_false",
                    help="desliga a simplificação painterly/splat (ligada por padrão)")
    ap.set_defaults(painterly=True)
    args = ap.parse_args()
    args.clips = [c.strip() for c in args.clips.split(",") if c.strip()]
    bad = [c for c in args.clips if c not in CLIP_FRAMES]
    if not args.clips or bad:
        ap.error(f"clipes invalidos {bad or args.clips}; use {','.join(CLIP_FRAMES)}")
    return args


def render_dir(args, clip, yaw, workdir):
    """Roda unirig_walk.py ou unirig_quadruped.py para um clipe e uma direção; devolve workdir."""
    env = os.environ.copy()
    env["BAKE_PASSES"] = "1"
    for var, val in (("FUR_PRESET", args.fur_preset), ("ARCHETYPE_MODE", args.archetype),
                     ("ORTHO_WORLD_SCALE", args.ortho_scale), ("GAME_H_OVERRIDE", args.game_h)):
        if val is not None:
            env[var] = str(val)
    if args.quadruped:
        game_h = args.game_h if args.game_h is not None else "1.1"  # quadruped lê altura por argv
        cmd = [
            BLENDER, "-b", "--python-exit-code", "1", "-P", UNIRIG_QUAD, "--",
            args.mesh, args.skel, workdir, args.unit, str(CLIP_FRAMES[clip]), str(args.px), str(yaw), str(game_h), clip,
        ]
    else:
        cmd = [
            BLENDER, "-b", "--python-exit-code", "1", "-P", UNIRIG_WALK, "--",
            args.mesh, args.skel, workdir, args.unit, str(CLIP_FRAMES[clip]), str(args.px), str(yaw), "-", clip,
        ]
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    if proc.returncode != 0:
        raise RuntimeError(f"blender falhou ({clip} yaw={yaw}) exit={proc.returncode}: {proc.stdout[-400:]}{proc.stderr[-400:]}")
    return workdir


def load_frame(path, px):
    im = Image.open(path).convert("RGBA")
    if im.size != (px, px):
        raise RuntimeError(f"{path}: tamanho {im.size}, esperado {(px, px)}")
    return im


def with_albedo_alpha(rgb_frame, albedo_frame):
    """Cor do passe (normal/altura) com alpha do albedo: mesma máscara nos três atlas."""
    out = rgb_frame.convert("RGB").convert("RGBA")
    out.putalpha(albedo_frame.getchannel("A"))
    return out


def collect(args, clip_index, clip, workdir, bucket):
    n = CLIP_FRAMES[clip]
    for di, yaw in enumerate(YAWS):
        wd = render_dir(args, clip, yaw, os.path.join(workdir, f"{clip}_{yaw}"))
        row = clip_index * 8 + di
        for f in range(n):
            alb = load_frame(os.path.join(wd, f"{args.unit}_f{f:02d}.png"), args.px)
            nrm = with_albedo_alpha(load_frame(os.path.join(wd, f"{args.unit}_normal_f{f:02d}.png"), args.px), alb)
            hgt = load_frame(os.path.join(wd, f"{args.unit}_height_f{f:02d}.png"), args.px)
            if args.painterly:
                alb, nrm = simplify_pil_pair(alb, nrm, kuwahara_r=3 if args.px >= 220 else 2)
            bucket[("albedo", row, f)] = alb
            bucket[("normal", row, f)] = nrm
            bucket[("height", row, f)] = with_albedo_alpha(hgt, alb)
        print(f"[export] {clip} yaw={yaw} ok", flush=True)


def pack(bucket, kind, cols, rows, px):
    sheet = Image.new("RGBA", (cols * px, rows * px), (0, 0, 0, 0))
    for (k, row, f), im in bucket.items():
        if k == kind:
            sheet.paste(im, (f * px, row * px))
    return sheet


def ground_row(bucket, px):
    bottoms = []
    for (k, _row, _f), im in bucket.items():
        if k == "albedo":
            bbox = im.getchannel("A").getbbox()
            if bbox:
                bottoms.append(bbox[3])
    return int(statistics.median(bottoms)) if bottoms else px - 1


def manifest_entry(args, clips, ground_y):
    px = args.px
    return {
        "id": args.unit,
        "file": f"{args.unit}.png",
        "cell": [px, px],
        "anchor": [px // 2, ground_y],
        "density": 1,
        "height": True,
        "clips": [
            {"name": c, "row": i * 8, "dirs": 8, "frames": CLIP_FRAMES[c], "fps": CLIP_FPS[c]}
            for i, c in enumerate(clips)
        ],
    }


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    bucket = {}
    with tempfile.TemporaryDirectory() as workdir:
        for ci, clip in enumerate(args.clips):
            collect(args, ci, clip, workdir, bucket)

    cols = max(CLIP_FRAMES[c] for c in args.clips)
    rows = 8 * len(args.clips)
    sizes = {}
    for kind, name in (("albedo", f"{args.unit}.png"), ("normal", f"{args.unit}.normal.png"), ("height", f"{args.unit}.height.png")):
        sheet = pack(bucket, kind, cols, rows, args.px)
        path = os.path.join(args.outdir, name)
        sheet.save(path)
        sizes[name] = sheet.size
        print(f"[export] wrote {path} {sheet.size[0]}x{sheet.size[1]}", flush=True)

    if len(set(sizes.values())) != 1:
        print(f"[export] FAIL size mismatch {sizes}", file=sys.stderr)
        sys.exit(1)

    entry = manifest_entry(args, args.clips, ground_row(bucket, args.px))
    man_path = os.path.join(args.outdir, f"{args.unit}_manifest_entry.json")
    with open(man_path, "w", encoding="utf-8") as fh:
        json.dump(entry, fh, indent=2)
    print(f"[export] wrote {man_path}", flush=True)
    print("EXPORT_DONE", json.dumps(sizes), flush=True)


if __name__ == "__main__":
    main()
