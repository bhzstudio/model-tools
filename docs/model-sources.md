# Ready-made 3D sources (placeholders before generating)

The game runs on alpha placeholders (`.claude/rules/art-profile.md`). Before generating or hand-scripting a new
model, the agent searches these sources and **suggests** up to 3 matches. The user picks one or says "generate".
Nothing from here is downloaded into git: files go under `$CF_PAPER/datasets/<source>/`.

## Sources

| Source | License | What | Fit for Castle Fight | Search |
|---|---|---|---|---|
| [codepawl/pixel-atlas-glb](https://huggingface.co/datasets/codepawl/pixel-atlas-glb) | CC0 1.0 (credit welcome: Angais, Pixel Art Atlas; packed by CodePawl) | 6,194 low-poly props (median ~584 tris), 16x16 nearest texture, no outline seams, 1 unit wide on y = 0. Folders `engine/` (plain GLB), `objects/` (meshopt), `collision/` | **best fit**: weapons, shields, chests, barrels, torches, banners, projectiles, scenery props | `metadata.jsonl` (4 MB: `id`, `title`, `subject`, `caption`, `triangles`, `files.engine`) |
| [scenario-labs/3d-collection](https://huggingface.co/datasets/scenario-labs/3d-collection) | CC BY 4.0, **credit "Scenario"** | 1,342 AI-generated assets (1,271 GLB, also .blend, VOX, PLY, SPZ, FBX), ~39 GB, prompt per asset | characters, creatures, buildings as shape reference or placeholder; mixed styles, often high-poly and textured: must be reduced and flattened | Dataset Viewer search over `prompt` |
| [scenario-labs/3d-collection-hunyuan](https://huggingface.co/datasets/scenario-labs/3d-collection-hunyuan) | Tencent Hunyuan licenses, **gated** | 393 assets | not used until the user requests access through Hugging Face and accepts the license | n/a |

## Search (no download)

```bash
# pixel-atlas: match title/subject/caption
curl -sL https://huggingface.co/datasets/codepawl/pixel-atlas-glb/resolve/main/metadata.jsonl \
  | grep -i -E '"(title|subject|caption)":"[^"]*(sword|shield)' | head
# scenario 3d-collection: full-text search over the prompt
curl -s 'https://datasets-server.huggingface.co/search?dataset=scenario-labs/3d-collection&config=default&split=train&query=knight&length=10'
```

Thumbnails: pixel-atlas `thumbs/<id>.webp`; scenario `assets/<asset>/preview.jpg` (paths in the rows). Show them
when suggesting.

## Flow

1. Unit/building/prop needs a model -> search both sources with its name, role and race keywords.
2. Suggest up to 3: source, id, thumbnail, tris, license. Unattended: pick none, report the candidates.
3. User picks -> download that one file to `$CF_PAPER/datasets/<source>/`.
4. Convert to the art profile: flat colours on the unit's 64x64 palette (A3), scale and pivot (A10), weapon on the
   family socket; rig family if it moves. Then the normal gates (`mesh_lint.py`, `hand_review.sh`, model-reviewer).
5. Record provenance: one row in `docs/references.md` (source, id, license, credit) in the same commit. CC BY 4.0
   requires the "Scenario" credit.
6. A placeholder that fails the gates is dropped, not patched by eye: generate instead.

## Tooling

- Fetch + SHA-256 check (issue #10): `uv run --with huggingface_hub --with pyarrow tools/dataset_3d/fetch.py --n 50 --seed 0`
- Fetch pixel-atlas `engine/` GLBs (issue #13): `python3 tools/dataset_3d/fetch.py --source pixel-atlas --match 'sword|shield' --n 20`
- Sweep (`mesh_lint.py` + `--parts` + `building_holes`): `python3 tools/dataset_3d/sweep.py <folder> --json-out sweep.json`
- Import pixel-atlas prop onto a unit's 64x64 palette (issue #13): `python3 tools/blender/prop_import.py <item.glb|id> --palette <unit>/model.palette.png --out p.glb [--family biped] [--write]`
