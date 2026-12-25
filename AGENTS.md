# AGENTS.md

Instructions for coding agents (Claude Code, Codex, Cursor, ...) working in this repo.

## What this is
Low-poly unit/building model generation + animation tool for the game Castle Fight. Blender scripts build GLBs; Python
tools grade them against concept sheets. `paper/` is the research write-up (Portuguese) of how the pipeline evolved.

## Setup
- `make link CF_GAME=<castle_fight checkout>`: symlinks game data/assets (`game/`, `assets/`, `data/*.tsv`) and the
  ignored output folder. Without it, game data does not resolve.
- Optional: `CF_PAPER=<folder>` with `papers/` (reference PDFs) and `baseline/` (TRELLIS weights + runs, ~30 GB),
  linked into `paper/` by `make link`. Not in git.
- Needs `blender` (4.x) and `python3.14` on PATH; `uvx` for lint.

## Flow (current)
0. Before generating: search the ready-made sources in `docs/model-sources.md` and suggest up to 3 placeholders;
   generate only when the user picks none (or none fits).
1. Unit = hand script `tools/blender/units/<id>.py` (`hand_unit.py`: wedge pieces rigid on a rig family, family clips,
   64x64 palette). Family = 2nd arg of its `H.build(...)` line.
2. Review: `tools/blender/hand_review.sh <id> <family>` -> `artifacts/model-sheets/hand/<id>/` (sheet.png, clips.png,
   overlay.png, silhouette.txt) + `assets/models-sets/hand/<id>.glb`.
3. Grade: agent `docs/agents/model-reviewer.md`, gate by gate against `docs/art-profile.md`.
4. Install into the game: `make install CF_GAME=<game>` (also rebuilds the game's cloth table, `assets/unit_cloth.tsv`).
5. Buildings: hand-modelled Blender scripts `tools/blender/buildings_<race>.py` from the design text (`reports/design/`).

## Verify
- `make test` (unittest, blender suite) + `make lint` (ruff, C901 <= 10). Both must pass before a change is done.
- Install-type scripts write into the game checkout through the links: run them only on purpose.
- Never `make check` in castle_fight for model work. Never `pkill` castle_fight (other agents run it).

## Rules
- Generated output (runs, renders, sheets) lives in the ignored output folder, never in git.
- No absolute paths in code: resolve from `__file__`, `CF_GAME`, `CF_PAPER` or `CF_PIPELINE_OUT`.
- Lessons: `tasks/lessons.md` (add one after any correction).
- Every paper used -> one row in `docs/references.md`, same commit.

## Review rules
- Gates fail closed: missing file, failed parse or nothing matched exits non-zero, never PASS by not reading
  (`tests/tools/blender/test_gates_fail_closed.py`).
- A script never overwrites a file it did not create (input, game file, user scene) without an explicit `--write`.
- One fact in one place: two files stating the same value differently is a severe bug (e.g. a threshold in
  `art-profile.md` and in code); the doc points at the code constant.

## model-tools
This repo is becoming model-tools, one engine serving several games. How a game uses it, and the only allowed way to move code into `model_tools/`: `FOR-AGENTS.md`.
Reusable agent guides for rig, VFX study, polish loop, and installing into a game: `skills/` (`install-into-game` included). Art rules: `docs/art-profile.md`.
