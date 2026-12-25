---
name: character-rig
description: Rig, gate, retarget, foot-lock, mark attack contacts, and visually verify a character GLB in this repo's Blender + UniRig pipeline.
---

# Character Rig

Reusable checklist for taking a rigged GLB from bind verification to reviewable clips. Run every gate fail-closed; do not skip forward past a failing step.

## Order of work

1. **Bind gate** — verify rest pose, per-joint vertex movement, seam opening, and double-parenting before retargeting.
   ```bash
   python3.14 tools/ai_rig_pipeline/bind_gate.py <rigged.glb> <out.json> <out.png>
   ```
   Exits `0` on PASS, `1` on FAIL or unreadable/skinless input.

2. **Skeleton containment gate** — verify joints stay inside the mesh and above the floor using `gate.json` emitted by `GATE_JSON=<path>` during retarget (or exported from the rig).
   ```bash
   python3.14 tools/ai_rig_pipeline/skel_gate.py <gate.json> <out.png>
   ```
   Exits `0` on PASS, `1` on FAIL.

3. **Retarget (UniRig -> game clip)** — run headless inside Blender and emit `GATE_JSON` and `ANIM_3D_JSON` for downstream checks.
   ```bash
   GATE_JSON=<gate.json> ANIM_3D_JSON=<anim_3d.json> \
     blender -b --python-exit-code 1 -P tools/ai_rig_pipeline/retarget_unirig.py -- \
     <mesh.glb> <skel.fbx> <outdir> <name> 8 256 45 - walk
   ```
   Env overrides: `ARCHETYPE_MODE` (`biped` | `pillar` | `floating`), `GAME_H_OVERRIDE` (default `1.8`), `ORTHO_WORLD_SCALE`, `BAKE_PASSES=1`.
   If multiple UniRig seeds fail `skel_gate.py` or `anim_gate.py`, run `tools/ai_rig_pipeline/auto_repair_skel.py`.

4. **Foot lock** — remove ground sliding on planted feet in `anim_3d.json`, then verify with `anim_gate.py`.
   ```bash
   python3.14 tools/ai_rig_pipeline/foot_lock.py <anim_3d.json> -o <locked_anim_3d.json>
   python3.14 tools/ai_rig_pipeline/anim_gate.py <outdir> <name> --clip walk --anim-3d <locked_anim_3d.json> --max-slide-cm 2
   ```
   Use `--write` instead of `-o` only when updating the file intentionally. Put `gate.json` beside the clip so `foot_lock.py` locks the real sole contacts instead of falling back to the shin tail.

5. **Attack contact markers** — detect contact/release/recover frames with `attack_gate.py`, stamp them into glTF animation `extras`, and verify every marked clip (`attack`, `spell`, `cast`, `shoot`).
   ```bash
   blender -b --python-exit-code 1 -P tools/blender/attack_gate.py -- <model.glb> <attack.json>
   python3.14 tools/clip_markers.py --stamp <attack.json> <model.glb> --write
   python3.14 tools/clip_markers.py <model.glb>
   ```

6. **Visual verification (fixed camera + motion trace)** — compare before/after strips from five fixed cameras and inspect long-exposure + bone trails.
   ```bash
   python3.14 tools/ai_rig_pipeline/motion_preview.py <model.glb> <clip> <outdir> [--before <prev_outdir>] [--px 256]
   python3.14 tools/blender/motion_trace.py <model.glb> <clip> --out <trace.png> --json-out <trace.json> --window 0.8 --px 256
   ```

## Symptom -> first check -> fix

| Symptom | First check | Fix |
|---|---|---|
| Mesh explodes, collapses, or moves 2x when a bone turns | `bind_gate.py` JSON + PNG | Re-parent skinned mesh out from under joint nodes; fix bad skin weights / rest pose before retargeting. |
| Joint outside mesh or floating feet | `skel_gate.py <gate.json> <out.png>` | Try another UniRig seed or switch `ARCHETYPE_MODE` (`biped` -> `pillar` / `floating`) via `auto_repair_skel.py`. |
| Planted foot skates during walk/run | `anim_gate.py --anim-3d ... --max-slide-cm` | Run `foot_lock.py` with sibling `gate.json`; verify declared `treadmill` velocity matches in-place clip direction. |
| Rotation pops / quaternion flips between frames | `anim_gate.py` `metrics.motion.rotation_flips` | Run `anim_gate.py --fix-flips` and re-check `motion_trace.py` red reversal runs. |
| Weapon hit deals damage before swing connects | `clip_markers.py <model.glb>` | Run `attack_gate.py`, inspect tip velocity, stamp with `clip_markers.py --stamp <attack.json> <model.glb> --write`. |
| Jitter or dead/locked limb invisible in single stills | `motion_trace.py <model.glb> <clip>` | Inspect exposure row (sharp limb that should blur = locked; blur on static part = drift) and red reversal trails. |
| Side/back silhouette broken after edit | `motion_preview.py ... --before <prev>` | Revert to approved baseline and fix in owner system; see `skills/polish-loop/SKILL.md`. |

## Blender version traps (verified in this repo)

- **4.x vs 5.x split.** `AGENTS.md` targets **Blender 4.x** for hand-authored scripts, whereas `tools/ai_rig_pipeline/retarget_unirig.py` docstring explicitly targets **Blender 5.x**. Always check which version is on PATH (`blender --version`) when running UniRig retarget scripts vs hand unit scripts.
- **Silent Python failures.** Headless Blender exits `0` even on Python exceptions unless you pass `--python-exit-code 1`. Always include it.
- **Script args separator.** Everything after `--` goes to the script (`sys.argv[sys.argv.index("--") + 1:]`); omitting `--` causes Blender to try parsing script args as Blender flags.
- **Render determinism.** `motion_preview.py` uses `tools/blender/motion_frames.py` (CPU Cycles, fixed cameras and frames) so identical GLBs produce identical bytes (`cmp -s`).
