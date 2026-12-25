---
name: game-vfx
description: Study a reference clip with vfx_study/measure.py and vid2joints.py, extract timing/spatial parameters into a table, and review the resulting effect motion.
---

# Game VFX Study

Turn a short reference clip into measurable timing parameters and human-biped joint motion, then validate the result against the game camera.

## Workflow

1. **Validate & trim reference footage.**
   Capture rules (enforced by `tools/vfx_study/measure.py`):
   - Single **human biped** (`--body-type human_biped`). Quadruped, 8-leg, winged, and legless creatures are rejected by design.
   - Full body visible the entire clip, feet in frame, static camera, no occlusion, tight clothing preferred (loose clothing warns).
   - No real footage? Generate a clean reference clip: 1 character, plain background, locked camera, beat-by-beat action.
   - Trim strictly to the strike/effect window with `--start-frame` and `--end-frame`.

2. **Measure timing & spatial milestones -> `study.json`.**
   ```bash
   python3.14 tools/vfx_study/measure.py <video_or_frames.json> \
     --start-frame <S> --end-frame <E> --fps 24 --threshold 0.25 \
     --body-type human_biped --out <study.json> --write
   ```
   Accepts either a video file or a pre-extracted frames JSON for offline/deterministic checks.

3. **Extract human-biped pose -> `joints.json` (when motion transfer is needed).**
   ```bash
   python3.14 tools/vfx_study/vid2joints.py <video_or_poses.json> --clip <name> \
     --start-frame <S> --end-frame <E> --fps 24 --axes identity \
     --body-type human_biped --out <joints.json> --write
   ```
   If the extracted pose looks sideways or upside-down, fix `--axes` before treating the capture as failed.
   Outputs the bone layout expected by `tools/blender/rig_retarget.py` (`kaykit_biped` map).

4. **Build the parameter table before implementing.**
   Translate `study.json` milestones into explicit engine/effect parameters:

   | Parameter | Source in `study.json` / clip | Example unit |
   |---|---|---|
   | `onset` | Frame crossing `ONSET_RATIO` (5% peak) | frames / s |
   | `flash_peak` | Frame crossing `FLASH_RATIO` (15% peak) -> max energy | frames / s |
   | `half_decay` | Frame returning to `HALF_RATIO` (50% peak) | frames / s |
   | `duration` | Trimmed strike window (`end - start`) | frames / s |
   | `contact_frame` | Weapon/impact frame (align with `tools/clip_markers.py`) | frame index |
   | `recover_frame` | Return-to-guard frame | frame index |

5. **Retarget onto an existing rig family (never re-rig a unit with a family).**
   Map `joints.json` through `tools/blender/rig_retarget.py` or `tools/blender/rig_remap.py` onto the unit's known skeleton family.

6. **Review effect & timing.**
   - Verify attack markers hold: `python3.14 tools/clip_markers.py <model.glb>`
   - Render fixed-camera before/after strips:
     ```bash
     python3.14 tools/ai_rig_pipeline/motion_preview.py <model.glb> <clip> <outdir> [--before <prev_outdir>]
     ```
   - Inspect full-window exposure and weapon trails (yellow) vs red jitter reversals:
     ```bash
     python3.14 tools/blender/motion_trace.py <model.glb> <clip> --out <trace.png> --json-out <trace.json>
     ```
   - Judge final readability from the game camera angle (see `.claude/rules/art-profile.md` rule A7).
