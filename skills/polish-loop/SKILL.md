---
name: polish-loop
description: Run a resumable, hypothesis-driven polish loop for visual defects using docs/POLISH-LOOP.md, tasks/polish-record.md, and improve_dispatch.py --record.
---

# Polish Loop

Use this skill whenever fixing a visual, silhouette, rig, or animation defect across one or more iterations.

## Read first

- Method and routing rules: [`docs/POLISH-LOOP.md`](../../docs/POLISH-LOOP.md)
- Record template: [`tasks/polish-record.md`](../../tasks/polish-record.md)

## Quick start

1. Copy `tasks/polish-record.md` to a task-specific file (e.g. `tasks/polish-<id>.md`).
2. Fill **Target (observable)**, **Baseline**, and **Acceptance criteria** BEFORE editing any code or asset.
3. Verify the record gate passes:
   ```bash
   python3.14 tools/improve_dispatch.py --record tasks/polish-<id>.md
   ```
   Exit `1` means acceptance criteria are missing, empty, or still placeholders.
4. Capture baseline with fixed camera, lighting, seed, and clip (`tools/ai_rig_pipeline/motion_preview.py` / `tools/blender/motion_trace.py`).
5. Loop one variable at a time (max 3 rounds from approved baseline):
   - Write hypothesis (cause), one change in the owner system, and falsifying observation.
   - Implement, re-capture with `--before <baseline_dir>`, compare same case + control.
   - Defect survives 2 similar tries -> switch experiment (inspect loaded bytes, transforms, axes, order).
   - Follow cheapest-first routing from `docs/POLISH-LOOP.md`: local fix -> deterministic pass -> delta clause -> refs -> swap model.
6. Update **Attempts** and **Next step** after every round so another agent or session can resume cleanly.
