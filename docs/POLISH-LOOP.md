# Polish Loop

Fixed method for driving a visual defect down to zero without spinning in circles or losing context across sessions.

## Loop

1. **Capture** with fixed inputs: same camera, lighting, seed, and clip (`tools/ai_rig_pipeline/motion_preview.py`, `tools/blender/motion_trace.py`).
2. **Pick** the single highest-impact visible failure. Do not batch unrelated fixes.
3. **Write** before editing:
   - **Cause**: one falsifiable root cause.
   - **One change**: minimal edit in the owner system.
   - **Falsifying observation**: what output proves this cause wrong.
4. **Implement** in the owner system only (no downstream band-aids).
5. **Compare** the same case plus one control case (before/after with `--before` on `motion_preview.py`).
6. **Switch experiment** if the defect survives 2 similar tries: inspect loaded bytes, transforms, coordinate axes, and evaluation order instead of tweaking numbers again.
7. **Continue** with the strongest remaining objection until acceptance criteria pass.

Record every session in a copy of [`tasks/polish-record.md`](../tasks/polish-record.md) and gate dispatch with:

```bash
python3.14 tools/improve_dispatch.py --record tasks/polish-record.md
```

`improve_dispatch.py --record` fails closed (exit `1`) when the acceptance criteria section is missing, empty, or still contains template placeholders.

## `scenario-refine-loop` rules

1. **Rubric first.** Write pass/fail acceptance criteria BEFORE generating or editing.
2. **One variable per round.** Change one thing per attempt so causality stays legible.
3. **Branch from approved baseline.** Regenerate from the approved baseline, never from the last failed attempt.
4. **Cap at 3 rounds.** If the same rubric line fails twice under different fixes, switch method instead of repeating.

## Cheapest-first fix routing

Start at the top; escalate only when the cheaper layer cannot fix the defect.

| Order | Layer | When to use | Repo examples |
|---|---|---|---|
| 1 | Local fix | Single wrong value, path, offset, or flag | Unit script, clip parameter, `--axes` remap |
| 2 | Deterministic pass | Repeatable geometric or animation constraint | `foot_lock.py`, `clip_markers.py --stamp`, `anim_gate.py --fix-flips` |
| 3 | Delta clause | Specific prompt/spec omission on an otherwise good baseline | Prompt delta in `artifacts/model-sheets/prompts/` |
| 4 | References | Ambiguous silhouette, proportions, or motion timing | Approved sheet, `tools/vfx_study/measure.py` `study.json`, `vid2joints.py` `joints.json` |
| 5 | Swap model | Structural failure that survives 2 method switches or 3 rounds | Re-generate mesh/rig seed (`auto_repair_skel.py`) or fall back to hand script |

## Gates used during comparison

- Bind / skin sanity: `tools/ai_rig_pipeline/bind_gate.py`
- Skeleton containment: `tools/ai_rig_pipeline/skel_gate.py`
- Foot sliding and motion metrics: `tools/ai_rig_pipeline/anim_gate.py`
- Attack contact markers: `tools/clip_markers.py`
- Fixed-camera before/after strips: `tools/ai_rig_pipeline/motion_preview.py`
- Long-exposure and bone trails: `tools/blender/motion_trace.py`
