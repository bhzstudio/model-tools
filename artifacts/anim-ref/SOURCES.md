# Reference animations

`tools/blender/ref_capture.py` records these models' clips as joint positions
(`<model>/joints.json`); `rig_retarget.py` transfers them onto our rig families. The motion
in a unit built from them is an adaptation of the clip, so each source's license applies.

| model | source | license | used for |
|---|---|---|---|
| `kk_melee`, `kk_ranged`, `kk_general`, `kk_move`, `kk_sim`, `kk_tools` | KayKit Character Animations 1.1 (Rig_Medium), Kay Lousberg, https://kaylousberg.itch.io/kaykit-character-animations (the free download; filmed on its Mannequin_Medium) | CC0-1.0 | biped (melee, bow, guns, magic, tools), the rider of every mounted family, naga/centaur/wraith/harpy upper bodies, ghoul forelegs |
| `e006` | Quaternius animal (poly.pizza) | CC0-1.0 | quadruped, mounts, centaur body, drake body |
| `n017` | Quaternius wolf (poly.pizza) | CC0-1.0 | quadruped and drake bite |
| `n00U` | Quaternius spider (poly.pizza) | CC0-1.0 | spider, crustacean |
| `n01N` | "Spider animated character" by TheGameAssets, https://sketchfab.com/3d-models/746f5c5173ce4f47ad0970b62ee4106e | **CC-BY-4.0**: credit TheGameAssets | spider `rear_strike`, `lunge` |
| `h009` | Quaternius dragon (poly.pizza) | CC0-1.0 | wings of drake/harpy/wyrm, bird and bird_rider bodies, ray, shard |
| `o009` | "Wyvern" by clintbellanger, https://sketchfab.com/3d-models/3f11883f300842878e46b22fce554e81 | **CC-BY-SA-4.0**: credit, and an adaptation must stay CC-BY-SA | only the optional `wyvern_*` motions; no default uses it |
| `n00H` | Quaternius snake (poly.pizza) | CC0-1.0 | serpent, sled, wyrm, hydra body, naga tail |
| `n01P` | Quaternius apatosaurus (poly.pizza) | CC0-1.0 | hydra necks |
| `cr_rat` | Rat by Quaternius, https://poly.pizza/m/iltq5bVNaV | CC0-1.0 | crawler |
| `h097` | Quaternius robot (poly.pizza) | CC0-1.0 | walker |

Hand-keyed (no reference): the machines (vehicle, tracked, aircraft, crew), the pod, and the
`keyed_*` motions of biped, quadruped and spider.

## Video references (`tools/vfx_study/`)

`tools/vfx_study/measure.py` measures VFX milestones (`study.json`) and
`tools/vfx_study/vid2joints.py` extracts human-biped pose frames (`joints.json`).
Every video clip added here must be listed below with its origin and license.

Capture rules (issue #5 comment 8066696245): single person, full body and feet
visible for the whole clip, locked/static camera, no occlusion, tight clothing.
Without real footage, generate a clip with 1 character, plain background, locked
camera, and beat-by-beat action; trim to the strike before measuring. Human bipeds
only — quadruped, 8-leg, winged and legless creatures use frame-by-frame review (#7).

| clip | source | license | used for |
|---|---|---|---|
| _(none committed yet)_ | add recorded or generated clip URL/provenance | must be permissive (e.g. CC0 / CC-BY) | human-biped VFX / motion study |
