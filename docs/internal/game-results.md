# Game kit (P15): results

Measured on orb9 with `scripts/eval_pack.py` (loop joins and variation sets) and
the gates below. Start point: stage 67fba75.

## Measures

The original `runs/gaps/measure.py` is gone, so `eval_pack.py` redefines the measures:

The loop file is played twice end to end and the join is measured.

- **dip**: the power of a 200 ms window centred on the join, against the mean power of the same window
  at ±0.3, 0.5, 0.7 and 0.9 s, in the 200 Hz to 10 kHz band, in dB. Positive means quieter at the join.
  The target is |dip| < 0.5.
- **clicks**: `orb.eval.quality.dc_and_clicks` over ±0.25 s around the join. The target is 0.
- **band**: the octave bands from 125 Hz to 8 kHz, the 1 s after the join minus the 1 s before. The
  broadband mean is removed and the largest remaining band difference is reported, in dB. The target is < 1.5.
- **ctl**: the same dip and band at 12 interior points of the same file (p90 of the absolute value).
  This is the natural spread of the bed, and is a control for the join numbers.
- **max corr**: the largest normalised cross-correlation (mono, ±5 ms of lag) over every pair of
  takes in a set. The target is < 0.9.

GAPS claimed 1 of 13 loops passing. These measures give 0 of 13 before.

## Loops (12 s beds, seed 0)

Before: the bed rendered as a one-shot and played twice. After: `orb.export.render_loop` (loop mode and loop point rotation).

| bed | before dip | clicks | band | after dip | clicks | band | ctl dip | ctl band |
|---|---|---|---|---|---|---|---|---|
| room_cold | 3.49 | 0 | 0.88 | 0.00 | 0 | 0.22 | 0.42 | 1.33 |
| wind | 3.85 | 0 | 0.29 | -0.05 | 0 | 0.30 | 0.70 | 1.77 |
| city_hum | 3.22 | 0 | 0.66 | -0.06 | 0 | 0.18 | 0.30 | 1.26 |
| vinyl | 2.63 | 0 | 0.79 | 0.07 | 0 | 0.22 | 1.02 | 1.18 |
| drone | 2.80 | 0 | 0.69 | 0.03 | 0 | 0.14 | 0.65 | 2.14 |
| rain | 2.69 | 0 | 1.22 | -0.10 | 0 | 0.31 | 0.68 | 1.16 |
| fire | 1.80 | 0 | 1.08 | 0.13 | 0 | 0.42 | 2.00 | 1.41 |
| sci_fi | 2.12 | 0 | 0.83 | 0.04 | 0 | 0.33 | 1.01 | 3.22 |
| ocean | 3.09 | 0 | 2.01 | -0.15 | 0 | 0.43 | 2.57 | 2.00 |
| stream | 2.49 | 0 | 2.66 | -0.18 | 0 | 0.51 | 1.54 | 3.74 |
| forest | 17.32 | 0 | 12.32 | -0.32 | 0 | 1.02 | 5.77 | 14.83 |
| night | -0.15 | 0 | 15.21 | 0.11 | 0 | 0.59 | 4.34 | 23.96 |
| traffic | 3.22 | 0 | 2.83 | 0.00 | 0 | 0.43 | 0.45 | 4.57 |

- Before: 0 of 13 pass. After: 13 of 13.
- Loop mode without rotation (`--no-rotate`): 3 of 13 pass, with dips from -4.98 to 1.61 dB.
- Seeds 1, 2 and 3, and a 16 s length: 13 of 13 each. Forest needed the seed fallback at seeds 1 and 3.
- Measured from the exported files, in the all-beds pack, from both the WAV and the decoded OGG: 13 of 13.
- Demo pack:
  - amb_brook: WAV -0.11 / 0 / 0.44, OGG -0.15 / 0 / 0.47.
  - amb_hearth: WAV -0.10 / 0 / 0.40, OGG -0.10 / 0 / 0.35.

The loop point is chosen by the same dip and band measures that are gated. This is a weakness: the
ctl columns show how much the beds vary at points that were not selected. Forest and night vary by
more than the target inside the file, so for those two the gate says the join is no worse than a
good interior moment, not that the bed is steady.

The looped beds are checked in `eval_pack.py` with the same targets, not added to `eval_noise.py`.

## Variation sets (eval roles, 6 takes)

Before: the event seed is stepped (as `orb_variants` does), or only the render seed is changed.
After: `orb.export.variation_set`.

| role | before (event seed) | before (render seed) | after |
|---|---|---|---|
| footsteps_wood | 0.577 | 1.000 | 0.577 |
| footsteps_gravel | 0.216 | 1.000 | 0.216 |
| footsteps_metal | 0.413 | 1.000 | 0.413 |
| footsteps_snow | 0.126 | 1.000 | 0.126 |
| door_open_creak | 0.051 | 1.000 | 0.051 |
| coin_drop | 0.111 | 1.000 | 0.111 |
| coins_jingle | 0.071 | 1.000 | 0.071 |
| impact | 0.976 | 1.000 | 0.788 |
| ui_pop | 0.973 | 1.000 | 0.819 |
| click | 0.577 | 1.000 | 0.420 |
| bell | 0.934 | 1.000 | 0.078 |
| metal_clang | 0.176 | 1.000 | 0.176 |
| sword_clash | 0.027 | 1.000 | 0.027 |
| glass_break | 0.103 | 1.000 | 0.103 |
| chest_open | 0.061 | 1.000 | 0.061 |

The render seed does nothing to a one-shot (its takes are identical). Three roles failed with the
event seed alone (impact, ui_pop, bell); they pass once their parameters are varied as well.

## Demo pack (examples/game-demo/pack.json)

Before: the event seed stepped by 37 per take, with the pack's own seed and duration. After: the
exported files, measured with `eval_pack.py --pack`.

| sound | role | takes | before | after |
|---|---|---|---|---|
| step_wood | footsteps_wood | 6 | 0.693 | 0.665 |
| step_gravel | footsteps_gravel | 6 | 0.302 | 0.326 |
| step_metal | footsteps_metal | 6 | 0.347 | 0.327 |
| step_snow | footsteps_snow | 6 | 0.155 | 0.162 |
| door_open | door_open_creak | 3 | 0.024 | 0.024 |
| coin_pickup | coin_drop | 5 | 0.152 | 0.152 |
| bump | impact | 4 | 0.953 | 0.882 |
| ui_select | ui_pop | 4 | 0.977 | 0.798 |
| ui_click | click | 4 | 0.565 | 0.468 |

The footstep "after" values differ slightly from "before" because the exported files are mastered
and 16-bit. Bump at 0.882 is close to the limit.

Demo loops (exported files, played twice; the columns are dip, clicks, band, ctl dip, ctl band):

| file | dip | clicks | band | ctl dip | ctl band |
|---|---|---|---|---|---|
| amb_brook.wav | -0.11 | 0 | 0.44 | 1.50 | 3.21 |
| amb_brook.ogg | -0.15 | 0 | 0.47 | 1.54 | 3.17 |
| amb_hearth.wav | -0.10 | 0 | 0.40 | 1.08 | 1.59 |
| amb_hearth.ogg | -0.10 | 0 | 0.35 | 1.11 | 1.61 |

`pack targets: OK`

## Runtime and demo (node 18.19.1, `node --test runtime/test/ examples/game-demo/test/`)

- Without a pack: 17 tests, 16 pass, 0 fail, 1 skipped (the real-manifest test).
- With `ORB_PACK_DIR` set to the exported demo pack: 17 tests, 17 pass.
- The tests cover:
  - The schema and the semantic validation.
  - No immediate repeat over 10,000 plays for every one-shot, weighted and shuffled.
  - Every surface resolving, and an unknown surface falling back to the group default.
  - The pitch and gain jitter limits.
  - Loop points and loop=true.
  - The zone crossfade.
  - Bus volumes.
  - The ogg to wav fallback.
  - The level played end to end: all four surfaces, the door, six coins, brook to hearth to brook.
  - index.html's own script run in a fake DOM.

## Gates (orb9, tree at stage 4983107)

- `scripts/eval_noise.py`: `targets: OK`. The looped beds are checked in `eval_pack.py` with the same
  targets, not added to eval_noise.
- `tests/test_render_baseline.py`: `188 passed in 89.45s (0:01:29)`.
- Full `pytest tests`: `1773 passed, 14 skipped, 9 warnings in 2893.74s (0:48:13)`.
