# Master fix: mastering made realism-neutral

Branch `v02/master-fix`, code commit `123c008`. Gates ran on orb2 with the
tree at that commit; the logs are in `~/orb-results/master-fix/g3/` and the
"before" log is `~/orb-results/master-fix/before_master.log` (the rooms1
gate run, `targets: 29 FAILED`).

## The problem

Under the loud presets, the full dynamics allowances (programme: 9 dB of
compression and 6 dB of limiting; one-shots: 6 dB of limiting) reshaped some
sounds enough to make them measurably less like real recordings. The
`scripts/eval_master.py` refdist gate (a score may worsen by at most 0.10 of
the real-vs-real floor) failed 29 times across 9 sounds.

## The fix

`src/orb/render/master.py` now has a shape allowance:

- **What it measures.** `_shape_db` is the energy-weighted spread (dB RMS) of
  the chain's total gain-reduction curve. A reduction that is the same
  everywhere the sound is counts as a level change and scores 0; one that
  takes the hits down against the rest counts as reshaping.
- **How it is enforced.** `_shape_cap` bisects for the gain at which the
  spread reaches the allowance. The gain stops there even if reduction
  allowance is left, and the report names the stop (`dynamics_budget` for
  programme, `ceiling` for a one-shot).
- **The allowances.** `SHAPE_MAX_DB` is 0.4 dB. `STEADY_SHAPE_MAX_DB` is
  0.6 dB, for programme whose level is steady: `_level_spread_db`, the std of
  the 100 ms levels within 20 dB of the loud end, is at most 1.5 dB. The
  texture beds measure 0.9 to 1.4 dB and need 0.6 to land (sci-fi under
  -14 LUFS). A skateboard roll measures 2.5 to 3.1 dB and at 0.6 was worse by
  0.109.
- **Limiter-alone fallback.** The compressor starts reshaping 6 dB under the
  ceiling, while the limiter only reshapes at the ceiling. So when the shape
  cap binds on programme, the limiter alone is tried too and the louder
  result is kept. Without this, the shape-capped gain went negative on
  fire_crackle and brushing_teeth.
- **How the thresholds were chosen.** A grid of 102 roles x 13 allowance
  settings (1326 results; `grid*.jsonl` and `shape*.jsonl` in
  `~/orb-results/master-fix/`):

  | Spread allowed | One-shots, worst change | Programme, worst change |
  |---|---|---|
  | 0.4 dB | +0.04 | – |
  | 0.5 dB | +0.09 | – |
  | 0.6 dB | – | +0.07 |
  | 0.7 dB | – | +0.09 |
  | over 1 dB | up to +0.43 | up to +0.43 |

REFDIST_TOL is unchanged at 0.10.

## Gates (g3, orb2)

| Gate | Result |
|---|---|
| eval_master | `targets: OK` |
| eval_noise | `targets: OK` |
| eval_space | `targets: OK` |
| test_render_baseline | `188 passed in 124.56s (0:02:04)` (bit-identical, not re-recorded) |
| full pytest | `1744 passed, 14 skipped, 9 warnings in 3759.03s (1:02:39)` |

## Refdist summary, before and after

The before median over the 102 roles with a referent is 1.460.

| Preset | Before: worst change | After: worst change | After: median | After: worse / better by > 0.02 |
|---|---|---|---|---|
| streaming | +0.423 paper_rustle | +0.087 skateboard_roll | 1.458 | 17 / 25 (was 35 / 35) |
| mobile | +0.423 paper_rustle | +0.087 skateboard_roll | 1.458 | 15 / 25 (was 26 / 36) |
| ebu | +0.428 paper_rustle | +0.076 cork_pop | 1.458 | 5 / 13 (was 13 / 21) |
| atsc | +0.428 paper_rustle | +0.076 cork_pop | 1.458 | 5 / 13 (was 13 / 22) |
| game | +0.423 paper_rustle | +0.087 skateboard_roll | 1.458 | 15 / 25 (was 26 / 36) |

### The sounds that failed before

Scores are unmastered -> mastered. A dash means that sound passed under that
preset before.

| Sound | Unmastered | streaming | mobile | ebu / atsc | game |
|---|---|---|---|---|---|
| applause | 1.001 | 1.138 | 1.122 | – | 1.122 |
| chainsaw | 1.186 | 1.306 | – | – | – |
| engine | 1.626 | 1.799 | 1.784 | – | 1.784 |
| fireworks | 1.164 | 1.358 | 1.358 | – | 1.358 |
| footsteps_snow | 1.466 | 1.590 | 1.590 | 1.578 | 1.590 |
| paper_rustle | 1.624 | 2.047 | 2.047 | 2.052 | 2.047 |
| scissors_cut | 1.399 | 1.523 | 1.523 | – | 1.523 |
| skateboard_roll | 2.320 | 2.585 | 2.486 | – | 2.486 |
| tape_pull | 1.459 | 1.626 | 1.610 | – | 1.610 |

After the fix, every one of these 29 cases is within +0.10. The gate prints
only failures and the worst role per preset, so the exact after score is
known only for the worst ones:

- skateboard_roll is +0.087 under streaming, mobile and game (it was +0.109
  in g2, when all programme got 0.6).
- cork_pop is the worst under ebu and atsc at +0.076; it did not fail before.

A per-role after table needs `eval_master.py --json`, which was not run.

## Cost: loudness on-target counts

The fix trades loudness for realism. A sparse or moving sound that could only
reach a loud target by being reshaped is now delivered short, with
`limited_by = dynamics_budget`. The gate's loudness targets still pass, but
the on-target counts fell. Old is the rooms1 run, new is g3.

| Preset | bed | mix | space | role |
|---|---|---|---|---|
| streaming | 8/8 -> 8/8 | 21/30 -> 21/30 | 0/19 -> 0/19 | 275/360 -> 244/360 |
| mobile | 8/8 -> 8/8 | 23/30 -> 22/30 | 9/19 -> 0/19 | 305/360 -> 272/360 |
| ebu | 8/8 -> 8/8 | 30/30 -> 28/30 | 18/19 -> 13/19 | 349/360 -> 327/360 |
| atsc | 8/8 -> 8/8 | 30/30 -> 28/30 | 18/19 -> 13/19 | 349/360 -> 327/360 |
| game | 8/8 -> 8/8 | 25/30 -> 23/30 | 10/19 -> 0/19 | 306/360 -> 272/360 |

Two changes for the better:

- Attack loss: programme clips whose attack lost more than 6 dB went from 6
  per preset (fire_crackle, frying_sizzle, brushing_teeth) to 0.
- Compressor use: the most the compressor applies under streaming went from
  9.0 to 5.4 dB.
