# P10 granular engine: results (2026-11-26, box orb3)

Branch `v02/granular`. The code and the 18 presets are in commit 09e841a.

The eval is the full leave-uploaders-out run:
- 72 folds (4 per family × 18 families).
- Every held-out clip: 542 clips and 1979 judged renders.
- Judges: refdist (fused), CLAP and AST.
- No sampling.

## Gates (all pass)

| gate | result (quoted) |
|---|---|
| `scripts/eval_noise.py` | `targets: OK` |
| `tests/test_render_baseline.py` + `tests/test_granular.py` | `206 passed in 116.51s (0:01:56)`. The baseline is bit-identical and was not re-recorded. |
| full `pytest tests` | `1732 passed, 14 skipped, 9 warnings in 3289.28s (0:54:49)` |
| cost (`eval_granular.py --cost`) | `targets: OK`. The worst is fire at 0.071 × RT CPU. Grid peaks are ≤ 0.675. |

## What changed in this round

- **Judge chunk cache, `fg.top_grain` with GRAIN_SHARE, and `--regain`** all ran on the box.
- **Gain rounding.** `test_shipped_presets_bound_their_loudest_grain` failed for frying: 0.1232 × 4.846 > 0.5956. Cause: the gain was set before the pack rounding. Fix: `set_gain` now runs on the packed preset, the gain is floored to 4 significant digits, and every preset was regained.
- **Step cap.** Footsteps were very quiet because `top_grain` added the level-law top plus 3 step sd, and the engine's step offset was an unbounded normal. Fix:
  - The step offset is clipped to ±3 sd.
  - A joint cap `step_top` = level top + 1.5 step sd is enforced in the engine.
  - The cap bites on at most 3.4e-3 of grains (gravel); leaves are at 8.9e-5 and snow at 4.8e-5.
  - The test `test_step_cap_rarely_bites` covers this.
  - The leaves and snow gains rose about 2.5×.
- **Calibration backtracking.** An iterate worse than the best by 0.15 restarts from the best with half the step size. This stops the fire drift.
- **Frying rate.** The bed alone now makes 1–7 detections/s against a target of about 52, so the grains carry the events. The loss is 1.44.
- **paper_tear crest.** The crest error went from −3.45 to about −2, and the loss is 0.98. In the eval, crest is 2.9 dB, the best of all candidates.

## Per-sound table (medians over every held-out clip)

The candidates are:
- `engine`: fitted without the clip's uploader.
- `shipped`: the committed preset, on the clips it was not fitted on.

Lower is better for logmel, spectrum, modspec, events, crest and fused.

| family | n | logmel | spectrum | modspec | events | crest | bed dB | wobble | fused | clap1 | clap5 | AST top-1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| boiling | 40 | 9.27 | 6.50 | 6.50 | 2.52 | 4.2 | -3.3 | +1.6 | 0.52 | 0.47 | 0.97 | Rain on surface |
| cutlery | 15 | 17.68 | 5.73 | 7.06 | 3.25 | 4.5 | +0.8 | -2.7 | **1.01** | 0.00 | 0.00 | Crackle |
| fire | 32 | 14.51 | 7.09 | 8.65 | 3.33 | 5.1 | **+4.1** | -3.1 | 0.59 | 1.00 | 1.00 | Fire |
| footsteps_gravel | 26 | 12.76 | 5.43 | 4.48 | **2.37** | 4.0 | -0.1 | -0.7 | 0.49 | 0.15 | 0.88 | Crackle |
| footsteps_leaves | 34 | 11.82 | 4.99 | 4.86 | 1.83 | **8.0** | -0.4 | -0.1 | 0.51 | 0.00 | 0.41 | Rain on surface |
| footsteps_snow | 26 | 12.87 | 8.61 | 5.95 | 2.04 | **10.0** | -2.1 | -0.4 | 0.54 | 0.50 | 1.00 | Rain on surface |
| frying | 39 | 6.88 | 5.63 | 5.97 | 1.41 | 4.9 | +0.5 | +1.7 | 0.46 | 0.79 | 1.00 | Rain on surface |
| hail | 11 | 7.06 | 5.25 | 5.54 | 2.96 | **6.7** | -1.7 | +3.1 | - | 0.27 | 1.00 | Rain on surface |
| keyboard | 36 | 15.81 | 5.70 | 4.82 | 2.68 | 5.3 | -9.7 | +0.8 | 0.82 | 0.00 | 0.03 | Eruption |
| paper_crumple | 37 | 13.08 | 3.00 | 5.23 | 2.08 | 4.4 | -2.2 | -1.7 | 0.44 | 0.00 | 0.38 | Rain on surface |
| paper_tear | 23 | 11.12 | 3.19 | 5.08 | 1.69 | 2.9 | +0.7 | -0.6 | 0.85 | 0.00 | 0.00 | Crack |
| plastic_bag | 35 | 11.26 | 3.42 | 4.72 | 1.70 | 4.8 | +0.6 | -2.2 | 0.47 | 0.00 | 0.54 | Rain on surface |
| rain | 39 | 8.22 | 6.40 | 4.98 | 2.18 | 4.6 | +0.2 | -0.4 | 0.29 | 0.03 | 1.00 | Rain on surface |
| rain_on_surface | 38 | 7.13 | 5.94 | 4.51 | 2.13 | 3.7 | -1.3 | +1.8 | 0.32 | 0.00 | 0.95 | Rain on surface |
| rain_on_window | 30 | 9.36 | 8.22 | 5.57 | 2.70 | **6.0** | -1.4 | -0.4 | 0.48 | 0.00 | 0.77 | Rain on surface |
| sand | 35 | 16.10 | 10.09 | 9.33 | 2.50 | 5.3 | -1.0 | +5.6 | 0.71 | 0.11 | 0.31 | Vehicle |
| velcro | 21 | 14.52 | 3.73 | 4.67 | 1.60 | 4.3 | +3.7 | -1.7 | 0.66 | 0.05 | 0.52 | Crack |
| zipper | 25 | 13.17 | 5.35 | 5.48 | 2.63 | 5.5 | +2.7 | -2.1 | 0.85 | 0.00 | 0.00 | Rain on surface |

The `shipped`, `role`, `fitcore` and `real` rows were kept out of this file. They are in the eval log, and the per-clip rows are in `eval_clips.tsv` (2374 rows). Both are listed under "Files off the box" below.

## Eval targets: 10 failed

These are eval quality targets, not the brief's gates. They are reported as open weaknesses.

```
FAIL fire: bed-to-grain +4.1 dB vs the real clips > +0.0
FAIL boiling: events 2.52 not below the incumbents' 2.20
FAIL rain_on_window: crest error 6.0 dB > 6.0
FAIL hail: crest error 6.7 dB > 6.0
FAIL footsteps_gravel: events 2.37 not below the incumbents' 2.04
FAIL footsteps_snow: crest error 10.0 dB > 6.0
FAIL footsteps_leaves: crest error 8.0 dB > 6.0
FAIL cutlery: fused 1.01 >= 1.0
FAIL CLAP top-1 of the engine 0.20 < 0.8 x real 0.61
FAIL AST hears static / noise / speech first in 5 engine renders
targets: 10 FAILED
```

The outlier flags are bed > +3 dB, wobble > +3 dB, harm > 0.3, CLAP rank ≥ 5, or AST hearing noise or speech. They are counted over 529 engine and shipped renders. Outliers per family:
- boiling 35, cutlery 15, fire 34
- footsteps_gravel 15, footsteps_leaves 38, footsteps_snow 16
- frying 45, hail 8, keyboard 48
- paper_crumple 38, paper_tear 28, plastic_bag 33
- rain 26, rain_on_surface 36, rain_on_window 22
- sand 43, velcro 19, zipper 30

The per-clip list is in the eval log.

## Worst sounds and open weaknesses

1. **keyboard and cutlery are heard as fire.**
   - CLAP ranks the true label 7–17 and hears "a crackling fire" on almost every clip.
   - Cutlery's hiss bed is +11 to +15 dB over real on 5 of 15 clips.
   - Next step: tonal or resonant atoms (clicks with a body mode, a metal ring) instead of noise-burst grains.
2. **footsteps crest.**
   - The crest error is 8.0 dB for leaves and 10.0 dB for snow; snow is the worst of all sounds.
   - The defaults are still quiet: RMS about 0.001–0.002 at the default gain. Gains are .018, .021 and .023.
   - footsteps_gravel calibrates to spread 1.48, with about 3% of grains piled at the level-law clip and sd_db at its bound of 8. This is a fit pathology.
   - Next step: model a step as a body envelope with grains inside it, rather than as independent grains with a level offset.
3. **fire bed.**
   - The bed is +4.1 dB over the real clips; the target is ≤ 0.
   - The calibration loss stays about 3.5 because the targets are heterogeneous: rates 4–128/s, aq50 from −64 to −21 dB.
   - Bed detections at −63 dB widen the level spread.
   - Next step: split fire into a crackle-only family and a roar-bed family, or fit the bed depth against the grain-free gaps.
4. **CLAP character is low overall.**
   - Engine top-1 is 0.20 against 0.61 for real.
   - AST hears "Rain on surface" first for 9 of 18 families.
   - The spectral and modulation metrics are mostly at or better than real-vs-real, but the timbre of individual grains is generic.
5. **boiling and footsteps_gravel events** are slightly worse than the incumbents (2.52 vs 2.20 and 2.37 vs 2.04).
6. **Caveats.**
   - The refdist reference set contains the held-out recordings, which favours `real`.
   - The fitcore presets may have been fitted on held-out clips, which favours `fitcore`.

## Files off the box

These copies are not committed:
- The listening set, at `~/orb-listen/granular/` on the Mac. It has 97 files: 96 WAVs plus `index.md`, and also `FEEDBACK.md`.
- The eval outputs and logs, in the session scratchpad on the Mac under `granular-box/`:
  - `eval.json`, `eval_clips.tsv`, `eval_judges.json`, `eval_cost.json`
  - fit, regain, cost, noise, tests, pytest, eval and diag logs
