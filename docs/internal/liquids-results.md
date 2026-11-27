# Liquids engine (P7): results

This note covers the last mechanism pass on the liquids engine (`src/orb/render/engines/liquids.py`) and its fitter (`src/orb/fit/liquids.py`), with 14 presets of 4 prototypes each. The chain ran on orb4 on 2026-11-27, at 4 jobs under `nice -n 10`:

| step | time (UTC) |
|---|---|
| refit | 03:41–03:55 |
| eval (folds, judges, cost, guard, evidence) | 03:59–08:30 |
| gates | 08:30–09:09 |
| listening set | 09:09–09:10 |

Copied off the box: `scratchpad/liquids/final/p7last/` holds the logs, tables, folds, embeddings and the refit presets, plus `prev/` with the 38abd52 run's tables. The evidence table is committed next to this note as `evidence_liquids.tsv`. The listening set is in `~/orb-listen/liquids/` (local only), with FEEDBACK.md to fill in.

## Verdict

- **Tiers (all rows):** A 0, B 0, C 9, F 5.
- **Engine closest to real:** 2 of 14 presets, fill and drain. Both are tier C, so by BRIEF-exit neither becomes a resolver candidate:
  - fill: the engine is at 0.776 against pouring_water at 0.794, with judges 0.08 against 0.00. The incumbent keeps serving fill.
  - drain: there is no incumbent, so drain gets an honest unknown or the nearest A/B neighbour (there is none).
- **Incumbents kept:** in the other 12 presets.
- **Prototype rows:** 3 reach tier B (boiling p0 0.602, boiling p1 0.557, stream p1 0.515). The fitted core is closer to real for all three.
- **Hygiene:** fails in 34 of the 70 rows. 28 of them fail on hiss alone and 6 have AST noise (some also hiss). The guard is not engaged anywhere (0.0 dB).
- **Targets:** 17 FAILED, down from 25 in the 38abd52 run.
  - Fixed by this pass:
    - the 8 "peak over the control grid" failures
    - the bathtub wobble
    - the bubbles and drip_water crest errors
    - the tap_running and toilet_flush hiss
    - the bubbles events
  - New in this pass:
    - drain and trickle hiss
    - 4 eval-level misses

## Mechanism in this pass

- **e7d69ab:**
  - per-cluster capped spreads
  - a compressed control loudness law (LOUD 0.4)
  - an attenuate-only peak guard (CEILING 0.95)
  - family gain to the pre-refit level target at default and ±1 sd
- **348eced, crest match.** Each prototype's dynamics (bed modulation depth, upper event-level spreads) are scaled by k ∈ [0.25, 1] until its median default crest is at most its real cluster's crest + 1 dB.
  - k < 1 in 22 of 56 prototypes.
  - k reached the floor of 0.25 in 5: drip_water p1, drip_surface p2, drain p2, shower p1 and stream p1.
- **b85a433, reach.** A family left more than 1 dB under its target by peak-bound prototypes gets those prototypes' dynamics scaled further, so the level is bought with dynamics rather than a limiter. It was used twice:
  - toilet_flush p0: k 0.70, level −36.7 → −34.1, family −36.0 → −34.0 (target −33.7).
  - stream p0: k 0.91, −29.4 → −27.8, family −29.3 → −27.8 (target −27.4).

### Coordinator items a–f

| item | result |
|---|---|
| a, tilt ≤ 1 dB/oct | Holds (TILT_MAX 1.0 in every fitted var). |
| b, loudest corner ≤ +6 dB, monotone | **Missed in one row:** drip_surface p2's loudest corner is +6.7 dB at rate 8, size 4. The next is boiling p1 at +5.9. Monotonicity is not complete either: in 16 prototypes, 19 control ranges are out of order (16 on size, 3 on rate). In 18 of them the top end (size 4 or rate 8) renders 0.5–2.1 dB quieter than default. The worst is pour p3: size 0.25 is −2.0 dB and size 4 is −2.1 dB. In the remaining one, toilet_flush p0, size 0.25 is +0.5 dB louder than default. These are listed as "out of order" in the `all` notes. |
| c, attenuate-only guard | In the engine. |
| d, family level within 1 dB of target | **At fit time:** all 14 families are within 0.4 dB. **In the eval** (its own seeds and lengths), 4 families miss by 1.0–1.4 dB, all louder than target: drip_water +1.2, splash +1.0, stream +1.0, toilet_flush +1.4. The fit measures 3 seeds at 6 s, the eval measures differently, and the gap between the two measures was not chased. |
| e, prototype within ±4 dB of its family median | **At fit time, 2 exceptions:** drip_surface p2 is 4.7 dB under (peak-bound, crest k at its floor). splash p3 is 5.8 dB under, but its real cluster is recorded 5.0 dB quieter, so the exception applies. **In the eval,** every prototype is within ±4 dB: drip_surface p2 −3.7, splash p3 +2.5. The fit and eval per-prototype levels differ by up to 10 dB for one-shot splash p3; the cause was not checked. |
| f, guard engagement 0 dB at default and ±1 sd, ≤ 3 dB at the corners | **0.0 dB everywhere.** The highest raw default peak is 0.932 (fill p2); the ceiling is 0.95. Edges 0. |

## Gates (exact lines, `logs/gates.log`, run on orb4 after the eval)

```
== noise        (eval_noise)
targets: OK
EXIT noise 0
== baseline     (test_render_baseline, bit-identical)
188 passed in 71.54s (0:01:11)
EXIT baseline 0
== liquids      (tests/test_liquids.py)
31 passed in 212.58s (0:03:32)
EXIT liquids 0
== full
1745 passed, 14 skipped, 9 warnings in 1963.13s (0:32:43)
EXIT full 0
EXIT gates
```

## Failed targets (exact lines, `logs/report.txt`)

```
FAIL boiling: events 2.98 not below the incumbents' 2.28
FAIL bubbles: hiss +5.8 dB vs real > +1.5
FAIL drain: hiss +2.8 dB vs real > +1.5
FAIL drip_surface: hiss +4.9 dB vs real > +1.5
FAIL drip_water: hiss +7.7 dB vs real > +1.5
FAIL fill: events 3.38 not below the incumbents' 2.05
FAIL pour: events 2.62 not below the incumbents' 1.90
FAIL stream: events 2.14 not below the incumbents' 1.87
FAIL toilet_flush: events 2.91 not below the incumbents' 2.06
FAIL trickle: hiss +2.5 dB vs real > +1.5
FAIL fused: engine beats the role in 0.31 of the families < 0.7
FAIL CLAP top-1 of the engine 0.25 < 0.8 x real 0.48
FAIL AST hears static / noise / speech first in 161 engine renders
FAIL drip_water: default level -33.9 dBFS, +1.2 dB from its target -35.1
FAIL splash: default level -40.0 dBFS, +1.0 dB from its target -41.0
FAIL stream: default level -26.4 dBFS, +1.0 dB from its target -27.4
FAIL toilet_flush: default level -32.3 dBFS, +1.4 dB from its target -33.7
targets: 17 FAILED
```

## Evidence table

The columns follow BRIEF-exit. Rules used:
- **fused** is the median fused refdist of the 12 renders to the reference class. **floor** is the class's real-vs-real value.
- **judge** is the CLAP top-1 share among the 14 family prompts; real clips are in brackets.
- **Tiers:**
  - F if hygiene fails.
  - A if ratio ≤ 1.25 and the judge is within 10 points of real.
  - B if fused < 0.8 and the top wrong class is not heard more often than in the real clips.
  - C otherwise.
- **incumbent** is whichever of the hand-written role and the fitted core is closer to real on the same class, measured with the same rows.
- **best = engine** needs tier ≠ F, fused below the incumbent's and a judge share at least the incumbent's.

The per-row notes (corner guard, loudest corner, floor vs real, AST top-1, out-of-order controls) are in the TSV.

| preset | proto | tier | fused | floor | ratio | judge (real) | confused with | level dB | peak | hygiene | incumbent | inc fused | inc judge | best |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| drip_water | 0 | F | 0.645 | 0.449 | 1.44 | 0.83 (0.59) | drip_surface:0.17 | -34.2 | 0.729 | fail:hiss(+7.8dB) | water_drop | 0.889 | 1.00 | incumbent |
| drip_water | 1 | F | 1.507 | 0.449 | 3.36 | 0.00 (0.59) | boiling:1.00 | -35.2 | 0.125 | fail:hiss(+17.6dB) | water_drop | 0.889 | 1.00 | incumbent |
| drip_water | 2 | F | 1.013 | 0.449 | 2.26 | 0.00 (0.59) | boiling:0.83 | -32.9 | 0.784 | fail:hiss(+11.7dB) | water_drop | 0.889 | 1.00 | incumbent |
| drip_water | 3 | F | 0.846 | 0.449 | 1.88 | 0.17 (0.59) | boiling:0.50 | -33.4 | 0.858 | fail:hiss(+9.7dB) | water_drop | 0.889 | 1.00 | incumbent |
| drip_water | all | F | 0.622 | 0.449 | 1.39 | 0.58 (0.59) | drip_surface:0.33 | -33.9 | 0.858 | fail:hiss(+7.8dB) | water_drop | 0.889 | 1.00 | incumbent |
| drip_surface | 0 | F | 0.968 | 0.449 | 2.16 | 0.25 (0.14) | boiling:0.75 | -31.8 | 0.547 | fail:hiss(+6.1dB) | dripping_tap | 0.792 | 0.00 | incumbent |
| drip_surface | 1 | F | 1.310 | 0.449 | 2.92 | 0.00 (0.14) | boiling:1.00 | -31.8 | 0.236 | fail:hiss(+4.6dB) | dripping_tap | 0.792 | 0.00 | incumbent |
| drip_surface | 2 | F | 0.894 | 0.449 | 1.99 | 0.58 (0.14) | boiling:0.42 | -35.8 | 0.691 | fail:hiss(+4.2dB)+noise(AST 10/12 vs real 0.00) | dripping_tap | 0.792 | 0.00 | incumbent |
| drip_surface | 3 | F | 1.270 | 0.449 | 2.83 | 0.00 (0.14) | shower:0.58 | -32.4 | 0.296 | fail:hiss(+6.2dB) | dripping_tap | 0.792 | 0.00 | incumbent |
| drip_surface | all | F | 0.985 | 0.449 | 2.19 | 0.08 (0.14) | boiling:0.75 | -32.0 | 0.691 | fail:hiss(+6.1dB)+noise(AST 1/12 vs real 0.00) | dripping_tap | 0.792 | 0.00 | incumbent |
| pour | 0 | C | 0.848 | 0.368 | 2.30 | 0.00 (0.29) | fill:0.58 | -35.5 | 0.200 | ok | pouring_water | 0.750 | 0.00 | incumbent |
| pour | 1 | F | 0.939 | 0.368 | 2.55 | 0.00 (0.29) | bubbles:0.42 | -35.0 | 0.245 | fail:hiss(+8.1dB) | pouring_water | 0.750 | 0.00 | incumbent |
| pour | 2 | C | 0.863 | 0.368 | 2.35 | 0.00 (0.29) | drip_water:0.33 | -36.2 | 0.421 | ok | pouring_water | 0.750 | 0.00 | incumbent |
| pour | 3 | C | 1.246 | 0.368 | 3.39 | 0.00 (0.29) | drain:1.00 | -34.0 | 0.599 | ok | pouring_water | 0.750 | 0.00 | incumbent |
| pour | all | C | 0.809 | 0.368 | 2.20 | 0.00 (0.29) | fill:0.50 | -35.7 | 0.445 | ok | pouring_water | 0.750 | 0.00 | incumbent |
| fill | 0 | C | 0.849 | 0.328 | 2.59 | 0.00 (0.00) | bubbles:0.83 | -28.5 | 0.506 | ok | pouring_water | 0.794 | 0.00 | incumbent |
| fill | 1 | C | 0.755 | 0.328 | 2.30 | 0.33 (0.00) | bubbles:0.25 | -28.6 | 0.441 | ok | pouring_water | 0.794 | 0.00 | engine |
| fill | 2 | F | 0.982 | 0.328 | 2.99 | 0.00 (0.00) | boiling:0.50 | -30.9 | 0.932 | fail:hiss(+4.4dB) | pouring_water | 0.794 | 0.00 | incumbent |
| fill | 3 | F | 1.065 | 0.328 | 3.25 | 0.00 (0.00) | shower:0.33 | -29.1 | 0.729 | fail:hiss(+8.3dB) | pouring_water | 0.794 | 0.00 | incumbent |
| fill | all | C | 0.776 | 0.328 | 2.37 | 0.08 (0.00) | bubbles:0.67 | -28.6 | 0.932 | ok | pouring_water | 0.794 | 0.00 | engine |
| splash | 0 | C | 0.865 | 0.396 | 2.18 | 0.08 (0.56) | bubbles:0.75 | -41.2 | 0.154 | ok | splash | 0.634 | 0.33 | incumbent |
| splash | 1 | C | 0.935 | 0.396 | 2.36 | 0.00 (0.56) | bubbles:0.42 | -38.0 | 0.288 | ok | splash | 0.634 | 0.33 | incumbent |
| splash | 2 | F | 0.980 | 0.396 | 2.47 | 0.00 (0.56) | bubbles:0.67 | -40.5 | 0.148 | fail:hiss(+5.5dB) | splash | 0.634 | 0.33 | incumbent |
| splash | 3 | C | 0.812 | 0.396 | 2.05 | 0.00 (0.56) | drain:0.42 | -36.8 | 0.418 | ok | splash | 0.634 | 0.33 | incumbent |
| splash | all | C | 0.820 | 0.396 | 2.07 | 0.00 (0.56) | bubbles:0.58 | -40.0 | 0.418 | ok | splash | 0.634 | 0.33 | incumbent |
| toilet_flush | 0 | F | 0.773 | 0.184 | 4.20 | 0.50 (0.95) | bubbles:0.25 | -32.1 | 0.731 | fail:hiss(+2.0dB) | toilet_flush | 0.617 | 0.17 | incumbent |
| toilet_flush | 1 | F | 0.965 | 0.184 | 5.24 | 0.00 (0.95) | boiling:0.83 | -33.2 | 0.477 | fail:hiss(+8.3dB) | toilet_flush | 0.617 | 0.17 | incumbent |
| toilet_flush | 2 | F | 0.706 | 0.184 | 3.84 | 0.33 (0.95) | drain:0.50 | -33.2 | 0.303 | fail:hiss(+2.7dB) | toilet_flush | 0.617 | 0.17 | incumbent |
| toilet_flush | 3 | F | 0.726 | 0.184 | 3.95 | 0.33 (0.95) | fill:0.58 | -32.9 | 0.523 | fail:noise(AST 3/12 vs real 0.00) | toilet_flush | 0.617 | 0.17 | incumbent |
| toilet_flush | all | C | 0.754 | 0.184 | 4.10 | 0.50 (0.95) | fill:0.17 | -32.3 | 0.570 | ok | toilet_flush | 0.617 | 0.17 | incumbent |
| bubbles | 0 | F | 0.770 | 0.416 | 1.85 | 0.83 (0.56) | boiling:0.17 | -30.7 | 0.560 | fail:hiss(+5.2dB) | boiling_water | 0.546 | 1.00 | incumbent |
| bubbles | 1 | F | 0.910 | 0.416 | 2.19 | 0.00 (0.56) | boiling:0.92 | -31.1 | 0.486 | fail:hiss(+4.6dB)+noise(AST 1/12 vs real 0.02) | boiling_water | 0.546 | 1.00 | incumbent |
| bubbles | 2 | F | 0.851 | 0.416 | 2.05 | 1.00 (0.56) | - | -30.4 | 0.532 | fail:hiss(+7.2dB) | boiling_water | 0.546 | 1.00 | incumbent |
| bubbles | 3 | F | 0.729 | 0.416 | 1.75 | 1.00 (0.56) | - | -30.9 | 0.615 | fail:hiss(+3.3dB) | boiling_water | 0.546 | 1.00 | incumbent |
| bubbles | all | F | 0.737 | 0.416 | 1.77 | 0.92 (0.56) | boiling:0.08 | -30.8 | 0.615 | fail:hiss(+4.7dB) | boiling_water | 0.546 | 1.00 | incumbent |
| boiling | 0 | B | 0.602 | 0.296 | 2.03 | 1.00 (0.86) | - | -30.2 | 0.240 | ok | fitcore:bubbles | 0.456 | 0.50 | incumbent |
| boiling | 1 | B | 0.557 | 0.296 | 1.88 | 1.00 (0.86) | - | -29.6 | 0.406 | ok | fitcore:bubbles | 0.456 | 0.50 | incumbent |
| boiling | 2 | C | 0.832 | 0.296 | 2.81 | 0.25 (0.86) | stream:0.58 | -31.1 | 0.252 | ok | fitcore:bubbles | 0.456 | 0.50 | incumbent |
| boiling | 3 | C | 0.563 | 0.296 | 1.90 | 0.83 (0.86) | bubbles:0.17 | -29.7 | 0.744 | ok | fitcore:bubbles | 0.456 | 0.50 | incumbent |
| boiling | all | C | 0.583 | 0.296 | 1.97 | 0.83 (0.86) | bathtub:0.08 | -30.1 | 0.638 | ok | fitcore:bubbles | 0.456 | 0.50 | incumbent |
| stream | 0 | C | 0.446 | 0.235 | 1.90 | 0.25 (0.63) | boiling:0.75 | -26.4 | 0.813 | ok | fitcore:stream | 0.291 | 0.83 | incumbent |
| stream | 1 | B | 0.515 | 0.235 | 2.19 | 1.00 (0.63) | - | -27.4 | 0.569 | ok | fitcore:stream | 0.291 | 0.83 | incumbent |
| stream | 2 | C | 0.550 | 0.235 | 2.34 | 0.67 (0.63) | boiling:0.33 | -26.9 | 0.494 | ok | fitcore:stream | 0.291 | 0.83 | incumbent |
| stream | 3 | C | 1.140 | 0.235 | 4.85 | 0.00 (0.63) | boiling:1.00 | -26.8 | 0.445 | ok | fitcore:stream | 0.291 | 0.83 | incumbent |
| stream | all | C | 0.414 | 0.235 | 1.76 | 0.50 (0.63) | boiling:0.50 | -26.4 | 0.813 | ok | fitcore:stream | 0.291 | 0.83 | incumbent |
| trickle | 0 | F | 0.755 | 0.379 | 1.99 | 0.00 (0.00) | bubbles:0.50 | -34.0 | 0.367 | fail:hiss(+1.9dB) | texture:stream | 0.867 | 0.00 | incumbent |
| trickle | 1 | F | 0.987 | 0.379 | 2.60 | 0.00 (0.00) | boiling:0.92 | -34.2 | 0.322 | fail:hiss(+6.7dB) | texture:stream | 0.867 | 0.00 | incumbent |
| trickle | 2 | C | 1.276 | 0.379 | 3.37 | 0.00 (0.00) | drain:0.83 | -34.3 | 0.347 | ok | texture:stream | 0.867 | 0.00 | incumbent |
| trickle | 3 | C | 0.961 | 0.379 | 2.54 | 0.00 (0.00) | boiling:0.83 | -33.7 | 0.431 | ok | texture:stream | 0.867 | 0.00 | incumbent |
| trickle | all | F | 0.731 | 0.379 | 1.93 | 0.00 (0.00) | bubbles:0.75 | -33.9 | 0.417 | fail:hiss(+2.0dB) | texture:stream | 0.867 | 0.00 | incumbent |
| tap_running | 0 | C | 0.971 | 0.311 | 3.12 | 0.00 (0.64) | boiling:1.00 | -33.2 | 0.473 | ok | tap_running | 0.676 | 0.42 | incumbent |
| tap_running | 1 | C | 1.010 | 0.311 | 3.25 | 0.00 (0.64) | bubbles:0.75 | -32.3 | 0.455 | ok | tap_running | 0.676 | 0.42 | incumbent |
| tap_running | 2 | F | 0.898 | 0.311 | 2.89 | 0.00 (0.64) | boiling:1.00 | -32.7 | 0.380 | fail:hiss(+2.7dB) | tap_running | 0.676 | 0.42 | incumbent |
| tap_running | 3 | C | 1.138 | 0.311 | 3.66 | 0.00 (0.64) | bubbles:0.75 | -33.0 | 0.503 | ok | tap_running | 0.676 | 0.42 | incumbent |
| tap_running | all | C | 0.954 | 0.311 | 3.07 | 0.00 (0.64) | boiling:0.92 | -33.0 | 0.598 | ok | tap_running | 0.676 | 0.42 | incumbent |
| bathtub | 0 | C | 0.763 | 0.337 | 2.26 | 0.08 (0.42) | bubbles:0.67 | -34.8 | 0.378 | ok | bath_filling | 0.720 | 0.08 | incumbent |
| bathtub | 1 | F | 0.857 | 0.337 | 2.54 | 0.08 (0.42) | shower:0.75 | -34.9 | 0.167 | fail:hiss(+12.3dB) | bath_filling | 0.720 | 0.08 | incumbent |
| bathtub | 2 | F | 1.286 | 0.337 | 3.82 | 0.00 (0.42) | boiling:1.00 | -34.6 | 0.315 | fail:hiss(+9.5dB) | bath_filling | 0.720 | 0.08 | incumbent |
| bathtub | 3 | F | 0.943 | 0.337 | 2.80 | 0.00 (0.42) | boiling:0.75 | -34.7 | 0.461 | fail:hiss(+4.0dB) | bath_filling | 0.720 | 0.08 | incumbent |
| bathtub | all | C | 0.782 | 0.337 | 2.32 | 0.00 (0.42) | bubbles:0.50 | -34.8 | 0.461 | ok | bath_filling | 0.720 | 0.08 | incumbent |
| shower | 0 | C | 0.648 | 0.361 | 1.80 | 0.00 (0.38) | boiling:1.00 | -35.3 | 0.247 | ok | shower | 0.506 | 0.08 | incumbent |
| shower | 1 | F | 0.705 | 0.361 | 1.95 | 0.08 (0.38) | boiling:0.67 | -35.4 | 0.250 | fail:hiss(+2.5dB)+noise(AST 7/12 vs real 0.02) | shower | 0.506 | 0.08 | incumbent |
| shower | 2 | F | 0.535 | 0.361 | 1.48 | 0.92 (0.38) | stream:0.08 | -35.4 | 0.217 | fail:hiss(+2.0dB) | shower | 0.506 | 0.08 | incumbent |
| shower | 3 | C | 0.806 | 0.361 | 2.23 | 0.33 (0.38) | boiling:0.58 | -34.2 | 0.289 | ok | shower | 0.506 | 0.08 | incumbent |
| shower | all | F | 0.653 | 0.361 | 1.81 | 0.00 (0.38) | boiling:1.00 | -35.2 | 0.279 | fail:noise(AST 1/12 vs real 0.02) | shower | 0.506 | 0.08 | incumbent |
| drain | 0 | C | 0.731 | 0.416 | 1.76 | 0.08 (0.00) | boiling:0.67 | -33.8 | 0.528 | ok | - | - | - | engine |
| drain | 1 | C | 0.961 | 0.416 | 2.31 | 0.00 (0.00) | bubbles:0.83 | -33.9 | 0.488 | ok | - | - | - | engine |
| drain | 2 | F | 0.995 | 0.416 | 2.39 | 0.00 (0.00) | boiling:1.00 | -34.2 | 0.286 | fail:hiss(+8.0dB) | - | - | - | none |
| drain | 3 | C | 0.807 | 0.416 | 1.94 | 0.00 (0.00) | bubbles:0.83 | -33.7 | 0.430 | ok | - | - | - | engine |
| drain | all | C | 0.690 | 0.416 | 1.66 | 0.17 (0.00) | boiling:0.50 | -33.8 | 0.473 | ok | - | - | - | engine |

### Columns written as `-`

None of these values are proxies:
- **drain incumbent, inc_fused, inc_judge:** no hand-written role or fitted core covers drain.
- **drain ref_class:** shows bubbles (FSD50K Gurgling|Boiling) because FSD50K has no drain label.
- **confused_with in 5 rows** (bubbles p2, p3; boiling p0, p1; stream p1): every render was judged as its own class, so there is no wrong class.
- **loop seam:** `-` in the cost lines for the one-shot presets (drips, pour, fill, splash, toilet_flush). A one-shot has no loop.

Where judge_real is 0.00 (fill, trickle, drain), the CLAP judge never picks the class even for the real clips. For those presets the judge columns carry no information, and the "not worse on the judges" rule is met at 0.00 against 0.00.

## Engine, fitted core and incumbent on the same held-out clips

These are the held-out folds from `logs/report.txt`: fused distance (lower is closer to real), with the CLAP top-1 share in brackets.

| sound | engine | fitted core | hand-written role | real vs real | closest |
|---|---|---|---|---|---|
| drip_water | **0.59** (0.62) | 1.06 (0.55) | 0.88 water_drop (1.00) | 0.40 (0.59) | engine |
| drip_surface | 0.91 (0.33) | 1.08 (0.00) | **0.76** dripping_tap (0.00) | 0.62 (0.14) | role |
| splash | 0.78 (0.24) | 1.04 (0.05) | **0.66** splash (0.26) | 0.27 (0.56) | role |
| pour | 0.79 (0.01) | **0.72** (0.00) | 0.75 pouring_water (0.00) | 0.32 (0.29) | fitted core |
| stream | 0.38 (0.45) | **0.31** (0.66) | 0.52 (0.00) | 0.20 (0.63) | fitted core |
| bubbles | 0.71 (0.88) | **0.51** (0.47) | 0.55 boiling_water (1.00) | 0.44 (0.56) | fitted core |
| boiling | 0.59 (0.88) | **0.45** (0.47) | 0.53 (0.00) | 0.22 (0.86) | fitted core |
| fill | 0.78 (0.22) | **0.77** (0.00) | 0.80 (0.00) | 0.23 (0.00) | fitted core, by 0.01 |

The evidence table uses the full reference, which ranks pour and bubbles the other way. There the role is closer than the fitted core (pour 0.750, bubbles 0.546), and the engine is still behind the incumbent on fused (0.809 and 0.737). On the component measures the engine is closer to real than both incumbents in three places:
- the spectrum for pour (6.33 against 6.94 and 12.28)
- the modulation spectrum for pour (5.47 against 5.56 and 7.45)
- the hiss for bubbles (+5.8 against +11.5 and +13.8)

The incumbents fail the same hiss target, often by more than the engine.

## This pass against 38abd52 (same held-out clips, engine fused)

| family | 38abd52 | now | change |
|---|---|---|---|
| bathtub | 0.81 | 0.74 | −0.07 |
| shower | 0.71 | 0.65 | −0.06 |
| fill | 0.80 | 0.78 | −0.02 |
| drip_water | 0.60 | 0.59 | −0.01 |
| drain | 0.69 | 0.69 | 0 |
| drip_surface | 0.90 | 0.91 | +0.01 |
| stream | 0.37 | 0.38 | +0.01 |
| trickle | 0.73 | 0.76 | +0.03 |
| boiling | 0.54 | 0.59 | +0.05 |
| splash | 0.73 | 0.78 | +0.05 |
| pour | 0.73 | 0.79 | +0.06 |
| bubbles | 0.62 | 0.71 | +0.09 |
| toilet_flush | 0.62 | 0.73 | +0.11 |
| tap_running | 0.71 | 0.93 | +0.22 |

Fused got better in 4 families, stayed the same in 1 and got worse in 9 (median +0.02). The hiss moved as follows:
- **Fixed in this pass:** tap_running (+4.7 → −2.0) and toilet_flush (+3.4 → +0.2). These two lost the most fused.
- **Worse:** drip_water (+3.4 → +7.7) and bubbles (+3.6 → +5.8).
- **New failures:** drain (+1.5 → +2.8) and trickle (+1.0 → +2.5).

Crest match and hiss pull against each other. Among the 10 prototypes with k ≤ 0.53, 8 fail hiss (median +8.2 dB). Among the 34 prototypes with k = 1, 14 fail.

## Caveats

- The refdist reference contains the held-out clips, which favours the real floor.
- The fitted core presets may have been fitted on the held-out clips, which favours the fitted core.
- The trickle clips are also labelled Pour.
- The hiss target (+1.5 dB) applies to the engine only. Real against real it is −4.2 (bathtub) to +3.8 (drain), so the real recordings would fail it for drain (+3.8) and bubbles (+2.2).

## Open weaknesses

1. **Hiss.** The floor between events is too high in drip_water (+7.7 dB, real against real −4.1), drip_surface (+4.9, real −1.2), bubbles (+5.8, real +2.2), trickle (+2.5, real +0.8) and drain (+2.8, real +3.8). The worst prototype is drip_water p1 at +17.6 dB: a 1-clip cluster with k at its floor and AST top-1 "Hiss".
2. **Events** are farther from real than the incumbents in boiling, fill, pour, stream and toilet_flush.
3. **Judges.** The engine's CLAP top-1 is 0.25 against 0.48 for real. AST hears static, noise or speech first in 161 renders. drip_surface p2 is heard as white noise in 10 of 12 renders, and shower p1 as pink noise in 7 of 12.
4. **Controls.** The size and rate ends are out of order in 16 prototypes, and one corner is at +6.7 dB.
5. **Level.** The eval and the fit measure level differently, so 4 families are 1.0–1.4 dB over target in the eval while being within 0.4 dB at fit time.
6. **Distance from real.** No row reaches tier A. The best ratio to the real floor is 1.39 (drip_water `all`).

## Cost

0.054–0.082× real time on one CPU for every preset, with edges 0.
