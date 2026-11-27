# P10 granular engine: results, phase 2 (2026-11-27, box orb6)

Branch `v02/granular`. Phase 2 is in two commits:
- 77427b6: resonant atoms (decay groups and ringing modes), the step body envelope, the bed cap and the no-bed floor (`FLOOR_DB`), with all 18 presets refitted (phase 2a).
- d7aca7e: a calibrated top cut on the level law (crest), ringing modes only where the sound rings (cutlery, keyboard, boiling), and all 18 presets refitted (phase 2b, the shipped state).

Phase 1 was commit 09e841a on box orb3. Its table is in this file's git history.

The eval is the full leave-uploaders-out run:
- 72 folds (4 per family × 18 families).
- Every held-out clip: 542 clips and 1979 judged renders.
- Judges: refdist (fused), CLAP and AST.
- No sampling.

## Gates (all pass, phase 2b)

| gate | result (quoted from the box logs) |
|---|---|
| `scripts/eval_noise.py` | `targets: OK` |
| `pytest -q tests/test_granular.py tests/test_render_baseline.py` | `209 passed in 127.11s (0:02:07)`. The baseline is bit-identical and was not re-recorded. |
| full `pytest -q tests` | `1735 passed, 14 skipped, 9 warnings in 3248.55s (0:54:08)` |
| cost (`eval_granular.py --cost`) | `targets: OK`. The worst grid peak is **fire at 0.842** (then cutlery 0.739, plastic_bag 0.720). The most expensive preset is boiling at 0.263 × RT cpu; every other preset is under 0.055 × RT. |

## Verdict per sound (BRIEF-exit tiers)

The evidence table is `evidence_granular.tsv`. It was written on the box and copied to the scratchpad (`granular/final/`) and to `~/orb-results/granular/p2/`.

How the tiers were computed:
- The judge is CLAP zero-shot over the 18 family prompts, top-1.
- The floor is refdist's `fused_real` for the class.
- A needs fused ≤ 1.25 × floor and a CLAP top-1 within 10 points of the real clips'.
- B needs fused < 0.8, and the renders' most frequent wrong class must have a share no higher than the real clips' most frequent wrong class.
- `engine` is the fold fit, made without the clip's uploader.

| sound | tier | fused / floor (ratio) | CLAP top-1 engine / real | engine heard as (share) | real heard as (share) | incumbent | incumbent fused / CLAP top-1 | replace? |
|---|---|---|---|---|---|---|---|---|
| boiling | C | .484 / .271 (1.79) | .53 / .90 | fire .35 | frying .10 | role boiling_water | .530 / 1.00 | no |
| cutlery | C | .945 / .417 (2.27) | .80 / .87 | fire .20 | velcro .13 | role cutlery_clink | .804 / .80 | no |
| **fire** | **B** | .620 / .376 (1.65) | 1.00 / .50 | - | boiling .19 | role fire_crackle | .679 / 1.00 | **yes, the role** (see below) |
| footsteps_gravel | C | .482 / .327 (1.47) | .12 / .92 | fire .46 | snow .08 | role footsteps_gravel | .493 / .08 | no |
| footsteps_leaves | C | .539 / .338 (1.60) | .00 / .12 | fire .88 | gravel .41 | role footsteps_leaves | .552 / .00 | no |
| footsteps_snow | C | .501 / .320 (1.57) | .50 / 1.00 | plastic bag .31 | - | role footsteps_snow | .729 / .15 | no |
| frying | C | .478 / .251 (1.90) | .64 / .97 | fire .36 | fire .03 | role frying_sizzle | .635 / .44 | no |
| hail | C | - | .45 / .55 | fire .55 | rain on surface .18 | fitcore hail | - / .45 | no |
| keyboard | C | .841 / .195 (4.31) | .00 / 1.00 | fire 1.00 | - | role keyboard_typing | .793 / .33 | no |
| paper_crumple | C | .466 / .274 (1.70) | .00 / .41 | fire .92 | plastic bag .24 | role paper_rustle | .710 / .00 | no |
| paper_tear | C | .827 / .283 (2.92) | .00 / .83 | fire 1.00 | velcro .17 | role paper_tear | .886 / .00 | no |
| plastic_bag | C | .526 / .312 (1.69) | .00 / .46 | fire .91 | paper crumple .29 | role plastic_bag_rustle | .682 / .46 | no |
| rain | C | .327 / .284 (1.15) | .00 / .10 | rain on surface .67 | hail .44 | role texture:rain | .569 / .54 | no |
| rain_on_surface | C | .355 / .268 (1.33) | .00 / .24 | fire .97 | hail .47 | role rain_on_umbrella | .506 / .00 | no |
| rain_on_window | C | .470 / .370 (1.27) | .00 / .43 | rain on surface .43 | hail .37 | role rain_on_window | .577 / .00 | no |
| sand | C | .725 / .549 (1.32) | .03 / .31 | fire .66 | snow .17 | fitcore sand | .731 / .06 | no |
| velcro | C | .660 / .309 (2.14) | .00 / 1.00 | fire 1.00 | - | role velcro_rip | .758 / .48 | no |
| zipper | C | .989 / .244 (4.05) | .00 / .92 | fire .76 | velcro .04 | - | - | no incumbent |

**What should replace a role:**
- **fire: the engine preset should replace the `fire_crackle` role.** It is closer to real (fused .620 against .679) and level on CLAP top-1 (1.00 against 1.00). AST hears "Fire" first, against "Scissors" for the role.
- Against the fitted core `fitcore:fire_crackle`, the engine is a tie on distance (.620 against .615). By the rule ("closer to real") it does not displace the fitted core on distance. It is better on CLAP top-1 (1.00 against 0.91) and it does not have the fitted core's hiss bed (below). Which of the two serves the role is the user's call; the numbers favour the engine.

**What should not replace a role:** the other 17 presets. They are tier C, so the resolver should not point at them:
- **Closer than the incumbent on both distance and CLAP, but held back by confusion:**
  - frying (fused .478 against .635, CLAP .64 against .44) is heard as fire in 36 % of renders, against 3 % for real clips.
  - footsteps_snow (.501 against .729, CLAP .50 against .15) is heard as a plastic bag in 31 %, against 0 % for real clips.
  - These two are the nearest to B.
- **rain** has the best distance of any preset: 1.15 × floor, against .569 for the role. It misses A by 0.3 CLAP points (0/39 against 4/39). It misses B because CLAP confuses the rain siblings: the renders are heard as "rain on a surface" 67 % of the time, and real rain clips as hail 44 % of the time. The role is heard correctly 54 % of the time, so it stays.
- **Closer on distance, level at CLAP 0, and more confused than real:** paper_crumple, rain_on_surface, rain_on_window, footsteps_gravel, footsteps_leaves.
- **Worse than the incumbent:** cutlery, keyboard, boiling (on CLAP), plastic_bag (on CLAP), velcro (on CLAP) and sand (on CLAP).
- **Not computable:** hail has no distance because it has no refdist class.
- **zipper** has no incumbent. It should resolve to "unknown" or a neighbour, not to this preset.

**The common failure:** CLAP's most frequent wrong answer is "a crackling fire" for 13 of the 17 non-fire presets. Sparse broadband grains read as crackle whatever the family. The atoms' timbre (single-grain character), not the rate or level laws, is what keeps most presets at C.

## Fire: the bed against real, and whether the crackles stand apart

The user complained of a hiss bed under the crackles in the fitted-core fire. The bed-to-grain ratio is `fg.split_ratio`: the energy of the median-clipped bed against the grains above it, in dB. Above 0, the bed is louder than the crackles.

These are medians over the 32 held-out fire recordings. The IQR is in brackets.

| candidate | bed-to-grain, absolute | signed error vs the held-out clip (eval metric) | clips over +3 dB | crest error | events |
|---|---|---|---|---|---|
| real recordings (held out) | **-1.2** (-15.0 to +12.1; range -40 to +17.4) | - | - | - | - |
| engine (fold fit) | **-3.0** (-5.9 to 0.0) | +1.8 | 50 % | 8.8 | 3.71 |
| shipped preset | -4.7 (-5.3 to -4.1)¹ | -6.5 (its 8 unfitted clips) | 38 %¹ | 5.7 (8 clips) | 4.40 (8 clips) |
| role fire_crackle | +2.7 (+0.1 to +5.4) | +6.2 | 56 % | 8.2 | 3.63 |
| fitcore fire_crackle | **+9.0** (+4.5 to +13.6) | +9.1 | 66 % | 9.0 | 3.71 |
| another real recording | -0.7 (-9.4 to +12.2) | +1.7 | 50 % | 8.0 | 3.19 |

¹ Over all 32 clips, including the 24 the shipped preset was fitted on.

**The bed level against real:**
- In the engine fire, the median bed sits 3.0 dB under the crackles. In the median real recording it sits 1.2 dB under. So the crackles stand further apart from the bed than in a typical recording, by about 2 dB. They do not sink into it.
- The fitted core's bed is 9 dB over its crackles, which is the hiss the user heard. The role's bed is 2.7 dB over its crackles.
- The engine's spread is narrow (IQR 6 dB, against 27 dB for the recordings). It is one middle-of-the-road fire. It is neither the near-silent-bed crackle recordings nor the roaring ones.

**The target:**
- The eval's fire-bed target is a signed per-clip median ≤ 0. **It fails at +1.8 dB.**
- Another real recording scores +1.7 dB on the same metric, so real-vs-real fails it too.
- The per-clip error is dominated by how much the real beds differ. The worst engine clips are +42.7 dB (202748), +39.4 (238853) and +32.7 (349364). Those are recordings with almost no bed (their own ratio is -40, -40 and -28.5 dB), so any render with a bed scores high against them. 386199 (own ratio -17.8 dB) is +14.8 dB, and AST hears "Speech" there.

**Other targets:**
- Fire crest error is 8.8 dB, against 8.0 for real-vs-real; the target is 6.
- Fire events are 3.71, against 3.63 for the role and 3.19 for real-vs-real.
- Both are failed targets, and both are near what a second real recording scores.

**To listen to:** `fire__preset1-3` against `fire__real1-3`. Real 1 (400414) and real 3 (164939) are loud-bedded recordings (their own bed-to-grain is +12.4 and +12.6 dB). Real 2 (386199) is crackle-dominated (-17.8 dB).

**What would fix it:** a split into a crackle family and a roar family. That needs a new role, which is flagged and not added.

## Hygiene (all 18 presets: ok)

Measured per preset by `evidence.py` on the box (`hygiene_granular.json`):
- **Deterministic:** the same seed gives the same bytes (8 s).
- **No click at the start or end:** the first and last samples are exactly 0 over 10 seeds × 8 s. The engine applies a 2 ms fade-in and a 10 ms fade-out.
- **Default peak:** .095 (gravel) to .399 (fire), the maximum over 10 seeds.
- **Grid peak ≤ 1:** the worst is .842 (fire), with every value finite. The grid has 7 to 11 control settings per preset × 3 seeds:
  - intensity 0.1 to 2, size 0.25 to 2, density 0 to 8, width
  - wetness, where the preset has it
  - pace and weight for steps
- **No limiter or guard** is in the engine.

What hygiene does not cover:
- **The noise gate.** `eval_noise` prints `targets: OK`, but it measures the DSP roles and textures, not granular presets. No per-preset noise number exists, so the hygiene column does not include it. The nearest per-preset evidence is the eval's hiss flag (bed > +3 dB) and AST hearing static or noise:
  - velcro: bed +4.9 dB, 71 % of clips over +3, 5 renders heard as "Static". This is the noise risk.
  - zipper: +2.4 dB, 44 %, 3 "Static".
  - sand: 3 "Hum", 1 "Noise", 1 "Static".
- **Clicks at grain onsets.** These are not measured. Grains are transients by design, and an onset-click detector cannot tell a grain from a click.
- **Loop joins.** Not applicable: there are no loops, and the bed is generated per render.
- **"±1 sd of the spread".** The engine exposes no spread control. The grid's loudest corners (intensity 2, size 2, density 8) stand in for it.

## Columns written as `-` in the evidence table

- **No per-prototype rows.** Granular presets have no prototypes a caller can choose. The 6 atoms are drawn per grain inside every render, and the eval never renders one atom alone. A single-atom render is not a sound the engine makes, so scoring one would be a proxy. Only the `all` row exists per preset.
- **hail: fused, floor, ratio and inc_fused.** There is no refdist class for hail.
- **zipper: incumbent, inc_fused and inc_judge.** No role or fitted core covers zipper.
- **fire: confused_with.** CLAP named fire for every render.
- **Other column notes:**
  - `n_real` is the number of held-out real recordings the renders were scored against, one render per clip. `n_render` is the number of CLAP-judged renders.
  - AST is reported (its top-1 label and the bad count are in `note`) but not used as the judge share. Its labels are AudioSet classes and do not map one to one onto the families.

## What changed in phase 2

The brief's five items, and what came of them:

1. **Keyboard and cutlery were heard as fire.**
   - Atoms now carry decay groups (a short high band and a longer low band, `t60b`) and fitted ringing modes, so a grain can ring at a frequency.
   - Cutlery has no bed: its median-clipped "bed" was the ring tails, and noise put in their place was heard as hiss.
   - With no bed, the render floor is silent, so ring tails passed the detector as very quiet events. Render events more than `FLOOR_DB` = 10 dB under the recording's 10 % level are not counted.
   - Ringing modes are kept only for cutlery, keyboard and boiling. Elsewhere the fitted peaks are combs of repeated clicks (zipper teeth), and AST heard them as "Music" (25 zipper renders in phase 2a).
   - **Result:** cutlery is better but still C. CLAP top-1 went from 0.00 to 0.80 and AST hears "Ding". Fused went from 1.01 to 0.94, still worse than the role's 0.80.
   - **Keyboard is not fixed:** CLAP top-1 and top-5 are 0.00 and AST hears "Eruption", although its events (2.68 → 2.05) and crest (5.3 → 2.8) improved.
2. **Footsteps.**
   - Steps have a heel/toe body envelope fitted on the median step, a band-shaped body noise, and a step offset truncated at ±3 sd.
   - Crest: snow went from 10.0 to 3.2 dB and leaves from 8.0 to 3.8 dB. Both now pass.
   - Quietness: the default gains rose 2–4×, from .018–.023 to .049 (gravel), .081 (leaves) and .099 (snow). The top cut lowers the loudest grain, so the peak bound allows more gain.
   - Gravel: the calibration is no longer pathological (spread 1.14, not 1.48; sd_db 5.3, not 8 at its bound; calibration events 1.20).
   - **Gravel held-out events still fail, and are worse:** 2.66 against the role's 2.04 (phase 1: 2.37).
3. **Fire bed.**
   - The bed is capped after calibration at the recordings' bed-to-grain ratio less 2 dB, and the grains are recalibrated with the bed held.
   - The signed error went from +4.1 to +1.8 dB, still a fail of the eval target. See the fire section above for what that number means.
4. **Boiling and gravel events** remain above the incumbents. Boiling improved (2.52 → 2.34, against 2.20); gravel regressed (2.37 → 2.66, against 2.04).
5. **Single-grain timbre (CLAP/AST).**
   - CLAP top-1 is 0.21 (phase 1: 0.20) and top-5 is 0.59 (phase 1: just over 0.6, a pass).
   - Cutlery gained the most. Leaves (top-5 0.41 → 0.18) and plastic_bag (0.54 → 0.17) lost.
   - AST bad renders went from 5 in phase 1, to 37 in phase 2a, to 20 now.

**The top cut (phase 2b)** is a new calibrated factor, `cal["top"]` (dB ≥ 0):
- It is taken off the loudest level the law can draw: `level_top(lev, spread, cut)`, and `step_top` for steps. The render clips grain levels there, and `top_grain` (the peak bound for the gain) uses it.
- The loop moves it by 0.6 dB per dB of crest error (target − render). It stays at least 6 dB above the median grain.
- The crest weight in the loss went from 1/20 to 1/10.
- Why it was needed: in phase 2a, every family's calibration ended with renders 5–11 dB peakier than the recordings. The crest only entered through the spread, and a diagnostic showed that neither the decay groups nor the modes caused it.
- After the refit, the calibration crest errors are −0.1 to −5 dB. Fire (−5.0), hail (−4.7), sand (−4.6) and zipper (−3.9) are still too peaky, held by the 6 dB floor.

## Per-sound table (engine, medians over every held-out clip)

`engine` is fitted without the clip's uploader. Lower is better for logmel, spectrum, modspec, events, crest and fused. The p1 and p2a values in brackets are the same metric in phase 1 and phase 2a.

| family | n | logmel | spectrum | modspec | events (p1 / p2a) | crest dB (p1 / p2a) | bed dB (p1) | wobble | fused (p1) | clap1 (p1) | clap5 | AST top-1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| boiling | 40 | 8.83 | 6.36 | 6.47 | **2.34** (2.52 / 2.43) | 5.6 (4.2 / 5.4) | -3.7 (-3.3) | +1.8 | 0.48 (0.52) | 0.53 (0.47) | 0.95 | Rain on surface |
| cutlery | 15 | 19.83 | 6.18 | 5.81 | 4.03 (3.25 / 3.48) | 4.2 (4.5 / 6.7) | -11.6 (+0.8) | +2.8 | 0.94 (1.01) | 0.80 (0.00) | 1.00 | Ding |
| fire | 32 | 14.70 | 7.61 | 8.36 | **3.71** (3.33 / 3.53) | **8.8** (5.1 / 5.8) | **+1.8** (+4.1) | -2.3 | 0.62 (0.59) | 1.00 (1.00) | 1.00 | Fire |
| footsteps_gravel | 26 | 12.94 | 5.25 | 4.36 | **2.66** (2.37 / 2.49) | 4.2 (4.0 / 5.5) | -0.0 (-0.1) | -0.5 | 0.48 (0.49) | 0.12 (0.15) | 0.88 | Firecracker |
| footsteps_leaves | 34 | 12.10 | 5.21 | 4.85 | 1.98 (1.83 / 1.91) | 3.8 (8.0 / 6.3) | -0.0 (-0.4) | -0.6 | 0.54 (0.51) | 0.00 (0.00) | 0.18 | Crack |
| footsteps_snow | 26 | 14.05 | 8.78 | 4.77 | 2.36 (2.04 / 2.01) | 3.2 (10.0 / 7.1) | +0.9 (-2.1) | -1.1 | 0.50 (0.54) | 0.50 (0.50) | 1.00 | Crackle |
| frying | 39 | 7.17 | 5.69 | 6.70 | 1.41 (1.41 / 1.57) | 4.2 (4.9 / 4.8) | -0.3 (+0.5) | +2.0 | 0.48 (0.46) | 0.64 (0.79) | 1.00 | Rain on surface |
| hail | 11 | 7.58 | 4.80 | 6.16 | **3.15** (2.96 / 3.13) | **6.2** (6.7 / 8.8) | -2.2 (-1.7) | +4.9 | - | 0.45 (0.27) | 1.00 | Rain on surface |
| keyboard | 36 | 16.35 | 5.94 | 4.40 | 2.05 (2.68 / 1.99) | 2.8 (5.3 / 3.8) | -5.4 (-9.7) | +0.1 | 0.84 (0.82) | 0.00 (0.00) | 0.00 | Eruption |
| paper_crumple | 37 | 12.61 | 2.75 | 4.95 | 2.01 (2.08 / 2.00) | 4.5 (4.4 / 4.7) | -3.2 (-2.2) | -1.6 | 0.47 (0.44) | 0.00 (0.00) | 0.30 | Rain on surface |
| paper_tear | 23 | 10.82 | 3.27 | 5.02 | 1.85 (1.69 / 2.11) | 2.7 (2.9 / 2.4) | +0.8 (+0.7) | -1.0 | 0.83 (0.85) | 0.00 (0.00) | 0.00 | Crack |
| plastic_bag | 35 | 10.80 | 3.46 | 4.88 | 1.42 (1.70 / 1.63) | 4.9 (4.8 / 3.7) | -2.3 (+0.6) | -0.3 | 0.53 (0.47) | 0.00 (0.00) | 0.17 | Crackle |
| rain | 39 | 8.02 | 6.75 | 5.91 | 2.60 (2.18 / 2.55) | 4.2 (4.6 / 4.6) | -2.4 (+0.2) | +2.2 | 0.33 (0.29) | 0.00 (0.03) | 0.97 | Rain on surface |
| rain_on_surface | 38 | 7.19 | 6.03 | 5.16 | 2.03 (2.13 / 2.16) | 4.5 (3.7 / 4.0) | -2.3 (-1.3) | +2.0 | 0.35 (0.32) | 0.00 (0.00) | 0.76 | Rain on surface |
| rain_on_window | 30 | 9.24 | 7.68 | 5.43 | 2.92 (2.70 / 2.95) | 5.0 (6.0 / 8.2) | -2.4 (-1.4) | +0.4 | 0.47 (0.48) | 0.00 (0.00) | 0.87 | Rain on surface |
| sand | 35 | 16.24 | 8.87 | 9.96 | **3.12** (2.50 / 3.08) | 3.9 (5.3 / 6.3) | -4.2 (-1.0) | **+7.4** | 0.72 (0.71) | 0.03 (0.11) | 0.17 | Eruption |
| velcro | 21 | 13.70 | 3.46 | 4.68 | 1.42 (1.60 / 1.40) | 2.0 (4.3 / 2.9) | **+4.9** (+3.7) | -2.2 | 0.66 (0.66) | 0.00 (0.05) | 0.67 | Crack |
| zipper | 25 | 13.13 | 5.23 | 5.29 | 2.58 (2.63 / 2.12) | 4.3 (5.5 / 3.0) | +2.4 (+2.7) | -1.0 | 0.99 (0.85) | 0.00 (0.00) | 0.00 | Rain on surface |

Bold marks a failed target or a listener-level outlier. The `shipped`, `role`, `fitcore` and `real` rows are in the eval log (lines 180–256), and the per-clip rows are in `eval_clips.tsv`.

## Eval targets: 11 failed (phase 1: 10, phase 2a: 15)

These are eval quality targets, not the brief's gates. They are quoted from the log:

```
FAIL fire: events 3.71 not below the incumbents' 3.63
FAIL fire: crest error 8.8 dB > 6.0
FAIL fire: bed-to-grain +1.8 dB vs the real clips > +0.0
FAIL boiling: events 2.34 not below the incumbents' 2.20
FAIL hail: events 3.15 not below the incumbents' 3.04
FAIL hail: crest error 6.2 dB > 6.0
FAIL footsteps_gravel: events 2.66 not below the incumbents' 2.04
FAIL sand: events 3.12 not below the incumbents' 2.75
FAIL CLAP top-5 of the engine 0.59 < 0.6
FAIL CLAP top-1 of the engine 0.21 < 0.8 x real 0.61
FAIL AST hears static / noise / speech first in 20 engine renders
targets: 11 FAILED
```

Against phase 1:
- **Now passing:** cutlery fused, snow crest, leaves crest and rain_on_window crest.
- **New fails:**
  - Fire events and fire crest. Fire's calibration still ends 5 dB too peaky, and the held-out uploaders are heterogeneous (rates 4–128/s).
  - Hail and sand events, about 0.1 and 0.4 over their incumbents.
  - CLAP top-5, at 0.59 (just under 0.6).
- **Still failing:** the fire bed, boiling events, gravel events, hail crest, CLAP top-1 and AST.

The 20 AST-bad renders are:
- velcro: 5 Static
- zipper: 3 Static
- sand: 3 Hum, 1 Noise, 1 Static
- paper_tear: 2 Static
- boiling: 2 Music
- cutlery: 1 Music
- fire: 1 Static, 1 Speech

**Outliers.** The eval flags a render when any of these holds:
- the bed is more than +3 dB over the real clip's
- wobble is more than +3 dB
- harm is over 0.3
- the CLAP rank is 5 or worse
- AST hears noise or speech

547 engine and shipped renders of the 542 held-out clips are flagged. CLAP rank is most of it: keyboard, paper_tear and zipper are never in CLAP's top 5. Flagged renders per family:
- boiling 39, cutlery 10, fire 33
- footsteps_gravel 17, footsteps_leaves 39, footsteps_snow 12
- frying 44, hail 8, keyboard 48
- paper_crumple 39, paper_tear 28, plastic_bag 43
- rain 34, rain_on_surface 39, rain_on_window 23
- sand 41, velcro 20, zipper 30

The per-clip list is in the eval log, from line 260.

## Worst sounds and open weaknesses

1. **keyboard**, the worst for character.
   - CLAP never ranks a keyboard first or in its top 5 (0/36); it hears fire every time. AST hears "Eruption".
   - Four ringing-mode atoms did not change that.
   - The next step is a key-press model: a two-contact (down/up) event with a plastic body mode, rather than independent grains.
2. **Grain timbre across the board.** "A crackling fire" is CLAP's first wrong answer for 13 of the 17 non-fire presets. This, not rate or level, is what holds 17 presets at C.
3. **fire.** See the fire section. The engine has no hiss bed, but one preset cannot span the recordings, from sparse crackle to roaring beds. The proposal is a crackle family and a roar family, which needs a new role (flagged, not added).
4. **sand.** Wobble is +7.4 dB (2–20 Hz modulation too strong), events are 3.12 against 2.75, and AST hears "Hum" or "Eruption". CLAP top-5 is 0.17.
5. **footsteps_gravel events.** These are 2.66 against the role's 2.04. The calibration fits its own clips (1.20), but that does not carry over to other uploaders.
6. **velcro.** The bed is +4.9 dB, an audible-hiss outlier, and it has 5 AST "Static" renders. It is the main noise risk (see Hygiene).
7. **Caveats.**
   - Real-vs-real crest error is already 4–8.5 dB (snow 8.5), so the 6 dB crest target is near the metric's noise floor.
   - The refdist reference set contains the held-out recordings, which favours `real`.
   - The fitcore presets may have been fitted on held-out clips, which favours `fitcore`.
   - The tier thresholds are provisional (BRIEF-exit), so the raw numbers are kept in the table.

## Files off the box (not committed)

- **Listening set**, at `~/orb-listen/granular/` on the Mac. The top level is this phase's set:
  - Per sound, 3 real recordings by 3 different uploaders (`real1-3`), the shipped preset at the same length and seed (`preset1-3`), and the incumbent (`incumbent1-3`; zipper has none). That is 159 WAVs.
  - The first 6 s of each clip, mono, peak 0.5.
  - The files come from the eval's own fold checkpoints (no new fit). `index.md` lists them, and `FEEDBACK.md` has one section per sound.
  - The shipped preset was fitted on all the clips, these included, so this set favours it slightly. The held-out numbers are the ones above.
  - Earlier sets are in `2026-11-26-phase1/`, with its own FEEDBACK.md, and `2026-11-27-phase2b-eval/` (the eval's one-clip-per-sound set).
- **Evidence and eval outputs**, in `~/orb-results/granular/p2/`:
  - `evidence_granular.tsv`, `hygiene_granular.json` and `fire_bed.json`
  - `eval.json`, `eval_clips.tsv`, `eval_judges.json` and `eval_cost.json`
  - the fit, cost, noise, tests, pytest, eval, evidence and listen logs
  - `box/`, a copy of the whole box work directory except the fold checkpoints (2.1 GB of float16 audio, reproducible from the code), the embeddings and the analysis cache
- **The same box copy** is in the session scratchpad, at `granular/final/`.
- **Earlier outputs:** phase 2a is in `~/orb-results/granular/p2a/`, and phase 1 is in `~/orb-results/granular/`.
