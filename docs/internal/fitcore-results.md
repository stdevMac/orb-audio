# fitcore phase 4: results (run7, box orb2, 2026-11-27)

This file replaces the phase 3 results. Phase 3 numbers appear here only as the "before" column.

The phase 4 code is in the stage commits `f6754ce`, `645cbf6` and `2131c53`. The refitted presets are in the commit "Phase 4 refit (run7)". The core is `src/orb/render/engines/core.py`, md5 `033eb6ef894a`.

Every number below was computed on the box from held-out recordings: md5(id)[0] % 4 == 0, never used for fitting. Nothing was sampled. Each family is scored on every held-out clip the checker could use.

- Phase 3 = `real6.json`: phase 3 presets on the phase 3 core.
- Phase 4 = `real7.json`: run7 presets on the phase 4 core.

Box outputs are not in the repo. They are copied to `~/orb-results/fitcore/phase4/` on the Mac:

- `real7.*`, `proof7.*`, `noise7.txt`, `bench7.txt`, `user7_*.txt`;
- `p7_*` (the phase 4 checks) and `p5_table.md`, `p5_layers.txt`;
- `compat_rd/`, `compat/`;
- the test logs and the fitted presets.

## Gates

The gates were run on the final tree. See "Gates on the final tree" at the end.

## How to read the table

- **fused**: from `scripts/eval_fit_real.py`, the real-reference check.
  - 1.0 means the renders are as far from the held-out recordings as a *different* sound is. Lower is better.
  - **floor** is where held-out recordings land against each other. A good fit sits near its floor.
- **spectrum**: the mean absolute third-octave error (50 Hz-16 kHz), render minus real, in dB.
- **worst band**: the third-octave band with the largest error, as dB@Hz.
- **flags**: the checker's flags on the phase 4 presets. A measure is flagged when the median of the renders falls outside the 10-90 % range of the held-out recordings.

## Per-sound table (26 sounds, phase 3 → phase 4)

| sound | kind | held-out items | fused p3 | fused p4 | change | floor | spectrum dB p3 → p4 | worst band p3 → p4 | flags p4 (short) |
|---|---|---|---|---|---|---|---|---|---|
| glass_clink | event | 167 | 0.743 | 0.754 | +0.011 | 0.437 | 2.22 → 2.11 | -6.6@10079 → -5.3@62 | modulation |
| metal_hit | event | 136 | 0.929 | **0.776** | -0.153 | 0.633 | 10.68 → 6.46 | -19.7@62 → +14.4@1000 | +14.4 dB at 1 kHz; envelope, modulation |
| wood_knock | event | 281 | 0.690 | **0.612** | -0.078 | 0.287 | 3.08 → 3.40 | -9.8@62 → -10.7@50 | -10.7 dB at 50 Hz; modulation |
| ceramic_clink | event | 6 | 0.880 | 0.931 | +0.051 | 0.640 | 5.65 → 8.46 | -14.8@125 → +20.4@157 | +20.4 dB at 157 Hz; envelope, modulation; 6 items only |
| coin_drop | event | 142 | 0.931 | **0.809** | -0.122 | 0.350 | 1.96 → 2.98 | -6.0@50 → -6.8@50 | tail 4.2 dB cleaner; bursts +2.3 dB; envelope |
| door_slam | event | 144 | 0.710 | 0.754 | +0.044 | 0.308 | 1.82 → 2.56 | +7.2@16000 → -8.0@4000 | -8 dB at 4 kHz; modulation |
| water_drip | event | 46 | 1.176 | **0.960** | -0.216 | 0.405 | 3.35 → **8.00** | +8.3@794 → +16.4@1000 | +16.4 dB at 1 kHz; spectrum, envelope, modulation, fine |
| gravel_step | event | 8 | 0.992 | **0.864** | -0.128 | 0.363 | 4.29 → 2.82 | -8.6@3175 → +6.8@12699 | envelope; 8 items only |
| splash | event | 118 | 1.003 | 1.012 | +0.009 | 0.356 | 3.30 → 2.93 | -10.1@630 → -8.1@397 | fused past a different sound; envelope, modulation, fine |
| leaves_step | event | 4 | 0.877 | 0.908 | +0.031 | 0.380 | 8.77 → 9.73 | -27.4@50 → -32.2@50 | tail 35.6 dB cleaner; decay 10 vs 70 ms; bursts +27.8 dB; 4 items only |
| snow_step | event | 4 | 0.988 | **0.880** | -0.108 | 0.361 | 10.37 → 12.35 | +18.8@99 → -24.6@12699 | tail 27.3 dB cleaner; decay 48 vs 108 ms; bursts +27.8 dB; 4 items only |
| pouring_water | texture | 14 | 0.625 | **0.513** | -0.112 | 0.368 | 4.41 → 2.80 | +14.1@50 → -9.6@99 | -9.6 dB at 99 Hz |
| rain | texture | 32 | 0.459 | 0.512 | +0.053 | 0.284 | 3.97 → 4.86 | +8.1@125 → +9.9@125 | +9.9 dB at 125 Hz |
| fire_crackle | texture | 44 | 0.612 | 0.617 | +0.005 | 0.376 | 3.80 → 5.53 | +10.0@50 → +10.8@50 | +10.8 dB at 50 Hz |
| wind | texture | 23 | 0.537 | 0.652 | **+0.115** | 0.382 | 5.18 → 4.54 | +9.7@500 → +9.9@1260 | +9.9 dB at 1.26 kHz |
| engine_idle | texture | 23 | 0.474 | 0.518 | +0.044 | 0.349 | 5.52 → 8.20 | -12.8@5040 → -19.0@5040 | -19 dB at 5 kHz |
| paper_crumple | texture | 7 | 0.548 | 0.607 | +0.059 | 0.310 | 2.39 → 1.81 | +8.6@50 → +17.2@50 | quiet parts -5.9 dB; wobble 5.8 vs 4.0 dB; peaks -6.4 dB; 7 items only |
| stream | texture | 37 | 0.246 | **0.216** | -0.030 | 0.208 | 1.82 → 3.60 | -5.5@62 → -21.3@50 | -21.3 dB at 50 Hz |
| waves | texture | 24 | 0.189 | 0.205 | +0.016 | 0.241 | 0.94 → 0.66 | -3.8@79 → +2.1@198 | none |
| bubbles | texture | 23 | 0.493 | 0.549 | +0.056 | 0.384 | 3.40 → 4.98 | +7.3@250 → +12.4@10079 | +12.4 dB at 10 kHz |
| steam_hiss | texture | 14 | 0.702 | 0.735 | +0.033 | 0.479 | 3.08 → 5.96 | +7.6@79 → +15.1@79 | +15.1 dB at 79 Hz |
| fan | texture | 24 | 0.361 | 0.386 | +0.025 | 0.317 | 3.16 → 4.13 | +9.4@99 → +10.7@62 | +10.7 dB at 62 Hz |
| drill | texture | 20 | 0.748 | 0.881 | **+0.133** | 0.398 | 4.06 → 6.57 | +11.0@125 → +16.2@250 | +16.2 dB at 250 Hz; spectrum |
| vacuum | texture | 10 | 0.581 | **0.531** | -0.050 | 0.270 | 3.56 → 4.40 | +14.2@16000 → +21.5@16000 | +21.5 dB at 16 kHz; less tone than real |
| hail | texture | 1 | - | - | - | - | 6.03 → 7.41 | +21.4@62 → +17.6@79 | no reference class; 1 item, unreliable |
| sand | texture | 2 | 0.808 | **0.705** | -0.103 | 0.587 | 10.77 → 13.04 | -16.7@50 → +20.0@3175 | bed +10 dB above 5 kHz; too steady; 2 items, unreliable |

Summary of the table:

- **Events, 5 of 11 clearly better.** water_drip, metal_hit, gravel_step, coin_drop and snow_step improved by 0.11 to 0.22, and wood_knock by 0.08. glass_clink, splash and leaves_step are unchanged within 0.03. ceramic_clink (6 items) and door_slam are slightly worse.
- **Textures, 11 of 14 scored worse or unchanged.** drill (+0.13) and wind (+0.12) got clearly worse. The rest moved by less than 0.06 either way, except pouring_water and sand, which improved by 0.11 and 0.10.
  - The main cause is the phase 4 prototype choice. Textures now ship 1-3 prototypes chosen by low-band typicality and modulation depth. Phase 3 shipped 3 prototypes chosen by the fused score alone. The fused score pays for this.
- **Spectrum error rose in 16 of 26 sounds.** The biggest rises are water_drip (+4.7 dB), steam_hiss (+2.9), engine_idle (+2.7), drill (+2.5), ceramic_clink (+2.8) and stream (+1.8).

The full block, with every measure and the five lowest third-octave bands for each sound, is `p5_table.md` in the results folder.

## The seven phase 4 scope points

### 1. Texture event layers (the fire complaint)

**Done:**

- The keep rule for an event layer is now `library.event_layer_test`. An event layer stays when all three of these hold:
  - the median evd ratio is under 1;
  - the median fused ratio is at most 1;
  - at least a third of the splittable clips could test it.
- The old 5 % margin on the fused score could not see crackles. In it, the quantile and modulation terms of the averaged band envelopes outweigh a 1 ms click 20 dB over the bed. A synthetic known answer shows the score can see clicks; on real clips it is outweighed.
- The event fit now splits the bed from the events. Before this, the bed under an event layer came out about 8 dB too loud.

**Result: no texture ships an event layer.** Phase 3 shipped one (steam_hiss).

The test recomputed from the run7 caches (`p5_layers.txt`):

| family | tested clips | median evd ratio | median fused ratio | outcome |
|---|---|---|---|---|
| fire_crackle | 18/18 | 1.049 | 0.981 | fails only the evd condition |
| paper_crumple | 15/15 | 0.838 | 1.025 | fails only the fused condition |
| pouring_water | 18/18 | 0.984 | 1.042 | fails only the fused condition |
| hail | 4/7 | 0.960 | 1.145 | fails only the fused condition |
| every other family | - | above 1 | above 1 | fails both |

Fire measures from `user7_fire.txt` (family draws against all real fire clips):

| measure | phase 3 | phase 4 | real median | real IQR |
|---|---|---|---|---|
| bed level | -5.25 dB | -4.96 dB | -11.05 dB | -17.0 to -6.1 |
| bursts over the bed | 14.6 dB | 13.0 dB | 20.3 dB | 13.9 to 28.5 |
| 2-20 Hz modulation | 2.23 | 2.23 | 3.52 | 2.53 to 4.6 |

So the fire bed is **not fixed**:

- The bed is still 6.1 dB above the real median.
- The crackles stand 7.3 dB less far over the bed than in real fires. In phase 3 they were 5.7 dB short.

### 2. The low-band error

**Done:**

- Event fits are high-passed at 20 Hz (`segment.subsonic`). A known-answer test shows infrasound in a recording used to make the lowest band's background 12 dB too high, which hid low modes.
- Texture prototypes must be typical in their low band (`low_typical`, family 25-75 %, slack 1 dB). The texture chain alone reproduces the low band within 1.3 dB, so for textures the cause was prototype choice.

**Results:**

| family | low band p3 → p4 |
|---|---|
| metal_hit | -19.7 dB → -2 to -6 dB at 50-100 Hz |
| pouring_water | +14.1 dB → -0.5 dB at 50 Hz |
| glass_clink | about the same |
| wood_knock | about the same |

**Not fixed:**

- In most textures, one band between 50 and 125 Hz is still 10-21 dB off: fire, rain, steam_hiss, fan, paper, stream, hail.
- ceramic_clink (+20 dB at 157 Hz) and water_drip (now worse at 50-125 Hz) moved the wrong way.
- A 20 Hz high-pass moves the held-out low thirds by only -0.2 dB at the median. So the real low band is not leakage from below 20 Hz, and the remaining error is in the band model or the fine spectrum. It is still not traced.

### 3. Unstable harmonic layer

**Done:**

- The fitter caps shimmer at `SHIM_MAX` = 9.4 dB, the p90 of 93 clean harmonic clips in a corpus of 1327 measured clips.
- The renderer clips the shimmer exponent at `SWING_MAX` = 14.2.

**Results:**

- The drill fit of clip 386257 used to peak at 285. It is now a test case (`tests/data/fit_drill_386257.json`).
- The new corpus test `test_no_fit_of_any_corpus_clip_renders_above_full_scale` runs on the run7 caches on the box and passed in the full suite.
- In `proof7`, the worst held-out texture fit peaks are 0.59-1.08:
  - waves 1.08 and fan 1.05 are just over full scale;
  - drill is 0.89.
- Shipped texture peaks are at most 0.63.

### 4. Event peaks bounded

**Done:**

- The level, residual, transient and contact draws are clipped at ±2 SD.
- A drawn hit is set to its prototype's peak moved by its level draw (`drawn_peak`).
- The gain is calibrated exactly: 0.8 / (peak0 × 10^(2 SD/20)).
- The vary-0 prototype of a family with spreads is set to its own nominal peak.

**Results** (`p7_ep_{a,b,c}`, 2000 draws on seeds nobody calibrated on, every event family):

- The maximum is **0.800** and p99.9 is 0.800. No draw is over 0.9.
- Phase 3 on the same check: max 1.32-9.61, and 0.2-1.35 % of draws over 0.9. door_slam was the worst at 9.61.
- The vary-0 prototype on 64 other noise streams has max = min = its nominal peak for every prototype. Phase 3 had gravel at 1.41.
- No limiter is needed.

### 5. Texture modulation (the fan and drill complaints)

**Done:**

- Texture prototypes must sit inside the family's 2-20 Hz modulation range (p25-p75 per band).
- The range is measured on every training clip: `mod_reference`, the first 12 s of the steady span.
- `MIN_TEX_PROTOS` = 2.

**Results** (`p7_modsel.jsonl`): prototypes inside the range in all four bands.

| family | phase 3 | phase 4 |
|---|---|---|
| fan | 1 of 3 | **3 of 3** |
| drill | 0 of 3 | **1 of 1** |
| engine_idle | - | 2/2 |
| rain | - | 2/2 |
| vacuum | - | 1/1 |
| steam_hiss | - | 1/1 |
| stream | - | 1/1 |
| bubbles | - | 1/1 |
| wind | - | 2/3 |
| pouring_water | - | 2/3 |
| sand | - | 1/2 |
| waves | - | 1/3 |
| paper_crumple | - | 1/3 |
| fire_crackle | - | **0/2** |
| hail | - | **0/1** |

Fan, from `user7_fan.txt`:

| measure | phase 3 | phase 4 | real |
|---|---|---|---|
| family modulation | 1.39 | 1.53 | 1.56 |
| mid band | 1.53 | 1.11 | 1.12 |
| top band | 0.5 | 0.78 | 1.02 |

The fan prototypes' mid bands (1.56, 0.99, 1.18) are all inside the IQR of 0.78-1.82.

Drill: the family modulation is 2.02 against a real 2.46 (IQR 1.66-4.19). The single prototype is at 1.8-2.2 in every band, inside the range.

**The fused score did not follow.** Drill got worse (0.75 → 0.88, +16 dB at 250 Hz) and fan is slightly worse (0.36 → 0.39). Modulation is fixed, but the prototypes that pass the gate are worse on spectrum.

### 6. The worst sounds

**Done:**

- Later contacts are fitted as hits, so the fit no longer mistakes them for beating.
- The fit is refitted before the first rise.
- An ev gate in prototype selection stops ringing drips.

**Results:** see the table above.

| sound | fused p3 → p4 | other measures |
|---|---|---|
| water_drip | 1.18 → 0.96 | tonal ratio 0.60 → 0.40 (real 0.03); t20 65 → 40 ms (real 32.5) |
| gravel_step | 0.99 → 0.86 | tail and bed/event ratio now in range |
| coin_drop | 0.93 → 0.81 | |
| metal_hit | 0.93 → 0.78 | |
| snow_step | 0.99 → 0.88 | |
| splash | 1.00 → 1.01 | |
| leaves_step | 0.88 → 0.91 | |

**Not fixed:**

- splash is unchanged.
- leaves_step and snow_step still have tails 27-36 dB cleaner than real. For snow that is the recording's noise floor, which the no-noise rule keeps out of the fit.
- leaves_step has 1 usable held-out clip. It is limited by data, not by the fit.

Datasets that would give the step families 20 or more held-out items have been named for the user. Nothing was downloaded.

### 7. Package compatibility

The five package trees (game:air, liquids, granular, rotary, solids) all carry the packages' core, md5 `afdbef2f527c`. Phase 4 changes the core to `033eb6ef894a`.

- No signature is removed and no default is changed.
- One keyword is added: `render_texture(even=False)`, which is used for fitting only.
- New names: N_FINE, fine_*, N_PHASE, swell_*, EV_PROBS, _even_spec, SHIM_MAX, SWING_MAX, NOMINAL_SEED, drawn_peak.
- Behaviour changes for every package:
  - drawn hits are now peak-normalised;
  - draws are clipped at ±2 SD;
  - the vary-0 prototype of a family with spreads is set to its nominal peak.

The compatibility results (box orb2, 27 Nov, final core `033eb6ef894a`; `compat/compat.txt`, `compat_rd/compat_rd_cmp.txt`):

**Renders (`compat.sh`).** Every package tree was rendered twice: on its own core (`afdbef2f527c`) and with only the core swapped for the phase 4 core. Each preset was rendered at several seeds and the hashes compared.

| package | its own presets | bit-identical | the 26 fitted presets carried in that tree |
|---|---|---|---|
| game (air) | 8 presets, 24 renders | 24 | 60 of 104 bit-identical |
| granular | 18 presets, 54 renders | 54 | 60 of 104 |
| liquids | 14 presets, 42 renders | 42 | 60 of 104 |
| rotary | 14 presets, 42 renders | 42 | 60 of 104 |
| solids | 77 presets, 231 renders | 231 | 60 of 104 |

- **All 393 package-engine renders are bit-identical.** There were 0 errors.
- The only renders that differ are the 44 per tree that belong to the 11 *event* presets in the old `fits/` set: 220 of 913 in total.
  - These are expected, because phase 4 changes how a drawn hit is drawn.
  - Those old event presets render on the new core with peaks of 0.25-2.9. They were never calibrated for it.
  - The 15 texture presets render bit-identically.
- The result is the same as the earlier run against core `f42dd70d5987`.

**Real-reference check (`compat_rd`).** The 11 event presets of the package trees were scored on the same full held-out check through both cores:

| event | fused, old core | fused, phase 4 core |
|---|---|---|
| glass_clink | 0.806 | 0.797 |
| metal_hit | 0.919 | 0.919 |
| wood_knock | 0.675 | 0.674 |
| coin_drop | 0.992 | 0.993 |
| ceramic_clink | 0.852 | 0.852 |
| door_slam | 0.719 | 0.717 |
| water_drip | 1.176 | 1.173 |
| gravel_step | 0.992 | 0.992 |
| splash | 1.011 | 1.011 |
| leaves_step | 0.877 | 0.877 |
| snow_step | 1.008 | 1.008 |

The median change is +0.000 (min -0.009, max +0.001). All 11 are within 0.02. So **the new core does not change how real those presets sound.** It changes only their seeds' draws and peaks.

- How the first run failed: `treeC_old` imports phase 3 names (`N_FINE` and others) from the core, and the packages' core lacks them. The old run therefore died with an `AttributeError` after 2 s.
- The rerun adds only the missing names to the old core and asserts that `render` is still the old core's.

**Conclusion.** A package can take the phase 4 core without changing any of its own sounds. It must then also take the phase 4 event presets, or its old event presets lose their peak calibration.

## Speed

`bench7.txt`, in ms per second of stereo audio:

- Textures are unchanged at 32-35 ms. steam_hiss went from 61 to 33 ms.
- **Events are about 2× slower:** 84-243 ms, and snow_step 423 ms. Phase 3 was 46-93 ms.
  - The cause is that a drawn hit is rendered twice: once at vary 0 on the same noise for `drawn_peak`, and once as drawn.

## Open weaknesses

1. **Textures went backwards on the fused score.** drill (+0.13) and wind (+0.12) are the clearest cases.
   - The new prototype gates (low band, modulation, `MIN_TEX_PROTOS`) pick prototypes that are typical on their own measure but further from real overall.
   - 6 texture families now ship a single prototype.
   - The gates need a fused-score guard. For example, take the gated set only when it is not worse than the ungated set on held-out fused.
   - For now the per-sound choice works around this: those 10 textures ship their phase 3 fit (see "Per-sound choice"). The phase 4 fitter itself is not fixed.
2. **The fire bed is not fixed.** fire_crackle ships phase 3, whose bed is no better (-5.25 dB, against a real -11.05). The bed is 6.1 dB too loud and the crackles 7.3 dB too low over it. No texture ships an event layer.
   - fire_crackle fails the new rule only on the evd ratio (1.049).
   - fire_crackle has 0 of 2 prototypes inside its modulation range.
3. **The low band is still 10-21 dB off in most textures.** It got worse in steam_hiss (+15 dB at 79 Hz), paper (+17 at 50), stream (-21 at 50) and ceramic_clink (+20 at 157). The cause is not traced.
4. **The water_drip spectrum is worse** (mean error 3.4 → 8.0 dB, +16 dB at 1 kHz), even though its fused score improved.
5. **splash, water_drip, ceramic_clink, leaves_step, snow_step and gravel_step are still near "a different sound"** (fused 0.86-1.01).
   - The three step families and hail and sand have 1-8 held-out items. Their numbers are indicative only.
6. **Events render about 2× slower** than in phase 3, because of the double render for `drawn_peak`.
7. **Two held-out texture fits peak just over full scale** in `proof7` (waves 1.08, fan 1.05). Shipped presets are fine.
8. **The phase 3 three-part fit itself loses realism.** The solids package's B-split measured this, and it is the main target for a phase 5. The proposal is in the hand-back report; it has not been started.

## Per-sound choice: phase 3 or phase 4

Phase 4 is taken per sound, by evidence. This choice was accepted, and the tree now ships it: `src/orb/render/fits/_choice.py`, checked by `tests/test_fit_choice.py`.

| sound | fused p3 | fused p4 | take | why |
|---|---|---|---|---|
| glass_clink | 0.743 | 0.754 | p4 | Fused is within noise and the spectrum is better. p3 peaks reach 3.31. |
| metal_hit | 0.929 | 0.776 | p4 | Better. |
| wood_knock | 0.690 | 0.612 | p4 | Better. |
| ceramic_clink | 0.880 | 0.931 | p4 | Worse, but only 6 items, and the p3 preset is not peak-bounded (2.22). |
| coin_drop | 0.931 | 0.809 | p4 | Better. |
| door_slam | 0.710 | 0.754 | p4 | Worse by 0.044, but p3 peaks reach 9.61 of full scale. |
| water_drip | 1.176 | 0.960 | p4 | Better. |
| gravel_step | 0.992 | 0.864 | p4 | Better. |
| splash | 1.003 | 1.012 | p4 | Unchanged, and p3 peaks reach 3.39. |
| leaves_step | 0.877 | 0.908 | p4 | Within noise on 4 items, and p3 peaks reach 1.88. |
| snow_step | 0.988 | 0.880 | p4 | Better. |
| pouring_water | 0.625 | 0.513 | p4 | Better. |
| rain | 0.459 | 0.512 | p3 | Worse. |
| fire_crackle | 0.612 | 0.617 | p3 | Equal on fused, spectrum worse (3.8 → 5.5 dB), the bed is no better. |
| wind | 0.537 | 0.652 | p3 | Worse. |
| engine_idle | 0.474 | 0.518 | p3 | Worse. |
| paper_crumple | 0.548 | 0.607 | p3 | Worse. |
| stream | 0.246 | 0.216 | p4 | Better. |
| waves | 0.189 | 0.205 | p3 | Worse by 0.016, within noise. Keep the version the user has heard. |
| bubbles | 0.493 | 0.549 | p3 | Worse. |
| steam_hiss | 0.702 | 0.735 | p3 | Worse; spectrum 3.1 → 6.0 dB. |
| fan | 0.361 | 0.386 | p4 | Worse by 0.025, but it fixes the user's "sounds like bubbles" complaint (modulation inside the range on 3 of 3 prototypes). |
| drill | 0.748 | 0.881 | p3 | Much worse (+16 dB at 250 Hz). The modulation fix does not pay for that. |
| vacuum | 0.581 | 0.531 | p4 | Better. |
| hail | - | - | p3 | No reference class. Spectrum 6.0 → 7.4 dB, on 1 item. |
| sand | 0.808 | 0.705 | p4 | Better (2 items). |

The rule:

- **Events always take p4**, because only the p4 event presets are peak-calibrated for the p4 core.
- **A texture takes p4** when its fused score is better by more than 0.02, or when it fixes a user complaint.

That gives 11 events + 5 textures (pouring_water, stream, fan, vacuum, sand) = 16 sounds on phase 4. The 10 on phase 3 are rain, fire_crackle, wind, engine_idle, paper_crumple, waves, bubbles, steam_hiss, drill and hail.

**How the tree builds with a per-sound choice:**

- Each fitted preset is its own generated file, `src/orb/render/fits/<name>.py`. The phase 3 set is the same as commit `2131c53` (`fits_out` on the box), and the phase 4 set is commit "Phase 4 refit (run7)".
- So a per-sound choice means checking in the chosen file for each sound. No second code path is needed.
- The table `src/orb/render/fits/_choice.py` records, for each sound, the phase and the md5 of its file. `tests/test_fit_choice.py` fails when a file and its row disagree. A refit must update the row.
- The 15 phase 3 texture presets render bit-identically on the phase 3 tree and on the phase 4 core: 60 of 60 renders (`final/p3hash.txt`). The 11 phase 3 event presets do not (0 of 44), which is why events take phase 4.
- `tests/data/render_baseline.json` holds no fitted preset (its cases are the site specs, the hand-written roles and the old textures). So it does not change for any choice, and stays bit-identical as long as the core is the phase 4 core.

## The shipped mixed set on the full held-out check

`final/realmix.json` scores the shipped set (16 on phase 4, 10 on phase 3) as a whole, on orb2 on 27 Nov, with embeddings on.

- **Every sound scored exactly what its chosen phase scored alone**, to three decimals (`realmix_cmp7.txt`, `realmix_cmp6.txt`). So the choice contradicts no sound's own best on fused.
- Against all of phase 4, the mixed set is better on 7 sounds (by 0.016-0.133) and worse on none.
- Against all of phase 3, it is better on 10 sounds and worse on 5:
  - four events kept on phase 4 for their peaks: glass_clink +0.011, ceramic_clink +0.051, door_slam +0.044, leaves_step +0.031;
  - fan +0.025, taken for the user's complaint.
- Secondary measures disagree with the fused verdict for some phase 3 sounds:
  - wind: combined 2.02, against phase 4's 1.43;
  - paper_crumple: spectrum 2.39 dB, against 1.81;
  - waves: spectrum 0.94 dB, against 0.66.

  The choice follows fused. This is stated here, not hidden.

**Tiers** use the gap = fused minus the real floor (lower is better):

| tier | meaning | gap |
|---|---|---|
| T1 | at the real floor | at most 0.10 |
| T2 | close | at most 0.25 |
| T3 | off | at most 0.45 |
| T4 | far | over 0.45 |

**Outliers** are the checker's flags on the shipped set. Sounds with fewer than 10 held-out items are marked in bold and are unreliable.

| sound | phase | items | fused | floor | gap | tier | outliers flagged |
|---|---|---|---|---|---|---|---|
| stream | 4 | 37 | 0.216 | 0.208 | 0.008 | T1 | -21.3 dB at 50 Hz |
| waves | 3 | 24 | 0.189 | 0.241 | -0.052 | T1 | none |
| fan | 4 | 24 | 0.386 | 0.317 | 0.069 | T1 | +10.7 dB at 62 Hz |
| bubbles | 3 | 23 | 0.493 | 0.384 | 0.109 | T2 | events buried (bursts 2.6 dB short); +7.3 dB at 250 Hz |
| sand | 4 | 2 | 0.705 | 0.587 | 0.118 | T2 | **2 items**; bed +10 dB above 5 kHz; too steady; +20 dB at 3.2 kHz |
| engine_idle | 3 | 23 | 0.474 | 0.349 | 0.125 | T2 | -12.8 dB at 5 kHz |
| metal_hit | 4 | 136 | 0.776 | 0.633 | 0.143 | T2 | +14.4 dB at 1 kHz; envelope and modulation as far as a different sound |
| pouring_water | 4 | 14 | 0.513 | 0.368 | 0.145 | T2 | -9.6 dB at 99 Hz |
| wind | 3 | 23 | 0.537 | 0.382 | 0.155 | T2 | +9.7 dB at 500 Hz |
| rain | 3 | 32 | 0.459 | 0.284 | 0.175 | T2 | +8.1 dB at 125 Hz |
| steam_hiss | 3 | 14 | 0.702 | 0.479 | 0.223 | T2 | +7.6 dB at 79 Hz |
| fire_crackle | 3 | 44 | 0.612 | 0.376 | 0.236 | T2 | +10 dB at 50 Hz; bed about 6 dB too loud (`user7_fire`) |
| paper_crumple | 3 | 7 | 0.548 | 0.310 | 0.238 | T2 | **7 items**; wobble 6.5 vs 4.0 dB; bursts +5.3 dB; +8.6 dB at 50 Hz |
| vacuum | 4 | 10 | 0.531 | 0.270 | 0.261 | T3 | +21.5 dB at 16 kHz; less tone than real |
| ceramic_clink | 4 | 6 | 0.931 | 0.640 | 0.291 | T3 | **6 items**; +20.4 dB at 157 Hz; envelope and modulation as far as a different sound |
| glass_clink | 4 | 167 | 0.754 | 0.437 | 0.317 | T3 | modulation as far as a different sound |
| wood_knock | 4 | 281 | 0.612 | 0.287 | 0.325 | T3 | -10.7 dB at 50 Hz; modulation as far as a different sound |
| drill | 3 | 20 | 0.748 | 0.398 | 0.350 | T3 | +11 dB at 125 Hz |
| door_slam | 4 | 144 | 0.754 | 0.308 | 0.446 | T3 | -8 dB at 4 kHz; modulation as far as a different sound |
| coin_drop | 4 | 142 | 0.809 | 0.350 | 0.459 | T4 | tail 4.2 dB cleaner; bursts +2.3 dB; envelope as far as a different sound |
| gravel_step | 4 | 8 | 0.864 | 0.363 | 0.501 | T4 | **8 items**; +6.8 dB at 12.7 kHz; envelope as far as a different sound |
| snow_step | 4 | 4 | 0.880 | 0.361 | 0.519 | T4 | **4 items**; events stick out: bursts over bed +27.8 dB; tail 27.3 dB cleaner; decay 48 vs 108 ms; -24.6 dB at 12.7 kHz |
| leaves_step | 4 | 4 | 0.908 | 0.380 | 0.528 | T4 | **4 items**; bursts over bed +27.8 dB; tail 35.6 dB cleaner; decay 10 vs 70 ms; -32 dB at 50 Hz |
| water_drip | 4 | 46 | 0.960 | 0.405 | 0.555 | T4 | +16.4 dB at 1 kHz; spectrum, envelope, modulation and fine all as far as a different sound |
| splash | 4 | 118 | 1.012 | 0.356 | 0.656 | T4 | fused past "a different sound"; -8.1 dB at 397 Hz |
| hail | 3 | 1 | - | - | - | - | **1 item, no reference class**; bursts +11.3 dB; +21.4 dB at 62 Hz |

Tier counts: T1 3, T2 10, T3 6, T4 6, and 1 unscored (hail). All six T4 sounds are events on phase 4.

- snow_step (phase 4) is the sound at fused 0.880 against a real floor of 0.361, with "events stick out: bursts over bed +27.8 dB". leaves_step (phase 4) has the same flag.
  - In both, the rendered step is clean. The real step is long and sits in its recording's noise floor, and the no-noise rule keeps that floor out of the fit, so part of this gap is by design.
  - Each has only 4 held-out items.
  - Phase 3 was no better for snow_step (0.988). leaves_step was 0.877 on phase 3, which is within noise on 4 items, and phase 3 is not peak-bounded.

## Gates on the final tree

**The phase 4 tree with all 26 presets on phase 4** (stage commit `b65c247`, core `033eb6ef894a`; box `final/`, 27 Nov):

- `scripts/eval_noise.py`: `targets: OK`
- `tests/test_render_baseline.py`: `188 passed in 87.01s (0:01:27)` (bit-identical)
- full suite: `1734 passed, 14 skipped, 12 warnings in 2352.06s (0:39:12)`

**The shipped mixed tree** (10 texture fits back on phase 3, plus `_choice.py` and its test; orb2, 27 Nov):

- `scripts/eval_noise.py`: `targets: OK`
- `tests/test_fit_choice.py` + `tests/test_render_baseline.py`: `191 passed in 72.22s (0:01:12)` (the 188 baseline cases are unchanged, as expected: no fitted preset is in the baseline)
- full suite on the mixed tree (orb2 `final/mixfull.log`, `mixfull.end` = `rc=0`): `1737 passed, 14 skipped, 12 warnings in 2229.11s (0:37:09)`. This is the fitcore stage tree's own `tests/` (the mixed phase 3/4 fits), not v2 with all the packages. That larger suite is the ruler tree's 2344.

`final/final.end` says `FAIL realmix`. That came only from the mix step's first launch: `waitmem.sh` was called as an executable, but it is not one. The gates in that run passed (`gates.fail` is empty). The mix step was rerun with `bash waitmem.sh` (`realmix.sh`, `realmix.end` = OK).

# fitcore phase 5 (orb2, 2026-11-27/28; in progress)

Stage commits so far:

- `d293a8e`: dense step events and the curated reference lists
- `540833e`: `_choice.py` and its test extended to phase 5
- `fda6927`: the fire bed and burst step

The nominal-peak cache and this note come next. The full run is `p5/run.sh` (marker `p5/run.end`). The 26-row table, the gates and the choice are filled in when it ends.

## Content between hits: the stored residual envelope (interface)

The core function is `orb.render.engines.core.render_renv`. This interface is meant to stay stable. Solids can call it without importing anything from the fit package.

```python
render_renv(renv: dict, room: int, sr: int, rng: np.random.Generator, *,
            amp_db=None, stretch=1.0, octaves=0.0, atk=0.0005, coh=None, channels=2)
    -> (left, right)        # channels=2; (mono, None) for channels=1; each `room` samples
```

- **`renv`** is the stored field: `{"bands": B, "hop": h, "frames": F, "lo": dB, "step": 0.5, "data": base64(zlib(F x B uint8))}`.
  - Byte (k, b) is the code difference from frame k-1, mod 256. Code 0 is silence; code c ≥ 1 is `lo + (c-1)·step` dB of mean band power over [k·h, (k+1)·h).
  - The bands are the B ERB bands of `Bank(.., B)`, centred at `band_centers(B)`.
  - Power is in peak-1 units: the event it was fitted on peaks at 1.
- **Rendering.** Each band's power is interpolated linearly between frame centres. It is held before the first centre and falls to 0 at F·h. Its square root shapes the band's noise carrier. The attack ramp is a sin² over `atk` s. Nothing is rendered after `room`.
- **Controls.**
  - `amp_db(fc) -> dB` per band centre: the gain.
  - `stretch`: scales the time axis (the hop).
  - `octaves`: moves the envelope along the bands, in dB. A cell that lands below `lo` is silent.
  - `coh`: per-band left/right coherence. The default is mono-source coherence: 1 below 150 Hz, falling to 0.6 above 2 kHz.
- **Random stream.** The draws do not depend on the stored levels. A silent band still draws its carrier, so changing one band does not reshuffle the others.
- **Helpers.**
  - `core.renv_encode(power[B, F], hop) -> renv`: a 120 dB range under the loudest cell, 0.5 dB codes.
  - `core.renv_decode(renv) -> power[B, F]`: cached on `data`.
  - `core.renv_band_env(P_b, hop, t)`: the interpolation alone.
- **Fitting** (fit side, not needed at render time). `orb.fit.event.fit_renv(x, inst, peak, at, sr, floor, bands, hop)`:
  - the recording less the event's rendered modes and transients, from `at`, in peak-1 units;
  - minus the recording's stationary floor (`segment.noise_floor`, the quietest fifth of the frames);
  - a cell that does not stand `RENV_FLOOR_DB` = 3 dB over the floor is stored silent. A recording's hiss or room tone is never stored, so it is never rendered.
- **Inside events** (`render_event` → `_event_renv`).
  - When an instance carries `renv` and `"resid"` is among `parts`, the envelope replaces the parametric residual of every contact of the instance: the main contact and each `hits` entry.
  - Modes and transients are unchanged.
  - Size, damping, effort, hardness, tilt and the residual's level draw act on it as on the parametric residual: `stretch = size / damping^0.5`, `octaves = -log2(size)`, and the contact-gain ratio goes into `amp_db`.
- **Morph.** `morph` drops `renv`. A morph between two instances falls back to their parametric `resid`, which every phase 5 instance still carries.
- **How solids would use it.** Fit one envelope per clip with `fit_renv`, or with `renv_power` + `renv_encode` on any residual. Store it on the solid's instance. At render time call `render_renv(renv, n - at, sr, rng, amp_db=..., channels=2)`, scale it by the hit level, and add it at `at`.
  - Neither `engines/solids.py` nor the solids fits were touched (solids phase 3 is on orb7).

## Sweep: bands × hop (coin_drop, metal_hit, gravel_step; held-out check without the embedding)

Setup:

- Box `p5/sweep/<B>x<H>/`. Every configuration has its `OK`, `real.txt`, `real.json` and `rtime.json`, with all three sounds.
- `sweep.log` shows `waitmem.sh: No such file or directory`. That came from the script's opening gate (`waitmem.sh 2 true`, a no-op command), so no step was skipped. The path is fixed in `sweep.sh`, which was moved over from `sweep.sh.next` after the sweep ended.
- The sweep tree still had the plain (non-dense) step events, so gravel_step was checked on 8 items.
- In the table below, lower is better. Each cell is score / ceiling. `fit` is the preset size; `ms` is the render time of one event while 3 sweep jobs ran.

| setting | coin_drop | metal_hit | gravel_step | sum | fit KB (coin / metal / gravel) | ms (coin / metal / gravel) |
|---|---|---|---|---|---|---|
| phase 4 (no renv) | **1.721** / 2.45 | 1.687 / 1.739 | 1.869 / 2.196 | 5.277 | 7.6 / 6.6 / 6.1 | 285 / 135 / 279 |
| 40×4 | 1.867 | 1.389 | **1.780** | **5.036** | 17.1 / 17.2 / 13.2 | 146 / 147 / 146 |
| 40×8 | 1.856 | 1.407 | 2.001 | 5.264 | 14.4 / 13.0 / 12.1 | 133 / 153 / 139 |
| 40×16 | 2.027 | 1.433 | 2.717 | 6.177 | 12.9 / 10.2 / 9.1 | 136 / 145 / 134 |
| 80×4 | 1.846 | 1.224 | 2.154 | 5.224 | 28.3 / 19.8 / 19.7 | 174 / 157 / 177 |
| 80×8 | 1.873 | 1.335 | 2.230 | 5.438 | 18.6 / 13.9 / 13.3 | 177 / 187 / 180 |
| 80×16 | 2.098 | **1.161** | 2.534 | 5.793 | 15.4 / 11.3 / 10.5 | 189 / 183 / 183 |
| 120×4 | 1.931 | 1.183 | 2.156 | 5.270 | 31.2 / 32.0 / 25.7 | 220 / 223 / 211 |
| 120×8 | 1.911 | 1.184 | 2.369 | 5.464 | 25.3 / 20.4 / 27.2 | 222 / 233 / 191 |
| 120×16 | 2.187 | 1.180 | 2.595 | 5.962 | 16.5 / 14.0 / 8.3 | 149 / 137 / 135 |

What the sweep shows:

- **Chosen setting: 40 × 4 ms.** It has the lowest sum and the best gravel score, metal_hit improves by 0.30, the fits are 13–17 KB and render time is the lowest.
- **metal_hit** gains most from more bands. **gravel_step** wants the short hop: its grains are 4 ms apart.
- **coin_drop is worse with any stored envelope** (1.85–2.19 against 1.72). The per-sound choice keeps coin_drop on phase 4 unless the full run says otherwise.
- **Size and time.** A fit grows by 2–2.6× at 40×4. Render time does not grow: one stored envelope replaces the parametric residual of every contact.

## Round trip: draw scatter or bias? (40×4, 4 envelopes per sound, 48 draws each, box `p5/bias.json`)

Method: `render_renv` with no gain, then measured again with `event.renv_power` at the stored bands and hop. The error is measured against the stored power, in dB, over live cells.

| sound | one draw: median / p90 abs | mean of 48 draws: median / p90 abs | per-band bias (mean over draws and frames) |
|---|---|---|---|
| coin_drop | +0.2..+0.7 / 7.6–8.1 | +0.7..+0.9 / 5.0–6.0 | −2.8 .. +5.3 dB |
| metal_hit | −0.3..+0.2 / 7.0–7.6 | +0.4..+0.8 / 3.7–5.3 | −2.0 .. +5.1 dB |
| gravel_step | +0.1..+0.5 / 7.1–7.9 | +0.6..+0.8 / 4.2–5.6 | −1.4 .. +5.1 dB |

What the round trip shows:

- **Part of the error is scatter, part is not.**
  - Averaging 48 draws should cut pure scatter about 7×. The p90 only falls from about 7.5 dB to 4–6 dB.
  - About +0.4..+0.9 dB of overall level bias remains, and the per-band error spans about −3..+5 dB.
- **The likely cause is how the envelope is measured and interpolated, not the noise draw.**
  - The linear interpolation between frame centres smears sharp onsets into the neighbouring frames, so peaks lose level and the frames around them gain.
  - The bands of the render filterbank overlap those of the measuring one.
- **Not fixed yet.** The fix is one correction pass in `fit_renv`: render, measure, then divide the stored envelope by the measured-to-stored ratio before encoding. This is a fit-side change that needs a refit. It is listed under open items.

## Speed

Measured before changing anything, with cProfile over 8 renders of each 40×4 preset (`p5/bias.json`):

- `render_renv` itself takes about 0.07 s per call: per-band carrier ifft 36–37 %, `Bank.add` fft + taper 41–42 %, the decode and interpolation under 5 %.
- Half of every drawn event's time was `drawn_peak`. It renders the prototype again on `NOMINAL_SEED` to set the drawn hit's peak, and does so for every event, with renv or without, and also for a vary-0 prototype of a family.

Change: `core.nominal_peak`. The nominal peak depends only on the instance's parameters, the controls, `n` and `sr`, so it is now cached on those (512 entries). The output is bit-identical (checks in `p5/peak_base.log`, `p5/peak_fit.log`).

Times are the best of the `rtime.py` runs on orb2, one process while the full run used 3 CPUs. The parametric resid has no renv; the stored envelope is 40×4.

| | coin_drop before → after | metal_hit before → after | gravel_step before → after |
|---|---|---|---|
| phase 4 presets (parametric resid) | 280 → 140 ms | 131 → 68 ms | 284 → 145 ms |
| phase 5 presets (stored envelope 40×4) | 138 → 68 ms | 141 → 69 ms | 140 → 68 ms |

## Steps: why snow_step printed nothing

`library.clip_events` returned no events for any clip that `segment.kind` calls a texture. A walk recording is one: steady steps with continuous crunch.

| step sound | training clips with events, before | training clips |
|---|---|---|
| snow_step | 4 | 23 |
| leaves_step | 5 | 28 |
| gravel_step | 15 | 33 |

The smoke check used the first three training clips, and none of the three snow clips had events.

Fix (`d293a8e`): `clip_events(..., dense=True)` skips the texture test, so the onsets of a walk are taken as events. It is on for the three step families (`FAMILIES[..]["dense"]`), in the fit and in the held-out check. Clip 94322: 0 events before, 4 after (the `max_events` cap).

Because the step items changed, phases 3 and 4 are checked again on the same items (`real3c` and `real4c` in the full run).

## Curated reference lists (`src/orb/fit/curated.json`, from the box store's FSD50K metadata; no downloads)

The lists were built from the FSD50K dev/eval metadata in the store (`p5/curate.py`):

- regex rules for the material and the action;
- voice labels excluded, and other families' labels excluded;
- added clips go only to the held-out side, from a hand-checked allowlist. The text-matched candidates were mostly wrong sounds: horses on dirt, sandpaper, breaking glass, writing, thunder, ice.
- Own clips keep the `md5(id)[0] % 4 == 0` split. A sound with fewer than 3 held-out clips moves its first fit clips, in hash order, to the held-out side.

| sound | clips | fit | held-out | held-out before | added (held-out only) | notes |
|---|---|---|---|---|---|---|
| hail | 11 | 8 | 3 | 1 | 0 | no text match in the store; 178571 and 394715 moved from fit to held-out |
| sand | 12 | 9 | 3 | 3 | 0 | 12 text candidates, none of them the sound |
| leaves_step | 37 | 28 | 9 | 8 | 1 (250842) | |
| snow_step | 29 | 23 | 6 | 5 | 1 (94370) | |
| ceramic_clink | 32 | 21 | 11 | 4 | 7 (20094, 435557, 50112, 50114, 50118, 205040, 11593) | 68 candidates |
| paper_crumple | 113 | 91 | 22 | 20 | 2 (82562, 79136) | 28 candidates |
| gravel_step | 47 | 33 | 14 | 13 | 1 (244591) | |

The phase 3 and 4 hail presets were fitted on two clips that are now held-out (178571, 394715). For hail they are measured on the new held-out side with that advantage; they were not refitted.

## Fire: bed and bursts (`fda6927`)

- **Cause.** The texture fit's `refine` matches per-band statistics only. Nothing holds a full-band statistic. Weak shared fast modulators average out over 40 bands, so the bed rises and the bursts flatten.
- **Measure (`texture.bed_burst`)**, as `dbg_user`: over 5 ms frames,
  - bed = the 25th percentile against the RMS;
  - burst = the 99th percentile over the 25th.
- **Fit step (`texture.match_bed_burst`).** For each prototype, a grid search against its own recording over two knobs:
  - the depth of the per-band level distribution `q` about its median, 1–2×;
  - the share by which each fast loading row `cf` moves towards norm 0.98, 0–1.

  The step keeps the prototype unless the summed |Δbed| + |Δburst| falls by 1 dB. `lv` is kept and `rms` is reset. Only fire has the option, and the renderer is unchanged.
- **Preview on the shipped protos** (box `p5/fire_bb.json`):

| | bed dB | burst dB |
|---|---|---|
| the 157 recordings (median; IQR) | −11.05 (−17.0..−6.1) | 20.32 (13.9..28.5) |
| family renders, before | −5.25 | 14.62 |
| family renders, after | −5.29 | 14.62 |
| proto 213887: target / before / after | −6.43 / −4.99 / −5.85 | 14.07 / 13.43 / 14.53 |
| proto 191579 (kept) | −5.91 / −4.99 / same | 13.94 / 13.39 / same |
| proto 17298 (kept) | −8.91 / −3.95 / same | 12.83 / 12.10 / same |

- **The step does not fix the bed.**
  - The two knobs do not reach it. On proto 17298 even depth 3 with the full share gives −6.1 dB against a −8.9 dB target.
  - The two lowest bands carry 19 % of the power. They have a narrow level spread (q −6.7..+3.5 dB) and almost no shared fast modulation (|cf| 0.10–0.13), so the bed is held up below about 100 Hz.
  - The next lever is the low bands' own `q` and `cf` (a per-band-group depth), or a full-band statistic in `refine`.
  - The refit with this step is in the full run. Its before/after against the 157 recordings is measured there.
