# Rotary engine (P9): results

The exit section comes first (P3 presets, 2026-11-27). The g12 round (2026-11-26) follows unchanged below it.
Every number here was run on orb5; nothing was computed on the Mac.

## Exit, 2026-11-27: P3 presets and the headroom fix

Tree: the stage copy at b6244df (v02/rotary 0c2be4d + P3 presets + this pass). It was gated on orb5, and the
source md5 was checked unchanged from the start of the run to its end.

Raw outputs, with every log, are in `~/orb-results/rotary/final/`:
- `evidence_rotary.tsv` / `.json`
- `eval_final.json`
- `probe_clicks.txt` and `clicks_table.txt`

### What changed since g12
- **P2** (35493ca..8709ff0):
  - No peak above the ceiling. The tilt draw is counted once, the whine reference is taken as rendered, and a
    static backstop sits at 0.99.
  - Firing dies out after drive-off.
  - eval_rotary reads the rpm law by whole-comb shift.
  - Fan: the blade pass is its own order, at +16.9 dB.
  - Calibrate deflates jitter and drift and keeps its best read.
  - Each family has its own nominal-speed quantile; the chainsaw is set at cutting speed (136 Hz).
  - The whine nearest the blade order is dropped.
- **P3** (0c2be4d, refit on orb5): calibrate reads the line target at the sweep's resolution (8192 frames,
  hop 240).
- **Headroom fix** (2cb21de, 76695eb, daf7829):
  - The bug: `orb.fit.rotary.headroom()` read the probe peak after the engine's ceiling. A probe that reached the
    ceiling read 0.99, which gave head_db = 20 log10(0.8 / 0.99) = -1.85 dB however far over it went.
    motor_small and toothbrush had exactly that value. motor_small still hit the ceiling on 2-3 of 8 default renders.
  - The fix: the probe now renders again at a lower `level` until it is under the ceiling, and scales the peak back.
  - `fit_rotary.py --rehead` rewrote only `head_db`: motor_small went from -1.85 to -6.29 (true peak 1.65), and
    toothbrush from -1.85 to -2.52 (true peak 1.07).
  - After the fix, motor_small's default path does not reach the ceiling at any vary (max 0.97).
  - A dry `--rehead` of all 14 (`rehead.txt`) also gave new values for four presets whose probe peak stays
    under the ceiling: drill -1.57 to -0.71, engine_idle 0 to -0.51, engine_rev 0 to -0.99 and fan 0 to -0.50
    (peaks 0.85-0.90).
    - Only the two presets capped by the bug were rewritten. The four were left as gated: none of them reaches
      the ceiling on a default path.
    - Why their fitted value differs from today's probe was not traced. One possibility is that the fit probed
      the preset before `write_preset` rounding.
- **`scripts/evidence_rotary.py`** (new) builds the exit evidence table, the hygiene battery and the listening set.

### Gates (orb5)
- `scripts/eval_noise.py`: `targets: OK`. eval_noise renders roles, textures and UI cues but no rotary preset. The
  hygiene column's noise check therefore means "gate passed on this tree", not a per-preset measurement.
- `tests/test_render_baseline.py`: `188 passed in 74.02s (0:01:14)`. Bit-identical.
- `tests/test_rotary.py`: `76 passed in 294.85s (0:04:54)`
- `pytest tests`: `1790 passed, 14 skipped, 9 warnings in 2455.46s (0:40:55)`
- `eval_rotary.py`: `families failing: 10/11 (+ 3 thin, not counted)`, `targets: 10 FAILED`. Same as P2 and P3.

### eval_rotary, P2 against P3
Columns: fused engine / real floor / CLAP top-1 engine / CLAP real / failed targets.

| family | P2 | P3 (= final) |
|---|---|---|
| engine_idle | 0.738 / 0.402 / 0.00 / 0.00 / 5 | same |
| engine_rev | 0.806 / 0.423 / 0.00 / 0.50 / 5 | same |
| fan | 0.311 / 0.347 / 0.50 / 0.125 / 0 | same |
| drill | 0.779 / 0.451 / 0.125 / 0.75 / 4 | same |
| vacuum | 0.432 / 0.301 / 0.00 / 0.00 / 2 | **0.423** / 0.301 / 0.00 / 0.00 / 2 |
| motor_hum | 1.107 / 0.586 / 0.00 / - / 3 | same |
| motor_small | 1.004 / 0.586 / 0.00 / 0.00 / 3 | same |
| lawn_mower | 0.710 / 0.405 / 0.50 / 0.375 / 2 | same |
| chainsaw | 0.798 / 0.296 / 0.00 / 0.875 / 5 | same |
| toothbrush | 1.099 / 0.376 / 0.125 / 0.625 / 6 | same |
| circular_saw | 0.753 / 0.457 / 0.00 / 0.60 / 1 | same |
| helicopter | 0.782 / 0.330 / 0.125 / 1.00 / 3 | same |
| blender | - / - / 0.25 / - / 1 | - / - / **0.50** / - / 1 |
| hair_dryer | - / - / 1.00 / - / 3 | same |

The final run (after the rehead) equals P3 on every fused, CLAP and failure line. refdist is level-normalised, so
the gain change only moved the eval's own peak reading: motor_small 0.99 to 0.617, toothbrush 0.787 to 0.729.

### Evidence table (`evidence_rotary.tsv`, one row per sound)

How the table was measured:
- Each preset and each incumbent gets 24 default-path renders (seeds 1000-1023).
- `fused` is the median of three sets of 8, each set against the class's real reference with the fitted clips
  excluded. `floor` is that reference's real leave-one-out floor at the same set size.
- The CLAP judge is top-1 over the 14 rotary prompts, a closed set. It is read on the renders and on every real
  clip of the family. Because the set is closed, hair_dryer and blender act as catch-alls for broadband sound,
  so the real clips' share on the same wrong label is given in brackets.
- The AST judge (top-1 on the class's AudioSet labels) is in the TSV note column.
- `proto` is always `all`, because the rotary engine has no prototypes.
- Hygiene is checked on 96 renders per preset (8 seeds x 4 ramps x vary 0/1/2). The checks are clicks, the first
  and last sample, DC, determinism, the stop tail and the ceiling.
  - `evidence_rotary.py` also runs the ceiling check on the 24 table renders.
  - A box-only probe (`clicks_table.txt`) runs the click check on them: there are 0 clicks on every preset
    except motor_small, which has 5 clicks on seed 1021.

| sound | ref (n real) | fused | floor | ratio | CLAP render / real | confused with (real) | AST render / real | incumbent: fused, CLAP, AST | tier | best |
|---|---|---|---|---|---|---|---|---|---|---|
| engine_idle | fsd Idling (46) | 0.723 | 0.402 | 1.80 | 0.00 / 0.00 | helicopter 0.46 (0.06) | 0.00 / 0.14 | role:engine 0.735, 0.00, 0.33 | C | incumbent |
| engine_rev | fsd Accelerating (45) | 0.806 | 0.423 | 1.91 | 0.00 / 0.52 | hair_dryer 0.46 (0.01) | 0.00 / 0.11 | role:engine 0.857, 0.00, 0.50 | C | incumbent |
| fan | fsd Mechanical_fan (31) | 0.311 | 0.347 | 0.90 | 0.25 / 0.25 | hair_dryer 0.54 (0.28) | 0.00 / 0.02 | core:fan 0.372, 0.08, 0.00 | **A** | **engine** |
| drill | fsd Drill (88) | 0.737 | 0.451 | 1.63 | 0.29 / 0.60 | hair_dryer 0.50 (0.03) | 0.21 / 0.21 | role:drill 0.593, 0.75, 0.00 | C | incumbent |
| vacuum | esc+fsd (59) | 0.423 | 0.301 | 1.41 | 0.00 / 0.05 | blender 0.71 (0.19) | 0.00 / 0.26 | role:vacuum_cleaner 0.307, 0.00, 0.42 | C | incumbent |
| motor_hum | fsd motor tags (103) | 1.107 | 0.586 | 1.89 | 0.00 / 0.12 | hair_dryer 0.33 (0.12) | 0.00 / 0.00 | role:washing_machine 1.012, 0.33, 0.00 | C | incumbent |
| motor_small | fsd motor tags (104) | 1.004 | 0.586 | 1.71 | 0.00 / 0.00 | toothbrush 0.79 (0.12) | 0.00 / 0.12 | role:washing_machine 0.939, 0.00, 0.00 | **F** | incumbent |
| lawn_mower | fsd tags (25) | 0.725 | 0.405 | 1.79 | 0.38 / 0.78 | hair_dryer 0.50 (0.00) | 0.25 / 0.42 | role:lawn_mower 0.779, 0.00, 0.00 | C | incumbent |
| chainsaw | esc+fsd (46) | 0.799 | 0.296 | 2.70 | 0.08 / 0.78 | blender 0.50 (0.04) | 0.00 / 0.33 | role:chainsaw 0.573, 0.38, 0.92 | C | incumbent |
| toothbrush | esc+fsd (76) | 1.092 | 0.376 | 2.90 | 0.38 / 0.54 | hair_dryer 0.54 (0.04) | 0.00 / 0.19 | role:brushing_teeth 0.769, 1.00, 0.00 | C | incumbent |
| circular_saw | fsd Power_tool (153) | 0.717 | 0.457 | 1.57 | 0.00 / 0.58 | blender 0.67 (0.26) | 0.08 / 0.11 | role:hand_saw 0.871, 0.00, 0.00 | C | incumbent |
| helicopter | esc+fsd (51) | 0.786 | 0.330 | 2.38 | 0.04 / 0.89 | hair_dryer 0.62 (0.00) | 0.00 / 0.29 | role:helicopter 0.437, 1.00, 0.75 | C | incumbent |
| blender | - | - | - | - | 0.42 / 0.25 | hair_dryer 0.58 (0.50) | - | - | C | none |
| hair_dryer | - | - | - | - | 1.00 / 1.00 | - | - | - | C | none |

**Tier counts:** A 1 (fan), B 0, C 12, F 1 (motor_small). **Best:** engine 1, incumbent 11, none 2.

Tier B needs two things: fused < 0.8, and no more confusion than the real clips have. Seven C presets meet the
fused test and miss on confusion alone:
- engine_idle
- drill
- vacuum
- lawn_mower
- chainsaw (0.799)
- circular_saw
- helicopter

engine_rev misses on fused (0.806). motor_hum and toothbrush miss on fused > 1.

Outliers, flagged:
- **Far from real.** chainsaw is at 2.70 times its floor and toothbrush at 2.90. motor_hum, motor_small and
  toothbrush have fused ≥ 1.0.
- **The median depends on the draw** (set-to-set spread over 0.05):
  - engine_rev 0.806 / 0.803 / 0.869
  - engine_idle 0.738 / 0.723 / 0.689
  - circular_saw 0.753 / 0.717 / 0.686
  - vacuum 0.423 / 0.389 / 0.449
- **The judge does not hear the class** while it does for the real clips:
  - engine_rev CLAP 0.00 against 0.52
  - circular_saw 0.00 against 0.58
  - helicopter 0.04 against 0.89
  - chainsaw 0.08 against 0.78
- **Thin or in-sample:** motor_hum (8 clips, none held out), blender (4) and hair_dryer (1).
- **Data overlap:** FSD clip 258049 is in the held-out sets of both motor_small and toothbrush. That may be part
  of why CLAP hears motor_small as toothbrush 79% of the time.
- **Ceiling guard off the default path only** (start_stop / rev at vary ≥ 1, out of 96 battery renders):
  - drill 2
  - vacuum 1
  - chainsaw 1
  - motor_small 2

  No preset engages the guard on the default path, in the battery or on the 24 table renders.

### Which presets should replace a role
- **Replace: fan.** The engine preset replaces `core:fan`. It is closer to real than core:fan (0.311 against
  0.372, below the real floor), better on CLAP (0.25 against 0.08, equal to the real clips) and equal on AST.
- **Do not replace, but these are the next candidates: lawn_mower and circular_saw.**
  - Each is closer to real than its incumbent and no worse on either judge:
    - lawn_mower 0.725 against role:lawn_mower 0.779, with CLAP 0.38 against 0.00 and AST 0.25 against 0.00;
    - circular_saw 0.717 against role:hand_saw 0.871, which is not a circular saw anyway.
  - Each is tier C only because CLAP's closed set calls it hair_dryer (0.50, real 0.00) or blender (0.67, real
    0.26).
  - Under the rule they stay with the incumbent. They are the first to revisit when the tiers are recalibrated
    against the user's ears.
- **Do not replace: engine_idle, engine_rev, drill, vacuum, motor_hum, motor_small, chainsaw, toothbrush,
  helicopter.**
  - For each, the incumbent is closer to real, better on a judge, or both.
  - engine_idle and engine_rev are slightly closer than role:engine (0.723 against 0.735, and 0.806 against
    0.857) but worse on AST (0.00 against 0.33 / 0.50). core:engine_idle (0.489) is closer than both.
- **No incumbent: blender and hair_dryer.** They are tier C because there is no reference to measure them against.
  The resolver should not point at them; they are served by an honest "unknown" unless the user's ears say
  otherwise.

### Columns written as `-`, and why
- blender and hair_dryer:
  - ref_class, n_real, fused, floor, ratio, incumbent, inc_fused and inc_judge are `-`. There is no reference
    class with enough open recordings (4 and 1 clips, all used in the fit), and no role covers either sound.
  - The AST judge needs a reference label set and is not computed.
  - The tier is capped at C, because A and B need a distance.
- hair_dryer `confused_with`: every render was named hair_dryer, so there is no wrong class.
- `proto`: only `all`, as above.

### motor_small: tier F (clicks), diagnosed, not fixed
- **Where it clicks:**
  - 6 of 96 battery renders: seed 6 at rev/vary 1 and at auto, steady, rev and start_stop at vary 2, plus
    seed 3 at start_stop/vary 2.
  - 1 of the 24 table renders (seed 1021, 5 clicks).
  - No other preset clicks anywhere.
- **Cause** (`probe_clicks.txt`):
  - motor_small is the only preset whose fitted harmonic phases (`ph`) are all zero. Each cycle's pulse is
    therefore a zero-phase band-limited impulse.
  - It also has by far the widest f0 spread: `var.f0` is 1.82 oct, and the next widest is 0.93.
  - When a draw or a rev puts f0 near 400 Hz, the impulse is 1-2 samples wide (up to 54 harmonics, to
    21.6 kHz). Every cycle then trips the detector: the median spacing is 2.4 ms (one click per cycle), the jump
    is 38% of the peak, and 13% of the energy is above 16 kHz.
  - rev/vary 1/seed 6 has a single jump of 71% of the peak.
- **Fix, stated but not applied:** give motor_small's pulse non-zero phases (fit them, or spread them where the
  fit leaves zeros), cap its f0 spread, and refit motor_small only. It would not change what ships: at fused 1.004
  it stays C at best, and role:washing_machine (0.939) stays closer.

### Still open (unchanged by this pass)
- circular_saw: f0 is about 3 oct off and there is no whine.
- chainsaw: f0 is about 1 oct off (eval f0 error 1.03 oct).
- fan: the main line is h2.
- vacuum: the g2/g3 lines are missing.
- engine_rev: too pure.
- engine_idle: reads as a helicopter.
- toothbrush and the two motors: fused about 1.0-1.1.
- The rpm-law slope failures on engine_idle, engine_rev and helicopter are partly an eval artifact (see below).

---

# g12 round, 2026-11-26

Presets: g12, commit c78b6c7 on v02/rotary, fitted on orb5 from FSD50K with leave-uploaders-out.

## What changed in this pass

- **v11 presets regenerated** (ab35699). The whine now sits on the lone slot/gear lines, so fan and drill now whine.
- **Band grain** (c78b6c7). Real engines, mowers and saws have slow (2-20 Hz) level wander that differs per
  third-octave band. The v11 renders were "smoother than real": engine_idle grain was 2.0 against a real
  p10/p50/p90 of 2.7/5.2/11.2.
  - Render: an STFT gain mask with one independent slow level curve per third-octave band up to 1.5 kHz. It is
    applied to harmonics plus noise, with mean power held at 1.
  - Fit: the per-family target is the median grain of the fit clips. `calibrate()` sets the mask depth by
    analysis-by-synthesis; grain can switch on at any iteration, with a secant update.
  - Presets without `grain` render bit-identically.
  - Result: 11 families gained grain. Fan, vacuum and hair_dryer measured at target already and are unchanged.
- **Fan octave** (open, not fixed). The fan keeps the ACF tracker (f0 33.6 Hz): it puts energy on h2/h3 at 67/101 Hz
  and holds the rpm law (slope 1.018).
  - A trial with the SHS tracker (f0 52.4 Hz from 21 voiced clips) made the harmonics 42 dB weaker (c0 -27 vs +15).
    A fixed housing mode near 85 Hz then dominated, and the rpm law failed (f0 31.6, 41.9, 86.3, 65.5, 41.7 Hz).
  - So the sweep still flags "f0 off by ~1.8 oct" on fan: the dominant rendered line is h2 at 67 Hz, while the
    median strongest line in real fans is 93 Hz.
  - Fixing this needs the blade-pass line modelled as its own order (blade count x shaft), not a different tracker.

## Gates (orb5, tree as pushed at c78b6c7)

- `scripts/eval_noise.py`: `targets: OK`
- `tests/test_render_baseline.py`: `188 passed in 81.70s (0:01:21)`. Bit-identical; no re-record was needed.
- `pytest tests`: `1761 passed, 14 skipped, 9 warnings in 2067.82s (0:34:27)`

## eval_rotary, all 14 families: v11 vs g12

Both versions: `families failing: 10/11 (+ 3 thin, not counted)`, `targets: 10 FAILED`. Fan is the only main family
that meets every target in both.

| cause | v11 | g12 |
|---|---|---|
| spectrum/log-mel/modspec | engine_rev, chainsaw | same |
| f0 | vacuum, chainsaw | same |
| periodicity | engine_rev, vacuum, toothbrush | + engine_idle, lawn_mower |
| crest | engine_idle, engine_rev, lawn_mower, chainsaw, toothbrush | same |
| fused > max | engine_rev, motor_small, chainsaw, toothbrush | same (chainsaw 1.03 -> 0.92) |
| fused vs comparator | 7 | 8 (+ motor_small) |
| CLAP | engine_rev, drill, chainsaw, toothbrush, circular_saw, helicopter | same (helicopter 0.25 -> 0.50) |
| AST | engine_idle, engine_rev, drill, motor_small, toothbrush | drill fixed, chainsaw added |
| controls (rpm law) | 9 | 8 (engine_idle now slope 0.997, monotonic; blender fixed too) |
| hygiene | lawn_mower peak 1.07 | lawn_mower peak 1.13 (worse) |

g12 per-family target lines:

```
## engine_idle  (fit 102, held out 46; ref engine_idle, 46 ref clips after excluding 104 fitted)
targets: periodicity diff 0.25 > 0.06; crest diff 1.5 dB > 0.9; fused 0.79 not below role:engine 0.73; fused 0.79 not below core:engine_idle 0.49; AST top-1 generic on 62% (Music)
## engine_rev  (fit 137, held out 43; ref engine_rev, 45 ref clips after excluding 137 fitted)
targets: spec 13.95 > 1.25x real 10.61; periodicity diff 0.31 > 0.06; crest diff 3.6 dB > 0.6; fused 0.864 > 0.85; fused 0.86 not below role:engine 0.83; CLAP top-1 0.00 < real 0.50 - 0.15; AST top-1 generic on 75% (Music); rpm law slope 0.698 mono False
## fan  (fit 63, held out 30; ref fan, 31 ref clips after excluding 63 fitted)
targets: met
## drill  (fit 62, held out 55; ref drill, 88 ref clips after excluding 62 fitted)
targets: fused 0.70 not below role:drill 0.60; CLAP top-1 0.00 < real 0.75 - 0.15; rpm law slope 0.641 mono False
## vacuum  (fit 43, held out 15; ref vacuum, 59 ref clips after excluding 44 fitted)
targets: f0 err 2.000 oct > 0.477; periodicity diff 0.40 > 0.10; fused 0.39 not below role:vacuum_cleaner 0.31; rpm law slope 0.467 mono False
## motor_hum  (fit 8, held out 0, IN-SAMPLE; ref motor, 103 ref clips after excluding 8 fitted)
targets: realism not evaluable (no held-out uploaders): counted as failed; fused 1.023 > 0.85; fused 1.02 not below role:washing_machine 1.01
## motor_small  (fit 7, held out 1; ref motor, 104 ref clips after excluding 7 fitted)
targets: fused 0.956 > 0.85; fused 0.96 not below role:washing_machine 0.93; AST top-1 generic on 25% (Music, Speech); rpm law slope 2.204 mono False
## lawn_mower  (fit 21, held out 24; ref lawn_mower, 25 ref clips after excluding 21 fitted)
targets: periodicity diff 0.07 > 0.07; crest diff 2.3 dB > 0.8; rpm law slope 1.535 mono False; hygiene {'finite': True, 'deterministic': True, 'dc': 0.00013580364024886975, 'clicks': 0, 'peak': 1.1306175093316284}
## chainsaw  (fit 19, held out 8; ref chainsaw, 46 ref clips after excluding 19 fitted)
targets: spec 11.54 > 1.25x real 7.59; f0 err 2.508 oct > 0.874; crest diff 3.7 dB > 0.8; fused 0.92 > 0.85; fused 0.92 not below role:chainsaw 0.58; CLAP top-1 0.00 < real 0.88 - 0.15; AST top-1 generic on 88% (Hum, Music, Speech); rpm law slope -0.249 mono False
## toothbrush  (fit 15, held out 11; ref toothbrush, 76 ref clips after excluding 8 fitted)
targets: periodicity diff 0.18 > 0.08; crest diff 3.1 dB > 1.8; fused 1.193 > 0.85; fused 1.19 not below role:brushing_teeth 0.78; CLAP top-1 0.12 < real 0.62 - 0.15; AST top-1 generic on 50% (Hum, Sine wave); rpm law slope 0.721 mono False
## circular_saw  (fit 14, held out 5; ref power_tool, 153 ref clips after excluding 0 fitted)
targets: CLAP top-1 0.00 < real 0.60 - 0.15
## helicopter  (fit 20, held out 8; ref helicopter, 51 ref clips after excluding 18 fitted)
targets: fused 0.75 not below role:helicopter 0.42; CLAP top-1 0.50 < real 1.00 - 0.15; rpm law slope 1.623 mono False
## blender  (fit 4, held out 0, IN-SAMPLE; ref None)
targets: realism not evaluable (no held-out uploaders): counted as failed
## hair_dryer  (fit 1, held out 0, IN-SAMPLE; ref None)
targets: realism not evaluable (no held-out uploaders): counted as failed; AST top-1 generic on 12% (White noise); rpm law slope 1.288 mono True
```

### The rpm-law failures are half real and half an eval artifact

eval_rotary's `acf_f0` reads the shortest strong ACF lag. On tonal families it hops octaves: drill reads
[499, 702, 319, 795, 1020] Hz.

A log-frequency cross-correlation of the fine spectral structure (fixed body removed, v11 presets, `scripts/rotary_shift_probe.py`)
measures how the whole harmonic comb moves with rpm. It gives:

- **Holds the law, so the eval failure is an estimator artifact:**
  - drill: slope 1.008
  - toothbrush: slope 0.999
  - motor_small: slope 1.003
  - blender: slope 1.003
  - circular_saw: slope 1.001
  - motor_hum: slope 1.006
  - fan: slope 1.002
- **Genuinely off:** engine_rev, lawn_mower, chainsaw, helicopter, vacuum (above rpm 1.25) and hair_dryer.
  - The pulse-train firing source holds a fixed comb, or the body modes dominate, so the pitch does not follow rpm.
  - Engine_idle is fixed in g12 (eval slope 0.997).
- **Open:** a better rpm-law estimator in eval_rotary (comb shift instead of ACF lag), and a firing source whose
  comb follows rpm for the pulse families.

## Per-sound real-reference sweep (every family x 14 settings, every held-out real clip)

There is one row per sound below (196 rows), from `scripts/eval_rotary_sweep.py` on g12. No sampling: every
held-out real clip of each family was used.

Listener-flag totals:

| family | flags v11 | flags g12 | grain (steady) v11 -> g12 |
|---|---|---|---|
| engine_idle | 61 | 48 | 2.0 -> 5.8 |
| engine_rev | 95 | 89 | 2.5 -> 8.3 |
| fan | 38 | 38 | 5.0 -> 5.0 |
| drill | 67 | 69 | 6.6 -> 9.8 |
| vacuum | 104 | 104 | 5.2 -> 5.2 |
| motor_hum | 92 | 89 | 5.5 -> 7.1 |
| motor_small | 53 | 54 | 13.3 -> 28.2 |
| lawn_mower | 90 | 80 | 1.6 -> 4.6 |
| chainsaw | 128 | 119 | 1.9 -> 6.4 |
| toothbrush | 52 | 45 | 3.2 -> 5.4 |
| circular_saw | 109 | 113 | 4.0 -> 5.6 |
| helicopter | 58 | 51 | 3.8 -> 5.3 |
| blender | 98 | 95 | 4.9 -> 5.6 |
| hair_dryer | 6 | 6 | 6.5 -> 6.5 |
| **total** | **1051** | **1000** | |

### Worst sounds (audible outliers)

- **engine_idle / engine_rev stop and start_stop.**
  - mod_g0 is about 95 against a real p90 of 7: the bass throbs hard while the engine winds down.
  - The pre-existing coast law modulates level far too much.
- **engine_rev, all settings.**
  - "too pure / whistly" (hnr 3.0 > real p90 2.2).
  - CLAP 0%: heard as another machine.
  - 89 flags. By flag count the worst families are chainsaw 119, circular_saw 113, vacuum 104, blender 95, engine_rev 89.
- **chainsaw.**
  - 119 flags, the worst family.
  - f0 off by 2.5 oct, spectrum off, crest +3.7 dB.
  - CLAP 0%: does not read as a chainsaw.
- **vacuum and circular_saw.**
  - hnr_g1/g2 -60 on many rows: the mid band is all hiss and the whine/gear lines are missing.
  - The fit found no lines there to place.
- **lawn_mower rpm0.6/1.6.**
  - Bass is noise, not tone, and f0 is off by 2 oct.
- **fan.** f0 off by ~1.8 oct (see above).
- **Clipping.** `peak > 1` on engine_idle vary2 (1.10, new with grain) and helicopter vary2 (1.24, pre-existing).
  lawn_mower eval hygiene peak 1.13. The headroom estimate does not cover vary 2 with grain.
- **motor_small.** The mask depth is 55, near the cap of 60. The measured grain is 28 against a fit target of 24,
  from only 7 fit clips, so check it by ear.

Full table (g12):


## engine_idle  (46 real reference clips)

| setting | hnr | bed | grain | mod 2-20 Hz (4 groups) | wobble c | per | crest | f0 err | logmel | fused | clap | ast | listener flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **real p10/50/90** | -13/1/9 | -9/-4/-1 | 2.7/5.2/11.2 | 2.2 1.2 0.8 1.1 | 93 | 0.60 | 13.7 | - | rr 14.2 | | | | |
| auto | 3 | -6 | 5.8 | 2.3 2.5 3.6 4.4 | 243 | 0.81 | 12.9 | 0.24 | 11.0 | 0.76 | 0.00 | Music | CLAP top-1 = family on 0% (mostly 'chainsaw'): heard as another machine; AST top-1 generic on 62% ('Music') |
| steady | 3 | -6 | 5.8 | 2.3 2.5 3.6 4.4 | 243 | 0.81 | 12.9 | 0.24 | 11.0 | 0.76 | 0.00 | Music | CLAP top-1 = family on 0% (mostly 'chainsaw'): heard as another machine; AST top-1 generic on 62% ('Music') |
| start | 2 | -5 | 6.6 | 2.2 2.9 1.0 0.1 | 232 | 0.78 | 14.0 | 0.22 | 13.2 | 0.76 | 0.00 | White noise | mod_g3 0.1 < real p10 0.2: top static; CLAP top-1 = family on 0% (mostly 'hair_dryer'): heard as another machine; AST top-1 generic on 75% ('White noise') |
| stop | 3 | -5 | 52.9 | 94.0 49.6 25.4 3.3 | 502 | 0.57 | 16.0 | 0.23 | 17.8 | 0.89 | 0.00 | Music | mod_g0 94.0 > real p90 7.3: bass wobbles / throbs (2-20 Hz); mod_g1 49.6 > real p90 7.0: low-mid wobbles (2-20 Hz); mod_g2 25.4 > real p90 7.3: mid-high flutters (2-20 Hz); grain 52.9 > real p90 11.2: grainy / bubbling bands (2-20 Hz); wobble 501.8 > real p90 398.5: pitch warble; logmel 17.8 > 1.25 x real-real 14.2: wrong tone colour; fused 0.89 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'chainsaw'): heard as another machine; AST top-1 generic on 62% ('Music') |
| start_stop | -0 | -4 | 48.3 | 94.7 45.9 23.0 1.3 | 457 | 0.56 | 16.8 | 0.11 | 20.0 | 0.91 | 0.00 | Music | mod_g0 94.7 > real p90 7.3: bass wobbles / throbs (2-20 Hz); mod_g1 45.9 > real p90 7.0: low-mid wobbles (2-20 Hz); mod_g2 23.0 > real p90 7.3: mid-high flutters (2-20 Hz); grain 48.3 > real p90 11.2: grainy / bubbling bands (2-20 Hz); wobble 457.5 > real p90 398.5: pitch warble; logmel 20.0 > 1.25 x real-real 14.2: wrong tone colour; fused 0.91 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'chainsaw'): heard as another machine; AST top-1 generic on 50% ('Music') |
| rev | 0 | -4 | 6.5 | 2.2 2.6 3.3 3.9 | 262 | 0.81 | 13.2 | 0.25 | 11.0 | 0.76 | 0.00 | Music | CLAP top-1 = family on 0% (mostly 'chainsaw'): heard as another machine; AST top-1 generic on 75% ('Music') |
| rpm0.6 | -1 | -3 | 23.3 | 16.8 14.3 7.0 3.9 | 336 | 0.72 | 15.6 | 0.23 | 11.7 | 0.83 | 0.00 | Sound effect | mod_g0 16.8 > real p90 7.3: bass wobbles / throbs (2-20 Hz); mod_g1 14.3 > real p90 7.0: low-mid wobbles (2-20 Hz); grain 23.3 > real p90 11.2: grainy / bubbling bands (2-20 Hz); CLAP top-1 = family on 0% (mostly 'helicopter'): heard as another machine; AST top-1 generic on 38% ('Sound effect') |
| rpm0.8 | 1 | -4 | 5.8 | 2.2 2.9 3.9 3.9 | 260 | 0.77 | 13.8 | 0.24 | 11.1 | 0.76 | 0.00 | Vehicle | CLAP top-1 = family on 0% (mostly 'helicopter'): heard as another machine |
| rpm1.25 | 2 | -5 | 6.4 | 3.0 2.4 3.1 4.3 | 37 | 0.73 | 14.1 | 0.23 | 11.2 | 0.73 | 0.00 | Music | CLAP top-1 = family on 0% (mostly 'chainsaw'): heard as another machine; AST top-1 generic on 62% ('Music') |
| rpm1.6 | 7 | -8 | 6.0 | 1.8 2.3 3.3 4.8 | 19 | 0.86 | 12.7 | 0.23 | 11.1 | 0.74 | 0.00 | Music | per 0.9 > real p90 0.8: more periodic than real (buzzy); CLAP top-1 = family on 0% (mostly 'chainsaw'): heard as another machine; AST top-1 generic on 88% ('Music') |
| load0.5 | 3 | -6 | 6.3 | 2.3 3.0 3.3 4.3 | 235 | 0.79 | 13.5 | 0.18 | 11.0 | 0.75 | 0.00 | Music | CLAP top-1 = family on 0% (mostly 'helicopter'): heard as another machine; AST top-1 generic on 50% ('Music') |
| load1 | 3 | -5 | 6.0 | 2.5 2.4 3.9 4.2 | 312 | 0.78 | 14.0 | 0.17 | 10.9 | 0.75 | 0.00 | Vehicle | CLAP top-1 = family on 0% (mostly 'helicopter'): heard as another machine |
| vary0 | 5 | -6 | 6.2 | 2.1 2.3 2.8 4.0 | 546 | 0.85 | 12.8 | 0.31 | 10.7 | 0.79 | 0.00 | Music | wobble 546.1 > real p90 398.5: pitch warble; per 0.9 > real p90 0.8: more periodic than real (buzzy); CLAP top-1 = family on 0% (mostly 'chainsaw'): heard as another machine; AST top-1 generic on 100% ('Music') |
| vary2 | 1 | -5 | 6.4 | 2.1 2.9 3.5 4.2 | 144 | 0.77 | 13.6 | 0.36 | 14.1 | 0.73 | 0.00 | Music | peak 1.10: clips; CLAP top-1 = family on 0% (mostly 'chainsaw'): heard as another machine; AST top-1 generic on 38% ('Music') |

## engine_rev  (43 real reference clips)

| setting | hnr | bed | grain | mod 2-20 Hz (4 groups) | wobble c | per | crest | f0 err | logmel | fused | clap | ast | listener flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **real p10/50/90** | -14/-1/2 | -5/-3/-1 | 3.9/5.7/10.4 | 3.1 1.5 0.9 1.0 | 117 | 0.54 | 15.1 | - | rr 13.8 | | | | |
| auto | 3 | -6 | 30.2 | 32.5 20.7 24.2 5.6 | 130 | 0.66 | 14.8 | 0.53 | 13.3 | 0.92 | 0.00 | Music | hnr 3.0 > real p90 2.2: too pure / whistly; hnr_g2 -18.7 > real p90 -19.0: whine too pure; mod_g0 32.5 > real p90 7.9: bass wobbles / throbs (2-20 Hz); mod_g1 20.7 > real p90 6.3: low-mid wobbles (2-20 Hz); mod_g2 24.2 > real p90 5.4: mid-high flutters (2-20 Hz); grain 30.2 > real p90 10.4: grainy / bubbling bands (2-20 Hz); bed -5.6 < real p10 -4.9: noise bed too quiet; f0 off by 0.53 oct: wrong pitch; fused 0.92 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'chainsaw'): heard as another machine; AST top-1 generic on 88% ('Music') |
| steady | 4 | -6 | 8.3 | 3.6 4.0 2.5 5.9 | 32 | 0.73 | 13.2 | 0.50 | 11.4 | 0.91 | 0.00 | Music | hnr 4.2 > real p90 2.2: too pure / whistly; bed -6.2 < real p10 -4.9: noise bed too quiet; fused 0.91 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'lawn_mower'): heard as another machine; AST top-1 generic on 100% ('Music') |
| start | 3 | -6 | 8.4 | 4.8 4.0 2.3 0.2 | 55 | 0.69 | 13.5 | 0.47 | 13.7 | 0.95 | 0.00 | Music | hnr 3.4 > real p90 2.2: too pure / whistly; hnr_g2 -18.5 > real p90 -19.0: whine too pure; mod_g3 0.2 < real p10 0.2: top static; bed -5.7 < real p10 -4.9: noise bed too quiet; fused 0.95 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'toothbrush'): heard as another machine; AST top-1 generic on 100% ('Music') |
| stop | 3 | -6 | 62.0 | 83.8 52.0 60.4 4.7 | 218 | 0.55 | 16.0 | 0.51 | 16.5 | 0.94 | 0.00 | Music | hnr 3.0 > real p90 2.2: too pure / whistly; hnr_g2 -18.9 > real p90 -19.0: whine too pure; mod_g0 83.8 > real p90 7.9: bass wobbles / throbs (2-20 Hz); mod_g1 52.0 > real p90 6.3: low-mid wobbles (2-20 Hz); mod_g2 60.4 > real p90 5.4: mid-high flutters (2-20 Hz); grain 62.0 > real p90 10.4: grainy / bubbling bands (2-20 Hz); bed -5.6 < real p10 -4.9: noise bed too quiet; f0 off by 0.51 oct: wrong pitch; fused 0.94 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'chainsaw'): heard as another machine; AST top-1 generic on 100% ('Music') |
| start_stop | 2 | -5 | 63.0 | 85.6 53.3 64.9 4.4 | 214 | 0.48 | 17.0 | 0.39 | 18.3 | 0.95 | 0.00 | Music | hnr_g2 -18.5 > real p90 -19.0: whine too pure; mod_g0 85.6 > real p90 7.9: bass wobbles / throbs (2-20 Hz); mod_g1 53.3 > real p90 6.3: low-mid wobbles (2-20 Hz); mod_g2 64.9 > real p90 5.4: mid-high flutters (2-20 Hz); grain 63.0 > real p90 10.4: grainy / bubbling bands (2-20 Hz); bed -5.1 < real p10 -4.9: noise bed too quiet; logmel 18.3 > 1.25 x real-real 13.8: wrong tone colour; fused 0.95 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'chainsaw'): heard as another machine; AST top-1 generic on 88% ('Music') |
| rev | 2 | -5 | 8.8 | 4.9 4.1 2.7 6.1 | 109 | 0.71 | 13.3 | 0.53 | 11.3 | 0.87 | 0.00 | Music | bed -5.1 < real p10 -4.9: noise bed too quiet; f0 off by 0.53 oct: wrong pitch; fused 0.87 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'blender'): heard as another machine; AST top-1 generic on 100% ('Music') |
| rpm0.6 | 1 | -4 | 8.2 | 3.8 4.4 2.9 5.8 | 103 | 0.57 | 15.3 | 0.29 | 12.3 | 0.92 | 0.00 | Vehicle | hnr_g2 -18.2 > real p90 -19.0: whine too pure; fused 0.92 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'blender'): heard as another machine; AST top-1 generic on 50% ('Vehicle') |
| rpm0.8 | 4 | -6 | 8.2 | 4.5 4.2 3.0 7.0 | 46 | 0.65 | 14.3 | 0.48 | 11.7 | 0.86 | 0.00 | Music | hnr 3.9 > real p90 2.2: too pure / whistly; hnr_g2 -18.0 > real p90 -19.0: whine too pure; bed -5.9 < real p10 -4.9: noise bed too quiet; fused 0.86 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'blender'): heard as another machine; AST top-1 generic on 100% ('Music') |
| rpm1.25 | 6 | -7 | 9.4 | 4.7 4.6 3.1 6.2 | 31 | 0.75 | 12.8 | 0.51 | 11.0 | 0.93 | 0.00 | Music | hnr 5.6 > real p90 2.2: too pure / whistly; hnr_g0 6.5 > real p90 5.5: bass tones too pure; bed -7.1 < real p10 -4.9: noise bed too quiet; f0 off by 0.51 oct: wrong pitch; fused 0.93 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'lawn_mower'): heard as another machine; AST top-1 generic on 88% ('Music') |
| rpm1.6 | -3 | -3 | 9.1 | 4.3 4.2 3.0 6.4 | 28 | 0.55 | 14.3 | 0.77 | 10.8 | 0.86 | 0.00 | Music | f0 off by 0.77 oct: wrong pitch; fused 0.86 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'lawn_mower'): heard as another machine; AST top-1 generic on 50% ('Music') |
| load0.5 | 3 | -5 | 7.9 | 3.8 3.6 2.7 5.9 | 39 | 0.70 | 12.9 | 0.41 | 11.5 | 0.88 | 0.00 | Music | hnr 3.0 > real p90 2.2: too pure / whistly; bed -5.5 < real p10 -4.9: noise bed too quiet; fused 0.88 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'blender'): heard as another machine; AST top-1 generic on 100% ('Music') |
| load1 | 4 | -6 | 8.1 | 3.7 3.9 2.9 6.1 | 32 | 0.68 | 13.2 | 0.33 | 11.6 | 0.89 | 0.00 | Music | hnr 3.9 > real p90 2.2: too pure / whistly; bed -6.0 < real p10 -4.9: noise bed too quiet; fused 0.89 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'blender'): heard as another machine; AST top-1 generic on 100% ('Music') |
| vary0 | 1 | -4 | 8.4 | 3.2 3.9 2.2 5.6 | 47 | 0.63 | 13.5 | 0.63 | 10.2 | 0.90 | 0.00 | Music | f0 off by 0.63 oct: wrong pitch; fused 0.90 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'blender'): heard as another machine; AST top-1 generic on 100% ('Music') |
| vary2 | 2 | -5 | 9.5 | 4.0 4.9 3.4 6.0 | 66 | 0.65 | 13.5 | 0.65 | 12.0 | 0.84 | 0.00 | Music | hnr 2.3 > real p90 2.2: too pure / whistly; bed -5.1 < real p10 -4.9: noise bed too quiet; f0 off by 0.65 oct: wrong pitch; CLAP top-1 = family on 0% (mostly 'lawn_mower'): heard as another machine; AST top-1 generic on 75% ('Music') |

## fan  (30 real reference clips)

| setting | hnr | bed | grain | mod 2-20 Hz (4 groups) | wobble c | per | crest | f0 err | logmel | fused | clap | ast | listener flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **real p10/50/90** | -10/0/13 | -13/-4/-2 | 3.3/4.9/9.5 | 2.8 1.0 0.5 0.5 | 51 | 0.52 | 12.5 | - | rr 12.3 | | | | |
| auto | 2 | -5 | 5.0 | 2.4 0.9 0.4 0.3 | 23 | 0.53 | 12.4 | 1.79 | 9.3 | 0.31 | 0.75 | Vehicle | hnr_g1 -60.0 < real p10 -37.2: low-mid hiss over the motor tones; f0 off by 1.79 oct: wrong pitch |
| steady | 2 | -5 | 5.0 | 2.4 0.9 0.4 0.3 | 23 | 0.53 | 12.4 | 1.79 | 9.3 | 0.31 | 0.75 | Vehicle | hnr_g1 -60.0 < real p10 -37.2: low-mid hiss over the motor tones; f0 off by 1.79 oct: wrong pitch |
| start | 2 | -4 | 5.1 | 2.3 0.9 0.5 0.3 | 48 | 0.48 | 13.0 | 1.11 | 11.0 | 0.37 | 0.25 | Waves, surf | hnr_g1 -60.0 < real p10 -37.2: low-mid hiss over the motor tones; f0 off by 1.11 oct: wrong pitch; CLAP top-1 = family on 25% (mostly 'hair_dryer'): heard as another machine |
| stop | 2 | -4 | 4.9 | 3.1 0.7 0.5 0.3 | 193 | 0.48 | 15.1 | 1.50 | 17.3 | 0.60 | 0.00 | Waves, surf | hnr_g1 -60.0 < real p10 -37.2: low-mid hiss over the motor tones; f0 off by 1.50 oct: wrong pitch; logmel 17.3 > 1.25 x real-real 12.3: wrong tone colour; CLAP top-1 = family on 0% (mostly 'chainsaw'): heard as another machine |
| start_stop | 1 | -4 | 4.7 | 3.5 0.9 0.4 0.3 | 205 | 0.16 | 17.3 | 1.53 | 19.2 | 0.66 | 0.00 | Waves, surf | hnr_g1 -60.0 < real p10 -37.2: low-mid hiss over the motor tones; per 0.2 < real p10 0.3: less periodic than real (noisy); crest 17.3 > real p90 16.8: spiky / clicky; f0 off by 1.53 oct: wrong pitch; logmel 19.2 > 1.25 x real-real 12.3: wrong tone colour; CLAP top-1 = family on 0% (mostly 'hair_dryer'): heard as another machine |
| rev | -0 | -4 | 4.9 | 2.0 0.9 0.4 0.3 | 175 | 0.48 | 13.7 | 1.46 | 9.3 | 0.32 | 0.50 | Vehicle | hnr_g1 -60.0 < real p10 -37.2: low-mid hiss over the motor tones; f0 off by 1.46 oct: wrong pitch |
| rpm0.6 | -3 | -2 | 5.0 | 3.3 0.9 0.4 0.3 | 98 | 0.17 | 12.9 | 0.72 | 9.1 | 0.37 | 0.50 | Waves, surf | hnr_g1 -60.0 < real p10 -37.2: low-mid hiss over the motor tones; per 0.2 < real p10 0.3: less periodic than real (noisy); f0 off by 0.72 oct: wrong pitch |
| rpm0.8 | -3 | -2 | 4.7 | 2.9 0.8 0.4 0.3 | 48 | 0.17 | 13.0 | 0.89 | 9.2 | 0.34 | 0.62 | Waves, surf | hnr_g1 -60.0 < real p10 -37.2: low-mid hiss over the motor tones; per 0.2 < real p10 0.3: less periodic than real (noisy); f0 off by 0.89 oct: wrong pitch |
| rpm1.25 | 3 | -5 | 4.6 | 1.9 1.0 0.4 0.3 | 8 | 0.48 | 12.6 | 2.29 | 9.3 | 0.33 | 0.75 | Vehicle | hnr_g1 -60.0 < real p10 -37.2: low-mid hiss over the motor tones; f0 off by 2.29 oct: wrong pitch |
| rpm1.6 | 4 | -6 | 4.9 | 1.5 0.9 0.4 0.3 | 7 | 0.66 | 12.7 | 2.34 | 9.8 | 0.30 | 0.62 | Vehicle | hnr_g1 -60.0 < real p10 -37.2: low-mid hiss over the motor tones; f0 off by 2.34 oct: wrong pitch |
| load0.5 | 1 | -4 | 5.3 | 2.4 0.8 0.4 0.3 | 28 | 0.47 | 12.8 | 1.23 | 9.2 | 0.32 | 0.62 | Vehicle | hnr_g1 -60.0 < real p10 -37.2: low-mid hiss over the motor tones; f0 off by 1.23 oct: wrong pitch |
| load1 | -2 | -3 | 4.8 | 3.1 0.9 0.4 0.3 | 49 | 0.32 | 13.0 | 1.36 | 9.2 | 0.34 | 0.50 | Waves, surf | hnr_g1 -60.0 < real p10 -37.2: low-mid hiss over the motor tones; f0 off by 1.36 oct: wrong pitch |
| vary0 | 2 | -4 | 4.9 | 2.1 1.0 0.4 0.3 | 7 | 0.51 | 12.4 | 0.95 | 8.6 | 0.35 | 1.00 | Vehicle | hnr_g1 -60.0 < real p10 -37.2: low-mid hiss over the motor tones; f0 off by 0.95 oct: wrong pitch |
| vary2 | -1 | -3 | 5.1 | 2.5 1.0 0.4 0.3 | 46 | 0.36 | 12.7 | 2.00 | 10.6 | 0.34 | 0.38 | Vehicle | hnr_g1 -60.0 < real p10 -37.2: low-mid hiss over the motor tones; f0 off by 2.00 oct: wrong pitch; CLAP top-1 = family on 38% (mostly 'hair_dryer'): heard as another machine |

## drill  (55 real reference clips)

| setting | hnr | bed | grain | mod 2-20 Hz (4 groups) | wobble c | per | crest | f0 err | logmel | fused | clap | ast | listener flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **real p10/50/90** | -19/-8/2 | -5/-2/-1 | 4.7/12.9/42.3 | 7.9 8.4 8.2 7.4 | 16 | 0.33 | 19.9 | - | rr 20.5 | | | | |
| auto | -18 | -1 | 12.7 | 6.0 6.1 4.5 5.1 | 16 | 0.33 | 19.6 | 0.32 | 17.0 | 0.74 | 0.00 | Water | hnr_g0 -31.5 < real p10 -17.3: bass is noise, not tone (rumble / bubbling); hnr_g3 -60.0 < real p10 -40.4: top end is all hiss; bed -0.5 > real p90 -0.8: noise bed too loud; CLAP top-1 = family on 0% (mostly 'blender'): heard as another machine; AST top-1 generic on 25% ('Water') |
| steady | -14 | -1 | 9.8 | 5.5 3.8 1.7 3.6 | 12 | 0.34 | 16.9 | 0.31 | 16.7 | 0.73 | 0.00 | Water | hnr_g0 -27.3 < real p10 -17.3: bass is noise, not tone (rumble / bubbling); hnr_g2 -31.2 < real p10 -29.3: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -40.4: top end is all hiss; bed -0.6 > real p90 -0.8: noise bed too loud; CLAP top-1 = family on 0% (mostly 'hair_dryer'): heard as another machine |
| start | -18 | -0 | 9.4 | 5.4 3.2 1.3 2.0 | 11 | 0.32 | 15.7 | 0.34 | 18.3 | 0.70 | 0.00 | Blender | hnr_g0 -27.4 < real p10 -17.3: bass is noise, not tone (rumble / bubbling); hnr_g3 -60.0 < real p10 -40.4: top end is all hiss; bed -0.4 > real p90 -0.8: noise bed too loud; CLAP top-1 = family on 0% (mostly 'blender'): heard as another machine; AST top-1 generic on 12% ('Blender') |
| stop | -16 | -1 | 15.8 | 5.9 11.1 7.6 6.4 | 13 | 0.35 | 20.3 | 0.29 | 17.2 | 0.72 | 0.00 | Blender | hnr_g0 -28.5 < real p10 -17.3: bass is noise, not tone (rumble / bubbling); hnr_g3 -60.0 < real p10 -40.4: top end is all hiss; bed -0.6 > real p90 -0.8: noise bed too loud; CLAP top-1 = family on 0% (mostly 'blender'): heard as another machine |
| start_stop | -20 | -0 | 15.4 | 6.2 10.0 6.3 4.9 | 14 | 0.16 | 19.7 | 0.34 | 19.1 | 0.68 | 0.00 | Blender | hnr -19.6 < real p10 -18.6: hiss: broadband noise over the tones; hnr_g0 -30.4 < real p10 -17.3: bass is noise, not tone (rumble / bubbling); hnr_g3 -60.0 < real p10 -40.4: top end is all hiss; bed -0.5 > real p90 -0.8: noise bed too loud; CLAP top-1 = family on 0% (mostly 'blender'): heard as another machine; AST top-1 generic on 25% ('Blender') |
| rev | -18 | -0 | 10.3 | 5.3 3.6 2.1 3.1 | 12 | 0.17 | 17.0 | 0.30 | 16.9 | 0.68 | 0.00 | Speech | hnr_g0 -29.2 < real p10 -17.3: bass is noise, not tone (rumble / bubbling); hnr_g3 -60.0 < real p10 -40.4: top end is all hiss; bed -0.5 > real p90 -0.8: noise bed too loud; CLAP top-1 = family on 0% (mostly 'blender'): heard as another machine; AST top-1 generic on 38% ('Speech') |
| rpm0.6 | -13 | -1 | 9.6 | 4.6 4.0 2.5 2.9 | 14 | 0.15 | 16.9 | 0.31 | 16.1 | 0.76 | 0.00 | Blender | hnr_g0 3.4 > real p90 2.1: bass tones too pure; hnr_g2 -36.7 < real p10 -29.3: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -40.4: top end is all hiss; bed -0.6 > real p90 -0.8: noise bed too loud; CLAP top-1 = family on 0% (mostly 'hair_dryer'): heard as another machine |
| rpm0.8 | -15 | -1 | 10.5 | 4.7 4.3 1.8 3.0 | 13 | 0.16 | 17.0 | 0.30 | 16.4 | 0.75 | 0.00 | Water | hnr_g0 4.1 > real p90 2.1: bass tones too pure; hnr_g3 -60.0 < real p10 -40.4: top end is all hiss; bed -0.6 > real p90 -0.8: noise bed too loud; CLAP top-1 = family on 0% (mostly 'hair_dryer'): heard as another machine |
| rpm1.25 | -16 | -1 | 9.3 | 5.3 2.9 1.4 3.5 | 12 | 0.00 | 16.7 | 0.31 | 17.0 | 0.71 | 0.00 | Pump (liquid) | hnr_g0 -35.3 < real p10 -17.3: bass is noise, not tone (rumble / bubbling); hnr_g2 -44.3 < real p10 -29.3: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -40.4: top end is all hiss; bed -0.5 > real p90 -0.8: noise bed too loud; CLAP top-1 = family on 0% (mostly 'hair_dryer'): heard as another machine; AST top-1 generic on 25% ('Pump (liquid)') |
| rpm1.6 | -18 | -0 | 11.5 | 5.3 3.3 1.7 3.2 | 12 | 0.00 | 16.5 | 0.31 | 17.3 | 0.71 | 0.00 | Speech | hnr_g0 -60.0 < real p10 -17.3: bass is noise, not tone (rumble / bubbling); hnr_g2 -60.0 < real p10 -29.3: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -40.4: top end is all hiss; bed -0.4 > real p90 -0.8: noise bed too loud; CLAP top-1 = family on 0% (mostly 'hair_dryer'): heard as another machine; AST top-1 generic on 38% ('Speech') |
| load0.5 | -15 | -1 | 9.6 | 5.0 3.4 1.8 2.9 | 12 | 0.33 | 16.1 | 0.31 | 16.6 | 0.72 | 0.00 | Blender | hnr_g3 -60.0 < real p10 -40.4: top end is all hiss; bed -0.6 > real p90 -0.8: noise bed too loud; CLAP top-1 = family on 0% (mostly 'blender'): heard as another machine |
| load1 | -15 | -1 | 9.8 | 5.1 3.8 1.8 2.6 | 13 | 0.34 | 16.5 | 0.31 | 16.6 | 0.74 | 0.00 | Blender | hnr_g0 2.8 > real p90 2.1: bass tones too pure; hnr_g3 -60.0 < real p10 -40.4: top end is all hiss; bed -0.6 > real p90 -0.8: noise bed too loud; CLAP top-1 = family on 0% (mostly 'hair_dryer'): heard as another machine |
| vary0 | -17 | -1 | 10.1 | 5.4 3.2 1.4 3.0 | 11 | 0.35 | 16.8 | 0.03 | 16.5 | 0.76 | 0.00 | Pump (liquid) | hnr_g0 -60.0 < real p10 -17.3: bass is noise, not tone (rumble / bubbling); hnr_g3 -60.0 < real p10 -40.4: top end is all hiss; bed -0.5 > real p90 -0.8: noise bed too loud; CLAP top-1 = family on 0% (mostly 'blender'): heard as another machine; AST top-1 generic on 12% ('Pump (liquid)') |
| vary2 | -13 | -1 | 9.2 | 4.3 3.3 1.9 3.4 | 12 | 0.16 | 16.8 | 0.61 | 17.1 | 0.73 | 0.00 | Water | hnr_g0 -27.5 < real p10 -17.3: bass is noise, not tone (rumble / bubbling); hnr_g2 -60.0 < real p10 -29.3: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -40.4: top end is all hiss; bed -0.7 > real p90 -0.8: noise bed too loud; f0 off by 0.61 oct: wrong pitch; CLAP top-1 = family on 0% (mostly 'toothbrush'): heard as another machine |

## vacuum  (15 real reference clips)

| setting | hnr | bed | grain | mod 2-20 Hz (4 groups) | wobble c | per | crest | f0 err | logmel | fused | clap | ast | listener flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **real p10/50/90** | -23/-14/8 | -9/-1/-1 | 5.4/6.5/8.2 | 3.9 1.6 1.3 0.4 | 24 | 0.00 | 16.5 | - | rr 13.4 | | | | |
| auto | -15 | -0 | 5.2 | 3.2 0.7 0.4 1.0 | 13 | 0.00 | 14.3 | 2.00 | 12.0 | 0.44 | 0.00 | Vehicle | hnr_g2 -60.0 < real p10 -32.2: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -44.9: top end is all hiss; mod_g2 0.4 < real p10 0.4: mid-high static; grain 5.2 < real p10 5.4: smoother than real; bed -0.4 > real p90 -0.6: noise bed too loud; f0 off by 2.00 oct: wrong pitch; CLAP top-1 = family on 0% (mostly 'hair_dryer'): heard as another machine |
| steady | -15 | -0 | 5.2 | 3.2 0.7 0.4 1.0 | 13 | 0.00 | 14.3 | 2.00 | 12.0 | 0.44 | 0.00 | Vehicle | hnr_g2 -60.0 < real p10 -32.2: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -44.9: top end is all hiss; mod_g2 0.4 < real p10 0.4: mid-high static; grain 5.2 < real p10 5.4: smoother than real; bed -0.4 > real p90 -0.6: noise bed too loud; f0 off by 2.00 oct: wrong pitch; CLAP top-1 = family on 0% (mostly 'hair_dryer'): heard as another machine |
| start | -16 | -0 | 4.9 | 3.5 0.7 0.5 1.1 | 14 | 0.00 | 14.7 | 1.58 | 14.5 | 0.47 | 0.00 | Rain on surface | hnr_g2 -60.0 < real p10 -32.2: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -44.9: top end is all hiss; grain 4.9 < real p10 5.4: smoother than real; bed -0.4 > real p90 -0.6: noise bed too loud; f0 off by 1.58 oct: wrong pitch; CLAP top-1 = family on 0% (mostly 'hair_dryer'): heard as another machine |
| stop | -16 | -0 | 5.7 | 3.3 0.6 0.4 0.9 | 52 | 0.00 | 16.8 | 2.00 | 16.0 | 0.53 | 0.00 | Rain on surface | hnr_g2 -60.0 < real p10 -32.2: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -44.9: top end is all hiss; mod_g1 0.6 < real p10 0.6: low-mid static; mod_g2 0.4 < real p10 0.4: mid-high static; bed -0.5 > real p90 -0.6: noise bed too loud; f0 off by 2.00 oct: wrong pitch; CLAP top-1 = family on 0% (mostly 'hair_dryer'): heard as another machine |
| start_stop | -18 | -0 | 5.6 | 3.6 0.6 0.5 0.9 | 52 | 0.00 | 17.5 | 0.82 | 18.5 | 0.48 | 0.00 | Vehicle | hnr_g2 -60.0 < real p10 -32.2: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -44.9: top end is all hiss; mod_g1 0.6 < real p10 0.6: low-mid static; bed -0.5 > real p90 -0.6: noise bed too loud; f0 off by 0.82 oct: wrong pitch; logmel 18.5 > 1.25 x real-real 13.4: wrong tone colour; CLAP top-1 = family on 0% (mostly 'hair_dryer'): heard as another machine |
| rev | -25 | -0 | 5.2 | 3.0 0.7 0.4 0.9 | 66 | 0.00 | 14.8 | 2.00 | 13.1 | 0.46 | 0.00 | Vehicle | hnr -25.2 < real p10 -23.1: hiss: broadband noise over the tones; hnr_g2 -60.0 < real p10 -32.2: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -44.9: top end is all hiss; mod_g2 0.4 < real p10 0.4: mid-high static; grain 5.2 < real p10 5.4: smoother than real; wobble 66.0 > real p90 56.2: pitch warble; bed -0.3 > real p90 -0.6: noise bed too loud; f0 off by 2.00 oct: wrong pitch; CLAP top-1 = family on 0% (mostly 'hair_dryer'): heard as another machine |
| rpm0.6 | -18 | -0 | 5.1 | 3.6 0.6 0.4 1.0 | 17 | 0.00 | 13.8 | 2.00 | 11.2 | 0.48 | 0.00 | Vehicle | hnr_g0 -0.1 > real p90 -3.3: bass tones too pure; hnr_g1 -60.0 < real p10 -22.7: low-mid hiss over the motor tones; hnr_g2 -60.0 < real p10 -32.2: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -44.9: top end is all hiss; mod_g1 0.6 < real p10 0.6: low-mid static; mod_g2 0.4 < real p10 0.4: mid-high static; grain 5.1 < real p10 5.4: smoother than real; bed -0.3 > real p90 -0.6: noise bed too loud; f0 off by 2.00 oct: wrong pitch; CLAP top-1 = family on 0% (mostly 'hair_dryer'): heard as another machine |
| rpm0.8 | -16 | -0 | 5.1 | 3.5 0.7 0.4 1.0 | 13 | 0.00 | 13.9 | 2.00 | 11.5 | 0.47 | 0.00 | Rain on surface | hnr_g2 -60.0 < real p10 -32.2: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -44.9: top end is all hiss; mod_g2 0.4 < real p10 0.4: mid-high static; grain 5.1 < real p10 5.4: smoother than real; bed -0.4 > real p90 -0.6: noise bed too loud; f0 off by 2.00 oct: wrong pitch; CLAP top-1 = family on 0% (mostly 'hair_dryer'): heard as another machine |
| rpm1.25 | -18 | -0 | 5.1 | 3.3 0.7 0.4 1.0 | 13 | 0.00 | 13.8 | 2.00 | 12.5 | 0.48 | 0.00 | Rain on surface | hnr_g2 -60.0 < real p10 -32.2: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -44.9: top end is all hiss; mod_g2 0.4 < real p10 0.4: mid-high static; grain 5.1 < real p10 5.4: smoother than real; bed -0.3 > real p90 -0.6: noise bed too loud; f0 off by 2.00 oct: wrong pitch; CLAP top-1 = family on 0% (mostly 'hair_dryer'): heard as another machine |
| rpm1.6 | -28 | -0 | 5.2 | 3.1 0.6 0.5 0.9 | 20 | 0.00 | 13.8 | 2.00 | 13.3 | 0.53 | 0.00 | Rain on surface | hnr -28.1 < real p10 -23.1: hiss: broadband noise over the tones; hnr_g2 -60.0 < real p10 -32.2: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -44.9: top end is all hiss; mod_g1 0.6 < real p10 0.6: low-mid static; grain 5.2 < real p10 5.4: smoother than real; bed -0.3 > real p90 -0.6: noise bed too loud; f0 off by 2.00 oct: wrong pitch; CLAP top-1 = family on 0% (mostly 'hair_dryer'): heard as another machine |
| load0.5 | -16 | -0 | 4.5 | 3.4 0.7 0.4 1.0 | 12 | 0.00 | 14.1 | 2.00 | 11.8 | 0.44 | 0.00 | Rain on surface | hnr_g2 -60.0 < real p10 -32.2: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -44.9: top end is all hiss; mod_g2 0.4 < real p10 0.4: mid-high static; grain 4.5 < real p10 5.4: smoother than real; bed -0.4 > real p90 -0.6: noise bed too loud; f0 off by 2.00 oct: wrong pitch; CLAP top-1 = family on 0% (mostly 'hair_dryer'): heard as another machine |
| load1 | -16 | -0 | 4.9 | 3.6 0.7 0.5 1.0 | 12 | 0.00 | 14.1 | 2.00 | 11.7 | 0.45 | 0.00 | Rain on surface | hnr_g2 -60.0 < real p10 -32.2: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -44.9: top end is all hiss; grain 4.9 < real p10 5.4: smoother than real; bed -0.4 > real p90 -0.6: noise bed too loud; f0 off by 2.00 oct: wrong pitch; CLAP top-1 = family on 0% (mostly 'hair_dryer'): heard as another machine |
| vary0 | -14 | -0 | 4.0 | 3.3 0.6 0.4 1.0 | 12 | 0.00 | 13.9 | 2.00 | 11.7 | 0.38 | 0.00 | Rain on surface | hnr_g2 -60.0 < real p10 -32.2: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -44.9: top end is all hiss; mod_g1 0.6 < real p10 0.6: low-mid static; mod_g2 0.4 < real p10 0.4: mid-high static; grain 4.0 < real p10 5.4: smoother than real; bed -0.4 > real p90 -0.6: noise bed too loud; f0 off by 2.00 oct: wrong pitch; CLAP top-1 = family on 0% (mostly 'hair_dryer'): heard as another machine |
| vary2 | -22 | -0 | 5.3 | 3.6 0.8 0.4 0.9 | 14 | 0.00 | 14.6 | 1.41 | 12.9 | 0.47 | 0.00 | Rain on surface | hnr_g1 -27.2 < real p10 -22.7: low-mid hiss over the motor tones; hnr_g2 -60.0 < real p10 -32.2: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -44.9: top end is all hiss; mod_g2 0.4 < real p10 0.4: mid-high static; grain 5.3 < real p10 5.4: smoother than real; bed -0.3 > real p90 -0.6: noise bed too loud; f0 off by 1.41 oct: wrong pitch; CLAP top-1 = family on 0% (mostly 'hair_dryer'): heard as another machine |

## motor_hum  (8 real reference clips IN-SAMPLE (no held-out uploaders: judged against its fit clips), thin)

| setting | hnr | bed | grain | mod 2-20 Hz (4 groups) | wobble c | per | crest | f0 err | logmel | fused | clap | ast | listener flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **real p10/50/90** | -2/4/10 | -11/-6/-3 | 2.5/5.4/8.6 | 3.3 1.1 0.5 0.7 | 15 | 0.67 | 15.4 | - | rr nan | | | | |
| auto | 1 | -4 | 7.1 | 3.9 1.7 1.1 0.6 | 10 | 0.57 | 14.0 | 1.09 | 10.5 | 1.01 | 0.00 | Vehicle | hnr_g1 -19.8 < real p10 -5.7: low-mid hiss over the motor tones; hnr_g2 -60.0 < real p10 -15.1: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -19.9: top end is all hiss; f0 off by 1.09 oct: wrong pitch; fused 1.01 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'helicopter'): heard as another machine |
| steady | 1 | -4 | 7.1 | 3.9 1.7 1.1 0.6 | 10 | 0.57 | 14.0 | 1.09 | 10.5 | 1.01 | 0.00 | Vehicle | hnr_g1 -19.8 < real p10 -5.7: low-mid hiss over the motor tones; hnr_g2 -60.0 < real p10 -15.1: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -19.9: top end is all hiss; f0 off by 1.09 oct: wrong pitch; fused 1.01 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'helicopter'): heard as another machine |
| start | -0 | -4 | 6.7 | 4.0 1.6 1.2 0.7 | 16 | 0.54 | 14.5 | 1.00 | 11.5 | 0.99 | 0.00 | Vehicle | hnr_g1 -23.3 < real p10 -5.7: low-mid hiss over the motor tones; hnr_g2 -60.0 < real p10 -15.1: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -19.9: top end is all hiss; f0 off by 1.00 oct: wrong pitch; fused 0.99 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'lawn_mower'): heard as another machine |
| stop | 0 | -4 | 6.7 | 2.9 1.4 1.1 0.6 | 210 | 0.46 | 16.3 | 0.61 | 14.7 | 0.98 | 0.00 | Vehicle | hnr_g1 -18.5 < real p10 -5.7: low-mid hiss over the motor tones; hnr_g2 -60.0 < real p10 -15.1: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -19.9: top end is all hiss; f0 off by 0.61 oct: wrong pitch; fused 0.98 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'helicopter'): heard as another machine |
| start_stop | -0 | -3 | 6.9 | 3.4 1.6 1.1 0.6 | 220 | 0.50 | 17.3 | 0.31 | 16.2 | 0.96 | 0.00 | Vehicle | hnr_g1 -60.0 < real p10 -5.7: low-mid hiss over the motor tones; hnr_g2 -60.0 < real p10 -15.1: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -19.9: top end is all hiss; fused 0.96 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'lawn_mower'): heard as another machine |
| rev | -4 | -2 | 7.1 | 4.6 1.7 1.0 0.6 | 191 | 0.57 | 13.9 | 0.65 | 10.2 | 0.98 | 0.00 | Vehicle | hnr -3.5 < real p10 -2.1: hiss: broadband noise over the tones; hnr_g1 -46.0 < real p10 -5.7: low-mid hiss over the motor tones; hnr_g2 -60.0 < real p10 -15.1: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -19.9: top end is all hiss; bed -2.4 > real p90 -3.1: noise bed too loud; f0 off by 0.65 oct: wrong pitch; fused 0.98 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'helicopter'): heard as another machine |
| rpm0.6 | -7 | -1 | 7.1 | 3.1 1.8 1.1 0.7 | 78 | 0.16 | 14.1 | 0.97 | 9.5 | 0.98 | 0.00 | Vehicle | hnr -7.0 < real p10 -2.1: hiss: broadband noise over the tones; hnr_g1 -60.0 < real p10 -5.7: low-mid hiss over the motor tones; hnr_g2 -60.0 < real p10 -15.1: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -19.9: top end is all hiss; bed -1.3 > real p90 -3.1: noise bed too loud; per 0.2 < real p10 0.4: less periodic than real (noisy); f0 off by 0.97 oct: wrong pitch; fused 0.98 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'helicopter'): heard as another machine |
| rpm0.8 | -1 | -3 | 7.3 | 4.2 1.7 1.1 0.7 | 17 | 0.47 | 13.7 | 0.22 | 10.1 | 0.99 | 0.00 | Vehicle | hnr_g1 -21.6 < real p10 -5.7: low-mid hiss over the motor tones; hnr_g2 -60.0 < real p10 -15.1: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -19.9: top end is all hiss; bed -2.9 > real p90 -3.1: noise bed too loud; fused 0.99 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'helicopter'): heard as another machine |
| rpm1.25 | 2 | -4 | 7.3 | 4.0 1.8 1.0 0.6 | 9 | 0.61 | 13.6 | 0.79 | 11.2 | 1.08 | 0.00 | Vehicle | hnr_g1 -15.8 < real p10 -5.7: low-mid hiss over the motor tones; hnr_g2 -60.0 < real p10 -15.1: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -19.9: top end is all hiss; f0 off by 0.79 oct: wrong pitch; fused 1.08 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'helicopter'): heard as another machine |
| rpm1.6 | 2 | -5 | 7.1 | 5.6 1.5 1.0 0.7 | 9 | 0.63 | 13.2 | 0.53 | 12.0 | 1.10 | 0.00 | Vehicle | hnr_g1 -15.0 < real p10 -5.7: low-mid hiss over the motor tones; hnr_g2 -60.0 < real p10 -15.1: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -19.9: top end is all hiss; f0 off by 0.53 oct: wrong pitch; fused 1.10 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'helicopter'): heard as another machine |
| load0.5 | 0 | -3 | 6.5 | 4.2 1.5 1.1 0.6 | 10 | 0.53 | 13.4 | 0.29 | 10.4 | 0.98 | 0.00 | Vehicle | hnr_g1 -18.2 < real p10 -5.7: low-mid hiss over the motor tones; hnr_g2 -60.0 < real p10 -15.1: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -19.9: top end is all hiss; fused 0.98 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'helicopter'): heard as another machine |
| load1 | -1 | -3 | 7.0 | 3.9 1.6 1.1 0.6 | 11 | 0.50 | 13.5 | 0.46 | 10.2 | 0.99 | 0.00 | Vehicle | hnr_g1 -24.5 < real p10 -5.7: low-mid hiss over the motor tones; hnr_g2 -60.0 < real p10 -15.1: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -19.9: top end is all hiss; bed -2.9 > real p90 -3.1: noise bed too loud; fused 0.99 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'helicopter'): heard as another machine |
| vary0 | 1 | -4 | 6.5 | 3.9 1.6 1.1 0.6 | 9 | 0.57 | 13.2 | 1.50 | 10.1 | 1.03 | 0.00 | Vehicle | hnr_g1 -23.2 < real p10 -5.7: low-mid hiss over the motor tones; hnr_g2 -60.0 < real p10 -15.1: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -19.9: top end is all hiss; f0 off by 1.50 oct: wrong pitch; fused 1.03 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'helicopter'): heard as another machine |
| vary2 | -2 | -3 | 7.3 | 4.2 1.8 1.2 0.7 | 27 | 0.45 | 14.1 | 0.38 | 11.6 | 0.96 | 0.00 | Vehicle | hnr -2.4 < real p10 -2.1: hiss: broadband noise over the tones; hnr_g1 -41.6 < real p10 -5.7: low-mid hiss over the motor tones; hnr_g2 -60.0 < real p10 -15.1: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -19.9: top end is all hiss; bed -2.7 > real p90 -3.1: noise bed too loud; per 0.4 < real p10 0.4: less periodic than real (noisy); fused 0.96 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'lawn_mower'): heard as another machine |

## motor_small  (1 real reference clips)

| setting | hnr | bed | grain | mod 2-20 Hz (4 groups) | wobble c | per | crest | f0 err | logmel | fused | clap | ast | listener flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **real p10/50/90** | -12/-12/-12 | -1/-1/-1 | 4.9/4.9/4.9 | 3.1 0.6 0.3 0.3 | 9 | 0.00 | 13.9 | - | rr 12.6 | | | | |
| auto | -26 | -0 | 28.2 | 12.1 13.6 6.5 11.7 | 9 | 0.00 | 17.5 | 0.87 | 10.0 | 0.94 | 0.00 | Liquid | f0 off by 0.87 oct: wrong pitch; fused 0.94 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'toothbrush'): heard as another machine; AST top-1 generic on 38% ('Liquid') |
| steady | -26 | -0 | 28.2 | 12.1 13.6 6.5 11.7 | 9 | 0.00 | 17.5 | 0.87 | 10.0 | 0.94 | 0.00 | Liquid | f0 off by 0.87 oct: wrong pitch; fused 0.94 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'toothbrush'): heard as another machine; AST top-1 generic on 38% ('Liquid') |
| start | -25 | -0 | 28.5 | 10.9 12.2 6.5 10.5 | 8 | 0.00 | 18.3 | 1.16 | 10.4 | 0.95 | 0.00 | Liquid | f0 off by 1.16 oct: wrong pitch; fused 0.95 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'toothbrush'): heard as another machine; AST top-1 generic on 12% ('Liquid') |
| stop | -25 | -0 | 25.8 | 11.9 13.7 6.4 11.7 | 9 | 0.00 | 20.5 | 1.41 | 19.5 | 0.96 | 0.00 | Sound effect | f0 off by 1.41 oct: wrong pitch; logmel 19.5 > 1.25 x real-real 12.6: wrong tone colour; fused 0.96 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'toothbrush'): heard as another machine |
| start_stop | -23 | -0 | 28.2 | 10.7 14.4 5.8 12.8 | 9 | 0.00 | 20.4 | 1.36 | 19.9 | 1.03 | 0.00 | Slosh | f0 off by 1.36 oct: wrong pitch; logmel 19.9 > 1.25 x real-real 12.6: wrong tone colour; fused 1.03 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'toothbrush'): heard as another machine |
| rev | -25 | -0 | 29.9 | 13.1 14.1 6.1 13.6 | 8 | 0.00 | 18.2 | 1.06 | 9.8 | 0.94 | 0.00 | Liquid | f0 off by 1.06 oct: wrong pitch; fused 0.94 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'toothbrush'): heard as another machine; AST top-1 generic on 25% ('Liquid') |
| rpm0.6 | -27 | -0 | 29.0 | 11.0 14.9 6.3 12.2 | 8 | 0.00 | 17.9 | 0.80 | 10.6 | 0.95 | 0.00 | Liquid | f0 off by 0.80 oct: wrong pitch; fused 0.95 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'toothbrush'): heard as another machine; AST top-1 generic on 12% ('Liquid') |
| rpm0.8 | -26 | -0 | 28.9 | 11.0 13.6 6.2 11.1 | 9 | 0.00 | 18.5 | 0.86 | 10.3 | 0.94 | 0.00 | Music | f0 off by 0.86 oct: wrong pitch; fused 0.94 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'toothbrush'): heard as another machine; AST top-1 generic on 62% ('Music') |
| rpm1.25 | -22 | -0 | 29.1 | 11.7 15.0 6.2 11.6 | 34 | 0.00 | 18.7 | 1.02 | 9.9 | 0.93 | 0.00 | Liquid | f0 off by 1.02 oct: wrong pitch; fused 0.93 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'toothbrush'): heard as another machine |
| rpm1.6 | -19 | -0 | 29.2 | 13.0 13.4 5.3 10.6 | 10 | 0.00 | 18.1 | 1.56 | 9.8 | 0.94 | 0.00 | Liquid | f0 off by 1.56 oct: wrong pitch; fused 0.94 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'toothbrush'): heard as another machine; AST top-1 generic on 25% ('Liquid') |
| load0.5 | -26 | -0 | 28.8 | 12.4 12.5 6.5 10.7 | 9 | 0.00 | 18.2 | 0.56 | 10.2 | 0.94 | 0.00 | Liquid | f0 off by 0.56 oct: wrong pitch; fused 0.94 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'toothbrush'): heard as another machine; AST top-1 generic on 38% ('Liquid') |
| load1 | -25 | -0 | 27.1 | 11.6 13.3 6.2 10.1 | 8 | 0.00 | 18.1 | 0.88 | 10.6 | 0.95 | 0.00 | Liquid | f0 off by 0.88 oct: wrong pitch; fused 0.95 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'toothbrush'): heard as another machine; AST top-1 generic on 25% ('Liquid') |
| vary0 | -26 | -0 | 28.2 | 9.5 14.9 6.5 11.6 | 8 | 0.00 | 17.7 | 0.19 | 9.8 | 0.97 | 0.00 | Liquid | fused 0.97 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'toothbrush'): heard as another machine; AST top-1 generic on 50% ('Liquid') |
| vary2 | -27 | -0 | 28.5 | 12.8 13.6 6.8 13.9 | 9 | 0.00 | 17.6 | 1.16 | 10.8 | 0.92 | 0.00 | Speech | f0 off by 1.16 oct: wrong pitch; fused 0.92 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'toothbrush'): heard as another machine; AST top-1 generic on 62% ('Speech') |

## lawn_mower  (24 real reference clips)

| setting | hnr | bed | grain | mod 2-20 Hz (4 groups) | wobble c | per | crest | f0 err | logmel | fused | clap | ast | listener flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **real p10/50/90** | -4/5/10 | -10/-7/-2 | 1.5/4.8/9.6 | 1.9 1.0 1.6 2.3 | 83 | 0.69 | 12.6 | - | rr 19.8 | | | | |
| auto | 2 | -5 | 4.6 | 2.6 2.1 1.8 1.7 | 13 | 0.65 | 12.3 | 2.01 | 15.5 | 0.76 | 0.88 | Vehicle | hnr_g1 -10.6 < real p10 -9.9: low-mid hiss over the motor tones; hnr_g2 -60.0 < real p10 -32.9: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -59.4: top end is all hiss; f0 off by 2.01 oct: wrong pitch |
| steady | 2 | -5 | 4.6 | 2.6 2.1 1.8 1.7 | 13 | 0.65 | 12.3 | 2.01 | 15.5 | 0.76 | 0.88 | Vehicle | hnr_g1 -10.6 < real p10 -9.9: low-mid hiss over the motor tones; hnr_g2 -60.0 < real p10 -32.9: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -59.4: top end is all hiss; f0 off by 2.01 oct: wrong pitch |
| start | 1 | -4 | 4.7 | 2.6 1.8 0.7 0.2 | 21 | 0.60 | 13.1 | 2.01 | 17.0 | 0.73 | 0.12 | Vehicle | hnr_g1 -12.0 < real p10 -9.9: low-mid hiss over the motor tones; hnr_g2 -60.0 < real p10 -32.9: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -59.4: top end is all hiss; mod_g3 0.2 < real p10 0.2: top static; f0 off by 2.01 oct: wrong pitch; CLAP top-1 = family on 12% (mostly 'hair_dryer'): heard as another machine; AST top-1 generic on 12% ('Vehicle') |
| stop | 1 | -4 | 37.2 | 21.9 33.7 10.4 1.4 | 204 | 0.52 | 14.2 | 2.01 | 15.4 | 0.78 | 0.00 | Music | hnr_g1 -13.0 < real p10 -9.9: low-mid hiss over the motor tones; hnr_g2 -60.0 < real p10 -32.9: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -59.4: top end is all hiss; mod_g1 33.7 > real p90 4.2: low-mid wobbles (2-20 Hz); mod_g2 10.4 > real p90 7.7: mid-high flutters (2-20 Hz); grain 37.2 > real p90 9.6: grainy / bubbling bands (2-20 Hz); f0 off by 2.01 oct: wrong pitch; CLAP top-1 = family on 0% (mostly 'chainsaw'): heard as another machine; AST top-1 generic on 62% ('Music') |
| start_stop | -0 | -4 | 37.3 | 23.6 34.2 8.9 0.3 | 212 | 0.46 | 16.3 | 1.95 | 17.2 | 0.81 | 0.00 | Sound effect | hnr_g0 1.0 < real p10 1.1: bass is noise, not tone (rumble / bubbling); hnr_g1 -12.0 < real p10 -9.9: low-mid hiss over the motor tones; hnr_g2 -60.0 < real p10 -32.9: mid-high hiss, the whine / gear lines missing; mod_g1 34.2 > real p90 4.2: low-mid wobbles (2-20 Hz); mod_g2 8.9 > real p90 7.7: mid-high flutters (2-20 Hz); grain 37.3 > real p90 9.6: grainy / bubbling bands (2-20 Hz); f0 off by 1.95 oct: wrong pitch; CLAP top-1 = family on 0% (mostly 'chainsaw'): heard as another machine |
| rev | 1 | -5 | 5.1 | 2.8 2.4 1.8 1.9 | 95 | 0.68 | 13.7 | 1.86 | 15.0 | 0.81 | 0.38 | Vehicle | hnr_g1 -11.9 < real p10 -9.9: low-mid hiss over the motor tones; hnr_g2 -60.0 < real p10 -32.9: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -59.4: top end is all hiss; f0 off by 1.86 oct: wrong pitch; CLAP top-1 = family on 38% (mostly 'chainsaw'): heard as another machine |
| rpm0.6 | -4 | -2 | 26.0 | 5.1 17.6 2.1 1.3 | 11 | 0.51 | 14.3 | 2.01 | 16.1 | 0.83 | 0.00 | Music | hnr_g0 -1.9 < real p10 1.1: bass is noise, not tone (rumble / bubbling); hnr_g1 -14.7 < real p10 -9.9: low-mid hiss over the motor tones; hnr_g2 -60.0 < real p10 -32.9: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -59.4: top end is all hiss; mod_g1 17.6 > real p90 4.2: low-mid wobbles (2-20 Hz); grain 26.0 > real p90 9.6: grainy / bubbling bands (2-20 Hz); f0 off by 2.01 oct: wrong pitch; CLAP top-1 = family on 0% (mostly 'helicopter'): heard as another machine; AST top-1 generic on 75% ('Music') |
| rpm0.8 | -1 | -3 | 7.0 | 2.5 3.3 1.9 1.5 | 12 | 0.55 | 13.4 | 2.01 | 15.6 | 0.78 | 0.25 | Vehicle | hnr_g0 0.2 < real p10 1.1: bass is noise, not tone (rumble / bubbling); hnr_g1 -12.5 < real p10 -9.9: low-mid hiss over the motor tones; hnr_g2 -60.0 < real p10 -32.9: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -59.4: top end is all hiss; f0 off by 2.01 oct: wrong pitch; CLAP top-1 = family on 25% (mostly 'helicopter'): heard as another machine |
| rpm1.25 | 4 | -6 | 5.2 | 2.5 2.0 1.6 1.8 | 8 | 0.75 | 12.3 | 2.01 | 15.6 | 0.78 | 0.88 | Vehicle | hnr_g1 -11.5 < real p10 -9.9: low-mid hiss over the motor tones; hnr_g2 -60.0 < real p10 -32.9: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -59.4: top end is all hiss; f0 off by 2.01 oct: wrong pitch |
| rpm1.6 | 7 | -8 | 5.1 | 2.9 2.3 1.7 1.7 | 7 | 0.85 | 11.6 | 2.02 | 15.5 | 0.85 | 0.12 | Vehicle | hnr_g1 -10.7 < real p10 -9.9: low-mid hiss over the motor tones; hnr_g2 -60.0 < real p10 -32.9: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -59.4: top end is all hiss; f0 off by 2.02 oct: wrong pitch; peak 1.16: clips; CLAP top-1 = family on 12% (mostly 'blender'): heard as another machine |
| load0.5 | 1 | -4 | 4.7 | 2.8 2.0 1.6 1.5 | 13 | 0.61 | 12.5 | 2.06 | 15.7 | 0.76 | 0.50 | Vehicle | hnr_g1 -11.8 < real p10 -9.9: low-mid hiss over the motor tones; hnr_g2 -60.0 < real p10 -32.9: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -59.4: top end is all hiss; f0 off by 2.06 oct: wrong pitch |
| load1 | 0 | -4 | 4.6 | 2.3 2.0 1.8 1.8 | 13 | 0.57 | 11.8 | 2.14 | 15.8 | 0.78 | 0.38 | Vehicle | hnr_g1 -12.2 < real p10 -9.9: low-mid hiss over the motor tones; hnr_g2 -60.0 < real p10 -32.9: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -59.4: top end is all hiss; f0 off by 2.14 oct: wrong pitch; CLAP top-1 = family on 38% (mostly 'helicopter'): heard as another machine; AST top-1 generic on 12% ('Vehicle') |
| vary0 | 2 | -5 | 4.5 | 2.7 2.0 1.7 1.8 | 12 | 0.67 | 11.7 | 1.98 | 15.8 | 0.79 | 0.62 | Vehicle | hnr_g2 -60.0 < real p10 -32.9: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -59.4: top end is all hiss; f0 off by 1.98 oct: wrong pitch; AST top-1 generic on 12% ('Vehicle') |
| vary2 | -0 | -4 | 4.5 | 2.5 1.9 1.9 1.6 | 29 | 0.57 | 12.8 | 2.03 | 15.5 | 0.74 | 0.62 | Vehicle | hnr_g1 -14.8 < real p10 -9.9: low-mid hiss over the motor tones; hnr_g2 -60.0 < real p10 -32.9: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -59.4: top end is all hiss; f0 off by 2.03 oct: wrong pitch |

## chainsaw  (8 real reference clips)

| setting | hnr | bed | grain | mod 2-20 Hz (4 groups) | wobble c | per | crest | f0 err | logmel | fused | clap | ast | listener flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **real p10/50/90** | -14/-6/1 | -4/-2/-1 | 9.7/13.4/21.0 | 6.3 7.9 6.1 6.7 | 106 | 0.46 | 17.1 | - | rr 16.1 | | | | |
| auto | -7 | -2 | 36.2 | 29.4 40.7 30.3 2.7 | 61 | 0.33 | 15.7 | 2.58 | 16.3 | 0.91 | 0.50 | Music | hnr_g3 -60.0 < real p10 -34.5: top end is all hiss; mod_g0 29.4 > real p90 19.5: bass wobbles / throbs (2-20 Hz); mod_g1 40.7 > real p90 16.1: low-mid wobbles (2-20 Hz); mod_g2 30.3 > real p90 27.6: mid-high flutters (2-20 Hz); grain 36.2 > real p90 21.0: grainy / bubbling bands (2-20 Hz); f0 off by 2.58 oct: wrong pitch; fused 0.91 > 0.85: unlike the real references; AST top-1 generic on 100% ('Music') |
| steady | -7 | -2 | 6.4 | 2.7 2.4 1.3 2.2 | 26 | 0.33 | 13.7 | 3.01 | 12.5 | 0.94 | 0.00 | Music | hnr_g3 -60.0 < real p10 -34.5: top end is all hiss; mod_g0 2.7 < real p10 3.4: bass static, lifeless; grain 6.4 < real p10 9.7: smoother than real; wobble 26.3 < real p10 40.4: pitch steadier than real; f0 off by 3.01 oct: wrong pitch; fused 0.94 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'blender'): heard as another machine; AST top-1 generic on 100% ('Music') |
| start | -7 | -2 | 6.7 | 2.7 3.0 1.3 0.6 | 37 | 0.16 | 15.0 | 3.17 | 15.0 | 0.99 | 0.00 | Static | hnr_g3 -60.0 < real p10 -34.5: top end is all hiss; mod_g0 2.7 < real p10 3.4: bass static, lifeless; grain 6.7 < real p10 9.7: smoother than real; wobble 37.1 < real p10 40.4: pitch steadier than real; f0 off by 3.17 oct: wrong pitch; fused 0.99 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'toothbrush'): heard as another machine; AST top-1 generic on 88% ('Static') |
| stop | -8 | -2 | 72.8 | 67.9 101.6 72.7 17.6 | 112 | 0.17 | 15.9 | 2.25 | 20.3 | 0.88 | 0.75 | Music | hnr_g3 -60.0 < real p10 -34.5: top end is all hiss; mod_g0 67.9 > real p90 19.5: bass wobbles / throbs (2-20 Hz); mod_g1 101.6 > real p90 16.1: low-mid wobbles (2-20 Hz); mod_g2 72.7 > real p90 27.6: mid-high flutters (2-20 Hz); grain 72.8 > real p90 21.0: grainy / bubbling bands (2-20 Hz); f0 off by 2.25 oct: wrong pitch; logmel 20.3 > 1.25 x real-real 16.1: wrong tone colour; fused 0.88 > 0.85: unlike the real references; AST top-1 generic on 88% ('Music') |
| start_stop | -8 | -2 | 76.5 | 70.0 100.8 69.1 13.4 | 109 | 0.15 | 19.4 | 1.92 | 22.8 | 0.95 | 0.62 | White noise | hnr_g3 -60.0 < real p10 -34.5: top end is all hiss; mod_g0 70.0 > real p90 19.5: bass wobbles / throbs (2-20 Hz); mod_g1 100.8 > real p90 16.1: low-mid wobbles (2-20 Hz); mod_g2 69.1 > real p90 27.6: mid-high flutters (2-20 Hz); grain 76.5 > real p90 21.0: grainy / bubbling bands (2-20 Hz); f0 off by 1.92 oct: wrong pitch; logmel 22.8 > 1.25 x real-real 16.1: wrong tone colour; fused 0.95 > 0.85: unlike the real references; AST top-1 generic on 75% ('White noise') |
| rev | -7 | -2 | 6.9 | 2.7 2.8 1.1 2.3 | 36 | 0.34 | 14.2 | 2.07 | 12.5 | 0.91 | 0.00 | Vehicle | hnr_g3 -60.0 < real p10 -34.5: top end is all hiss; mod_g0 2.7 < real p10 3.4: bass static, lifeless; grain 6.9 < real p10 9.7: smoother than real; wobble 35.7 < real p10 40.4: pitch steadier than real; f0 off by 2.07 oct: wrong pitch; fused 0.91 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'blender'): heard as another machine; AST top-1 generic on 38% ('Vehicle') |
| rpm0.6 | -10 | -1 | 5.3 | 2.5 2.8 1.4 2.1 | 23 | 0.00 | 16.1 | 2.01 | 13.0 | 1.09 | 0.00 | Hum | hnr_g3 -60.0 < real p10 -34.5: top end is all hiss; mod_g0 2.5 < real p10 3.4: bass static, lifeless; grain 5.3 < real p10 9.7: smoother than real; wobble 23.4 < real p10 40.4: pitch steadier than real; f0 off by 2.01 oct: wrong pitch; fused 1.09 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'toothbrush'): heard as another machine; AST top-1 generic on 50% ('Hum') |
| rpm0.8 | -8 | -2 | 6.1 | 2.6 2.3 1.3 1.9 | 34 | 0.00 | 15.5 | 2.69 | 12.8 | 1.05 | 0.00 | Music | hnr_g3 -60.0 < real p10 -34.5: top end is all hiss; mod_g0 2.6 < real p10 3.4: bass static, lifeless; mod_g1 2.3 < real p10 2.4: low-mid static; grain 6.1 < real p10 9.7: smoother than real; wobble 34.1 < real p10 40.4: pitch steadier than real; f0 off by 2.69 oct: wrong pitch; fused 1.05 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'toothbrush'): heard as another machine; AST top-1 generic on 75% ('Music') |
| rpm1.25 | -5 | -2 | 7.0 | 3.0 2.7 1.1 2.1 | 16 | 0.36 | 13.9 | 2.90 | 12.4 | 0.88 | 0.00 | Music | hnr_g3 -60.0 < real p10 -34.5: top end is all hiss; mod_g0 3.0 < real p10 3.4: bass static, lifeless; grain 7.0 < real p10 9.7: smoother than real; wobble 15.6 < real p10 40.4: pitch steadier than real; f0 off by 2.90 oct: wrong pitch; fused 0.88 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'blender'): heard as another machine; AST top-1 generic on 88% ('Music') |
| rpm1.6 | -2 | -3 | 6.8 | 2.9 2.9 1.2 2.4 | 15 | 0.45 | 13.5 | 1.99 | 12.4 | 0.91 | 0.00 | Vibration | hnr_g3 -60.0 < real p10 -34.5: top end is all hiss; mod_g0 2.9 < real p10 3.4: bass static, lifeless; grain 6.8 < real p10 9.7: smoother than real; wobble 14.7 < real p10 40.4: pitch steadier than real; f0 off by 1.99 oct: wrong pitch; fused 0.91 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'blender'): heard as another machine; AST top-1 generic on 25% ('Vibration') |
| load0.5 | -6 | -2 | 6.0 | 2.5 2.3 1.1 2.0 | 27 | 0.15 | 13.7 | 3.06 | 12.6 | 0.98 | 0.00 | Music | hnr_g3 -60.0 < real p10 -34.5: top end is all hiss; mod_g0 2.5 < real p10 3.4: bass static, lifeless; mod_g1 2.3 < real p10 2.4: low-mid static; grain 6.0 < real p10 9.7: smoother than real; wobble 27.4 < real p10 40.4: pitch steadier than real; f0 off by 3.06 oct: wrong pitch; fused 0.98 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'blender'): heard as another machine; AST top-1 generic on 62% ('Music') |
| load1 | -7 | -2 | 5.8 | 2.6 2.4 1.2 2.1 | 37 | 0.00 | 15.0 | 2.97 | 12.8 | 1.04 | 0.00 | Hum | hnr_g3 -60.0 < real p10 -34.5: top end is all hiss; mod_g0 2.6 < real p10 3.4: bass static, lifeless; mod_g1 2.4 < real p10 2.4: low-mid static; grain 5.8 < real p10 9.7: smoother than real; wobble 37.0 < real p10 40.4: pitch steadier than real; f0 off by 2.97 oct: wrong pitch; fused 1.04 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'toothbrush'): heard as another machine; AST top-1 generic on 62% ('Hum') |
| vary0 | -6 | -2 | 6.8 | 2.3 2.4 1.2 1.8 | 20 | 0.34 | 13.6 | 2.94 | 12.2 | 0.95 | 0.00 | Music | hnr_g3 -60.0 < real p10 -34.5: top end is all hiss; mod_g0 2.3 < real p10 3.4: bass static, lifeless; mod_g1 2.4 < real p10 2.4: low-mid static; grain 6.8 < real p10 9.7: smoother than real; wobble 19.7 < real p10 40.4: pitch steadier than real; f0 off by 2.94 oct: wrong pitch; fused 0.95 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'lawn_mower'): heard as another machine; AST top-1 generic on 100% ('Music') |
| vary2 | -6 | -2 | 6.1 | 2.6 2.4 1.4 2.3 | 25 | 0.16 | 14.0 | 2.95 | 13.4 | 0.94 | 0.00 | Music | hnr_g3 -60.0 < real p10 -34.5: top end is all hiss; mod_g0 2.6 < real p10 3.4: bass static, lifeless; mod_g1 2.4 < real p10 2.4: low-mid static; grain 6.1 < real p10 9.7: smoother than real; wobble 24.9 < real p10 40.4: pitch steadier than real; f0 off by 2.95 oct: wrong pitch; fused 0.94 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'toothbrush'): heard as another machine; AST top-1 generic on 75% ('Music') |

## toothbrush  (11 real reference clips)

| setting | hnr | bed | grain | mod 2-20 Hz (4 groups) | wobble c | per | crest | f0 err | logmel | fused | clap | ast | listener flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **real p10/50/90** | -20/-7/-0 | -4/-2/-0 | 1.5/4.9/34.7 | 6.2 0.6 1.4 0.7 | 12 | 0.43 | 20.5 | - | rr 14.0 | | | | |
| auto | -4 | -2 | 5.4 | 3.3 1.5 1.9 4.9 | 5 | 0.50 | 17.3 | 0.38 | 10.5 | 1.14 | 0.50 | Hum | fused 1.14 > 0.85: unlike the real references; AST top-1 generic on 62% ('Hum') |
| steady | -4 | -2 | 5.4 | 3.3 1.5 1.9 4.9 | 5 | 0.50 | 17.3 | 0.38 | 10.5 | 1.14 | 0.50 | Hum | fused 1.14 > 0.85: unlike the real references; AST top-1 generic on 62% ('Hum') |
| start | -6 | -2 | 5.6 | 3.6 1.4 1.9 4.1 | 7 | 0.47 | 17.2 | 0.37 | 12.3 | 1.06 | 0.50 | Electric toothbrush | fused 1.06 > 0.85: unlike the real references; AST top-1 generic on 38% ('Electric toothbrush') |
| stop | -5 | -2 | 18.1 | 4.5 13.1 21.2 15.5 | 27 | 0.43 | 19.3 | 2.19 | 21.0 | 1.19 | 0.00 | Sine wave | f0 off by 2.19 oct: wrong pitch; logmel 21.0 > 1.25 x real-real 14.0: wrong tone colour; fused 1.19 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'drill'): heard as another machine; AST top-1 generic on 62% ('Sine wave') |
| start_stop | -8 | -1 | 17.7 | 4.4 12.3 19.8 15.0 | 30 | 0.42 | 20.2 | 1.27 | 22.8 | 1.04 | 0.12 | Static | f0 off by 1.27 oct: wrong pitch; logmel 22.8 > 1.25 x real-real 14.0: wrong tone colour; fused 1.04 > 0.85: unlike the real references; CLAP top-1 = family on 12% (mostly 'drill'): heard as another machine; AST top-1 generic on 88% ('Static') |
| rev | -7 | -1 | 8.1 | 3.4 2.2 1.6 5.1 | 28 | 0.51 | 16.6 | 0.37 | 10.4 | 1.09 | 0.00 | Sine wave | fused 1.09 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'drill'): heard as another machine; AST top-1 generic on 75% ('Sine wave') |
| rpm0.6 | -7 | -1 | 4.8 | 3.1 1.5 2.8 4.2 | 5 | 0.39 | 19.0 | 0.38 | 10.7 | 1.06 | 0.88 | Hum | fused 1.06 > 0.85: unlike the real references; AST top-1 generic on 75% ('Hum') |
| rpm0.8 | -6 | -1 | 5.3 | 3.3 1.2 2.4 4.4 | 5 | 0.43 | 17.6 | 0.38 | 10.6 | 1.12 | 0.62 | Hum | fused 1.12 > 0.85: unlike the real references; AST top-1 generic on 88% ('Hum') |
| rpm1.25 | -3 | -2 | 7.0 | 3.8 1.8 1.5 5.2 | 5 | 0.58 | 16.7 | 0.37 | 10.4 | 1.17 | 0.25 | Fly, housefly | fused 1.17 > 0.85: unlike the real references; CLAP top-1 = family on 25% (mostly 'drill'): heard as another machine; AST top-1 generic on 50% ('Fly, housefly') |
| rpm1.6 | -1 | -3 | 7.2 | 3.8 2.7 0.8 5.7 | 5 | 0.64 | 15.8 | 0.38 | 10.5 | 1.19 | 0.00 | Fly, housefly | hnr_g1 6.0 > real p90 5.8: low-mid tones too pure; hnr_g2 -4.1 > real p90 -4.8: whine too pure; per 0.6 > real p90 0.6: more periodic than real (buzzy); fused 1.19 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'drill'): heard as another machine |
| load0.5 | -3 | -2 | 5.0 | 3.4 1.8 1.8 5.1 | 5 | 0.52 | 16.9 | 0.35 | 10.7 | 1.19 | 0.25 | Hum | fused 1.19 > 0.85: unlike the real references; CLAP top-1 = family on 25% (mostly 'drill'): heard as another machine; AST top-1 generic on 75% ('Hum') |
| load1 | -2 | -2 | 5.1 | 3.3 1.7 1.8 4.8 | 5 | 0.55 | 17.2 | 0.36 | 11.2 | 1.20 | 0.25 | Hum | hnr_g1 5.9 > real p90 5.8: low-mid tones too pure; fused 1.20 > 0.85: unlike the real references; CLAP top-1 = family on 25% (mostly 'toothbrush'): heard as another machine; AST top-1 generic on 88% ('Hum') |
| vary0 | -3 | -2 | 6.7 | 3.7 1.7 1.6 3.9 | 5 | 0.54 | 17.1 | 0.17 | 10.2 | 1.24 | 0.00 | Hum | hnr_g2 -4.3 > real p90 -4.8: whine too pure; fused 1.24 > 0.85: unlike the real references; CLAP top-1 = family on 0% (mostly 'drill'): heard as another machine; AST top-1 generic on 100% ('Hum') |
| vary2 | -5 | -2 | 5.9 | 3.4 1.9 2.1 4.7 | 5 | 0.43 | 17.4 | 0.68 | 10.7 | 1.07 | 0.62 | Fly, housefly | f0 off by 0.68 oct: wrong pitch; fused 1.07 > 0.85: unlike the real references; AST top-1 generic on 25% ('Fly, housefly') |

## circular_saw  (5 real reference clips)

| setting | hnr | bed | grain | mod 2-20 Hz (4 groups) | wobble c | per | crest | f0 err | logmel | fused | clap | ast | listener flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **real p10/50/90** | -22/-3/1 | -4/-3/-1 | 2.3/4.0/30.6 | 2.6 0.9 0.5 0.4 | 9 | 0.50 | 17.5 | - | rr 13.6 | | | | |
| auto | -12 | -1 | 6.9 | 3.7 1.2 0.5 0.7 | 68 | 0.31 | 16.2 | 2.74 | 19.1 | 0.64 | 0.00 | Blender | hnr_g0 -5.3 < real p10 -0.7: bass is noise, not tone (rumble / bubbling); hnr_g2 -60.0 < real p10 -23.3: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -36.4: top end is all hiss; bed -0.7 > real p90 -0.7: noise bed too loud; per 0.3 < real p10 0.5: less periodic than real (noisy); f0 off by 2.74 oct: wrong pitch; logmel 19.1 > 1.25 x real-real 13.6: wrong tone colour; CLAP top-1 = family on 0% (mostly 'blender'): heard as another machine |
| steady | -11 | -1 | 5.6 | 4.3 1.1 0.5 0.7 | 14 | 0.18 | 13.8 | 3.01 | 12.5 | 0.72 | 0.00 | Buzz | hnr_g0 -5.8 < real p10 -0.7: bass is noise, not tone (rumble / bubbling); hnr_g2 -60.0 < real p10 -23.3: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -36.4: top end is all hiss; bed -0.7 > real p90 -0.7: noise bed too loud; per 0.2 < real p10 0.5: less periodic than real (noisy); crest 13.8 < real p10 14.4: flat / compressed; f0 off by 3.01 oct: wrong pitch; CLAP top-1 = family on 0% (mostly 'blender'): heard as another machine; AST top-1 generic on 12% ('Buzz') |
| start | -12 | -1 | 6.0 | 3.7 1.2 0.6 0.7 | 15 | 0.32 | 14.0 | 3.00 | 14.2 | 0.69 | 0.00 | Power tool | hnr_g0 -26.1 < real p10 -0.7: bass is noise, not tone (rumble / bubbling); hnr_g2 -60.0 < real p10 -23.3: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -36.4: top end is all hiss; bed -0.6 > real p90 -0.7: noise bed too loud; per 0.3 < real p10 0.5: less periodic than real (noisy); crest 14.0 < real p10 14.4: flat / compressed; f0 off by 3.00 oct: wrong pitch; CLAP top-1 = family on 0% (mostly 'blender'): heard as another machine |
| stop | -11 | -1 | 6.4 | 3.3 1.0 0.5 0.6 | 88 | 0.17 | 16.8 | 2.74 | 19.2 | 0.63 | 0.00 | Blender | hnr_g0 -6.7 < real p10 -0.7: bass is noise, not tone (rumble / bubbling); hnr_g2 -60.0 < real p10 -23.3: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -36.4: top end is all hiss; per 0.2 < real p10 0.5: less periodic than real (noisy); f0 off by 2.74 oct: wrong pitch; logmel 19.2 > 1.25 x real-real 13.6: wrong tone colour; CLAP top-1 = family on 0% (mostly 'blender'): heard as another machine |
| start_stop | -13 | -1 | 6.0 | 3.6 1.1 0.5 0.6 | 87 | 0.16 | 17.7 | 3.00 | 20.8 | 0.59 | 0.00 | Chainsaw | hnr_g0 -27.1 < real p10 -0.7: bass is noise, not tone (rumble / bubbling); hnr_g2 -60.0 < real p10 -23.3: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -36.4: top end is all hiss; bed -0.6 > real p90 -0.7: noise bed too loud; per 0.2 < real p10 0.5: less periodic than real (noisy); f0 off by 3.00 oct: wrong pitch; logmel 20.8 > 1.25 x real-real 13.6: wrong tone colour; CLAP top-1 = family on 0% (mostly 'chainsaw'): heard as another machine |
| rev | -17 | -0 | 5.9 | 4.4 1.0 0.5 0.5 | 44 | 0.17 | 13.9 | 3.25 | 12.9 | 0.65 | 0.00 | Vehicle | hnr_g0 -34.1 < real p10 -0.7: bass is noise, not tone (rumble / bubbling); hnr_g2 -60.0 < real p10 -23.3: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -36.4: top end is all hiss; bed -0.4 > real p90 -0.7: noise bed too loud; per 0.2 < real p10 0.5: less periodic than real (noisy); crest 13.9 < real p10 14.4: flat / compressed; f0 off by 3.25 oct: wrong pitch; CLAP top-1 = family on 0% (mostly 'blender'): heard as another machine |
| rpm0.6 | -12 | -1 | 4.3 | 3.0 1.2 0.6 0.7 | 16 | 0.16 | 13.8 | 3.01 | 11.6 | 0.81 | 0.00 | Buzz | hnr_g2 -60.0 < real p10 -23.3: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -36.4: top end is all hiss; bed -0.6 > real p90 -0.7: noise bed too loud; per 0.2 < real p10 0.5: less periodic than real (noisy); crest 13.8 < real p10 14.4: flat / compressed; f0 off by 3.01 oct: wrong pitch; CLAP top-1 = family on 0% (mostly 'drill'): heard as another machine; AST top-1 generic on 12% ('Buzz') |
| rpm0.8 | -11 | -1 | 5.3 | 3.5 1.3 0.5 0.6 | 15 | 0.32 | 13.7 | 3.01 | 12.1 | 0.72 | 0.00 | Buzz | hnr_g2 -60.0 < real p10 -23.3: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -36.4: top end is all hiss; bed -0.7 > real p90 -0.7: noise bed too loud; per 0.3 < real p10 0.5: less periodic than real (noisy); crest 13.7 < real p10 14.4: flat / compressed; f0 off by 3.01 oct: wrong pitch; CLAP top-1 = family on 0% (mostly 'blender'): heard as another machine; AST top-1 generic on 12% ('Buzz') |
| rpm1.25 | -11 | -1 | 4.9 | 3.9 1.1 0.5 0.6 | 15 | 0.17 | 13.6 | 3.01 | 12.9 | 0.71 | 0.00 | Tools | hnr_g0 -31.1 < real p10 -0.7: bass is noise, not tone (rumble / bubbling); hnr_g2 -60.0 < real p10 -23.3: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -36.4: top end is all hiss; bed -0.6 > real p90 -0.7: noise bed too loud; per 0.2 < real p10 0.5: less periodic than real (noisy); crest 13.6 < real p10 14.4: flat / compressed; f0 off by 3.01 oct: wrong pitch; CLAP top-1 = family on 0% (mostly 'blender'): heard as another machine |
| rpm1.6 | -11 | -1 | 6.2 | 4.1 1.2 0.5 0.6 | 14 | 0.16 | 13.7 | 3.01 | 13.4 | 0.69 | 0.00 | Pump (liquid) | hnr_g0 -60.0 < real p10 -0.7: bass is noise, not tone (rumble / bubbling); hnr_g1 -2.1 > real p90 -2.2: low-mid tones too pure; hnr_g2 -60.0 < real p10 -23.3: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -36.4: top end is all hiss; bed -0.6 > real p90 -0.7: noise bed too loud; per 0.2 < real p10 0.5: less periodic than real (noisy); crest 13.7 < real p10 14.4: flat / compressed; f0 off by 3.01 oct: wrong pitch; CLAP top-1 = family on 0% (mostly 'blender'): heard as another machine |
| load0.5 | -11 | -1 | 4.9 | 3.7 1.1 0.5 0.6 | 13 | 0.33 | 13.5 | 2.89 | 12.3 | 0.71 | 0.00 | Vehicle | hnr_g0 -25.6 < real p10 -0.7: bass is noise, not tone (rumble / bubbling); hnr_g2 -60.0 < real p10 -23.3: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -36.4: top end is all hiss; bed -0.7 > real p90 -0.7: noise bed too loud; per 0.3 < real p10 0.5: less periodic than real (noisy); crest 13.5 < real p10 14.4: flat / compressed; f0 off by 2.89 oct: wrong pitch; CLAP top-1 = family on 0% (mostly 'blender'): heard as another machine |
| load1 | -11 | -1 | 5.1 | 3.6 1.0 0.5 0.7 | 15 | 0.16 | 13.8 | 2.78 | 12.1 | 0.74 | 0.00 | Power tool | hnr_g2 -60.0 < real p10 -23.3: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -36.4: top end is all hiss; bed -0.7 > real p90 -0.7: noise bed too loud; per 0.2 < real p10 0.5: less periodic than real (noisy); crest 13.8 < real p10 14.4: flat / compressed; f0 off by 2.78 oct: wrong pitch; CLAP top-1 = family on 0% (mostly 'blender'): heard as another machine; AST top-1 generic on 12% ('Power tool') |
| vary0 | -12 | -1 | 5.8 | 4.5 1.0 0.5 0.7 | 15 | 0.00 | 13.6 | 3.18 | 12.5 | 0.69 | 0.00 | Power tool | hnr_g0 -60.0 < real p10 -0.7: bass is noise, not tone (rumble / bubbling); hnr_g2 -60.0 < real p10 -23.3: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -36.4: top end is all hiss; bed -0.6 > real p90 -0.7: noise bed too loud; per 0.0 < real p10 0.5: less periodic than real (noisy); crest 13.6 < real p10 14.4: flat / compressed; f0 off by 3.18 oct: wrong pitch; CLAP top-1 = family on 0% (mostly 'blender'): heard as another machine |
| vary2 | -11 | -1 | 5.1 | 3.2 1.1 0.6 0.6 | 14 | 0.18 | 13.5 | 2.84 | 12.5 | 0.71 | 0.00 | Vehicle | hnr_g0 -11.2 < real p10 -0.7: bass is noise, not tone (rumble / bubbling); hnr_g2 -60.0 < real p10 -23.3: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -36.4: top end is all hiss; bed -0.7 > real p90 -0.7: noise bed too loud; per 0.2 < real p10 0.5: less periodic than real (noisy); crest 13.5 < real p10 14.4: flat / compressed; f0 off by 2.84 oct: wrong pitch; CLAP top-1 = family on 0% (mostly 'blender'): heard as another machine |

## helicopter  (8 real reference clips)

| setting | hnr | bed | grain | mod 2-20 Hz (4 groups) | wobble c | per | crest | f0 err | logmel | fused | clap | ast | listener flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **real p10/50/90** | -27/-10/-2 | -3/-1/-1 | 6.0/7.1/67.9 | 6.5 2.0 3.0 0.7 | 163 | 0.15 | 14.6 | - | rr 13.9 | | | | |
| auto | -12 | -1 | 5.3 | 2.3 2.5 5.2 5.4 | 79 | 0.00 | 15.9 | 0.47 | 11.4 | 0.78 | 0.12 | Vehicle | mod_g0 2.3 < real p10 3.3: bass static, lifeless; grain 5.3 < real p10 6.0: smoother than real; CLAP top-1 = family on 12% (mostly 'lawn_mower'): heard as another machine |
| steady | -12 | -1 | 5.3 | 2.3 2.5 5.2 5.4 | 79 | 0.00 | 15.9 | 0.47 | 11.4 | 0.78 | 0.12 | Vehicle | mod_g0 2.3 < real p10 3.3: bass static, lifeless; grain 5.3 < real p10 6.0: smoother than real; CLAP top-1 = family on 12% (mostly 'lawn_mower'): heard as another machine |
| start | -12 | -1 | 4.5 | 2.5 2.1 0.6 0.2 | 63 | 0.00 | 14.6 | 0.48 | 12.4 | 0.80 | 0.00 | Vehicle | mod_g0 2.5 < real p10 3.3: bass static, lifeless; mod_g2 0.6 < real p10 1.0: mid-high static; mod_g3 0.2 < real p10 0.2: top static; grain 4.5 < real p10 6.0: smoother than real; wobble 63.2 < real p10 76.7: pitch steadier than real; CLAP top-1 = family on 0% (mostly 'hair_dryer'): heard as another machine; AST top-1 generic on 12% ('Vehicle') |
| stop | -12 | -1 | 20.0 | 33.0 15.9 6.0 4.2 | 388 | 0.00 | 17.2 | 0.45 | 17.5 | 0.89 | 0.25 | Vehicle | logmel 17.5 > 1.25 x real-real 13.9: wrong tone colour; fused 0.89 > 0.85: unlike the real references; CLAP top-1 = family on 25% (mostly 'drill'): heard as another machine; AST top-1 generic on 12% ('Vehicle') |
| start_stop | -13 | -1 | 23.2 | 36.9 17.9 5.9 0.3 | 96 | 0.00 | 18.0 | 0.48 | 18.7 | 0.87 | 0.25 | Mechanical fan | logmel 18.7 > 1.25 x real-real 13.9: wrong tone colour; fused 0.87 > 0.85: unlike the real references; CLAP top-1 = family on 25% (mostly 'hair_dryer'): heard as another machine; AST top-1 generic on 12% ('Mechanical fan') |
| rev | -14 | -1 | 6.0 | 2.5 2.3 5.3 5.4 | 65 | 0.00 | 15.4 | 0.44 | 11.7 | 0.80 | 0.38 | Vehicle | mod_g0 2.5 < real p10 3.3: bass static, lifeless; wobble 65.2 < real p10 76.7: pitch steadier than real; CLAP top-1 = family on 38% (mostly 'helicopter'): heard as another machine |
| rpm0.6 | -15 | -1 | 13.5 | 16.4 7.2 5.2 5.7 | 65 | 0.16 | 15.6 | 0.48 | 10.7 | 0.64 | 0.88 | Vehicle | wobble 64.7 < real p10 76.7: pitch steadier than real |
| rpm0.8 | -14 | -1 | 6.9 | 3.2 2.8 5.5 5.6 | 58 | 0.00 | 15.8 | 0.45 | 11.0 | 0.70 | 0.75 | Vehicle | mod_g0 3.2 < real p10 3.3: bass static, lifeless; wobble 57.5 < real p10 76.7: pitch steadier than real |
| rpm1.25 | -13 | -1 | 6.3 | 2.6 2.5 5.1 5.2 | 69 | 0.00 | 15.5 | 0.47 | 11.8 | 0.79 | 0.25 | Vehicle | mod_g0 2.6 < real p10 3.3: bass static, lifeless; wobble 69.0 < real p10 76.7: pitch steadier than real; CLAP top-1 = family on 25% (mostly 'hair_dryer'): heard as another machine |
| rpm1.6 | -8 | -1 | 6.1 | 2.3 2.3 4.6 4.7 | 67 | 0.00 | 15.1 | 0.47 | 12.6 | 0.77 | 0.25 | Vehicle | mod_g0 2.3 < real p10 3.3: bass static, lifeless; wobble 66.6 < real p10 76.7: pitch steadier than real; CLAP top-1 = family on 25% (mostly 'hair_dryer'): heard as another machine; AST top-1 generic on 12% ('Vehicle') |
| load0.5 | -13 | -1 | 5.3 | 2.6 2.8 5.7 6.1 | 79 | 0.00 | 16.0 | 0.56 | 11.3 | 0.75 | 0.25 | Vehicle | mod_g0 2.6 < real p10 3.3: bass static, lifeless; grain 5.3 < real p10 6.0: smoother than real; f0 off by 0.56 oct: wrong pitch; CLAP top-1 = family on 25% (mostly 'lawn_mower'): heard as another machine |
| load1 | -13 | -1 | 4.9 | 2.7 2.7 5.0 5.5 | 61 | 0.00 | 16.0 | 0.63 | 11.1 | 0.72 | 0.62 | Vehicle | mod_g0 2.7 < real p10 3.3: bass static, lifeless; grain 4.9 < real p10 6.0: smoother than real; wobble 61.4 < real p10 76.7: pitch steadier than real; f0 off by 0.63 oct: wrong pitch |
| vary0 | -9 | -1 | 5.6 | 2.6 2.5 5.6 5.8 | 180 | 0.32 | 15.5 | 0.43 | 11.0 | 0.78 | 0.38 | Vehicle | mod_g0 2.6 < real p10 3.3: bass static, lifeless; grain 5.6 < real p10 6.0: smoother than real; CLAP top-1 = family on 38% (mostly 'hair_dryer'): heard as another machine |
| vary2 | -17 | -1 | 5.4 | 3.1 2.8 5.1 5.2 | 54 | 0.15 | 15.7 | 0.50 | 12.0 | 0.73 | 0.38 | Vehicle | mod_g0 3.1 < real p10 3.3: bass static, lifeless; grain 5.4 < real p10 6.0: smoother than real; wobble 54.1 < real p10 76.7: pitch steadier than real; bed -0.8 > real p90 -0.8: noise bed too loud; peak 1.24: clips; CLAP top-1 = family on 38% (mostly 'helicopter'): heard as another machine |

## blender  (4 real reference clips IN-SAMPLE (no held-out uploaders: judged against its fit clips), thin)

| setting | hnr | bed | grain | mod 2-20 Hz (4 groups) | wobble c | per | crest | f0 err | logmel | fused | clap | ast | listener flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **real p10/50/90** | -7/-4/-2 | -3/-2/-1 | 3.4/5.7/10.7 | 1.8 2.5 1.1 3.1 | 8 | 0.46 | 14.3 | - | rr nan | | | | |
| auto | -10 | -1 | 5.6 | 2.8 1.5 0.7 1.6 | 14 | 0.15 | 14.1 | 0.26 | 5.3 | - | 0.12 | Vehicle | hnr -10.0 < real p10 -7.1: hiss: broadband noise over the tones; hnr_g1 -4.8 < real p10 -0.9: low-mid hiss over the motor tones; hnr_g2 -36.7 < real p10 -22.8: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -46.9: top end is all hiss; bed -0.8 > real p90 -1.3: noise bed too loud; per 0.2 < real p10 0.4: less periodic than real (noisy); CLAP top-1 = family on 12% (mostly 'hair_dryer'): heard as another machine |
| steady | -10 | -1 | 5.6 | 2.8 1.5 0.7 1.6 | 14 | 0.15 | 14.1 | 0.26 | 5.3 | - | 0.12 | Vehicle | hnr -10.0 < real p10 -7.1: hiss: broadband noise over the tones; hnr_g1 -4.8 < real p10 -0.9: low-mid hiss over the motor tones; hnr_g2 -36.7 < real p10 -22.8: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -46.9: top end is all hiss; bed -0.8 > real p90 -1.3: noise bed too loud; per 0.2 < real p10 0.4: less periodic than real (noisy); CLAP top-1 = family on 12% (mostly 'hair_dryer'): heard as another machine |
| start | -10 | -1 | 5.4 | 2.7 1.8 0.7 1.6 | 8 | 0.32 | 14.2 | 0.26 | 7.9 | - | 1.00 | Power tool | hnr -10.0 < real p10 -7.1: hiss: broadband noise over the tones; hnr_g1 -4.4 < real p10 -0.9: low-mid hiss over the motor tones; hnr_g2 -33.9 < real p10 -22.8: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -46.9: top end is all hiss; bed -0.8 > real p90 -1.3: noise bed too loud; per 0.3 < real p10 0.4: less periodic than real (noisy) |
| stop | -10 | -1 | 5.7 | 2.7 1.3 0.6 1.3 | 49 | 0.16 | 16.6 | 0.26 | 22.0 | - | 0.88 | Blender | hnr -9.9 < real p10 -7.1: hiss: broadband noise over the tones; hnr_g1 -5.2 < real p10 -0.9: low-mid hiss over the motor tones; hnr_g2 -29.5 < real p10 -22.8: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -46.9: top end is all hiss; wobble 48.9 > real p90 31.0: pitch warble; bed -0.9 > real p90 -1.3: noise bed too loud; per 0.2 < real p10 0.4: less periodic than real (noisy); crest 16.6 > real p90 16.5: spiky / clicky |
| start_stop | -11 | -1 | 6.2 | 3.5 1.3 0.6 1.3 | 46 | 0.15 | 17.7 | 0.38 | 24.6 | - | 1.00 | Hair dryer | hnr -10.6 < real p10 -7.1: hiss: broadband noise over the tones; hnr_g1 -6.4 < real p10 -0.9: low-mid hiss over the motor tones; hnr_g2 -33.4 < real p10 -22.8: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -46.9: top end is all hiss; wobble 45.5 > real p90 31.0: pitch warble; bed -0.9 > real p90 -1.3: noise bed too loud; per 0.2 < real p10 0.4: less periodic than real (noisy); crest 17.7 > real p90 16.5: spiky / clicky |
| rev | -14 | -1 | 5.7 | 2.9 1.6 0.7 1.5 | 29 | 0.36 | 14.7 | 0.27 | 5.9 | - | 1.00 | Vehicle | hnr -14.0 < real p10 -7.1: hiss: broadband noise over the tones; hnr_g1 -9.4 < real p10 -0.9: low-mid hiss over the motor tones; hnr_g2 -23.8 < real p10 -22.8: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -46.9: top end is all hiss; bed -0.6 > real p90 -1.3: noise bed too loud; per 0.4 < real p10 0.4: less periodic than real (noisy) |
| rpm0.6 | -15 | -1 | 5.3 | 2.4 1.5 0.8 1.7 | 45 | 0.00 | 14.2 | 0.26 | 6.2 | - | 0.00 | Vehicle | hnr -14.8 < real p10 -7.1: hiss: broadband noise over the tones; hnr_g1 -11.5 < real p10 -0.9: low-mid hiss over the motor tones; hnr_g2 -60.0 < real p10 -22.8: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -46.9: top end is all hiss; wobble 45.1 > real p90 31.0: pitch warble; bed -0.5 > real p90 -1.3: noise bed too loud; per 0.0 < real p10 0.4: less periodic than real (noisy); CLAP top-1 = family on 0% (mostly 'hair_dryer'): heard as another machine |
| rpm0.8 | -11 | -1 | 5.0 | 2.5 1.4 0.7 1.5 | 10 | 0.00 | 14.4 | 0.26 | 5.4 | - | 0.00 | Vehicle | hnr -11.4 < real p10 -7.1: hiss: broadband noise over the tones; hnr_g1 -6.3 < real p10 -0.9: low-mid hiss over the motor tones; hnr_g2 -60.0 < real p10 -22.8: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -46.9: top end is all hiss; bed -0.7 > real p90 -1.3: noise bed too loud; per 0.0 < real p10 0.4: less periodic than real (noisy); CLAP top-1 = family on 0% (mostly 'hair_dryer'): heard as another machine |
| rpm1.25 | -8 | -1 | 5.4 | 2.4 1.7 0.7 1.3 | 8 | 0.38 | 14.3 | 0.26 | 5.8 | - | 0.25 | Vehicle | hnr -7.7 < real p10 -7.1: hiss: broadband noise over the tones; hnr_g1 -1.7 < real p10 -0.9: low-mid hiss over the motor tones; hnr_g3 -60.0 < real p10 -46.9: top end is all hiss; bed -1.1 > real p90 -1.3: noise bed too loud; per 0.4 < real p10 0.4: less periodic than real (noisy); CLAP top-1 = family on 25% (mostly 'hair_dryer'): heard as another machine |
| rpm1.6 | -7 | -1 | 5.8 | 2.9 1.4 0.7 1.3 | 7 | 0.41 | 13.9 | 0.26 | 6.6 | - | 0.50 | Vehicle | hnr_g1 -1.1 < real p10 -0.9: low-mid hiss over the motor tones; hnr_g3 -60.0 < real p10 -46.9: top end is all hiss; bed -1.2 > real p90 -1.3: noise bed too loud |
| load0.5 | -10 | -1 | 4.7 | 2.9 1.4 0.6 1.6 | 14 | 0.15 | 13.8 | 0.26 | 5.3 | - | 0.00 | Vehicle | hnr -10.1 < real p10 -7.1: hiss: broadband noise over the tones; hnr_g1 -4.2 < real p10 -0.9: low-mid hiss over the motor tones; hnr_g2 -52.5 < real p10 -22.8: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -46.9: top end is all hiss; bed -0.8 > real p90 -1.3: noise bed too loud; per 0.2 < real p10 0.4: less periodic than real (noisy); CLAP top-1 = family on 0% (mostly 'hair_dryer'): heard as another machine |
| load1 | -10 | -1 | 4.5 | 2.6 1.6 0.6 1.4 | 12 | 0.15 | 13.8 | 0.33 | 5.8 | - | 0.00 | Vehicle | hnr -9.7 < real p10 -7.1: hiss: broadband noise over the tones; hnr_g1 -5.5 < real p10 -0.9: low-mid hiss over the motor tones; hnr_g2 -60.0 < real p10 -22.8: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -46.9: top end is all hiss; bed -0.8 > real p90 -1.3: noise bed too loud; per 0.2 < real p10 0.4: less periodic than real (noisy); CLAP top-1 = family on 0% (mostly 'hair_dryer'): heard as another machine |
| vary0 | -9 | -1 | 4.9 | 2.6 1.6 0.7 1.4 | 10 | 0.32 | 13.8 | 0.07 | 5.2 | - | 0.00 | Vehicle | hnr -9.1 < real p10 -7.1: hiss: broadband noise over the tones; hnr_g1 -4.3 < real p10 -0.9: low-mid hiss over the motor tones; hnr_g2 -28.9 < real p10 -22.8: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -46.9: top end is all hiss; bed -0.9 > real p90 -1.3: noise bed too loud; per 0.3 < real p10 0.4: less periodic than real (noisy); CLAP top-1 = family on 0% (mostly 'hair_dryer'): heard as another machine |
| vary2 | -9 | -1 | 4.7 | 2.5 1.6 0.7 1.4 | 12 | 0.31 | 14.2 | 0.52 | 5.4 | - | 0.00 | Vehicle | hnr -9.5 < real p10 -7.1: hiss: broadband noise over the tones; hnr_g1 -5.9 < real p10 -0.9: low-mid hiss over the motor tones; hnr_g2 -39.2 < real p10 -22.8: mid-high hiss, the whine / gear lines missing; hnr_g3 -60.0 < real p10 -46.9: top end is all hiss; bed -0.9 > real p90 -1.3: noise bed too loud; per 0.3 < real p10 0.4: less periodic than real (noisy); f0 off by 0.52 oct: wrong pitch; CLAP top-1 = family on 0% (mostly 'hair_dryer'): heard as another machine |

## hair_dryer  (1 real reference clips IN-SAMPLE (no held-out uploaders: judged against its fit clips), thin)

| setting | hnr | bed | grain | mod 2-20 Hz (4 groups) | wobble c | per | crest | f0 err | logmel | fused | clap | ast | listener flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **real p10/50/90** | -11/-11/-11 | -2/-2/-2 | 6.5/6.5/6.5 | 3.2 3.0 0.3 0.1 | 32 | 0.77 | 13.8 | - | rr nan | | | | |
| auto | -5 | -2 | 6.5 | 3.6 3.4 0.3 0.3 | 12 | 0.79 | 13.9 | 0.00 | 1.9 | - | 1.00 | Hair dryer | none |
| steady | -5 | -2 | 6.5 | 3.6 3.4 0.3 0.3 | 12 | 0.79 | 13.9 | 0.00 | 1.9 | - | 1.00 | Hair dryer | none |
| start | -6 | -2 | 6.5 | 3.6 3.5 0.4 0.3 | 12 | 0.78 | 14.8 | 0.01 | 5.2 | - | 1.00 | Hair dryer | none |
| stop | -5 | -2 | 7.6 | 5.4 2.7 0.4 0.4 | 29 | 0.78 | 16.5 | 0.21 | 17.1 | - | 1.00 | Hair dryer | none |
| start_stop | -9 | -1 | 7.4 | 5.0 3.0 0.4 0.5 | 32 | 0.59 | 18.2 | 0.74 | 20.5 | - | 1.00 | Hair dryer | f0 off by 0.74 oct: wrong pitch |
| rev | -10 | -1 | 6.3 | 4.0 2.7 0.4 0.2 | 32 | 0.77 | 15.6 | 0.00 | 3.0 | - | 1.00 | Hair dryer | none |
| rpm0.6 | -10 | -1 | 6.1 | 3.5 2.9 0.3 0.3 | 11 | 0.63 | 13.9 | 0.33 | 8.7 | - | 1.00 | White noise | AST top-1 generic on 75% ('White noise') |
| rpm0.8 | -7 | -1 | 6.6 | 3.8 3.0 0.3 0.3 | 13 | 0.74 | 13.9 | 0.11 | 4.9 | - | 1.00 | Hair dryer | AST top-1 generic on 12% ('Hair dryer') |
| rpm1.25 | -2 | -2 | 6.4 | 4.1 2.9 0.4 0.2 | 5 | 0.60 | 14.0 | 1.04 | 3.5 | - | 1.00 | Hair dryer | f0 off by 1.04 oct: wrong pitch |
| rpm1.6 | -1 | -3 | 5.8 | 4.1 1.8 0.4 0.2 | 5 | 0.57 | 13.9 | 2.00 | 6.5 | - | 1.00 | Hair dryer | f0 off by 2.00 oct: wrong pitch |
| load0.5 | -5 | -2 | 7.2 | 3.9 3.2 0.3 0.3 | 7 | 0.79 | 13.3 | 0.03 | 1.7 | - | 1.00 | Hair dryer | AST top-1 generic on 12% ('Hair dryer') |
| load1 | -5 | -2 | 6.6 | 3.6 3.1 0.3 0.3 | 11 | 0.76 | 13.9 | 0.07 | 2.3 | - | 1.00 | Hair dryer | none |
| vary0 | -5 | -2 | 6.5 | 3.6 3.4 0.3 0.3 | 12 | 0.79 | 13.9 | 0.00 | 1.9 | - | 1.00 | Hair dryer | none |
| vary2 | -5 | -2 | 6.5 | 3.6 3.4 0.3 0.3 | 12 | 0.79 | 13.9 | 0.00 | 1.9 | - | 1.00 | Hair dryer | none |

## Flags by reading (count of family x setting rows)

- 149  heard as another machine
- 109  wrong pitch
-  97  top end is all hiss
-  73  unlike the real references
-  73  mid-high hiss, the whine / gear lines missing
-  61  noise bed too loud
-  57  low-mid hiss over the motor tones
-  32  less periodic than real (noisy)
-  30  smoother than real
-  24  bass is noise, not tone (rumble / bubbling)
-  22  bass static, lifeless
-  19  hiss: broadband noise over the tones
-  19  pitch steadier than real
-  17  wrong tone colour
-  12  low-mid wobbles (2-20 Hz)
-  12  grainy / bubbling bands (2-20 Hz)
-  12  AST top-1 generic on 100% ('Music')
-  11  noise bed too quiet
-  11  mid-high static
-  11  flat / compressed
-  10  mid-high flutters (2-20 Hz)
-  10  low-mid static
-   9  bass wobbles / throbs (2-20 Hz)
-   9  too pure / whistly
-   8  whine too pure
-   7  AST top-1 generic on 62% ('Music')
-   7  pitch warble
-   6  AST top-1 generic on 88% ('Music')
-   6  AST top-1 generic on 12% ('Vehicle')
-   5  AST top-1 generic on 75% ('Music')
-   5  bass tones too pure
-   4  top static
-   3  AST top-1 generic on 75% ('White noise')
-   3  AST top-1 generic on 50% ('Music')
-   3  more periodic than real (buzzy)
-   3  clips
-   3  spiky / clicky
-   3  AST top-1 generic on 38% ('Liquid')
-   3  AST top-1 generic on 25% ('Liquid')
-   3  AST top-1 generic on 62% ('Hum')
-   3  low-mid tones too pure
-   3  AST top-1 generic on 12% ('Buzz')
-   2  AST top-1 generic on 38% ('Speech')
-   2  AST top-1 generic on 12% ('Liquid')
-   2  AST top-1 generic on 88% ('Static')
-   2  AST top-1 generic on 75% ('Hum')
-   2  AST top-1 generic on 88% ('Hum')
-   2  AST top-1 generic on 12% ('Hair dryer')
-   1  AST top-1 generic on 38% ('Sound effect')
-   1  AST top-1 generic on 38% ('Music')
-   1  AST top-1 generic on 50% ('Vehicle')
-   1  AST top-1 generic on 25% ('Water')
-   1  AST top-1 generic on 12% ('Blender')
-   1  AST top-1 generic on 25% ('Blender')
-   1  AST top-1 generic on 25% ('Pump (liquid)')
-   1  AST top-1 generic on 12% ('Pump (liquid)')
-   1  AST top-1 generic on 50% ('Liquid')
-   1  AST top-1 generic on 62% ('Speech')
-   1  AST top-1 generic on 38% ('Vehicle')
-   1  AST top-1 generic on 50% ('Hum')
-   1  AST top-1 generic on 25% ('Vibration')
-   1  AST top-1 generic on 38% ('Electric toothbrush')
-   1  AST top-1 generic on 62% ('Sine wave')
-   1  AST top-1 generic on 75% ('Sine wave')
-   1  AST top-1 generic on 50% ('Fly, housefly')
-   1  AST top-1 generic on 100% ('Hum')
-   1  AST top-1 generic on 25% ('Fly, housefly')
-   1  AST top-1 generic on 12% ('Power tool')
-   1  AST top-1 generic on 12% ('Mechanical fan')
