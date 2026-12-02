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

## Browser check (orb9, headless Playwright, stage 268a873)

`scripts/check_game_browser.py --browsers chromium,firefox --modes demo,offline --variants ogg,wav
--rates 44100,48000 --soak 90` against the exported demo pack served over http. Chromium 159.0.8154.6,
Firefox 159.0. Run 3 (`full3.log`): 12 runs, 122 check rows, 0 FAIL, `browser checks: OK`. The
`tests/test_game_browser.py` test (Chromium, offline and demo, 2 s soak, 48 kHz) passed: `1 passed in 457.53s`.

- **demo**: the real page and level, walked by the harness. Audio is taken with an AudioWorklet tap on the
  master.
- **offline**: the runtime driven in an OfflineAudioContext at 44.1 and 48 kHz. It covers:
  - every take of four one-shots
  - both loop beds
  - two crossfades
  - a quick turn back at a zone edge
  - the bus volumes

### Per-run rows (run 3)

| run | takes match file (n; worst level / band / min corr) | quick turn back dip / bump | crossfades dip / bump (worst) | loop joins | slider | no clip (peak) |
|---|---|---|---|---|---|---|
| chromium_demo_ogg | 96/96; 0.43 / 0.84 / 0.998 | - | 0.10 / 0.16 | 5, dip 0.15 | 2 steps; -10.88, 10.87 (want ±10.88) | -1.23 dBFS |
| chromium_demo_wav | 96/96; 0.35 / 0.95 / 0.998 | - | 0.03 / 0.01 | 7, dip 0.11 | 2 steps; -10.88, 10.84 | -2.98 dBFS |
| firefox_demo_ogg/wav | n/a: the context never runs headless (no audio rows); no console, page or request errors; level walked; no repeat (runtime) | | | | | |
| chromium_off_44100_ogg | 44/44; 0.44 / 0.91 / 0.999 | 0.36 / 0.23 | 0.27 / 0.24 | 5+5, dip 0.15 | - | -3.11 dBFS |
| chromium_off_44100_wav | 44/44; 0.44 / 0.91 / 0.999 | 0.23 / 0.25 | 0.31 / 0.25 | 5+5, dip 0.11 | - | -3.10 dBFS |
| chromium_off_48000_ogg | 44/44; 0.00 / 0.00 / 1.000 | 0.36 / 0.23 | 0.11 / 0.18 | 5+5, dip 0.15 | - | -3.12 dBFS |
| chromium_off_48000_wav | 44/44; 0.00 / 0.00 / 1.000 | 0.23 / 0.25 | 0.00 / 0.00 | 5+5, dip 0.11 | - | -3.10 dBFS |
| firefox_off_44100_ogg | 44/44; 0.44 / 0.88 / 0.991 | 0.36 / 0.23 | 0.11 / 0.18 | 5+5, dip 0.15 | - | -3.11 dBFS |
| firefox_off_44100_wav | 44/44; 0.44 / 0.88 / 0.991 | 0.23 / 0.25 | 0.00 / 0.00 | 5+5, dip 0.11 | - | -3.10 dBFS |
| firefox_off_48000_ogg | 44/44; 0.09 / 0.74 / 0.988 | 0.36 / 0.23 | 0.11 / 0.18 | 5+5, dip 0.15 | - | -3.12 dBFS |
| firefox_off_48000_wav | 44/44; 0.10 / 0.74 / 0.987 | 0.23 / 0.25 | 0.00 / 0.00 | 5+5, dip 0.11 | - | -3.10 dBFS |

**Limits.** All limits are unchanged from the first run:
- level 0.5 dB, band 1.0 dB, corr 0.98
- crossfade and quick turn 0.5 dB against the exact equal-power render
- slider within `BUS_RT_DB`

**Every offline run, both browsers:**
- bus volumes are exact: sfx and master at 1, 0.5 and 0.25 come out at +0.000 dB; 0 is silent
- one path to the destination (master)
- no console errors, page errors or failed requests

**Codec.** The ogg variant requested 46 ogg and 0 wav; the wav-fallback variant requested 46 ogg and 46 wav.

**Timing (Chromium demo).**
- load 350 ms (ogg) and 628 ms (wav)
- first sound 508 ms and 778 ms after navigation

**Pytest, 2 s soak.** "ambience slider steps measured" was 1 in both runs: 0.2->0.7 read 10.89 and 10.88 dB.
The 0.7->0.2 step has no fit window clear of the last zone fade in 2 s, so it is not measured there. The
90 s full run measures both steps.

**Resampler model that won, Firefox offline takes (run 3):**

| run | ideal (band-limited) + delay | linear + delay |
|---|---|---|
| firefox_off_44100_ogg | 22 takes; worst level 0.12, band 0.04, min corr 0.996 | 22 takes; worst level 0.44, band 0.88, min corr 0.991 |
| firefox_off_44100_wav | 22 takes; worst level 0.12, band 0.04, min corr 0.997 | 22 takes; worst level 0.44, band 0.88, min corr 0.991 |
| firefox_off_48000_ogg | 19 takes; worst level 0.08, band 0.04, min corr 0.988 | 25 takes; worst level 0.09, band 0.74, min corr 0.999 |
| firefox_off_48000_wav | 19 takes; worst level 0.08, band 0.04, min corr 0.987 | 25 takes; worst level 0.10, band 0.74, min corr 0.999 |

The take that failed in run 2, ui_click take 3 (rate 0.9802), now matches with the ideal model in every
Firefox configuration:
- 44.1k: level -0.12 dB, band 0.03, corr 0.996-0.997
- 48k: level -0.08 dB, band 0.01, corr 0.998

The worst take is coin_pickup take 3:
- Firefox 44.1k: linear + 0.70 delay, level 0.44 dB, band 0.84, corr 0.991
- Chromium 44.1k: ideal - 0.35 delay, level -0.44 dB, band 0.91, corr 0.999

### Defects found and fixed, with a node test each

**Runtime (runtime/orb-audio.js):**

- **Crossfades were not equal power from the voice's real gain** (2bc806c, bc3fbc5).
  - Turning back at a zone edge started a second voice from 0 while the old one kept falling: a dip of about 2.1 dB.
  - The fading voice is now brought back from the gain it has.
- **Firefox refused fades that were interrupted** (8ddf2dc).
  - Firefox keeps a value curve that is still running after `cancelScheduledValues` and refuses any event inside it ("overlaps a value curve").
  - Fades are now 32 straight-ramp segments on an angle sweep, so repeated turn-backs stay equal power.
  - The mock has Firefox's curve rule.
- **Firefox silenced a loop that was brought back** (219685e).
  - This was the run 2 "quick turn back" FAIL in all four Firefox configurations: dip 20.3-20.9 dB, bump 23.3-24.6 dB, limit 0.5.
  - The revival calls `stop(t + 1e7)` to replace the fade-out's stop. Firefox throws a RangeError for stop times past its range.
  - Measured with probe_stop2.py in an OfflineAudioContext and a realtime context: 5e6 s is accepted, 9e6 s throws. Chromium accepts any finite time.
  - The try/catch hid the error, so the fade-out's stop stayed and the brook went silent about 1.3 s after the turn.
  - The far stop is now `FAR_STOP_S = 1e6` s (about 11.6 days).
  - The mock refuses stop times above 5e6 s when `firefox: true`. The test fails on the old runtime ("the brook that came back stops at 13.35") and passes now.
  - The fade curves themselves were never the cause: probe_ff.py rendered the runtime's own fade sequence on a DC source, and Firefox matched Chromium to 4 decimals.

**Demo (examples/game-demo):**
- It starts without waiting on `resume()`.
- Integer canvas size.
- Inline icon, so there is no favicon request.
- 3 dB master headroom.

### Check faults fixed (corrections, not looser limits)

- **Voice model at a rate other than 1** (268a873).
  - The check modelled every browser as Chromium: linear playbackRate after a decoder with about +0.3 sample delay. Firefox resamples decode and playbackRate with a band-limited (speex-like) resampler.
  - probe11 on the run 2 capture of ui_click take 3, Firefox 44.1k:
    - linear + delay: level 0.59 dB, band 0.78, corr 0.995 (the FAIL)
    - ideal + delay: level -0.12 dB, band 0.03, corr 0.997
  - At 48k the same take passed with the linear model by 0.013 dB (0.487). With the ideal model it is 0.08 dB.
  - The delay search (-0.75..+0.75 samples, step 0.05) now covers both models and the best correlation wins. The level, band and corr limits are unchanged.
  - **Open weakness**: the two models are close in correlation, so the winner per take is not always the browser's true resampler. For example, coin_pickup take 3 at 44.1k goes to linear in Firefox and to ideal in Chromium, both at 0.44 dB against the 0.5 limit. A stricter check would fit one model and one delay per browser and rate, and then judge every take with that fixed model. This is left as a follow-up.
- **Slider fit windows** (268a873).
  - The step was skipped only when its own time fell inside the last zone fade. The "before" window (tc-2.7..tc-0.2) could still reach back into the crossfade.
  - The pytest's 2 s soak read 0.7->0.2 as -9.56 and -9.53 dB (want -10.88), while the 90 s run read the same step right.
  - Both windows must now be clear, at least 1 s each:
    - after the last fade
    - after the previous step's 0.05 s ramp
    - before the next step
  - A new FAIL row, "ambience slider steps measured", fails a run that measured no step, so a short soak cannot pass by skipping.
- **Earlier rounds** (347e86c, 2bc806c):
  - The ogg path is matched against the decoded ogg, not the wav.
  - The crossfade is gated against the exact sample-wise equal-power render. The power sum is still reported.
  - The slider fit refits the bed phase per window: the phase walks 4 samples between 60 s and 126 s.
  - The codec is counted from page requests.
  - The quick-turn ideal follows the runtime's angle law.

### Known limits

- **WebKit was not run.** Playwright's WebKit needs system libraries that are missing on orb9, and there is no sudo there to install them. Safari behaviour (autoplay, decode of ogg) is unchecked.
- **Firefox headless never runs a realtime AudioContext**, so the Firefox demo runs have no audio rows. They check console, page and request errors, the walked level and the runtime's no-repeat. Firefox audio is covered by the offline runs at 44.1 and 48 kHz.
- **Firefox's stop-time range**: between 5e6 s and 9e6 s (measured). The runtime stays at 1e6 s.
- **Resampling at 44.1 kHz** moves bright takes by up to 0.44 dB level and 0.9 dB band against the file, in both browsers. This is within the limits, but it is the closest margin in the check.

### API proposals (not implemented)

- `dispose()` / `unload(ids)`: stop voices, disconnect nodes and drop decoded buffers, for scene changes and long sessions.
- A guard against a second `load()` on the same instance (now it decodes everything again).
- Lazy or per-area loading: `load({ only: [...] })`, so the first sound does not wait for every bed.
- An optional master limiter or soft clip (off by default) for games that stack many one-shots.
- A `sampleRate` option passed to the AudioContext, so a game can pick 48 kHz and skip the decoder resample.
- Auto-resume on `visibilitychange` and on the first user gesture, with an event when the context is blocked.

### Gates after the browser check (orb9, tree at stage 9bd9ccf, code as 268a873)

- `node --test runtime/test/ examples/game-demo/test/`: 24 pass, 1 skipped without `ORB_PACK_DIR`; 25 pass with it.
- `scripts/eval_noise.py`: `targets: OK`. `scripts/eval_pack.py --pack`: `pack targets: OK`.
- `tests/test_render_baseline.py`: `188 passed in 70.66s`; `tests/data/render_baseline.json` md5
  047bba283ce44f17fd088c9137a056e6, unchanged.
- Full `pytest tests` (with `ORB_PACK_DIR`, includes the browser test): `2304 passed, 14 skipped, 9 warnings in 2913.53s (0:48:33)`.
