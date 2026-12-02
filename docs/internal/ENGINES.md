# Engines: the fitted three-part model

Every physical sound in v2 is **modes + noise residual + transient**, with
parameters fitted from open recordings and stored as numbers only. This file is
the contract for the engine packages (`solids`, `liquids`, `air`, `rotary`,
`granular`) that build on the core.

| What | Where | Imports |
|---|---|---|
| Synthesis core | `src/orb/render/engines/core.py` | numpy only |
| Engine registry | `src/orb/render/engines/__init__.py` | numpy only |
| Fitted presets (generated) | `src/orb/render/fits/<name>.py`, `_index.py` | none (literals) |
| Analysis (offline) | `src/orb/fit/` | numpy, scipy, soundfile |
| Fitting CLI | `scripts/fit_sound.py` | |
| Proof | `scripts/eval_fit.py` | |
| Tests | `tests/test_fitcore.py` | |

Nothing under `src/orb/render/` may import scipy or `orb.fit`. Analysis may
import the core (it shares the filter bank, so what is measured is what is
rendered).

## Conventions

- Times in seconds, decays as T60 (s), levels in dB, frequencies in Hz.
- An event instance is normalised to a waveform peak of 1 at `effort=1`. A
  texture preset renders at its stored `rms` (0.1 unless its crest factor
  forbids it) at `level=1`.
- Renderers return float64 `(n, 2)` (`channels=1` gives `(n,)`), are
  deterministic for a given `rng` state, and never click: events start under a
  contact ramp and end under an 8 ms fade, textures fade at both ends unless
  `loop=True`, in which case the buffer is exactly periodic.
- Bands: `core.Bank`, `N_BANDS = 40` half-cosine ERB bands from 50 Hz to
  20 kHz, power-complementary (band powers add up to the signal power).
  `core.Bank(N, sr).fc` gives the centre frequencies.

## The engine contract

Each engine is a module `src/orb/render/engines/<engine>.py` with

```python
PRESETS: dict[str, dict]                       # name -> parameters, numbers only
def render(name_or_params, n, sr, rng, **controls) -> np.ndarray   # (n, 2) float64
```

- `name_or_params`: a key of `PRESETS` or a parameter dict.
- `rng`: `np.random.Generator`; the only source of randomness besides the
  optional `crng` control (the "object" stream: which prototype, object size,
  mode detuning). Same `rng`/`crng` state, same output.
- Unknown controls must raise `TypeError` (do not swallow `**controls`).
- Register the module name in `ENGINES` of `engines/__init__.py` (the five
  names are already listed; a missing module is skipped). The registry then
  serves `engines.render("solids/glass_tap", n, sr, rng, effort=0.6)` and
  `engines.presets()`.
- An engine composes the core, it does not re-implement it: schedule contacts,
  pick presets, map its own physical controls onto the core's, add what the
  core does not model (see "What the core does not do").

## Event preset format

A **family** (what `fits/<name>.py` holds):

```python
{"kind": "event",
 "protos": [instance, ...],     # fitted events of different real objects
 "var": {...}}                  # fitted spreads, see below
```

An **instance** (one fitted event; also accepted wherever a preset is):

| Key | Meaning |
|---|---|
| `contact` | contact time (s), from the 10-90 % rise of the hit |
| `dur` | length of the fitted event (s), informative |
| `modes` | `f`, `t60`, `a` (linear, relative to peak 1), `ph` (rad, cosine phase at the onset); optional `t60b` + `xb` (second decay stage that starts `xb` dB down), `gc` + `gt` (pitch glide: starts `gc` cents off, relaxes with time constant `gt`) |
| `trans` | the transient as up to 8 damped wavelets with T60 < 30 ms: `f`, `t60`, `a`, `ph`. Parametric, not a stored waveform |
| `resid` | per band: `lv` (dB power at the onset), `t1`, `xb`, `t2` (two-stage decay: `P0 [(1-c) 10^(-6t/t1) + c 10^(-6t/t2)]`, `c = 10^(-xb/10)`; `xb = 60` means single stage); `atk` (s, rise of the noise); optional `coh` (inter-channel coherence per band; a default curve is used when absent) |
| `resid.pk`, `resid.tp` | optional onset burst of the residual: `pk` dB over `lv`, falling with time constant `tp` (s). This is what puts the noise part of the attack on the contact |
| `lead`, `hits` | optional second contact on the same object: the main contact starts `lead` s into the event, and each entry of `hits` is another hit at `dt` s: `[dt, instance]`, a contact fitted on its own (the usual case), or `[dt, gain_db]`, a softer strike of the same instance |
| `gain` | calibrated level of the prototype (`orb.fit.library.calibrate_level`): the factor at which the loudest of 120 draws of it (all spreads on) peaks at 0.8. Fitted events are normalised to a modal peak of 1, and modes, residual and transient add up to several times that on some draws; the level is stored, nothing is limited |
| `vel_exp`, `resid_exp`, `nl`, `x_ref` | optional physical exponents an engine may set: level vs effort (default 1), extra residual growth with effort (0.3), tension-modulation glide (0), strike position of the recording (0.31) |

`var` (all fitted with robust SDs, see `src/orb/fit/variation.py`):

| Key | Unit | Drawn per |
|---|---|---|
| `f_jit`, `a_jit`, `t60_jit` | cents, dB, log10 | hit, per mode |
| `tilt` | dB / octave | hit (where and how hard) |
| `resid`, `trans`, `level` | dB | hit |
| `contact` | log10 | hit |
| `f_obj` | octaves | object (size) |
| `f_mode`, `t60_obj` | cents, log10 | object, per mode |

### Event controls (`core.render_event`)

`effort` (level, shorter Hertz contact as effort^-0.2, more residual),
`size` (frequencies / size, decays x size, contact x size),
`hardness` 0..1 (contact x2.5 .. x0.4; filters all three parts by the contact
spectrum), `position` 0..1 (mode k weighted |sin(pi k x)| against the recorded
hit), `damping` (> 1 shortens every ring), `vary` (scale of `var`; 0 is the
prototype itself), `proto` (which prototype; default drawn from `crng`),
`at` (start sample), `parts` and `gains` (which of `modes` / `resid` / `trans`,
dB per part), `channels`.

`core.instance(preset, crng, hit_rng, vary, proto)` draws one concrete
instance (use it when an engine needs the same object for many hits: draw the
object once with `crng`, pass the instance with a fresh `hit_rng` per hit).
`core.morph(p, q, x)` interpolates two instances (log frequency, log decay,
dB; modes paired by nearest frequency) or two texture presets.

## Texture preset format

A **family** (what `fits/<name>.py` holds) is up to three fitted clips of one
class and the spreads between the class's clips:

```python
{"kind": "texture",
 "protos": [texture, ...],
 "var": {"tilt": dB / octave, "band": dB, "depth": log2, "rate": log2,
         "f0": cents, "mix": 0..1}}
```

A **texture** (one fitted clip; also accepted wherever a preset is):

```python
{"kind": "texture", "v": 2,
 "lv":  [40],        # expected power of the noise layer per ERB band, dB
 "q":   [20][8],     # level distribution per pair of bands: dB re the median at
                     # the probabilities core.Q_PROBS (1 % .. 99.9 %)
 "ms":  [20][12],    # weight (dB) of each octave of modulation rate,
                     # 0.0625 .. 128 Hz (core.tex_mod_centers())
 "cs":  [40][2],     # loadings on two shared modulators below 4 Hz
 "cf":  [40][2],     # ... and two above
 "ev":  {...},       # optional micro-event layer
 "har": {...},       # optional periodic layer
 "sw":  {...},       # optional swell: a slow level cycle (shore waves)
 "sp":  [160],       # long-term spectrum inside the bands, dB (see "Noise from
                     # the recordings"); absent = flat
 "coh": [40],        # optional inter-channel coherence (stereo sources only)
 "crest": 12.3,      # peak / RMS of the recording (informative; the proof compares)
 "rms": 0.05}        # output RMS at level=1, see "Level" below
```

The noise layer is a Gaussian process per band with the modulation weights
`ms`, mapped point by point onto the level distribution `q`: mean, variance,
skew and kurtosis of the band envelopes are all in `q`, and the slow part of
`ms` (below 1 Hz) with the shared slow modulators `cs` is the gust / swell
model (level and tilt move together because the loadings differ across bands).

`ev`: `rate` (1/s), `c` and `fb` (onset process: `c` <= 1 is a renewal process
with that interval CV, 1 = Poisson; `c` > 1 is a Poisson process whose rate
wanders log-normally with spread `c - 1` below `fb` Hz: bursts), `amp` =
`[2, nine levels]` (law 2: the event energy in dB at the probabilities
`core.EV_PROBS`, 1 % .. 99.9 %, drawn by inverse CDF: the recording's own
level distribution, top tail included. A normal or exponential law cut at
99.5 % put the loudest 1 % of the events 6 to 10 dB under the recording's,
which is where a sparse sound's crest factor lives. Laws 0 and 1,
`[law, mu, sd, lo, hi]`, still render), `f` (median Hz, SD in octaves), `t60` (median s, SD log10, slope
against log frequency), `chirp` (median, SD in octaves / s; upward for bubbles),
`ton` (share of damped sinusoids; the rest are noise bursts with the band
profile `prof`), `eq` (per-band correction from the joint fit).

`har`: `f0`, `h` (harmonic levels, dB), `ph`, `jit` (% cycle-to-cycle),
`shim` (dB), `drift` (cents, rate), `cyd` / `cyp` (per band: depth and phase
of the noise pulsing with the cycle, i.e. noise modulated at the firing rate).

`sw` (`orb.fit.swell`): `p` (period s, from the autocorrelation of the
broadband level between 1.5 and 16 s), `j` (spread of the log cycle length),
`d` (spread of the cycle depth), `ac` (the autocorrelation at the period) and
`sh` `[8][16]`: the mean course in dB of each band group through one cycle,
crest at phase 0 (the wash coming in, the break, the hiss running out, each
with its own spectrum). Rendered as a level cycle on the noise bands with
jittered cycle lengths and depths (`core.swell_cycles`, `core.swell_db`); a
loop holds a whole number of cycles. `depth` scales it. Octave-band modulation
weights alone give the right amount of slow movement but no repeating cycle.

**Level.** A texture is fitted at an RMS of 0.1 and stored with `rms`, the
level at which it renders at `level=1`: 0.1, or lower when the recording's
crest factor is so high that 0.1 would clip (`rms * crest` stays at or under 0.6).
Ordinary presets need no limiter; a sparse one (single crackles in silence) is
simply quieter, as the recording is.

### Texture controls (`core.render_texture`)

`loop`, `level`, `rate` (event rate, drift speed), `pitch` (f0 and event
frequencies), `rpm` (rotary sources: f0 and the cycle-locked pulsing follow,
harmonic levels are re-read from the recorded spectral envelope, +3 dB per
doubling), `tilt` (dB / octave), `depth` (scales the level distributions about
their medians; 0 is stationary noise), `vary` (scale of the family's `var`; 0
is the fitted clip), `proto`, `crng` (which clip and where between clips),
`layers` and `gains` (`noise` / `events` / `harm`), `channels`, and
`kernel_fn(rng, i) -> np.ndarray`, which replaces the built-in micro-event
kernel, e.g. with a fitted three-part event (this is how `granular` should
make gravel, and `liquids` drips inside a pour).

`core.texture_instance(preset, crng, vary, proto)` returns the concrete
texture and the draw's offsets when an engine needs to hold one place.

### How a texture is fitted (`orb.fit.texture.fit_texture`)

1. **Statistics** (`orb.fit.texstats.measure`): band powers, level quantiles,
   modulation power per octave from 0.06 Hz (only bands the clip is long
   enough for: 1.5 periods), cross-band correlations of the slow and fast
   envelopes, envelope asymmetry. `texstats.distance` compares two of them.
2. **Analysis by synthesis** (`refine`): render the preset, measure the same
   statistics, move `q`, `ms`, `cs`, `cf` towards the target, repeat. `lv` is
   not iterated: it is the target band power minus what the event and harmonic
   layers put into the band, so the three layers together carry the
   recording's long-term spectrum by construction. The renders of this loop
   are made with `even=True`: in a modulation octave with 16 spectral bins or
   fewer (the slowest two or three of a render of some seconds) the noise's
   power is set to its expected value. Otherwise the loop fits the weights to
   the chance draw of one or two bins of its two seeds, and since the seeds
   are the same for every clip, every fit came out 6 to 9 dB too strong
   there on any other seed (waves: slow-modulation error 5.2 against 2.5
   between two halves of a recording).
3. **Micro-events** (`orb.fit.microevents`): onsets are peaks over a running
   background in six bands at 2 kHz frame rate, with per-band thresholds set
   on phase-randomised noise of the same spectrum (0.3 false events / s), the
   rate corrected for the detector's dead time. With an event layer the noise
   keeps a symmetric level distribution (`background_q`: the bursts belong to
   the events). The rate is the recording's and stays. The level law is
   calibrated on events per second above a level (`exceedance_steps`): each
   stored level moves by the difference between the recording's level at that
   probability and the level above which a render shows the same number of
   events per second, and stays within 10 dB of what was measured. Matching
   the quantiles of the two sets of detections instead does not converge: a
   render's detections are its events and the ripples of its noise, its weak
   events go undetected in any number, so the weak levels ran down to
   -110 dB and the rate up to 1600 / s with a third of the audible events.
   The interval CV is calibrated on the detected CV, the decay on how sharp
   the loud events are (`sharpness`: waveform peak over detected level,
   loudest tenth), since the detected decay of a render does not follow its
   kernel below some 10 ms. When the loud levels end at the lower bound the
   noise makes the detected events by itself and there is no event layer.
4. **Harmonic layer**: f0 from the autocorrelation, tracked per frame (jitter,
   drift), harmonic amplitudes, cycle-locked noise per band. Mains hum
   (50 / 60 Hz and doubles with no jitter) is not a source. With a harmonic
   layer the noise's fine spectrum `sp` is smoothed over ± f0
   (`texstats.decomb`): the comb of the recorded harmonics belongs to the
   layer that moves with `rpm`, not to the noise.
5. **Swell** (`orb.fit.swell.fit`): period, cycle shape per band group and
   jitter, when the level repeats (autocorrelation 0.3 or more at the period,
   level spread 0.7 dB or more, two whole cycles).
6. **Model selection**: with 8 s or more, `noise` and every combination of
   the layers found (`ev`, `har`, `sw`) are fitted on the first half and
   scored on the second (statistics distance + event statistics + harmonicity
   + crest factor error in dB / 3 + 4 x the difference in the level's
   autocorrelation at the held-out half's swell period); a layer stays only
   when it lowers the held-out score by 5 %. The chosen structure is then
   fitted on the whole clip. `diag["select"]` has the scores.
   `fit_texture(..., layers=(...))` forces a structure.
7. **Family** (`orb.fit.library.build_texture`): clips are fitted one by one,
   outliers (feature distance beyond median + 3 robust SD) and clips labelled
   with a class of another family are dropped (a family lists under `also`
   the classes it may share: every hail clip of the corpus is also labelled
   rain), and so are clips the reference corpus's label check did not hear as
   the class (`heard_as`: the purity-filtered class lists of
   `~/orb-work/refs/cache/index.json`; without that cache nothing is dropped).
   Which layers the family has is decided on held-out audio, like a clip's
   (`family_layers`: over the clips long enough to be split, a layer stays
   when the best candidate with it scores 5 % under the best without it in the
   median). A clip whose own fit chose other layers is fitted again with the
   family's (`library.build`, cache `texture_<layers>`): what wins held-out
   over the class is what ships, also from a clip too short to be split or
   one where the layer lost by a hair. Prototypes are clips whose own held-out score
   is in the better half and which are not in the least typical quarter of the
   class by `orb.eval.refdist` (`typicality`), in medoid order,
   and `var` is the robust spread between clips of tilt, band shape,
   modulation depth, rate and f0. The modulation bands a short prototype
   could not measure are filled from the family's long clips (`pool_slow`).

### Noise from the recordings

Recording noise must not reach a preset.

- Events: the clip's background is estimated before the onset (or from its
  quietest frames) per band and subtracted from the residual levels; a band's
  decay is followed only down to `GATE_DB` (8 dB) above the background and is
  kept only when its onset stands `PEAK_DB` (12 dB) above it; modal decays are
  capped at what was measured above the floor (`cap_modes`, and `cap_resid`
  for the residual bands, none of which rings longer than 4 s); events under
  `SNR_PROTO` (35 dB) are never prototypes and those under `SNR_STATS` (20 dB)
  do not count in the spreads.
- The renderer adds no floor of its own. A residual band is an envelope times
  band noise at the band's low rate; a sharp onset fills that whole baseband,
  and its hard edge (half the band rate, or 0 Hz for the lowest band) used to
  ring over the entire buffer as a sinc tail, 70 to 85 dB under the event and
  stationary. `Bank.add(..., taper=True)` rolls the baseband off smoothly and
  events are rendered with it: the tail is now under -150 dB.
- `orb.fit.event.tail_check` renders an event for 12 s and requires the tail
  at 10 s to be below -90 dB re peak with no stationary hiss in the residual;
  `build_event` takes no prototype that fails it, and `scripts/eval_fit.py`
  reports it for every held-out fit and every shipped prototype.
- Textures: `scripts/eval_fit.py` requires that no band 40 dB under the
  loudest one carries over 3 dB more than the source does, bands beside a
  spectral cliff included (mean power of three draws against the recording,
  which counts down to 90 dB under its loudest band). The same measure
  between the two halves of the recording is printed next to it
  (`floor_real`): where the recording itself moves by more than 3 dB in a
  quiet band, the target is not known to 3 dB there.
- Where the floor came from, and why `sp` exists. Replaying a recording's own
  band envelopes through the bank reproduces its quiet bands to 2-3 dB, so
  the statistics fit was not the cause. Stationary noise at the recording's 40
  band levels already stood 10 to 36 dB over the source beside a cliff: a
  cos² band half-overlaps its neighbours, so a band whose level ends inside it
  (a low-pass at 6 kHz, a notch, the rumble filter) is filled across its whole
  width by its own level. `sp` is the long-term spectrum inside the bands
  (`core.N_FINE` = 160 points, dB re the band shape, -60 .. +12), applied to
  the noise spectrum and as a zero-phase filter to the event layer. It starts
  as the measured fine shape (`texstats.fine_shape`) and is then refined by
  analysis by synthesis with the rest (`refine`), which also takes out what
  amplitude modulation spreads over the cliff (a band modulated at rate r is
  ±r wider): only the part of the error that 40 band levels cannot carry goes
  into `sp`, and outside 30 Hz .. `F_TOP` it can only cut.

## Adding a preset by fitting

Reference clips live on the compute box under `~/orb-work/refs/fsd50k/`
(`manifest.jsonl` + `clips/<id>.wav`, the CC0 / CC-BY slice of FSD50K). All
commands run from the repository root with `PYTHONPATH=src`.

1. Look at a clip first: how it segments and what the model makes of it.

   ```
   python scripts/fit_sound.py inspect ~/orb-work/refs/fsd50k/clips/108408.wav -v
   ```

2. Fit a class of the manifest into a family preset (cached per clip under
   `~/orb-work/fitcore/cache`; a quarter of the clips, by hash of the id, is
   held out for the proof and never becomes a prototype):

   ```
   python scripts/fit_sound.py family glass_tap --kind event --classes glass_clink --jobs 8
   python scripts/fit_sound.py family brook --kind texture --classes stream --jobs 8 --limit 24
   python scripts/fit_sound.py family anvil --kind event --ids 108408,386518   # curated clips
   ```

   A texture clip takes about a minute to fit, so `--limit` (long clips
   first) keeps a family to a few dozen. The manifest's labels are noisy:
   clips that also carry a class of another family and statistical outliers
   are dropped; `--ids` takes a hand-picked list instead (no label filter, no
   hold-out).

   or fit named files (your own CC0 / CC-BY recordings):

   ```
   python scripts/fit_sound.py files anvil --kind event --clip path.wav:ID:UPLOADER:CC0
   ```

   This writes `src/orb/render/fits/<name>.py` (`PRESET`, `PROVENANCE`) and
   refreshes `_index.py`. Only CC0 and CC-BY sources are accepted
   (`orb.fit.pack.credit` refuses anything else); ESC-50 is CC BY-NC and must
   never be fitted into a shipped preset.

3. Use it: `from orb.render.fits import PRESETS`, then
   `core.render(PRESETS["glass_tap"], n, sr, rng, effort=0.7)`, or list it in
   your engine's `PRESETS`.

4. Prove it: add the family to `FAMILIES` in `src/orb/fit/library.py` (kind,
   manifest classes, the hand-written role to beat) and run

   ```
   python scripts/eval_fit.py --families glass_tap --jobs 8
   ```

Do not edit generated preset files by hand. If a fit is wrong, fix the
analysis or the choice of clips and fit again; physical exponents
(`vel_exp`, `nl`, ...) belong in the engine, layered over the fitted numbers.

## What the core does not do

- One event is one contact (plus at most one fitted pre-contact). Bouncing,
  rolling, scraping and breaking are contact schedules: the engine's job.
- Modes are linear and independent; no coupling, no nonlinearity beyond the
  `nl` glide.
- The residual is band noise under smooth envelopes: fine structure inside a
  band (individual grains, bubbles) is only in the micro-event layer of a
  texture, or in an engine's own scheduler.
- No room. Reverberation in the source recordings ends up in the residual's
  second decay stage.
- FSD50K clips are mono, so `coh` is not fitted from them
  (`orb.fit.texture.coherence` fits it from stereo material); the default
  coherence curve applies.

## Engine: air

`src/orb/render/engines/air.py` (presets in `src/orb/render/fits/air/`, fit by
`orb.fit.air` through `scripts/fit_air.py`, proof `scripts/eval_air.py`,
tests `tests/test_air.py`). The module docstring is the full reference; in
short:

| Kind | Families | Model |
|---|---|---|
| `bed` | wind, howl (wind through gaps), trees (wind in leaves), steam, whistle (kettle and steam whistles), hiss | Gaussian band noise with fitted band levels, its level moved in dB by one common gust process and eight band-group processes, variances per octave of modulation rate (0.03-32 Hz); fitted tones (whistles) |
| `whoosh` | whoosh | the analysed events themselves: rise / fall envelope shapes, centroid trajectory (speed and Doppler), spectrum around the centroid, Aeolian tone |
| `burst` | spray | attack / hold / release, hold spectrum, brighter onset, slow drift |

- The modulation is fitted as the **excess over the floor**: a render of the
  same spectrum with no modulation is measured exactly as the recording, and
  an octave gets modulation only when the recording's variance is over that
  floor by more than its sampling scatter. A steady hiss gets none, so it
  does not wobble ("bubbles"); wind keeps its gusts and buffeting.
- Physics over the fit: flow noise ~ U^6, jets ~ U^8 (Lighthill), whistle
  pitch ~ U (Strouhal), U ~ sqrt(pressure); `decay` drops level and pitch
  together; leaves in trees (hand-built, no reference class) ~ U^3.
- Controls are keyword only and checked per family (`CONTROLS`); beds loop
  seamlessly with `loop=True`. `gustiness` runs 0-2: at 3 the gustiest
  fitted recordings put the extreme corner 13 dB over the default peak.
  Inside a bed, the level 2 sd above the median (`HOLD_Z`) sits where the
  fitted mean power would, whatever the gust strength, and a whistle or
  leaves share that level with the noise; the render as a whole is then
  levelled on its active RMS (below). Gustier air gets deeper lulls, not
  louder peaks. The fit renders with the mean
  held (`hold=False`), which is what its statistics are matched on.
- howl, trees and whistle are chosen by the uploader's title inside the
  broad classes (the corpus has no finer label) and come before the broad
  families. A kettle-only family would have 3 clips by 3 uploaders, too few
  for an uploader-held-out proof, so kettles are fitted with steam whistles.
- Level (no limiter): every render is levelled on what was drawn, one
  static gain: its active RMS (100 ms frames within 20 dB of the loudest)
  is the preset's `rms`, the median of the family's training recordings as
  uploaded, so a default sits where a real clip does; a render whose peak
  would then pass `ceil` (0.63, 0.7 less a 10 % margin) is put with its
  peak there instead. The level process is log-normal, so a few draws in
  ten crest 20-25 dB (as the real clips do: their median crest is 14-25
  dB); with the gain bounded instead by the worst draw and corner, as
  before, defaults sat 4-18 dB under the real clips (whistle, steam,
  whoosh, spray). `cal` in each preset records the levels, the peaks and
  the share of default draws held at the ceiling. Fold fits are calibrated
  on their own training clips. The expected-power hold (`HOLD_Z`) still
  sets the relative level of whistles and leaves inside a bed.
- No grammar role or token uses the engine yet; the comparison with the
  hand-written roles is in `eval_air.py`.
