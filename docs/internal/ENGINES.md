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
  texture preset is normalised to an RMS of 0.1 at `level=1`.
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
| `lead`, `hits` | optional second contact on the same object: the main contact starts `lead` s into the event, and each `[dt, gain_db]` of `hits` is another hit at `dt` s, rendered as a softer strike of the same instance |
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

```python
{"kind": "texture",
 "lv":  [40],        # long-term band power, dB
 "ms":  [40][10],    # modulation spectrum: dB variance of the log envelope per
                     # octave of modulation frequency (0.5 .. 256 Hz), in excess
                     # of plain band noise
 "cc":  [40][K],     # loadings of each band's envelope on K shared modulators
 "coh": [40],        # optional inter-channel coherence (stereo sources only)
 "ev":  {...},       # optional micro-event layer
 "har": {...}}       # optional periodic layer
```

`ev`: `rate` (1/s), `ioi_cv` (regularity: 1 = Poisson, < 1 regular, > 1
bursty), `lv` (dB power of the layer), `amp` (mean, SD in dB), `f` (median Hz,
SD in octaves), `t60` (median s, SD log10), `chirp` (median, SD in octaves
over the event), `ton` (0 noise burst .. 1 damped sinusoid), `prof` (band
profile of the bursts), optional `width`, `kernels`.

`har`: `f0`, `h` (harmonic levels, dB), `ph`, `jit` (% cycle-to-cycle),
`shim` (dB), `drift` (cents, rate), `cyd` / `cyp` (per band: depth and phase
of the noise pulsing with the cycle).

### Texture controls (`core.render_texture`)

`loop`, `level`, `rate` (event rate, drift speed), `pitch` (f0 and event
frequencies), `tilt` (dB / octave), `depth` (modulation depth), `layers` and
`gains` (`noise` / `events` / `harm`), `channels`, and
`kernel_fn(rng, i) -> np.ndarray`, which replaces the built-in micro-event
kernel, e.g. with a fitted three-part event (this is how `granular` should
make gravel, and `liquids` drips inside a pour).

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
   python scripts/fit_sound.py family brook --kind texture --classes stream --jobs 8
   ```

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
