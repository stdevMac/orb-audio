# P8 air engine: results

Branch `v02/air` (engine commits 03f2a6c and f22a9b3). Box: orb6. Eval: `scripts/eval_air.py`, full leave-uploader-out folds (4) on every FSD50K clip of every family, with no sampling. Every render is scored against its held-out real clip with logmel, spectrum, modspec, events, crest, HF share, floor, wobble, harmonic-to-noise, fused refdist, CLAP and AST. The listening set is in `~/orb-listen/air/` on the Mac (not committed), with `FEEDBACK.md`. The text results (eval.json, eval_clips.tsv with one row per held-out clip, judges, logs) are in `~/orb-listen/air/eval/`.

## Per-sound table (engine, medians over held-out clips)

| sound | n | logmel | spectrum | modspec | events | crest err | HF share dB | floor dB | wobble dB | harm | CLAP top-1 | CLAP top-5 | AST top-1 | engine / real-real (spectrum, modspec, logmel) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hiss | 59 | 12.38 | 8.70 | 5.55 | 4.76 | 5.1 | +0.4 | +7.2 | -4.8 | 0.12 | 0.00 | 0.00 | Rain on surface | x0.91, x0.87, x0.96 |
| howl | 23 | 9.26 | 12.68 | 10.29 | 4.17 | 3.4 | -14.9 | +3.7 | -5.0 | 0.26 | 1.00 | 1.00 | Eruption | x1.26, x1.40, x0.90 |
| spray | 18 | 17.42 | 10.12 | 8.27 | 8.97 | 6.5 | +2.2 | -70.7 | +2.8 | 0.11 | 0.22 | 0.72 | Explosion | x0.93, x1.17, x1.10 |
| steam | 69 | 10.90 | 7.41 | 5.57 | 4.06 | 4.5 | +0.5 | +4.5 | -2.0 | 0.11 | 0.04 | 0.26 | Rain on surface | x0.78, x0.72, x0.84 |
| trees | 14 | 17.01 | 16.11 | 5.66 | 5.64 | 8.2 | +3.2 | +2.1 | -2.9 | 0.07 | 0.00 | 0.64 | Rain on surface | x1.53, x0.97, x1.40 |
| whistle | 11 | 17.63 | 20.60 | 6.86 | 5.18 | 4.5 | +18.1 | +5.4 | -4.7 | 1.46 | 0.64 | 0.64 | Vehicle | x1.20, x1.19, x1.06 |
| whoosh | 193 | 13.87 | 11.75 | 4.95 | 6.54 | 3.3 | +1.1 | -27.4 | +1.7 | 0.52 | 0.96 | 0.97 | Sound effect | x1.06, x1.19, x1.17 |
| wind | 98 | 13.32 | 12.53 | 6.07 | 5.09 | 3.5 | +1.2 | +7.4 | -3.7 | 0.06 | 0.00 | 0.73 | Wind noise (microphone) | x0.86, x0.94, x0.88 |

The incumbents on logmel (lower is better):

| sound | engine | fitcore | role | shipped |
|---|---|---|---|---|
| hiss | 12.38 | 12.53 | - | 13.21 |
| howl | 9.26 | 10.14 | 13.38 / 10.26 | - |
| steam | 10.90 | 12.28 | - | 11.78 |
| trees | 17.01 | **10.75** | 11.24 | - |
| whistle | 17.63 | 18.99 | - | - |
| whoosh | 13.87 | - | 19.70 | 14.38 |
| wind | 13.32 | **12.25** | 15.31 / 13.26 | 13.33 |

Cost (`--cost`, under taskset): every family is at 0.025 to 0.067 x real time, and its worst-case peak is at or below the 0.63 ceiling. Cost and peak targets: OK.

## Eval targets: 9 failed (open weaknesses)

- whistle: HF share +18.1 dB vs real > +3.0
- howl: wobble -5.0 dB vs real, |.| > 3.0
- trees: logmel 17.01 not below the incumbents' 10.75
- trees: crest error 8.2 dB > 6.0
- trees: HF share +3.2 dB vs real > +3.0
- wind: logmel 13.32 not below the incumbents' 12.25
- wind: wobble -3.7 dB vs real, |.| > 3.0
- spray: crest error 6.5 dB > 6.0
- spray: AST hears noise / speech first in 5/18 engine renders (real 2/18)

Outliers: 616 engine or shipped renders over 485 held-out clips are flagged (HF share > +3 dB, floor > +6 dB, wobble > +3 dB, harm > 0.3, CLAP rank >= 5 or AST noise/speech). By sound, for the engine:

| sound | flagged | character | floor | harm | HF share | wobble |
|---|---|---|---|---|---|---|
| hiss | 59 | 59 | 32 | 9 | 22 | 6 |
| howl | 15 | 2 | 11 | 7 | 5 | - |
| spray | 15 | 9 | - | 4 | 7 | 4 |
| steam | 66 | 52 | 31 | 9 | 20 | 13 |
| trees | 11 | 5 | 4 | 1 | 7 | 2 |
| whistle | 11 | 4 | 4 | 9 | 7 | - |
| whoosh | 164 | 24 | 58 | 106 | 89 | 15 |
| wind | 84 | 26 | 54 | 21 | 46 | 11 |

Worst sounds:
- trees: loses logmel to fitcore and role. It is too steady (crest) and too bright, and the judges hear rain or a waterfall.
- whistle: HF share +18 dB. Harmonic-to-noise is off by 1.46 (real-real 0.51), and CLAP hears an airplane in 4 of 11 renders.
- hiss and steam: CLAP top-1 is near 0 and AST hears "Rain on surface". This is also true for fitcore and shipped, so the CLAP prompts for these classes may simply be weak. Both still beat every incumbent on logmel.
- wind: just behind fitcore on logmel, with too little fast flutter.

## Whistle level: tried, not changed

levels.py put the default whistle at -3.1 dB under the real active RMS, while calibration put it at -1.65 dB. The cause is crest: the render's crest is 17.2 dB against the recordings' 13.7 dB, so the render is held at the 0.63 peak ceiling (92% of renders) and cannot reach the real level. Crest diagnostics on the bed: gust process off gives 13.6 dB, x0.25 variance gives 14.5 dB, and the default gives 16.4 dB. Spread gust does not matter. I tried scaling the fitted gust process by hand and refitting:

| gust scale | calibration dB | levels.py dB | logmel | CLAP top-1 | targets (whistle-only eval) |
|---|---|---|---|---|---|
| 1.0 (shipped) | -1.65 | -3.1 | 17.63 | 0.64 | HF share fails |
| 0.7 | -1.2 | -2.2 | 19.73 | 0.55 | logmel, HF share, CLAP fail |
| 0.5 | -0.7 | -0.5 | 20.70 | 0.45 | logmel, HF share, CLAP fail |

A shallower gust fixes the level, but it costs 2 to 3 points of logmel (the gusts also move the whistle's pitch, which widens its line as in the recordings). It also drops the engine below fitcore and fails the CLAP target. I kept the fitted gust (scale 1.0). The test requirement (calibration within 3 dB) holds, and the 0.1 dB levels.py overshoot is the smaller cost. A better fix would separate the blast on/off envelope from the pitch-moving gust.

## Gates

Run on orb6 at f22a9b3 (fitted whistle unchanged):

- `scripts/eval_noise.py`: `targets: OK`
- `tests/test_render_baseline.py`: `188 passed in 69.78s (0:01:09)` (bit-identical, baseline not re-recorded)
- full `pytest tests`: `1731 passed, 14 skipped, 9 warnings in 1700.67s (0:28:20)`
- `scripts/eval_air.py --cost`: `targets: OK`
