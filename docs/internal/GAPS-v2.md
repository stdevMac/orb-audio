# ORB v2 gap tracker

Started 2026-11-24 on `v2` at 14c185a (planner v9, 120 roles, 13 textures). One entry per gap.
Stages: **track** → **investigate** (baseline + design + cost, then stop for OK) → **implement** (one branch `v02/<pkg>` per gap, `git merge --no-ff` into `v2`, before/after through the harness).

Status values: `tracked` → `investigated` → `approved` → `in progress` → `merged`.

All commands run from the repo root with `PY=.venv-torch/bin/python` and `PYTHONPATH=src`. Local only (M3, 16 GB): one heavy process at a time. Baseline outputs are in `runs/gaps/` (gitignored).

| # | gap | roadmap | status | days | rank |
|---|---|---|---|---|---|
| 1 | Rooms and distance | 1.2 | investigated | 2 | 1 |
| 2 | Mastering | 1.5 | investigated | 1 | 3 |
| 3 | Material × action engine | 2.1 | investigated | 4–5 | 5 |
| 4 | Game export + runtime | 4.3, 4.7 | investigated | 3 | 6 |
| 5 | Planner gaps | 3.2, 3.3 | investigated | 1 (evals) + 1.5 (data, fine-tune) | 2 (evals), 8 (fine-tune) |
| 6 | Ambience beds | 2.2 (5) | investigated | 3 | 7 |
| 7 | Proof (blind listening test) | 5 | investigated | 1 | 9 |
| 8 | Small items | – | investigated | 0.1 (8a) + 2 (8b) | 2 (8a), 4 (8b) |

Rank = realism gained per day of work; see "Plan" at the end.

Gates on every merge: `scripts/eval_noise.py` prints `targets: OK`; `tests/test_render_baseline.py` bit-identical unless the package says it re-records; no vocal sounds; no push.

## v2-max: the approved plan (2026-11-24)

The user approved the larger form: maximum realism and maximum sound count, no shortcuts, results over time. This section is the plan of record; the gap sections below keep their baselines and designs and are folded into the packages here. Standing rules are unchanged (no push, no deploy, no vocal sounds, ESC-50 never shipped, noise gate before every merge, listening test not run without the user).

**Compute.** Heavy work runs on `marcos@100.110.82.67` (16 threads, 27 GB, CPU only): `~/orb-work/venv` (torch CPU, transformers), reference audio in `~/orb-work/refs/`, one directory per branch in `~/orb-work/trees/`. The Mac is for editing and for planner training on MPS.

**Architecture decisions.**
- *Three-part sound model.* Every fitted sound = modes (ringing) + noise residual (band energies over time) + transient, fitted from CC0 / CC-BY recordings. Numbers only are stored (`src/orb/render/fits/`), never audio. ESC-50 is used for statistics and judging only.
- *Five engines* in `src/orb/render/engines/`: solids (action × material), liquids, air, rotary (machines), granular. Each exposes `render(params, n, sr, rng, crng)` and named presets. A role is a preset (data).
- *Migration by evidence.* An existing hand-written role is replaced by an engine preset only when the preset is closer to real recordings on the reference distance and not worse on the judges. Otherwise the old model stays.
- *Append-only vocabulary.* All new tokens (spaces, distances, actions, materials, sizes, new textures) go after the current last id, so old rows keep their ids and a warm start is a prefix copy. One planner fine-tune at the end.
- *numpy only in the render path*, so the site build keeps working at release.

| pkg | branch | what | depends on | status |
|---|---|---|---|---|
| P0 | – | remote box, judges, reference corpus (ESC-50 + FSD50K CC0/CC-BY clips) | – | in progress |
| P1 | `v02/ruler` | freetext import test; relabel evals for 120 roles; blind set v2 (200); blind excluded from training data | – | merged bcff03c |
| P2 | `v02/refdist` | distance to real recordings per role, with a real-vs-real floor; judges baseline for all roles | P0 | merged; purity filter and metric follow-up running |
| P3 | `v02/space` | 8 rooms + distance model, Spec `space` / event `distance` | – | merged |
| P4 | `v02/master` | LUFS presets, true-peak limiter, dither | – | merged; loudness reach + room low end in `v02/roomfix` |
| P5 | `v02/fitcore` | three-part analysis (modes + residual + transient), engine core, automatic preset fitting against P2 | P0, P2 | event half merged; texture half in rework |
| P6 | `v02/solids` | solids engine: 7 actions × 10+ materials, fitted | P5 | approved |
| P7 | `v02/liquids` | liquids engine: drops, pours, splashes, bubbles, flow | P5 | approved |
| P8 | `v02/air` | air engine: whoosh, wind, steam, hiss, jets | P5 | approved |
| P9 | `v02/rotary` | machines engine: engines, fans, drills, motors | P5 | approved |
| P10 | `v02/granular` | granular engine: rain, fire, gravel, crumple, tear | P5 | approved |
| P11 | `v02/roles` | migrate / fix existing roles by evidence, the 8 borderline ones first; click check | P2, P6–P10 | approved |
| P12 | `v02/beds` | 30+ beds built as loops, none vocal | P3, P7–P10 | approved |
| P13 | `v02/vocab` | compositional tokens, caption grammar, free-text generator, tools | P3, P6–P12 | approved |
| P14 | `v02/planner` | streaming data, fine-tune from v9, evals on old and new sets | P1, P13 | approved; training waits for the GPU machine (CPU box: ~5 s/step) |
| P15 | `v02/game` | packs, loop export, manifest, JS runtime, demo level | P4, P12 | approved |
| P16 | `v02/proof` | listening test kit (prepared, not run) | all | approved |

---

## Baseline of the gates and the harness (2026-11-24)

| check | command | result | wall-clock |
|---|---|---|---|
| noise gate | `$PY scripts/eval_noise.py --json runs/gaps/noise_base.json` | `targets: OK` | 70 s |
| quality, no judges | `$PY scripts/eval_quality.py --judges none --seeds 0-5 --jobs 4 --out runs/gaps/quality_base` | 720 clips, scorecard written | 5 min |
| free text, our set | `$PY scripts/eval_freetext.py --planner weights/planner.pt` | 66.0% (138/209); dev 68.6%, test 63.6% | 2 min 20 s |
| free text, blind | same, `--data data/freetext_blind.jsonl` | 87.5% (35/40) | ~30 s |
| free text, feedback | same, `--data data/feedback_eval.jsonl` | 5/7 | ~10 s |
| grammar | `$PY scripts/eval_spec.py --checkpoint weights/planner.pt --data data/heldout_v7.jsonl` | 498/500 roles exact (99.6%), 0 decode failures | 10 min |
| mix loudness, loops, variation | `PYTHONPATH=src:scripts $PY runs/gaps/measure.py` | see gaps 2, 4, 6 | 45 s |

**The judges cannot run on this Mac yet.** `.venv-torch` has no `transformers` or `soundfile`, there are no AST or CLAP weights in the Hugging Face cache, and ESC-50 is not on disk. Needs the user's OK (see "Asks"). Until then every per-role number below is from the objective metrics only (clank, bandwidth, loudness, onset, clicks), and those cannot tell whether a sound is recognisable.

Things the quality run showed that are not one of the eight gaps (tracked as 8d):

- Click detector counts over 6 seeds: car_horn 393, glitch 301, siren 187, insects_buzz 168, fireworks 76, door_open_creak 45, phone_vibrate 8, gunshot 3. Glitch and fireworks are clicks by design; car_horn, siren and insects_buzz are probably the detector reading a harsh periodic waveform, but that must be checked by ear before it is called a false alarm.
- 64 of 120 roles have a true peak above −1 dBTP (worst −0.2). Per-role loudness runs from −36.8 to −7.3 LUFS (median −20.5).

---

## 1. Rooms and distance (roadmap 1.2)

**Problem.** Everything renders dry and close. There is no room, and no way to say a sound is far away.

**Findings.**
- There is no shared room. Each role has its own built-in reverb (`dsp.reverb`, a decaying darkened-noise IR, 80 Hz–7 kHz): 115 of 120 roles use it, wet 0.08–0.16 for the middle half (max 0.4), decay 0.4–0.8 s for the middle half (max 2.0 s). So a door, a footstep and a bell in one cue each sit in a different, unrelated space.
- No early reflections anywhere, so nothing tells the ear the size of the room.
- "Distant" exists only in the free-text generator (`freetext.py:396`) and means −10 dB of gain. No high-frequency loss, no change in direct-to-reverb ratio, no narrowing.
- `Spec` has no `space`; `SpecEvent` has no `distance`. `tools.py` rejects unknown keys (`_SPEC_KEYS`, `_EVENT_KEYS`), so both must be added there.
- The site runs the renderer in Pyodide with numpy only. The room code must not need scipy (FFT convolution in numpy).
- The noise gate requires a −90 dBFS floor between events on no-bed cues. A reverb tail breaks that by design, so the gate needs space-aware cues (floor measured after the tail), and the existing cues stay as they are with `space` unset.

**Target.** 8 spaces (closet, bathroom, kitchen, office, hall, cathedral, street, forest) + a distance model. Spec gets `space` and per-event `distance`.

**Design.**
- `src/orb/render/space.py`. Each space is a small table: RT60 in three bands, pre-delay, room size, wall brightness. The IR is built once per space, deterministic: early reflections from a shoebox image-source model (first 8–14 taps, per-wall filtering, left/right from the source angle), then a decorrelated stereo late tail with per-band exponential decay. Outdoor spaces are different: street is a few discrete slap-back echoes off facades with almost no tail; forest is dense, short, strongly high-damped scattering.
- Distance in metres per event, default 1 m: level falls 6 dB per doubling (clamped), an air-absorption low-pass that falls with distance, the direct sound scaled by 1/d while the room send stays roughly constant (so the direct-to-reverb ratio falls with distance, which is the cue the ear uses), and the stereo image narrows.
- In `render_stems`: with a space set, the per-role reverb is switched off and each event goes to the bus as direct + send; one FFT convolution per mix. The bed gets a small send. With `space` unset nothing changes and the render is bit-identical.
- Spec: `space: str = "none"`, `SpecEvent.distance: float | None`. Caption grammar gets an optional "in a <space>" clause and "near/far/distant" per event. Until the next planner retrain, `orb.generate` reads these words from the prompt with rules (the same pattern as `unknowns.py`), so the feature works without new tokens. Tokens are added in the shared retrain (see Plan).

**Measure.** New `scripts/eval_space.py`:
- RT60 (Schroeder, T20) of each space's IR within 10% of its design value, per band.
- Direct-to-reverb ratio at 1, 4 and 16 m within 1 dB of the model, and strictly falling.
- A far render against a near render of the same event: lower LUFS, lower spectral centroid, lower DRR, in that order, for 10 roles.
- `space` unset: `tests/test_render_baseline.py` bit-identical. Noise gate `targets: OK`, with new space cues added to it.
- Listening WAVs: the same 6 cues in all 8 spaces, at 1 m and 12 m.

**Baseline.** 0 spaces. Distance = gain only (−10 dB). RT60 and DRR are per role and not designed, so there is no number to compare to a room.

**Cost.** 2 days. RAM and disk negligible; adds about 50 ms to a 12 s render. No planner change in this package.

## 2. Mastering (roadmap 1.5)

**Problem.** The mix is peak-normalised (foreground peak at 0.89). No delivery presets, no true-peak control.

**Findings** (`runs/gaps/measure.txt`, the 38 cues of the noise suite):
- Cues with events: −25.7 to −9.7 LUFS, a 16 LU spread, median −20.4. A click cue is 14 LU quieter than a sub drop. The "−20 LUFS" in the code is only applied to bed-only cues, and those actually land at −18.4 to −14.8.
- True peak: 20 of 30 event cues are above −1 dBTP; worst −0.07 dBTP. True peak is up to 0.94 dB above the sample peak, so the current sample-peak safety gain does not protect against clipping after a lossy encode.
- The BS.1770-4 meter and a 4× true-peak meter already exist in `orb/eval/quality.py`; nothing in the renderer uses them.

**Target.** Presets −14 / −16 / −23 / −24 LUFS (BS.1770-4 integrated), 4× oversampled true-peak limiter at −1 dBTP.

**Design.**
- `src/orb/render/master.py`, numpy only. Move the meter out of `eval/` so both use the same code.
- `master(audio, preset)`: measure, gain to target, look-ahead limiter (5 ms look-ahead, gain computed on the 4× oversampled peak, smoothed release), re-measure, at most three passes.
- Presets: `streaming` −14, `mobile` −16, `ebu` −23, `atsc` −24, each with a −1 dBTP ceiling. Default stays unmastered, so every existing render is bit-identical.
- Very short one-shots: BS.1770 gating is undefined below 400 ms, and a click cannot reach −14 LUFS without being crushed. For those the target is applied to the loudest 400 ms window, the limiter is capped at 6 dB of gain reduction, and the achieved loudness is returned so nothing is claimed that is not true.
- `render_spec(..., master=...)`, a CLI flag, a tool parameter, and TPDF dither when writing 16-bit.

**Measure.** New `scripts/eval_master.py`: the 38-cue suite × 4 presets. Pass = integrated loudness within 0.2 LU of the preset (or the reported cap for one-shots) and true peak ≤ −1.0 dBTP on every cue, checked with `pyloudnorm` as an independent meter (small pip install, see Asks) plus an 8× true-peak check.

**Baseline.** 16 LU spread; 20/30 cues over −1 dBTP; 0 presets.

**Cost.** 1 day. RAM and disk negligible.

## 3. Material × action engine (roadmap 2.1)

**Problem.** Coverage grows by one function per noun.

**Findings.**
- 120 roles in 11 kit files, about 7,500 lines of hand-written models. Each kit has its own private helpers (`_strike`, `_ring`, `_wood_modes`, `_slips`, `_grains` in `kit_furniture.py`, and near-copies in others).
- The fitted engine (`modal.py` + `modal_fits.py`) has 8 materials: bell, ceramic, coin, door, glass, metal, wood, church_bell, fitted from 19–53 clips each. Wood and church_bell have statistics but 0 prototype mode sets. There is no stone, concrete, plastic, cardboard, rubber or fabric.
- Only kit_kitchen, kit_sports and natural.py build sounds on the fitted engine; the other nine kits use their own hand-tuned mode tables.
- The engine has one action: `strike`. Scrape, roll, drop-and-bounce, slide, rattle and break exist only as private code inside individual roles.
- `SpecEvent.params` already exists and the planner never emits it, so an action/material pair can be carried in a Spec today without touching the vocabulary.

**Target.** action (hit, drop, scrape, roll, slide, rattle, break) × material (wood, metal, glass, ceramic, stone, plastic, cardboard, plus the fitted small objects).

**Design.**
- `src/orb/render/action.py`: one excitation model per action (hit = Hertz pulse; drop = hit + bounces with a restitution per material; scrape/slide = stick-slip noise driven by speed and pressure; roll = surface-roughness noise modulated by rotation; rattle = many small random hits; break = hit + fragment cloud) feeding the same modal bank. Material = mode set + damping law + contact stiffness from `modal_fits.py`; size scales `f1`.
- Stone, plastic and cardboard have no recordings. First version uses physical tables (stiffness, density, loss factor) and is marked `unfitted`; fitting them needs an open dataset, which is a separate ask later.
- Exposed as one role `act` with `params {action, material, size}`: the roadmap's `act:<action>:<material>`. Free text reaches it by rules first ("a glass bottle rolling on stone"); action and material tokens (about 15, not 56 roles) are added in the shared retrain.
- Existing roles are not rewritten in this package. Moving them onto the engine is a later, role-by-role job, each with a before/after judge score.

**Measure.** New `scripts/eval_actions.py`: for each of the 7 × 8 = 56 cells, renders 4 seeds and reports: passes audit, noise gate clean, clank metric (no spectral lines on non-ringing materials), and, once the judges run, AST top-5 for the material/action label where AudioSet has one (Wood, Glass, Shatter, Scrape, "Coin (dropping)", Rattle). Target: ≥ 40 of 56 cells pass all objective checks and a listening pass.

**Baseline.** 1 action (strike) × 8 fitted materials, of which 6 have prototypes. 0 of the other cells.

**Cost.** 4–5 days. RAM and disk negligible. No training in this package.

## 4. Game export + runtime (roadmap 4.3, 4.7)

**Problem.** No way to ship ORB sounds in a game.

**Findings.**
- `orb_variants` (tools.py) writes N takes of one Spec. That is all there is: no manifest, no loop mode, no runtime, no demo.
- Variation is weaker than it looks (`runs/gaps/measure.txt`, waveform correlation, 1.0 = identical): the render seed does not change a one-shot at all (1.000 on every role tested), only the event seed does. `impact` barely changes even then (0.925). Round robin between two hits of the same event: impact 0.92, metal_clang 0.84, sword_clash 0.51, glass_break 0.04.
- No bed loops as a file. Every bed is faded in (30 ms) and out (80 ms), so playing the file twice gives a level dip at the join of 3.5–8.3 dB on 12 of 13 beds. The 5 scene beds (ocean, stream, forest, night, traffic) are not loop-built at all; forest and traffic also change spectrum across the join (3.8 and 3.0 dB band mismatch).
- node and ffmpeg are installed, so the runtime can be unit-tested and OGG written locally.

**Target.** Variation packs, click-checked seamless loops, JSON manifest, a small JS runtime (no-repeat round-robin, surface switching), an original demo level.

**Design.**
- `orb.export`: a pack description (JSON: sound id → role or Spec, number of variations, surface group, loop yes/no) renders to WAV and OGG plus `manifest.json` (files, loop points, loudness, surface, weights).
- Loop mode in `render_texture`: no edge fades, the tail is crossfaded into the head so the last sample meets the first. Scene beds place events modulo the loop length so a wave that starts near the end finishes at the start.
- Variations are accepted only if they differ enough: pairwise correlation below 0.9, otherwise the event seed is stepped again. `impact` and the fixed-pitch roles need a real variation axis (which object, how hard).
- `runtime/orb-audio.js`, WebAudio, no dependencies, about 300 lines: load a manifest, `play(id, {surface})`, shuffle with no immediate repeat, small random pitch and gain, gapless loops, per-bus volume.
- Demo: an original top-down level in `examples/game-demo/` (canvas): walk over wood, gravel, metal and snow, open a door, pick up coins, cross between two ambience zones. Local only, not deployed.

**Measure.** New `scripts/eval_pack.py` + node tests:
- Every loop: join dip < 0.5 dB, 0 clicks at the join, band mismatch < 1.5 dB (the three numbers in `measure.py`).
- Every variation set: max pairwise correlation < 0.9.
- Runtime: no immediate repeat over 10,000 plays; every surface resolves; manifest validates.
- Demo loads with no console errors (checked in a local browser).

**Baseline.** Loops passing: 1 of 13 (night). Manifest, runtime, demo: none.

**Cost.** 3 days. Disk: a demo pack is about 20 MB (in `runs/`, not committed; a small one for the example).

## 5. Planner gaps (roadmap 3.2, 3.3)

**Problem.** Blind 87.5% (target 90), counts 53% (target 90), long multi-sound prompts 15%.

**Findings.** The published numbers reproduce exactly. But they measure less than they seem to:
- **The eval labels are out of date.** The sets were written before v9's new roles. The planner now picks the more specific role and is marked wrong: "footsteps on gravel in the wind" → `footsteps_gravel` (label wants `footsteps`); "close-up footsteps on a wooden floor" → `footsteps_wood`; "a punch then a body hitting the floor" → `punch` + `body_fall` (label does not allow `body_fall`); "a loud explosion followed by debris" → `explosion` + `rock_fall`. Four of the five blind failures are of this kind. Only one is a real error ("a phone buzzing twice on a wooden desk" → one vibrate plus two can openings).
- **The sets are too small for the claims.** Blind: 40 prompts, one prompt is 2.5 points, 95% interval about ±10 points. Counts: 15 prompts (8 pass). Long mixed: 13 prompts (2 pass). Neither tag can show a 5-point change.
- **Real errors that remain.** Counts: vague quantities are under-counted ("a few birds" → 1, "several fireworks" → 2, "a pair of sword hits" → 1), and "the clock tower strikes four" becomes four metal clangs. Sequences: 7 of 13 failures are an invented extra event for a phrase with no role ("someone picks it up" → `ui_pop`, "snooze button gets slapped" → `frying_sizzle`, "the rain starts" → `train`). Long prompts: roles dropped (no `wood_creak`, no `bird_chirp`), a repeated role ("a bright little chime" → 4 bells), and filler framing ("for my cooking video:") producing a stray event. Modifiers: intensity is the weakest check (68%).
- **Leak risk.** `gen_freetext.py` excludes only the prompts of `freetext_eval.jsonl` from training data, not the blind set. (Closed on `v02/ruler`: the default now excludes both blind sets and the feedback set; `tests/test_freetext.py` checks it.)
- **Training on this Mac.** `SpecDataset` reads the whole JSONL into memory (450k rows as Python dicts), and `configs/planner_v9.json` uses 8 workers, which copies it per worker. It must stream before any local run. Checkpoints and `--resume` already exist. `data/planner_v9_train.jsonl` is not on disk but is regenerable from the two generator commands in RESULTS.md.
- MPS step time (measured, v9 model, real rows up to 500 tokens): batch 16 = 0.67 s/step (24 rows/s), batch 32 = 1.33 s/step (same throughput), batch 8 = 0.60 s/step (13 rows/s). About 1.1 GB of GPU memory. CPU is 4–10× slower. So batch 16 on MPS. The v9 run (60k steps × 32 rows) would take about 22 hours here; a from-scratch run is out.

**Target.** Blind ≥ 90%, counts ≥ 90%, multi-sound ≥ 85%, grammar 100%, on sets large enough to trust.

**Design.** Two parts, on purpose separate.
- **5a. Fix the ruler (no training).** Relabel the three sets for the 120-role list (a specific role is accepted where its general role was), reporting old-label and new-label scores side by side so the change is visible. Write blind set v2: 200 fresh prompts, with at least 40 counts and 40 long mixed, never shown to the generator; add the blind files to the generator's exclude list. Keep the old 40 as a frozen subset so v9's 87.5% stays comparable.
- **5b. Fix the model (one fine-tune, shared with gaps 1, 3, 6).** Generator additions: vague-quantity words mapped to ranges, "strikes N" forms, clauses with no sound role that must produce no event, 3–5-item prompts with framing text and a bed. Then a short fine-tune from `weights/planner.pt` (low learning rate, streaming data, checkpoint every 500 steps, resumable, in the background). It is done once, after the vocabulary changes of gaps 1, 3 and 6 are in, because each of those shifts token ids and needs a retrain anyway.

**Measure.** `scripts/eval_freetext.py --planner weights/planner.pt` on `data/freetext_eval.jsonl` (by tag), `data/freetext_blind.jsonl`, the new `data/freetext_blind_v2.jsonl`; `scripts/eval_spec.py` on `data/heldout_v7.jsonl`.

**Baseline.** Our set 66.0% (counts 53.3%, sequence 43.5%, mixed_long 15.4%, modifiers 45.8%, ui_game 63.6%); blind 87.5%; feedback 5/7; grammar 99.6%. All with the old labels.

**Cost.** 5a: 1 day, no compute. 5b: 1.5 days of work plus the fine-tune: 20,000 steps at batch 16 (320k rows) ≈ 3 h 45 min in the background, resumable; about 1.1 GB GPU memory, under 3 GB RAM with streaming data; training file about 250 MB, checkpoints about 60 MB each (keep the last 3). A 2,000-step trial (22 min) comes first to check the loss falls before committing to the long run.

## 6. Ambience beds (roadmap 2.2 item 5)

**Problem.** 13 textures. No café, office, city night, cave, underwater, subway and so on.

**Findings.**
- Two kinds of bed: 8 noise presets (a spectral curve + slow LFO + grains; a new one is about 6 lines) and 5 scenes built from event models in `ambience.py` (30–40 lines each).
- All 8 noise beds pass the noise gate. The scene beds are not in the gate's suite at all.
- None is a seamless loop as a file (gap 4).
- Token ids: textures after the first 8 sit after the roles, and the no-bed token after them. `scripts/remap_planner_vocab.py` only handles a grown role list (it asserts the vocabulary grew by exactly the number of new roles). It must be extended to move the no-bed row when textures are added, and new texture rows need an init (mean of the existing texture rows).
- The rule "no vocal sounds" removes the obvious way to make a café or a subway (crowd murmur). They have to be built from objects: cups, a steam wand, chairs, a door; rails, brakes, doors, ventilation.

**Target.** 30+ textures, none vocal.

**Design.** 18 new beds → 31. Noise presets (cheap): office_hvac, server_room, airplane_cabin, car_interior, underwater, spaceship, desert_wind, blizzard. Scenes from existing event roles: cafe, kitchen, workshop, subway, train_interior, harbor, storm, cave (drips into a long dark space; gets better with gap 1), city_night, campfire. Each new bed is added to the noise gate's suite, built as a loop from the start, and gets free-text phrases. Planner: extended remap + the shared fine-tune.

**Measure.** Texture count; `scripts/eval_noise.py` with every bed in the suite, `targets: OK`; the loop test of gap 4 on every bed; CLAP rank of the bed's own description among all 31 descriptions (top-3), once the judges run.

**Baseline.** 13 textures; 8 in the gate, all pass; 1 of 13 loops; no judge score for any bed.

**Cost.** 3 days of work, then the shared fine-tune.

## 7. Proof (roadmap 5)

**Problem.** No blind listening test. The automatic judges disagree with ears.

**Findings.**
- There is nothing in the repo for a listening test.
- The judges are not even runnable here yet (see top). So today there is no proof of any kind on this machine beyond the objective metrics.
- ESC-50 is CC BY-NC. Using its clips as the "real" side of a test that other people take means distributing them, so they cannot be the references. Real references have to be CC0 recordings, which is a download to ask for.
- The role table still has no judge label that fits some roles (`skateboard_roll` → "Skateboard" scores 0), which is why the listening test matters.

**Target.** A prepared, randomised blind test that can be run when the user says so. Not run or published without the user.

**Design.** `listening/`: a static local page + a result script. Three tasks per listener, about 8 minutes: (1) name the sound, pick 1 of 6 labels, 30 roles; (2) rate realism 1–5, 30 clips, real recordings mixed in if CC0 references are approved; (3) real or generated, pairs. Order and sides randomised per listener from a seed, answers saved as a JSON file the listener sends back (no server, no account). The script gives identification accuracy per role, mean realism with 95% intervals, and the real-vs-generated confusion rate, and puts the AST/CLAP scores next to them so the disagreement is a number.

**Measure.** The kit exists; a dry run with simulated votes produces the result table; the clip list is frozen with hashes.

**Baseline.** None.

**Cost.** 1 day to prepare. Running it is the user's call.

## 8. Small items

- **8a. No test imports `src/orb/freetext.py`.** Confirmed: no file in `tests/` mentions it. Design: `tests/test_freetext.py` imports the module, generates 500 rows with a fixed seed, checks every row parses into a valid Spec and that every role in `ROLE_PHRASES` exists in `EVENT_ROLES`. Cost: 30 minutes.
- **8b. Borderline roles.** Objective baseline (6 seeds, `runs/gaps/quality_base/scorecard.json`):

  | role | LUFS | true peak | 95% rolloff | spectral lines | clicks |
  |---|---|---|---|---|---|
  | scissors_cut | −20.5 | −0.7 | 9.4 kHz | 0 | 0 |
  | hand_saw | −15.7 | −0.8 | 7.9 kHz | 0 | 0 |
  | car_door | −23.6 | −1.0 | 0.5 kHz | 0 | 0 |
  | lawn_mower | −18.5 | −1.0 | 1.1 kHz | 0 | 0 |
  | traffic_light_beep | −16.2 | −1.0 | 2.1 kHz | 1 | 0 |
  | velcro_rip | −20.2 | −0.2 | 9.3 kHz | 0 | 0 |
  | paper_tear | −18.4 | −0.8 | 9.1 kHz | 2 | 0 |
  | bowling_strike | −20.6 | −1.0 | 2.1 kHz | 0 | 0 |

  The objective metrics find almost nothing wrong with them (car_door is very dull at 530 Hz; paper_tear has two tonal lines it should not have). What is wrong is recognisability, and that needs the judges and ears. Design: per role, compare against the ESC-50 class or AudioSet label, fix the model, report judge before/after. Cost: about 2 days for the eight, after the judges are installed.
- **8c. Site int8 planner for v9.** At release, not now.
- **8d. Click counts** on car_horn, siren, insects_buzz, door_open_creak (see top). Listen first; either fix the roles or fix the detector. Cost: 2 hours.

---

## Asks (nothing is installed or downloaded until the user says yes)

| what | why | size |
|---|---|---|
| `pip install transformers soundfile pyloudnorm` into `.venv-torch` | judges; independent loudness meter | about 60 MB |
| AST weights `MIT/ast-finetuned-audioset-10-10-0.4593` (Hugging Face) | AST judge | about 350 MB |
| CLAP weights `laion/clap-htsat-unfused` (Hugging Face) | CLAP and ESC judges | about 600 MB |
| ESC-50 (GitHub, CC BY-NC, analysis only, never committed) | ESC judge, references for 8b | about 600 MB |
| later, only for gap 7: a small set of CC0 recordings | real references in the listening test | to be named when the test is built |

## Plan, ranked by realism gained per day

1. **Rooms and distance (gap 1), 2 days.** The largest audible change: every one of the 120 roles gains a real space and depth at once. No training.
2. **Ruler fixes (8a + 5a), 1 day.** No realism by itself, but every later number depends on it, and it is cheap. Includes installing the judges if approved.
3. **Mastering (gap 2), 1 day.** Removes the 16 LU spread and the clipping risk on 20 of 30 cues. Needed before any pack or listening test.
4. **Borderline roles + click check (8b, 8d), 2 days.** Eight roles made recognisable, measured with the judges.
5. **Material × action (gap 3), 4–5 days.** The largest coverage gain, and the slowest.
6. **Game export + runtime (gap 4), 3 days.** Product, not realism; loop mode is shared with gap 6.
7. **Ambience beds (gap 6), 3 days.** 18 new beds, built as loops.
8. **One planner fine-tune (5b), 1.5 days + training time.** After 1, 3 and 6 are in, so the vocabulary changes once.
9. **Listening test kit (gap 7), 1 day.** Last, so it tests the finished v2.

Total: about 19 working days.

---

## Log

- 2026-11-24: file created (stage 1).
- 2026-11-24: stage 2 baselines run, findings and designs written.
- 2026-11-24: user approved the larger plan (v2-max). Remote box set up. Stage 3 started.
- 2026-11-24: P1 merged (bcff03c). Planner v9 "before" numbers with 95 % intervals: our set 66.0 % old labels / 68.4 % v2 labels; old blind 87.5 % / 95.0 %; feedback 5/7 / 6/7; **blind v2 (200 new prompts) 34.0 % [27.8, 40.8]**. On blind v2: roles present 70 %, no extras 49 %, texture 74.5 %, counts 44 % by tag, long mixed 20 %, synonyms 25 %. Largest error class: invented extra events (102 rows), then literal-word confusions ("thunderous applause" adds thunder), unseen synonyms, wrong beds, ignored far/quiet and worded durations. Old blind prompts were not excluded from v8/v9 training data, so 87.5 % may be optimistic. Blind v2 prompts and labels were written by one agent; an independent label check is still open.
- 2026-11-24: user: run everything on the remote box; planner training waits for a GPU machine the user will provide.
- 2026-11-24: P3 merged. 15 spaces (closet, bathroom, kitchen, living_room, corridor, stairwell, hall, cathedral, tunnel, cave, car, next_room, street, forest, field), distance in metres. On the merged tree: `eval_noise.py` targets: OK, `eval_space.py` targets: OK, 345 tests passed (baseline bit-identical). RT (T20, 125 Hz–8 kHz) within 6 % of design in 10 rooms, car 14 % (< 10 ms); DRR within 1 dB in 7 spaces and within 2 dB in closet, car, corridor, tunnel (no diffuse field there). Open: 63 Hz decay off by up to 25 % in five rooms; bed and music are not sent to the room; citations written from memory, to verify; nobody has listened yet (set: box `~/orb-work/listen/space/`, 276 WAVs). Planner tokens needed later: 16 space names, distance buckets 0.5–64 m. Any master stage must also be applied in `spacemix.render_stems_space`.
- 2026-11-24: P5 event half merged (new files only; noise gate OK, 213 tests, baseline bit-identical). Held-out log-mel distance, three-part / modes only / current role / real-vs-real: glass 5.9/17.6/16.3/10.2, metal 4.7/17.0/15.4/7.8, wood 5.0/18.7/11.6/5.5, ceramic 5.3/15.3/15.8/11.1, coin 5.3/21.2/16.6/8.2, door slam 4.6/22.0/11.2/9.0, drip 7.3/16.2/16.9/10.6, gravel step 5.0/24.4/14.7/5.7. Onset rise is worse than modes-only on glass, metal, ceramic, gravel. Texture half fails the proof (worse than plain band noise on spectrum in all six families; fire and wind no better on modulation); sent back for a joint statistics fit, micro-event layer, slow modulation, background-noise subtraction. Nobody has listened yet (box: `~/orb-work/listen/fitcore/`).

- 2026-11-24: blind v2 labels audited by a second labeller (`docs/internal/BLIND-V2-AUDIT.md`, merged; docs and data only, no render code). No label points at the wrong sound; 27 rows are too strict (bed vs event, generic vs surface footsteps, `none` texture, uncounted plurals capped at two). Estimated cost to the 34 % figure: 1.5–4 points, ceiling 13.5. Proposed loosenings are in `data/freetext_blind_v2.fixes.jsonl`, not applied (the set stays frozen). To do in P13: re-score the saved v9 output with the fixes, and make family and bed-or-event equivalence scorer rules.
- 2026-11-24: P2 merged (noise gate OK, 245 tests, baseline bit-identical). Corpus on the box: 9,843 FSD50K clips (5,225 CC0, 4,618 CC-BY, 7.5 GB) + 1,320 ESC-50 (analysis only); 150 reference classes; roles 87 exact / 15 near / 18 none, beds 8 of 13. `refdist.distance(clips, family, sr, store, embeddings)`; 1.0 = like a held-out real set. Validation: real-vs-real 1.07; degradations worsen the score on average; nearest-class top-1 is 0.76 on signal alone and 0.93 with CLAP (target 0.90), so rank with `fused`, diagnose with the signal components. Borderline vs known-good separation is weak. Baseline worst: branch_snap 4.47, chopping 3.23, mouse_click 3.11, whoosh 2.79, impact 2.78; beds fire 2.48, stream 2.37, rain 2.28. Summary in `runs/gaps/refdist-515c81f/`. Open: AST purity pass (7 % done), signal-metric features, seed-count fairness; 2,047 selected clips not fetched (8 GB cap; raising it is the user's call).
- 2026-11-24: P4 merged (eval_noise and eval_space targets: OK, 270 tests, baseline bit-identical; default preset `none`). Meter matches pyloudnorm within 0.013 LU; true peak never over ceiling; 0 limiter clicks. On target: ebu/atsc 299/360 roles, 15/19 space cues; streaming 137/360 roles, 12/30 mixes, 0/19 space cues (6 dB gain-reduction cap). Found: small rooms carry infrasonic energy (bathroom 73 % under 10 Hz), worked around with a conditional 10 Hz filter; root-cause fix, bed-in-room, 63 Hz decay, peak-guard calibration, citation check and a proper loud-preset chain moved to `v02/roomfix`.
- 2026-11-24: P5 phase 2 merged (eval_noise/eval_space targets: OK; 1714 tests pass, 1 wall-clock speed test failed under box load 30 and passes alone; baseline bit-identical). 26 presets (11 event, 15 texture). Event tails silent, onset within real-real everywhere; textures beat plain band noise on spectrum (not waves) and modulation everywhere. Open: texture floor over source in 8 families (release blocker for those families; phase 3 running), event peaks up to 4.2, sparse crest, waves, shipped prototypes losing the event layer.
- 2026-11-24: FSD50K cap raised to 12 GB by the user. P2 follow-up merged (targets: OK, 243 tests). Corpus 12,894 FSD50K + ESC-50 = 14,214 clips, 167 classes, 11.27 GB. `fused` = (signal/ceiling + 2·CLAP/ceiling)/3 is the ranking score; fused top-1 0.909 on role classes. Baseline mean fused 0.75; worst metal_clang 1.25, light_switch 1.20, cork_pop 1.19. Purity pass covers 3,328 clips so far (rest running ~9 h). Still thin (<3 sources, FSD50K exhausted): pebbles, rubber_ball, wheel_roll, plastic_roll, cardboard sub-cells.

