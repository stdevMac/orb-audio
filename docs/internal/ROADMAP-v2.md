# ORB v0.2 → v1: "ready for full video production"

**Written 2026-11-20, after the launch (9.2k views, 254 likes, 264 bookmarks, 28 stars, 225 HF downloads).**

## The goal

> A video editor or a game developer types what they see, or hands ORB the video itself, and gets sound they ship without touching it. **Jorge (@tebayoso) scores his game with ORB instead of buying ElevenLabs credits, and says so in public. Parker (@parkerbrowndev) re-runs his media pipeline and drops "a bit clanky".**

Still tiny (whole system under 25 MB), still runs in the browser (iOS included), still deterministic and editable. No vocal sounds.

### Focus (2026-11-20): games and realism first

The user's call: **lean into games and realistic audio as much as possible.** This changes priorities, not the gates:

- **Realism leads.** Phase 1 (full band, rooms and distance, humanise, anti-clank, mastering) is the core of v2, and every package is judged against real recordings (ESC-50, FSD50K) with the 1.6 harness. "Sounds like a recording", not "sounds like a synth".
- **Games are the first audience.** The game kit (2.2 item 2), the material × action engine (2.1: footsteps on every surface, hits, drops, doors, pickups), round-robin variation (1.3) and game export (4.3: variation packs, seamless loops, Unity/Godot/web runtime) move ahead of film-only work.
- **New 4.7: game runtime.** A small JS + C# runtime that renders or plays ORB sounds in-engine: random round-robin with no-repeat, per-surface footstep switching, pitch/volume jitter, loopable beds with crossfaded variations, and parameter-driven sounds (an engine RPM, a rain intensity, a fire size) that change live. Ships with a playable web demo scene (a small original level: walk on grass/wood/stone, open doors, pick up coins, rain starts).
- **Deferred to after v2:** video → sound (4.2) and broadcast delivery (BWF/EDL, 4.4). Sample-accurate onsets (0.2) stay: games need them too.
- **Game north stars:** a 40-sound game pack (UI, footsteps × 6 surfaces, weapons, magic, doors, pickups, ambience loops) where every sound passes the harness and the blind test; loops click-free; 8+ round-robins per repeated sound with no audible repeat.

### North-star numbers (all measured, all published in RESULTS.md)

| | today | v1 target |
|---|---|---|
| Blind A/B vs ElevenLabs SFX on 100 video/game prompts (≥5 listeners, "would you ship it") | not measured | **ORB preferred or tied ≥ 50%** |
| Sync: asked time → first sample above −60 dBFS, every role | up to 46 ms late | **≤ 1 ms, or a published fixed offset the API returns** |
| Bandwidth | capped at 12 kHz | **full band to 20 kHz, alias-free** |
| Loudness | −20 LUFS, peak normalised | **delivery presets: −14 (web), −16 (mobile), −23 (EBU R128), −24 (ATSC); true peak ≤ −1 dBTP** |
| Roles / textures | 47 / 13 | **≥ 150 / ≥ 30**, plus a material × action system |
| ESC-50 non-vocal classes covered | 25 / 36 | **36 / 36**, each at ≥ 0.6 CLAP similarity to its class |
| Plain-words pass rate, blind set | 70% | **≥ 90%**; multi-sound prompts ≥ 85%; counts ≥ 90% |
| Unknown nouns | invents the nearest role ("horse" → engine) | **says what it can't do and offers the nearest** |
| Cue length / events | 30 s / 8 | **5 min / 64 events, plus timelines of any length** |
| iOS Safari | silent | **plays, first tap** |

## How we work

- **Heavy lifting: OpenCode with DeepSeek Pro** (`opencode run -m openrouter/~deepseek/deepseek-pro-latest`; the OpenCode Go key expired). One work package per run, on its own branch (`v02/<pkg>`), with a brief that names the files, the contract, what must not change and the acceptance checks.
- **Review: Claude.** Every package gets at least two review rounds before merge: (1) read the full diff against the brief, (2) run `pytest -q`, the render baseline, the noise suite and the package's own metric, (3) send DeepSeek concrete fix requests, repeat until clean. Nothing merges on a self-reported pass.
- **Heavy compute** (judges, training, batch renders) on `maceo@100.89.101.15:~/orb-work`; GPU training on a RunPod pod created for the run and deleted after.
- **Gates that never move:** no noise (release blocker), no vocal sounds, `tests/test_render_baseline.py` bit-identical unless a package deliberately re-baselines (and says so), the DSP path never imports torch.

## Phase 0: trust fixes (days 1–3)

The things that made launch users bounce.

| # | package | acceptance |
|---|---|---|
| 0.1 | **iOS audio.** Create and unlock the AudioContext inside the first tap (silent buffer play), resume before every play, handle the silent switch (`navigator.audioSession.type = "playback"` where available), WebAudio → `<audio>` fallback. | plays on iOS Safari on first tap of an example chip and of a typed prompt; desktop unchanged |
| 0.2 | **Sample-accurate onsets.** Every role puts its first audible sample on `ev.t`. Random lead-in pauses (keyboard, typewriter, footsteps, applause, …) move inside the event, never before the first hit. New `orb.render.onset_offset(role, seed)` returns the residual for anything that must ramp in. | Parker's audit re-run: all 47 roles × 8 seeds ≤ 1 ms at 48 kHz; `tests/test_sync.py` enforces it |
| 0.3 | **Merge PR #1** (per-event params) after review, thank Parker. **Done 2026-11-20** (07f9713, pushed; thanked on the PR). | 587 tests pass; pitches verified |
| 0.4 | **Honest unknowns (rules layer, before planner v9).** A lexicon of nouns ORB can't do (horse, dog, voice, music, …) → the site says "ORB has no horse yet; closest: footsteps on dirt" instead of rendering an engine. | the three launch-reply prompts give sensible output or an honest message |
| 0.5 | **Launch-feedback regression set** `data/feedback_eval.jsonl`: every prompt users posted, with expected roles. | runs in `eval_freetext.py` |

## Phase 1: de-clank (weeks 1–3): fidelity

"Clanky" = band-limited, dry, mechanically identical, metallic modal ringing, nothing breathing between hits. Fix the renderer, not the planner.

| # | package | acceptance |
|---|---|---|
| 1.1 | **Full band.** Lift the 12 kHz cap: band-limited synthesis (polyBLEP / oversample ×2 + decimate) where the cap was hiding aliasing. | energy above 12 kHz within ±6 dB of the ESC-50 class median for each covered role; aliasing test (no line above Nyquist fold) passes; noise suite OK |
| 1.2 | **Space.** A small convolution room engine: 8 rooms (closet, bathroom, kitchen, office, hall, cathedral, street, forest) as procedural IRs with early reflections + diffuse tail; distance model (air absorption, direct/reverb ratio, level). Spec gets `space` and per-event `distance`. | DRR and RT60 measured within 10% of target; CLAP "in a large hall" etc. rank test |
| 1.3 | **Humanise.** Round-robin micro-variation on every repeated hit (pitch ±1–3%, spectral tilt, timing ±5 ms for human actions, never for UI/sync roles), no two hits in a cue bit-identical. | repeated-hit correlation < 0.95 for human roles |
| 1.4 | **Anti-clank pass on the modal roles.** Detect over-sharp inharmonic ringing (narrow peaks > 25 dB over neighbours lasting > 300 ms on non-tonal roles) and fix per role: damping, contact-noise, mode density. | a new "clank" metric drops ≥ 50% on non-tonal roles; AST/CLAP per role do not regress |
| 1.5 | **Mastering.** Delivery presets (−14/−16/−23/−24 LUFS, BS.1770-4 integrated), true-peak limiter at −1 dBTP (4× oversampled), DC/HP clean-up, dither on 16-bit export. | pyloudnorm agrees within 0.2 LU; true peak measured ≤ −1.0 dBTP |
| 1.6 | **Quality harness v2.** One command (`scripts/eval_quality.py`) on the remote box: AST, CLAP rank, ESC similarity, FAD per role vs ESC-50 + FSD50K (CC0/CC-BY clips), clank, loudness, sync. Produces a per-role scorecard JSON + HTML. | every later package reports its delta through it |

## Phase 2: coverage (weeks 2–6): from 47 roles to a sound vocabulary

### 2.1 Material × action engine (the big one)

Most production foley is *a thing does something to another thing*. Instead of one function per noun, a physically based generator: **action** (hit, drop, scrape, slide, roll, rattle, crush, tear, rub, bounce) × **material** (wood, metal sheet, metal solid, glass, ceramic, plastic, stone, concrete, cardboard, paper, cloth, leather, rubber, dirt, gravel, sand, grass, snow, water, flesh/body) × **size** (tiny…huge) × **hardness of the striker**. Modal banks + contact models (Hertz impact, stick-slip friction, rolling via random micro-impacts), parameters fitted per material from real recordings. 10 actions × 20 materials × sizes = thousands of plausible sounds with one engine. Becomes Spec roles `act:<action>:<material>` with params.

### 2.2 New roles, prioritised by what people asked for and what video/games need

1. **Asked at launch:** horse gallop/trot on grass/dirt/cobbles (hooves only, no whinny), hummingbird wings, distant rolling thunder + bell layering (planner, Phase 3).
2. **Game kit:** UI set (hover, confirm, cancel, error, notification, level up, coin, power-up, menu open), weapons (reload, cock, shell drop, bow, laser, plasma), magic (cast, heal, shield, teleport), creature-free monsters avoided (vocal), pickups, jumps, landings per surface, doors (wood/metal/sci-fi/creaky), chests, levers, switches, traps.
3. **Film kit:** cloth/movement foley, body falls, punches (variants), car (start, idle, pass-by with Doppler, skid, door, crash), train, helicopter, airplane flyby, motorbike, bicycle, elevator ding + doors, phone vibration, typing variants, cups/plates/cutlery, pouring variants, fridge hum, AC, fluorescent buzz (low level, no "noise"), clock variants, paper/book, zipper, keys jingle.
4. **ESC-50 gaps (non-vocal):** drinking/sipping, brushing teeth, toilet flush, vacuum cleaner, washing machine, hand saw, chainsaw, helicopter, airplane, train, door wood knock (exists), mouse click (exists).
5. **Ambience beds (13 → 30+):** rain variants (light, heavy, on tin, on window, in car), wind variants, city day/night, crowd murmur (non-intelligible, no words: walla is vocal, so only as distant, unintelligible texture if it passes the no-vocal review; otherwise skip), café, office, hospital, spaceship, cave, underwater, desert, jungle, snowstorm, river, waterfall, campfire, market, subway, highway, harbour.

Every new role: physics notes in the docstring, ≥ 4 variants by seed, judged by the Phase 1.6 harness before it ships.

### 2.3 Optional learned texture layer (stretch, gated)

For what physics can't reach convincingly at small size (engines under load, crowds, big water): a ≤ 10 M-param neural texture model trained on CC0 recordings (flow matching on a compact latent, conditioned on role + params), used only where it wins the A/B. Kill criterion: no +10 pts over DSP-only on its roles.

## Phase 3: language (weeks 4–7): planner v9

| # | package | acceptance |
|---|---|---|
| 3.1 | **Spec v3.** Up to 64 events, cues to 5 min, `space`, per-event `distance`, `params` (from PR #1) and material/action fields, a `layer` flag (sounds at the same moment), an `UNKNOWN(noun)` output. | grammar tests; old Specs still parse; tokenizer round-trip |
| 3.2 | **Data v9.** 500k+ prompt → Spec pairs: template grammar (as v8) + LLM-written paraphrases (DeepSeek, filtered by a checker that re-derives roles) + compositional multi-sound prompts + counts ("three knocks") + sequences ("then") + modifiers → params ("deep bell", "small metal", "far away") + unknowns. Blind eval sets written by people who never saw templates. | no eval prompt in train (after normalisation) |
| 3.3 | **Train planner v9** on RunPod (same 5 M scale first; try 10 M if the curve says so). | blind ≥ 90%, multi-sound ≥ 85%, counts ≥ 90%, unknown recall ≥ 90%, grammar 100%, int8 web parity |

## Phase 4: production workflow (weeks 5–9): where Jorge and Parker live

| # | package | acceptance |
|---|---|---|
| 4.1 | **Timeline API.** `orb.timeline`: a list of `{t, prompt or role+params}` of any length → one track + stems, frame-accurate at 23.976/24/25/29.97/30/50/60 fps (times can be given as timecode). | sync audit on every fps |
| 4.2 | **Video → sound.** `orb score video.mp4 "a horse chase through a forest"`: ffmpeg scene cuts + motion-energy onsets propose hit points; the planner fills them; output WAV/stems + a muxed preview MP4. Site: drop a video, get it back with sound. | 10 test clips scored end to end; hits land on detected onsets within 1 frame |
| 4.3 | **Game export.** Variation packs (N round-robins per sound), seamless loops (crossfade-checked), OGG/WAV, a JSON manifest; Unity and Godot import snippets; a JS runtime that renders on the fly in the browser (Jorge's game is web). | a loop click test; a sample Unity project imports the pack |
| 4.4 | **Delivery.** 48/96 kHz, 24-bit WAV with BWF markers, stems per role, LUFS presets from 1.5, EDL/marker CSV import from Premiere/Resolve. | files open in Resolve with markers |
| 4.5 | **Agents.** MCP tools for timeline, video scoring, packs, params; `docs/agents.md` recipes ("score this cut", "make a UI kit"). Jorge drives Unity with agents; this is how he'd use it. | an agent scores a clip end to end through MCP only |
| 4.7 | **Game runtime** (see Focus): JS + C# runtime with round-robin, surface switching, live parameters (RPM, rain intensity, fire size), crossfaded loop variations, and an original playable web demo level. | demo plays in browser; Unity sample scene plays a pack; no clicks at loop points or parameter changes |
| 4.6 | **Site v2.** iOS-proof, timeline editor (drag cues), video drop, variation pack download, honest-unknown UI, "send to agent" snippet. | Lighthouse ≥ 90 mobile; works on iOS/Android/desktop |

## Phase 5: proof (weeks 8–10)

1. **The Jorge test.** Score fermis.planeflare.com's sound list (from his game, with permission) and a 60 s film scene; offer him the pack. Parker re-runs his pipeline.
2. **Blind listening test** vs ElevenLabs SFX and Stable Audio Open on 100 prompts (50 film, 50 game), ≥ 5 listeners, randomised, "would you ship it". Publish raw votes.
3. **Release v0.2** with a video made *entirely* with ORB sound (X-format: hook, muted-friendly captions, square, short).

## Risks

- **Physics ceiling.** Some sounds won't pass blind tests from DSP alone → 2.3 is the hedge, gated.
- **Planner scale.** 64 events × params may need > 5 M params → measure the curve before growing.
- **Baseline churn.** Full band and space change every render: re-baseline once, deliberately, in 1.1, with before/after audio on the site.
- **Delegation quality.** DeepSeek output is reviewed and measured, never trusted; small packages, explicit contracts.

## Order of execution

**No site or Space deploys until the v2 release (phase 5): the site, Space and `orb.zip` are rebuilt once, at launch.**

0.1 → 0.2 → 0.5 → 0.4 → 1.6 (harness first) → 1.1 → 1.4 → 1.2 → 1.3 → 1.5 → 2.1 (material × action) → 2.2 game kit, then asked-for, then ambience beds ∥ 3.1–3.2 → 4.3 game export → 4.7 game runtime → 3.3 planner v9 → 4.1 → 4.5 → 4.6 → 5. Deferred past v2: 4.2, 4.4.

**Integration branch:** finished packages merge into local branch `v2`, not `main`. Pushing `main` redeploys the site (the Pages workflow runs on `src/orb/**` changes), so `main` only moves at the v2 release.
