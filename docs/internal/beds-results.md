# Beds (P12): results

18 new layered, loopable, deterministic background beds in `src/orb/render/beds.py`, served
through `bed:<place>` rows of `src/orb/render/resolve_table.tsv`. Every bed was measured against
real recordings: 24 renders of 10 s per bed and per stand-in, in 4 sets of 6. Every bed was
measured; none was sampled. Run on orb5, 2026-11-28.

Result: tier A 1 (server_room), B 1 (cave), C 16, F 0 by the script. Storm should be F (see
Outliers). 11 beds are active: each is closer to the real place than the old bed the resolver
served (its stand-in), and no judge scores it below the stand-in. The other 7 stay candidate, and
the resolver keeps serving their stand-in.

This is a weak result. Most beds are closer to the place than what ORB had, but only one is near
the spread of the real recordings, and the CLAP judge hears 12 of the 18 as some other place
(mostly "blizzard"). The beds read as shaped noise with a few events on top. Recordings,
not the fit, are the main limit for half of them (see the per-bed causes).

## How it is measured

- Fused: the median over the 4 sets of `refdist.distance` to the reference class. The floor is
  the class's own 6-clip held-out distance, so the ratio fused/floor is 1.0 for a set of real
  clips.
- CLAP judge: the share of renders whose zero-shot top-1 over the 18 place prompts is the right
  place. AST judge: the share whose AST top-1 is one of the class's AST labels. The same two
  shares are computed over the real clips ("real").
- Tiers (BRIEF-exit):
  - A: fused ≤ 1.25 × floor, and both judges within 0.10 of the real clips.
  - B: fused < 0.8, and CLAP does not confuse the bed with another place more than it confuses
    the real clips.
  - C: otherwise.
  - F: fails hygiene (non-finite, non-deterministic, clicks, the loop seam, or the soft knee
    engaging at the default, low or high level).
- References come from the private beds cache `~/orb-work/beds/refs/cache` (place classes
  built from FSD50K under the 12 GB cap), falling back to the nearest shared class.
- The layers were fitted to the class median of the same clips (`fit/fit.json`), with no
  held-out split. The fused score is therefore slightly optimistic for every bed.

### AST scores: where they come from

- Renders: AST and CLAP are computed fresh on every render, cached by audio hash in
  `~/orb-work/beds/emb_cache`.
- Real clips: read from the cache's `embed.npz`. The shared `~/orb-work/refs/cache/embed.npz`
  has AST rows for only 9,216 of its 14,214 clips.
- Fault found and fixed:
  - The evidence read a missing (NaN) row as label 0, "Speech", so the real-clip AST judge was
    wrong.
  - The purity check kept unreached clips as "unchecked", so speech could stay in a reference.
  - `beds_refs.py ast` computed the missing rows for every place-class clip, then (`--also`)
    for every clip of the shared classes the table measures against. That is 1,625 clips,
    saved in `refs/ast_places.npz`. They are written only to a private `embed.npz`; the shared
    cache is untouched.
  - `beds_refs.py cache --also` then ran purity again on those shared classes with the new
    rows. It dropped 18 speech clips from airplane, 1 speech clip from wind, 1 music clip from
    fire, and off-class clips from all five shared classes (airplane 3, wind 51, waves 16,
    traffic 2, fire 82).
- The real AST judge now reads only clips with rows. Every row of the table has AST rows for
  all its real clips (ast_n = n on all 17 measured beds), so no row depends on a clip without
  an AST score.

## The table

Columns:
- fused (stand-in): the bed's fused distance, with the stand-in's in brackets.
- CLAP and AST: bed / real.
- confused: CLAP's top wrong place and its share of renders.

| bed | ref class (n) | fused (stand-in) | floor | ratio | CLAP | AST | confused | tier | row |
|---|---|---|---|---|---|---|---|---|---|
| server_room | hvac (50) | 0.393 (0.608) | 0.326 | 1.21 | 0.00 / 0.08 | 0.00 / 0.10 | blizzard 1.00 | A | active |
| cave | cave (12) | 0.639 (0.754) | 0.508 | 1.26 | 1.00 / 0.75 | 0.00 / 0.17 | - | B | active |
| office_hvac | hvac (50) | 0.446 (0.608) | 0.326 | 1.37 | 0.00 / 0.00 | 0.00 / 0.10 | blizzard 1.00 | C | active |
| blizzard | blizzard (51) | 0.464 (0.606) | 0.340 | 1.36 | 0.21 / 0.41 | 0.00 / 0.51 | storm 0.42 | C | active |
| desert_wind | wind (137) | 0.438 (0.558) | 0.402 | 1.09 | 0.29 / 0.36 | 0.12 / 0.28 | storm 0.42 | C | candidate |
| campfire | fire (260) | 0.710 (1.091) | 0.428 | 1.66 | 0.79 / 0.94 | 0.00 / 0.12 | storm 0.21 | C | active |
| airplane_cabin | airplane (103) | 0.597 (0.738) | 0.264 | 2.26 | 0.92 / 0.83 | 0.00 / 0.24 | blizzard 0.08 | C | active |
| city_night | traffic (152) | 0.652 (0.650) | 0.390 | 1.67 | 0.00 / 0.09 | 0.08 / 0.58 | blizzard 0.96 | C | candidate |
| harbor | waves (181) | 0.464 (0.300) | 0.250 | 1.86 | 0.00 / 0.30 | 0.33 / 0.68 | blizzard 1.00 | C | candidate |
| kitchen | kitchen_objects (341) | 1.238 (1.324) | 0.648 | 1.91 | 0.00 / 0.20 | 0.00 / 0.26 | storm 0.88 | C | active |
| workshop | workshop_tools (83) | 1.140 (1.243) | 0.561 | 2.03 | 0.00 / 0.84 | 0.00 / 0.39 | blizzard 0.75 | C | active |
| car_interior | car_interior (56) | 0.805 (0.842) | 0.360 | 2.24 | 0.00 / 0.57 | 0.00 / 0.71 | blizzard 0.50 | C | active |
| subway | train_interior (28) | 0.702 (0.812) | 0.304 | 2.31 | 0.00 / 0.86 | 0.00 / 0.82 | blizzard 1.00 | C | active |
| cafe | cafe_objects (91) | 1.161 (1.432) | 0.476 | 2.44 | 0.00 / 0.47 | 0.25 / 0.27 | blizzard 0.54 | C | active |
| underwater | underwater (16) | 1.098 (1.075) | 0.415 | 2.64 | 0.00 / 0.69 | 0.00 / 0.56 | blizzard 0.50 | C | candidate |
| train_interior | train_interior (28) | 0.808 (0.802) | 0.304 | 2.66 | 0.00 / 0.11 | 0.00 / 0.82 | storm 0.96 | C | candidate |
| storm | thunderstorm (204) | 0.764 (0.994) | 0.201 | 3.80 | 0.00 / 0.86 | 0.96 / 0.85 | campfire 1.00 | C (F, see Outliers) | candidate |
| spaceship | none | - | - | - | 0.00 / - | - | blizzard 0.83 | C (capped) | candidate |

The full table, with the per-set fused scores, the stand-in judges, the levels and every raw
number, is in `evidence_beds.tsv` and `evidence_beds.json` (copied off the box; not committed).

The other 13 beds, the v11 textures, are not in this table: this package does not re-measure
them. room_cold, vinyl, drone, sci_fi and forest have no reference class (no labelled open
recordings, or designed sounds; forest is birdsong-dominated, and vocal classes are excluded).
wind, city_hum, rain, fire, ocean, stream, night and traffic are measured by
`scripts/eval_noise.py`, which prints "targets: OK". Spaceship joins the not-measurable group:
it is a designed place with no real recordings, so its tier is capped at C.

## Why each bed is where it is, and what would move it

The cause named is the one the numbers point to:
- fit: the recipe is wrong and can be fixed in `beds.py`.
- recordings: the reference is the wrong class or too small.
- engine limit: the bed's noise-plus-events engine cannot make the sound.

- **server_room (A).** It meets every A rule, but on a borrowed reference (hvac, 50 clips).
  Only 1 real server-room clip exists, and CLAP hears every render as blizzard (the real hvac
  clips get 0.08 right). Moved by recordings: a server-room class of ≥ 12 clips.
- **cave (B).** It is 1.26× the floor, just over 1.25. CLAP gets 1.00 (real 0.75). It misses A
  only on AST: 0.00 against 0.17 on the real clips; AST hears the renders as noise. Moved by
  fit: more distinct drips and resonance. The reference is small (12 clips).
- **office_hvac (C).** At 1.37× it is close in fused, but CLAP hears blizzard on every render;
  the real clips are on blizzard 0.04. The broadband hiss is too wide and too airy. Moved by
  fit: narrow the hiss and add the low hum and fan whine. The event sweep did not help
  (×4: 0.455).
- **blizzard (C).** 1.36×. CLAP 0.21 against 0.41 on the real clips, and it is heard as storm
  0.42. AST 0.00 against 0.51. Moved by fit: the gust envelope and
  the howl (a tonal whistle) are missing.
- **desert_wind (C, candidate).** It is the nearest in fused (1.09×). It lost A when the wind
  reference was purity-checked again (AST 0.12 against 0.28). CLAP hears the stand-in as
  desert_wind more often than the bed (0.79 against 0.29), so it stays candidate. Moved by
  recordings: no desert-wind class exists, and generic wind is a stand-in reference. Also fit:
  the sand hiss reads as storm.
- **campfire (C).** 1.66×. CLAP 0.79 against 0.94; it is heard as storm 0.21. The ×4 events
  helped (CLAP 0.33 to 0.79). Moved by fit: crackle density and pops. The loop seam is an
  outlier (see below).
- **airplane_cabin (C).** CLAP passes (0.92 against 0.83), but fused is 2.26× and AST is 0.00
  against 0.24. The reference is the general airplane class (103 clips after purity), not a
  cabin class: the airplane_cabin class has 11 clips after purity, under MIN_CLIPS 12. Moved by
  recordings first.
- **city_night (C, candidate).** It ties the stand-in (0.652 against 0.650) and is heard as
  blizzard 0.96. Traffic is the only reference (154 clips, day traffic), and only 9 city-night
  clips exist. Moved by recordings; the fit can only go so far against day traffic.
- **harbor (C, candidate).** The stand-in (ocean) is far closer to the waves reference (0.300
  against 0.464), and it would be for any harbor bed: the reference is waves, because only 9
  harbor clips exist. Moved by recordings: a harbor class.
- **kitchen, workshop, cafe (C).** Fused is 1.1 to 1.2, about 2× the floor. CLAP hears storm or
  blizzard. The references are object classes (cutlery, pans, tools), not rooms, so a room bed
  with sparse events cannot be near them. Engine limit as well: the events are noise bursts,
  not object sounds. The ×4 events helped (cafe 1.386 to 1.161). Moved by recordings (cafe and
  kitchen place classes: 4 and 9 clips after purity today) and by an event engine with real object
  sounds (the solids engines).
- **car_interior (C).** 2.24×. CLAP 0.00 against 0.57, AST 0.00 against 0.71. The
  engine and road layer is noise, not a firing engine. Moved by engine: the rotary engine_idle
  family should drive this bed.
- **subway (C).** 2.31×, on the train_interior reference (28 clips; subway has 7 after purity).
  Heard as blizzard 1.00. Moved by recordings (FSD50K has 139 subway clips; 10 are on disk), and
  by a rail clack and brake layer.
- **underwater (C, candidate).** 2.64×. Not closer than the drone stand-in (1.098 against
  1.075). Moved by fit and engine: the real clips are bubbles and muffled boat noise, while the
  bed is low-passed noise.
- **train_interior (C, candidate).** It ties the stand-in (0.808 against 0.802) and is heard as
  storm 0.96. The rail clack reads as thunder. Moved by fit: shorter, drier clacks, plus the
  rotary engine family.
- **storm (C, really F, candidate).** 3.80×; heard as campfire 1.00. Rain from the granular
  engine would be the fix. The stand-in (rain) scores CLAP 1.00 and AST 1.00. Moved by engine:
  serve storm as the granular rain plus a thunder layer.
- **spaceship (C capped, candidate).** There is no real reference. It stays on its stand-in
  until a listener says otherwise.

## The event-balance sweep (scripts/beds_sweep.py)

12 beds were rendered with the event buses scaled by ×0.5, ×1, ×2 and ×4 before the 0.08 RMS
levelling: 12 renders each, 48 points. At ×4, 10 beds got closer to their references. They now
use `ev_gain=4`:
- cafe 1.386 to 1.165, kitchen 1.296 to 1.242, workshop 1.215 to 1.145
- subway 0.800 to 0.711, train_interior 0.833 to 0.802, harbor 0.500 to 0.466
- city_night 0.796 to 0.698
- cave 0.808 to 0.659, with CLAP 0.42 to 1.00
- campfire 0.764 to 0.722, with CLAP 0.33 to 0.92
- car_interior 0.810 to 0.798

office_hvac (0.442 to 0.455) and storm (peak 0.94 at every scale) stay at ×1. The sweep did not
cure the blizzard confusion at any scale. That confusion is in the continuous layers, not the
balance. The sweep made cave a B and active.

## Outliers

- **storm: soft knee engaged.** One of the 24 evidence renders (seed index 4) peaks at 0.938,
  above KNEE 0.9, so the soft knee engaged at the default level. The script's hygiene pass
  checks its own seeds and levels (default peak 0.63, high 0.83) and misses it, so it prints
  "ok". By BRIEF-exit, storm is F. It is a candidate, so nothing serves it. Fix: lower the
  thunder gain, and fold the evidence-render peaks into the hygiene check.
- **campfire: loop seam.** The step at the 12 s join is 7.4× typical (storm 4.1×, office_hvac
  3.4×, every other bed ≤ 3.0×). No seam clicks were found, but listen to
  `campfire_loop12s_x2.wav` at 12 s.
- **Fused spread over the sets.** The widest are city_night 0.653 to 0.718, harbor 0.431 to
  0.501 and campfire 0.687 to 0.746. All the others are within ±0.05.
- **Real clips that CLAP confuses.** city_night (traffic) is on blizzard 0.28, and harbor
  (waves) and car_interior on blizzard 0.20. The references themselves are not clean.
- **Small references.** cave (12 clips), underwater (16) and train_interior (28) are all under
  30 clips, and server_room is measured on hvac.

## Gates on the final tree

The gates are the ones gates_tree.sh runs: eval_noise, render_baseline (bit-identical),
render_baseline_v11 (re-recorded: only the 11 active `bed:` cases change), full pytest and
eval_pack. The lines are quoted in the hand-back.

## Listening set

`~/orb-listen/beds/` on the Mac: prepare only. See its README.md for the order (best to worst)
and FEEDBACK.md for the sheet. It holds generated clips and up to 3 FSD50K clips per bed (open
licences, no ESC-50). No audio is committed.
