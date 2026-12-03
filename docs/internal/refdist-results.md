# Refdist results: run 61cc5c3-purity (P2 follow-up)

Box orb1, 2026-11-26. Text only: no audio is committed. The full box outputs were at
orb1:/home/marcos/orb-work/refdist/baselines/refdist-61cc5c3-purity/, and the listening set is on the Mac at ~/orb-listen/refdist/ (FEEDBACK.md).

## What changed in this run

- AST second pass finished. AST and CLAP embeddings now cover all 14,214 corpus clips (12,894 FSD50K + 1,320 ESC-50) with 0 bad parts. Before this, AST had covered 9,216 clips. The run used `--shard I/N` on `eval_refdist.py embed` (two shards × 2 threads, about 2.6 h).
- So the purity filter (AST speech / music / off-class) is now checked on every clip, not just the 9,216 embedded ones:
  - memberships went from 22,854 to 20,130 (dropped: speech 153, music 112, off-class 2,459)
  - the off-class rule is skipped for 27 classes, where it would remove too much (898 clips kept)
  - the biggest losses were hooves 105→62, match_strike 114→69 and hiss 165→101
- `src/orb/eval/refmap_resolved.json` was regenerated. Only the clip counts changed. No reference or match kind changed: 87 exact, 15 near, 18 none.
- Embed assembly fix (b188451). `z["e"][i]` decompressed the whole array for each key, which got the process OOM-killed at about 11 GB. Assembly now loads each part once and copies rows, and takes about 1 s.

## Caveats

- The run metadata says code 7d79232. The box tree also had the b188451 assembly fix. Scoring code is identical in both.
- There is no `--compare` against the old-box baselines (refdist-515c81f, 65b87fe), because they are not on orb1. Purity removed 12% of reference memberships, so the numbers are not strictly comparable to those runs anyway.

## Worst sounds (fused ≥ 1.0 = further from real than a different real sound)

| role | fused | main issue |
|---|---|---|
| cork_pop | 1.19 | too short, too little slow movement |
| light_switch | 1.18 | |
| metal_clang | 1.13 | too pitched or tonal |
| branch_snap | 1.08 | too tonal (+18.8) |
| fire | 1.07 | too few events, too steady |
| bow_shot | 1.06 | |
| chair_scrape | 1.05 | |
| bed_creak | 1.05 | |
| lever_pull | 1.04 | |
| whoosh | 1.04 | |
| footsteps_metal | 1.02 | |
| gun_reload | 1.02 | |
| chopping | 1.00 | |

## Open weaknesses

- Impacts are too tonal. "too tonal / too many partials / too pitched" is the top fine-structure flag on most impact roles: branch_snap, footsteps_metal, car_door, chopping, impact, coin_drop, cabinet_close and shell_drop. Modal or resonator layers ring with too much pitch compared with real recordings.
- Short one-shots are too short or too static: cork_pop, light_switch and match_strike, plus "too little slow movement" on many roles.
- Textures are too regular or periodic: skateboard_roll, traffic, footsteps_water, footsteps_leaves and car_pass. Also, fire has too few events.
- Validation (d) still separates poorly:
  - car_door (0.99) is the only borderline role above every known-good role
  - coin_drop, which is known good, scores 0.93
  - two borderline roles (traffic_light_beep, bowling_strike) have no referent
- No referent for 23 roles (listed below). These are designed sounds, vocal sounds, or classes with too few open recordings. They cannot be judged against real audio without new downloads.

Code 7d79232, seeds [0, 1, 2, 3, 4, 5], 110 scored, 23 without a referent. Purity filter applied: True. Reference classes: 167.

Score 1.0 = a held-out set of real recordings of the same class. `ceil` = real recordings of other classes. `clap` = CLAP cosine distance to the class centroid in the same units. `fused` = the ranking score, tables are sorted by it: signal distance and CLAP distance, each over its own ceiling, weighted 1 : 2 (1.0 = as far as real recordings of a different sound; `real` = where held-out real recordings of the class sit).`near` = distance of each rendered item to its nearest real items (1.0 = a real item; independent of the number of clips). `worst part` = the component with the highest score.

## Validation (d): borderline roles against known-good roles

| role | group | reference | combined | ceil | rel | clap | fused | real |
|---|---|---|---|---|---|---|---|---|
| scissors_cut | borderline | scissors (exact) | 1.83 | 2.35 | 0.62 | 2.16 | 0.77 | 0.38 |
| hand_saw | borderline | sawing (exact) | 1.84 | 2.23 | 0.68 | 2.05 | 0.74 | 0.38 |
| car_door | borderline | car_door (exact) | 2.31 | 2.50 | 0.87 | 3.31 | 0.99 | 0.34 |
| lawn_mower | borderline | lawn_mower (exact) | 1.63 | 2.10 | 0.57 | 2.89 | 0.87 | 0.37 |
| traffic_light_beep | borderline | none: too few usable open recordings (crossing_beep) | - | - | - | - | - | - |
| velcro_rip | borderline | velcro (exact) | 2.03 | 2.78 | 0.58 | 2.51 | 0.77 | 0.33 |
| paper_tear | borderline | paper_tear (exact) | 1.97 | 2.62 | 0.60 | 3.44 | 0.87 | 0.31 |
| bowling_strike | borderline | none: too few usable open recordings (bowling) | - | - | - | - | - | - |
| glass_break | known good | glass_shatter (exact) | 1.57 | 1.65 | 0.88 | 1.22 | 0.51 | 0.36 |
| coin_drop | known good | coin_drop (exact) | 1.88 | 1.58 | 1.50 | 2.54 | 0.93 | 0.42 |
| rain | known good | rain (exact) | 2.24 | 3.25 | 0.55 | 1.73 | 0.56 | 0.30 |

On `fused`: known-good max 0.93, mean 0.67; borderline mean 0.83. Borderline roles above every known-good role: ['car_door']; not above: ['hand_saw', 'lawn_mower', 'paper_tear', 'scissors_cut', 'velcro_rip'].
On `combined` (signal only): known-good mean 1.89, borderline mean 1.93.

## Distance to real recordings, worst first

| # | role | reference | n ref | fused | real | combined | ceil | spectrum | envelope | modulation | fine | typ | near | clap | worst part | what is off | ast top1 | clap top1 | esc top1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | cork_pop | cork_pop (exact) | 13 | **1.19** | 0.56 | 1.98 | 1.35 | 1.62 | 1.96 | 3.43 | 1.29 | 2.18 | 1.42 | 2.23 | modulation | too short (-4.3); too little slow movement (<8 Hz) (-3.8); lacks highs (-1.6) | 0.00 | 0.33 | - |
| 2 | light_switch | light_switch (exact) | 69 | **1.18** | 0.71 | 2.25 | 1.43 | 1.69 | 3.53 | 1.77 | 2.06 | 0.99 | 0.83 | 1.38 | envelope | lacks a harmonic series (real has one) (-1.6); too spiky (+1.5); low end dies too fast (-1.3) | 0.00 | 0.00 | - |
| 3 | metal_clang | metal_hit (near) | 418 | **1.13** | 0.65 | 2.52 | 1.39 | 2.17 | 2.21 | 3.16 | 3.10 | 1.54 | 1.29 | 1.27 | modulation | too pitched (+3.1); too tonal (+2.7); spectrum too peaky (-1.6) | 1.00 | 0.00 | - |
| 4 | branch_snap | branch_snap (exact) | 50 | **1.08** | 0.31 | 4.30 | 2.94 | 6.57 | 1.50 | 3.67 | 6.58 | 3.28 | 2.55 | 2.97 | fine | too tonal (+18.8); too many partials (+7.3); too pitched (+6.3) | 0.00 | 0.00 | - |
| 5 | fire | fire (exact) | 260 | **1.07** | 0.44 | 2.51 | 1.85 | 2.20 | 3.41 | 2.48 | 2.29 | 1.53 | 1.15 | 2.41 | envelope | too few events (-2.2); level too steady (-1.7); too flat / compressed (-1.6) | 0.00 | 0.00 | 0.00 |
| 6 | bow_shot | bow_arrow (near) | 29 | **1.06** | 0.68 | 1.89 | 1.19 | 1.69 | 1.27 | 3.68 | 1.50 | 1.56 | 1.00 | 1.34 | modulation | too little slow movement (<8 Hz) (-3.6); too few events (-2.9); spectrum too static over time (-2.4) | 0.00 | 0.00 | - |
| 7 | chair_scrape | wood_scrape (near) | 23 | **1.05** | 0.66 | 1.59 | 1.39 | 1.30 | 1.58 | 1.57 | 1.91 | 1.29 | 0.96 | 1.59 | fine | too tonal (+6.0); too pitched (+2.3); too many partials (+1.5) | 0.00 | 0.00 | - |
| 8 | bed_creak | squeak (near) | 294 | **1.05** | 0.48 | 1.85 | 1.45 | 2.12 | 1.42 | 1.79 | 1.83 | 1.13 | 1.15 | 2.49 | spectrum | too pitched (+2.8); too tonal (+2.4); too regular / periodic (+2.4) | 0.00 | 0.00 | - |
| 9 | lever_pull | ratchet (near) | 49 | **1.04** | 0.44 | 2.50 | 1.68 | 3.77 | 1.82 | 1.28 | 2.75 | 2.28 | 1.54 | 2.25 | spectrum | too many partials (+6.3); too tonal (+5.8); lacks highs (-4.6) | 0.00 | 0.67 | - |
| 10 | whoosh | whoosh (near) | 179 | **1.04** | 0.34 | 2.42 | 1.79 | 2.44 | 2.70 | 3.10 | 2.16 | 2.12 | 1.60 | 3.92 | modulation | rings too long (+3.2); low end booms too long (+3.0); too little slow movement (<8 Hz) (-2.5) | 0.00 | 0.00 | - |
| 11 | footsteps_metal | footsteps_metal (exact) | 15 | **1.02** | 0.59 | 1.91 | 1.52 | 2.03 | 1.38 | 1.62 | 2.42 | 1.75 | 1.33 | 1.61 | fine | too tonal (+20.0); too many partials (+3.6); too harmonic / buzzy (+3.5) | 0.00 | 0.00 | 0.17 |
| 12 | gun_reload | gun_reload (exact) | 15 | **1.02** | 0.49 | 1.44 | 1.40 | 1.91 | 1.29 | 1.30 | 1.08 | 1.95 | 1.01 | 2.67 | spectrum | too dark (-6.0); lacks highs (-4.1); main peak too low (-3.4) | 0.00 | 0.00 | - |
| 13 | chopping | chopping (exact) | 36 | **1.00** | 0.46 | 2.75 | 1.91 | 2.17 | 1.95 | 1.62 | 6.06 | 1.60 | 1.38 | 1.85 | fine | too tonal (+10.0); too pitched (+4.0); too many partials (+2.7) | 0.00 | 0.00 | - |
| 14 | car_door | car_door (exact) | 88 | **0.99** | 0.34 | 2.31 | 2.50 | 2.13 | 1.95 | 1.27 | 3.35 | 1.98 | 1.43 | 3.31 | fine | too tonal (+20.0); too many partials (+4.8); spectrum too peaky (-2.0) | 0.00 | 0.00 | - |
| 15 | cup_set_down | ceramic_hit (near) | 86 | **0.97** | 0.64 | 1.35 | 1.09 | 1.96 | 1.44 | 1.30 | 1.06 | 1.27 | 1.13 | 1.66 | spectrum | lacks highs (-2.1); spectrum too peaky (-1.4); level too jumpy (+1.3) | 0.17 | 0.00 | - |
| 16 | camera_shutter | camera (exact) | 163 | **0.94** | 0.36 | 1.90 | 2.04 | 3.11 | 1.59 | 1.61 | 1.52 | 1.41 | 1.21 | 3.20 | spectrum | main peak too low (-2.4); too dark (-2.1); too little slow movement (<8 Hz) (-1.3) | 0.17 | 0.00 | - |
| 17 | impact | thump (near) | 310 | **0.94** | 0.53 | 2.90 | 1.84 | 2.95 | 1.79 | 3.39 | 4.43 | 1.59 | 1.38 | 1.19 | fine | too tonal (+10.9); spectrum too peaky (-2.4); too many partials (+1.4) | 0.00 | 0.00 | - |
| 18 | clock_tick | clock_tick (exact) | 177 | **0.93** | 0.44 | 1.90 | 1.52 | 1.17 | 2.20 | 2.28 | 2.04 | 1.27 | 0.89 | 2.33 | modulation | too rough / fluttery (+2.1); lacks a harmonic series (real has one) (-1.3); level too jumpy (+1.2) | 0.00 | 0.00 | 0.00 |
| 19 | coin_drop | coin_drop (exact) | 409 | **0.93** | 0.42 | 1.88 | 1.58 | 1.73 | 1.24 | 2.14 | 2.72 | 1.58 | 1.42 | 2.54 | fine | too tonal (+5.3); too many partials (+2.6); too harmonic / buzzy (+2.0) | 0.00 | 0.00 | - |
| 20 | bell | bell (near) | 174 | **0.92** | 0.45 | 2.44 | 2.09 | 2.84 | 1.82 | 3.08 | 2.18 | 1.45 | 1.05 | 1.84 | modulation | lacks highs (-2.5); too dark (-2.1); too smooth (no flutter / roughness) (-1.8) | 0.00 | 0.00 | - |
| 21 | cabinet_close | cupboard (exact) | 99 | **0.91** | 0.44 | 1.66 | 1.71 | 1.38 | 1.39 | 1.29 | 2.39 | 1.36 | 1.25 | 2.38 | fine | too tonal (+6.3); too many partials (+2.9); too pitched (+2.6) | 0.00 | 0.00 | - |
| 22 | wood_creak | creak (exact) | 238 | **0.90** | 0.44 | 1.75 | 1.52 | 1.76 | 1.61 | 2.19 | 1.49 | 1.17 | 1.16 | 2.37 | modulation | low end booms too long (+1.6); too regular / periodic (+1.5); spectrum too static over time (-1.5) | 0.17 | 0.00 | 1.00 |
| 23 | lighter_flick | lighter (exact) | 81 | **0.90** | 0.36 | 2.16 | 2.17 | 3.35 | 2.19 | 1.57 | 1.35 | 1.53 | 1.47 | 2.75 | spectrum | lacks highs (-2.7); too flat / compressed (-1.4); rings too long (+1.1) | 0.00 | 0.00 | - |
| 24 | door_slam | slam (exact) | 254 | **0.90** | 0.37 | 2.28 | 2.17 | 3.12 | 1.93 | 2.49 | 1.98 | 1.47 | 1.22 | 2.57 | spectrum | too many partials (+2.7); spectrum too peaky (-2.6); attack too sharp (-1.6) | 0.50 | 0.00 | - |
| 25 | tape_pull | packing_tape (exact) | 84 | **0.90** | 0.36 | 2.24 | 2.33 | 2.04 | 2.19 | 2.24 | 2.83 | 1.55 | 1.29 | 2.69 | fine | too many partials (+2.7); spectrum too static over time (-1.7); low end booms too long (+1.6) | 0.00 | 0.00 | - |
| 26 | shell_drop | metal_drop (near) | 72 | **0.90** | 0.56 | 2.37 | 1.59 | 3.66 | 1.73 | 1.90 | 2.46 | 1.80 | 1.43 | 1.15 | spectrum | too tonal (+6.5); spectrum too peaky (-5.5); too pitched (+3.7) | 0.33 | 0.83 | - |
| 27 | chest_open | creak (near) | 238 | **0.89** | 0.44 | 1.87 | 1.52 | 3.12 | 1.47 | 1.43 | 1.32 | 1.19 | 1.05 | 2.20 | spectrum | spectrum too peaky (-3.2); attack too dull against the body (-2.0); lacks highs (-1.7) | 0.00 | 0.67 | 0.83 |
| 28 | arrow_hit | bow_arrow (near) | 29 | **0.89** | 0.68 | 1.42 | 1.19 | 2.22 | 1.11 | 1.82 | 1.00 | 1.28 | 0.97 | 1.25 | spectrum | too dark (-2.2); spectrum too static over time (-1.9); lacks highs (-1.7) | 0.00 | 0.17 | - |
| 29 | sliding_door | sliding_door (exact) | 144 | **0.89** | 0.34 | 2.02 | 2.33 | 2.29 | 2.26 | 2.27 | 1.41 | 1.23 | 1.14 | 2.98 | spectrum | too regular / periodic (+2.4); too tonal (+2.2); decays too fast (-1.9) | 0.00 | 0.00 | - |
| 30 | mouse_click | mouse_click (exact) | 55 | **0.87** | 0.35 | 3.04 | 2.35 | 2.14 | 2.86 | 5.42 | 2.75 | 1.60 | 1.25 | 2.15 | modulation | level too jumpy (+2.0); too rough / fluttery (+1.9); spectrum too static over time (-1.6) | 0.00 | 0.00 | 1.00 |
| 31 | skateboard_roll | skateboard (exact) | 61 | **0.87** | 0.23 | 2.46 | 2.86 | 1.95 | 2.79 | 3.48 | 1.74 | 1.52 | 1.32 | 5.25 | modulation | too regular / periodic (+4.5); too little slow movement (<8 Hz) (-1.7); spectrum too peaky (-1.5) | 0.00 | 0.00 | - |
| 32 | footsteps_wood | footsteps_wood (exact) | 113 | **0.87** | 0.32 | 2.11 | 2.78 | 1.96 | 1.86 | 2.10 | 2.30 | 1.20 | 1.29 | 3.09 | fine | too many partials (+3.5); too tonal (+1.8); too harmonic / buzzy (+1.8) | 0.00 | 0.00 | 0.00 |
| 33 | lawn_mower | lawn_mower (exact) | 39 | **0.87** | 0.37 | 1.63 | 2.10 | 1.63 | 1.24 | 1.61 | 2.03 | 1.15 | 1.26 | 2.89 | fine | too tonal (+3.9); too many partials (+2.9); spectrum too peaky (-2.4) | 0.00 | 0.00 | 0.00 |
| 34 | paper_tear | paper_tear (exact) | 163 | **0.87** | 0.31 | 1.97 | 2.62 | 2.50 | 1.22 | 1.67 | 2.57 | 1.21 | 1.10 | 3.44 | fine | spectrum too peaky (-3.3); spectrum too static over time (-1.6); too regular / periodic (+1.1) | 0.00 | 0.00 | - |
| 35 | hammer_nail | hammer (exact) | 132 | **0.86** | 0.44 | 1.61 | 1.79 | 2.02 | 1.80 | 1.55 | 1.33 | 1.33 | 1.20 | 2.19 | spectrum | too little slow movement (<8 Hz) (-1.3); too tonal (+1.2); spectrum changes too much (+1.1) | 0.00 | 0.50 | - |
| 36 | sword_clash | sword_clash (exact) | 13 | **0.86** | 0.35 | 2.17 | 2.07 | 3.46 | 1.58 | 1.34 | 2.80 | 1.98 | 1.32 | 2.66 | spectrum | lacks highs (-3.2); too tonal (+3.0); too pitched (+2.9) | 0.67 | 0.00 | - |
| 37 | match_strike | match_strike (exact) | 69 | **0.86** | 0.34 | 2.28 | 2.19 | 2.36 | 3.43 | 1.64 | 1.67 | 1.54 | 1.38 | 2.76 | envelope | rings too long (+2.9); spectrum too static over time (-1.5); level too steady (-1.3) | 0.17 | 0.00 | - |
| 38 | rock_fall | rock_fall (exact) | 39 | **0.85** | 0.54 | 1.21 | 1.22 | 1.29 | 1.28 | 1.24 | 1.04 | 1.09 | 0.94 | 1.93 | spectrum | rings too long (+1.5); too little slow movement (<8 Hz) (-1.2); too many events (+1.1) | 0.00 | 0.00 | - |
| 39 | hooves | hooves (exact) | 62 | **0.84** | 0.42 | 1.51 | 1.57 | 2.69 | 1.39 | 1.25 | 0.95 | 1.30 | 1.04 | 2.45 | spectrum | spectrum too peaky (-3.5); lacks highs (-2.7); too dark (-1.6) | 0.00 | 0.00 | - |
| 40 | traffic | traffic (exact) | 152 | **0.84** | 0.38 | 2.31 | 3.22 | 2.98 | 1.61 | 3.25 | 1.81 | 1.20 | 1.00 | 2.17 | modulation | too regular / periodic (+3.9); too harmonic / buzzy (+2.2); lacks highs (-1.8) | 0.33 | 0.00 | - |
| 41 | sword_draw | sword_draw (exact) | 13 | **0.84** | 0.63 | 1.28 | 0.99 | 1.06 | 1.55 | 1.24 | 1.36 | 1.24 | 1.01 | 1.39 | envelope | too tonal (+3.6); too harmonic / buzzy (+2.5); lacks low end (-2.2) | 0.17 | 1.00 | - |
| 42 | water_drop | drip (exact) | 173 | **0.83** | 0.45 | 2.35 | 1.57 | 2.49 | 2.25 | 3.04 | 1.96 | 1.30 | 1.41 | 1.39 | modulation | spectrum too peaky (-2.2); too little slow movement (<8 Hz) (-1.4); lacks low end (-1.4) | 0.00 | 0.00 | 1.00 |
| 43 | brushing_teeth | toothbrush (exact) | 74 | **0.82** | 0.33 | 2.70 | 2.24 | 2.44 | 5.45 | 1.86 | 1.51 | 1.49 | 1.18 | 2.27 | envelope | too spiky (+3.3); lacks highs (-1.3); level too jumpy (+1.3) | 0.00 | 0.50 | 0.83 |
| 44 | phone_ring | phone_ring (exact) | 67 | **0.82** | 0.28 | 2.12 | 2.56 | 2.26 | 1.99 | 1.45 | 2.36 | 1.39 | 1.29 | 3.51 | fine | too harmonic / buzzy (+6.1); spectrum too peaky (-2.0); lacks highs (-1.6) | 0.83 | 0.00 | - |
| 45 | door_open_creak | creak (exact) | 238 | **0.81** | 0.44 | 1.70 | 1.52 | 1.44 | 1.55 | 1.49 | 2.31 | 1.22 | 1.12 | 2.02 | fine | too tonal (+4.2); too pitched (+2.4); too many partials (+1.8) | 0.00 | 0.00 | 0.67 |
| 46 | bottle_open_fizz | fizz (exact) | 83 | **0.81** | 0.64 | 1.61 | 1.46 | 1.95 | 1.58 | 1.69 | 1.26 | 1.04 | 1.00 | 1.09 | spectrum | spectrum too peaky (-1.4); lacks low end (-1.0) | 0.00 | 0.00 | - |
| 47 | coins_jingle | coins_jingle (exact) | 43 | **0.81** | 0.32 | 1.71 | 2.12 | 1.72 | 2.08 | 2.19 | 1.42 | 1.53 | 1.19 | 3.27 | modulation | too spiky (+1.8); too rough / fluttery (+1.6); too dark (-1.5) | 0.67 | 0.00 | - |
| 48 | dripping_tap | drip (exact) | 173 | **0.80** | 0.45 | 2.24 | 1.57 | 3.39 | 1.93 | 2.46 | 1.54 | 1.31 | 1.14 | 1.38 | spectrum | spectrum too peaky (-2.4); lacks highs (-1.7); too rough / fluttery (+1.3) | 0.00 | 0.00 | 1.00 |
| 49 | footsteps | footsteps (exact) | 269 | **0.78** | 0.40 | 1.66 | 2.23 | 1.42 | 1.65 | 1.57 | 2.12 | 0.92 | 0.97 | 2.13 | fine | too regular / periodic (+2.0); too few events (-1.7); level too jumpy (+1.2) | 0.00 | 0.00 | 0.17 |
| 50 | keyboard_typing | keyboard (exact) | 189 | **0.78** | 0.24 | 2.13 | 2.65 | 1.38 | 3.37 | 2.67 | 1.84 | 1.39 | 1.40 | 4.31 | envelope | level too jumpy (+2.8); too rough / fluttery (+1.5); lacks a harmonic series (real has one) (-1.2) | 0.00 | 0.00 | 0.00 |
| 51 | cutlery_clink | cutlery (exact) | 214 | **0.77** | 0.42 | 1.49 | 1.94 | 1.80 | 1.02 | 1.53 | 1.72 | 1.25 | 1.17 | 2.07 | spectrum | too pitched (+3.0); too tonal (+2.0); spectrum changes too much (+1.4) | 0.67 | 0.00 | - |
| 52 | velcro_rip | velcro (exact) | 44 | **0.77** | 0.33 | 2.03 | 2.78 | 2.20 | 2.11 | 1.72 | 2.15 | 1.30 | 1.18 | 2.51 | spectrum | level too steady (-2.8); spectrum too static over time (-2.3); rings too long (+1.9) | 0.00 | 0.00 | - |
| 53 | scissors_cut | scissors (exact) | 133 | **0.77** | 0.38 | 1.83 | 2.35 | 2.35 | 1.65 | 2.48 | 1.37 | 1.19 | 1.25 | 2.16 | modulation | too regular / periodic (+2.9); attack too slow (+2.4); too flat / compressed (-1.8) | 0.00 | 0.00 | - |
| 54 | engine | engine (exact) | 580 | **0.76** | 0.48 | 2.08 | 2.90 | 2.33 | 1.12 | 2.59 | 2.22 | 1.52 | 1.38 | 1.42 | modulation | too harmonic / buzzy (+4.5); too regular / periodic (+2.8); spectrum too peaky (-2.1) | 0.00 | 0.00 | 0.67 |
| 55 | pouring_water | pour (exact) | 224 | **0.76** | 0.41 | 1.93 | 1.87 | 2.09 | 2.28 | 1.96 | 1.51 | 1.24 | 1.22 | 1.80 | envelope | spectrum too peaky (-3.0); rings too long (+2.4); too flat / compressed (-1.6) | 0.00 | 0.00 | 0.50 |
| 56 | can_opening | can_opening (exact) | 56 | **0.74** | 0.40 | 2.44 | 2.37 | 2.23 | 2.80 | 3.41 | 1.63 | 1.66 | 1.39 | 1.56 | modulation | too little slow movement (<8 Hz) (-2.4); level too jumpy (+1.8); less rhythmic / periodic than real (-1.5) | 0.00 | 0.00 | 0.00 |
| 57 | hand_saw | sawing (exact) | 155 | **0.74** | 0.38 | 1.84 | 2.23 | 1.85 | 1.56 | 1.95 | 2.01 | 0.75 | 1.05 | 2.05 | fine | too regular / periodic (+2.1); spectrum too peaky (-1.3) | 0.00 | 0.00 | 0.67 |
| 58 | footsteps_snow | footsteps_snow (exact) | 30 | **0.71** | 0.31 | 1.86 | 2.61 | 1.84 | 1.73 | 2.25 | 1.51 | 1.31 | 0.90 | 2.62 | modulation | spectrum too peaky (-1.6); too rough / fluttery (+1.6); too regular / periodic (+1.5) | 0.00 | 0.00 | 0.33 |
| 59 | punch | punch (exact) | 149 | **0.71** | 0.62 | 1.19 | 1.09 | 1.06 | 1.10 | 2.28 | 0.78 | 0.76 | 0.97 | 1.11 | modulation | too short (-1.3) | 0.17 | 0.00 | - |
| 60 | splash | splash (exact) | 211 | **0.70** | 0.43 | 1.94 | 1.44 | 1.90 | 1.88 | 1.90 | 1.89 | 1.48 | 1.26 | 1.28 | spectrum | too tonal (+5.0); attack too slow (+1.8); too flat / compressed (-1.7) | 0.00 | 0.50 | 1.00 |
| 61 | paper_rustle | paper_crumple (near) | 110 | **0.67** | 0.31 | 1.86 | 2.80 | 2.49 | 1.18 | 1.96 | 1.32 | 1.31 | 1.29 | 2.35 | spectrum | spectrum too peaky (-2.6); too regular / periodic (+1.2); too dark (-1.1) | 0.00 | 0.00 | - |
| 62 | church_bell | church_bell (exact) | 106 | **0.67** | 0.23 | 2.59 | 3.26 | 1.76 | 3.01 | 3.77 | 2.04 | 1.82 | 1.50 | 3.13 | modulation | spectrum too static over time (-3.6); too smooth (no flutter / roughness) (-1.8); spectrum too peaky (-1.6) | 1.00 | 0.00 | 1.00 |
| 63 | fire_crackle | fire (exact) | 260 | **0.67** | 0.44 | 1.54 | 1.85 | 1.89 | 1.66 | 1.39 | 1.43 | 0.84 | 0.84 | 1.53 | spectrum | - | 0.17 | 0.67 | 1.00 |
| 64 | frying_sizzle | frying (exact) | 94 | **0.67** | 0.27 | 2.37 | 3.18 | 2.33 | 3.51 | 2.25 | 2.17 | 1.36 | 1.12 | 2.54 | envelope | too spiky (+2.1); spectrum changes too much (+1.9); lacks a harmonic series (real has one) (-1.5) | 0.00 | 0.83 | - |
| 65 | microwave_beep | microwave_beep (exact) | 49 | **0.67** | 0.35 | 1.47 | 1.77 | 1.36 | 1.45 | 1.28 | 1.75 | 0.89 | 1.01 | 2.38 | fine | low end booms too long (+2.2); spectrum too static over time (-2.1); too harmonic / buzzy (+1.1) | 0.67 | 0.00 | - |
| 66 | plastic_bag_rustle | plastic_rustle (exact) | 105 | **0.67** | 0.35 | 1.56 | 2.21 | 2.12 | 1.33 | 1.56 | 1.46 | 1.19 | 1.19 | 2.11 | spectrum | too pitched (+1.9); spectrum too peaky (-1.8); too regular / periodic (+1.8) | 0.00 | 0.00 | - |
| 67 | tap_running | tap_running (exact) | 259 | **0.67** | 0.34 | 1.89 | 2.12 | 1.81 | 2.36 | 1.78 | 2.05 | 1.05 | 1.11 | 2.07 | envelope | too tonal (+5.0); too many partials (+2.9) | 0.00 | 0.67 | - |
| 68 | footsteps_water | footsteps_water (exact) | 17 | **0.66** | 0.49 | 1.29 | 1.85 | 1.20 | 1.17 | 1.94 | 0.91 | 0.99 | 0.94 | 1.37 | modulation | too regular / periodic (+4.6) | 0.00 | 0.00 | 0.00 |
| 69 | gunshot | gunshot (exact) | 149 | **0.65** | 0.37 | 1.59 | 2.00 | 1.63 | 1.37 | 1.72 | 1.83 | 1.34 | 1.23 | 1.89 | fine | spectrum too peaky (-2.4); too pitched (+1.7); too many partials (+1.4) | 0.00 | 0.50 | - |
| 70 | chainsaw | chainsaw (exact) | 64 | **0.65** | 0.29 | 1.58 | 2.16 | 1.53 | 1.65 | 1.60 | 1.52 | 0.72 | 0.91 | 2.93 | envelope | spectrum too peaky (-1.2) | 0.17 | 0.67 | 1.00 |
| 71 | knock | knock (exact) | 355 | **0.64** | 0.32 | 1.72 | 2.42 | 1.79 | 2.04 | 1.86 | 1.43 | 0.89 | 0.92 | 2.25 | envelope | lacks low end (-1.3); too short (-1.2); too spiky (+1.1) | 1.00 | 0.00 | 1.00 |
| 72 | bath_filling | bathtub (exact) | 151 | **0.64** | 0.35 | 2.07 | 2.33 | 3.17 | 3.01 | 1.93 | 1.41 | 1.14 | 1.22 | 1.69 | spectrum | lacks highs (-2.5); too pitched (+2.1); spectrum too peaky (-1.7) | 0.00 | 0.50 | - |
| 73 | city_hum | traffic (near) | 152 | **0.64** | 0.38 | 1.79 | 3.22 | 2.15 | 1.55 | 2.11 | 1.53 | 0.77 | 0.76 | 1.64 | spectrum | lacks a harmonic series (real has one) (-1.3) | 0.00 | 0.00 | - |
| 74 | crickets | crickets (exact) | 174 | **0.63** | 0.33 | 2.57 | 2.34 | 3.39 | 1.82 | 1.47 | 3.38 | 1.74 | 1.62 | 1.37 | spectrum | too tonal (+17.1); spectrum too peaky (-4.9); too many partials (+4.2) | 0.50 | 1.00 | 1.00 |
| 75 | applause | applause (exact) | 181 | **0.62** | 0.40 | 1.09 | 2.01 | 1.64 | 1.04 | 0.93 | 1.11 | 0.86 | 0.90 | 1.89 | spectrum | too much low end (+1.6) | 0.50 | 0.33 | 0.67 |
| 76 | book_close | thump (near) | 310 | **0.62** | 0.53 | 1.55 | 1.84 | 1.53 | 2.08 | 1.39 | 1.33 | 0.75 | 0.95 | 0.97 | envelope | decays too fast (-1.9); too short (-1.6) | 0.00 | 0.00 | - |
| 77 | toilet_flush | toilet_flush (exact) | 215 | **0.60** | 0.20 | 2.05 | 2.82 | 2.32 | 2.09 | 1.97 | 1.53 | 1.21 | 1.21 | 4.36 | spectrum | spectrum too peaky (-2.5); too flat / compressed (-1.4); attack too slow (+1.3) | 1.00 | 0.83 | 1.00 |
| 78 | rain_on_window | rain_on_window (exact) | 26 | **0.59** | 0.34 | 1.48 | 2.78 | 1.83 | 1.72 | 1.56 | 1.13 | 0.83 | 0.86 | 1.91 | spectrum | too bright (+1.3); lacks low end (-1.1); lacks a harmonic series (real has one) (-1.1) | 0.50 | 0.00 | 0.67 |
| 79 | insects_buzz | insects (exact) | 154 | **0.58** | 0.34 | 1.88 | 1.94 | 1.88 | 1.84 | 1.51 | 2.35 | 1.23 | 1.11 | 1.51 | fine | spectrum too static over time (-2.0); too harmonic / buzzy (+1.9); spectrum too peaky (-1.5) | 1.00 | 0.67 | 1.00 |
| 80 | wind | wind (exact) | 137 | **0.57** | 0.40 | 2.01 | 2.34 | 2.05 | 2.07 | 2.63 | 2.25 | 1.18 | 0.72 | 1.12 | modulation | too few events (-2.6); too little slow movement (<8 Hz) (-1.3); level too steady (-1.2) | 0.00 | 0.00 | 0.17 |
| 81 | body_fall | body_fall (exact) | 28 | **0.57** | 0.46 | 1.39 | 2.02 | 1.41 | 1.66 | 1.39 | 1.21 | 0.98 | 0.84 | 1.14 | envelope | rings too long (+1.7); spectrum too static over time (-1.3); too harmonic / buzzy (+1.2) | 0.00 | 0.33 | - |
| 82 | doorbell | doorbell (exact) | 103 | **0.57** | 0.34 | 1.34 | 2.28 | 1.89 | 0.88 | 1.36 | 1.21 | 0.99 | 1.00 | 1.96 | spectrum | spectrum too peaky (-2.2); lacks highs (-1.5); too flat / compressed (-1.2) | 0.00 | 0.00 | - |
| 83 | landing | thump (near) | 310 | **0.57** | 0.53 | 1.49 | 1.84 | 1.74 | 1.53 | 1.41 | 1.54 | 0.74 | 0.86 | 0.86 | spectrum | - | 0.00 | 0.83 | 0.00 |
| 84 | boiling_water | boiling (exact) | 80 | **0.57** | 0.29 | 1.51 | 2.65 | 1.85 | 1.88 | 1.47 | 1.25 | 0.89 | 0.95 | 2.24 | envelope | spectrum too peaky (-1.2); spectrum changes too much (+1.1) | 0.00 | 0.33 | - |
| 85 | bicycle_bell | bicycle_bell (exact) | 105 | **0.56** | 0.26 | 1.96 | 2.91 | 2.88 | 1.55 | 2.47 | 1.50 | 1.46 | 1.31 | 2.32 | spectrum | spectrum too peaky (-1.6); lacks highs (-1.3); spectrum too static over time (-1.1) | 0.00 | 0.67 | - |
| 86 | rain | rain (exact) | 236 | **0.56** | 0.30 | 2.24 | 3.25 | 1.96 | 2.36 | 2.54 | 2.38 | 1.15 | 0.71 | 1.73 | modulation | main peak too high (+1.4); too few events (-1.4); lacks low end (-1.2) | 1.00 | 0.00 | 1.00 |
| 87 | footsteps_leaves | footsteps_leaves (exact) | 44 | **0.56** | 0.37 | 1.72 | 2.44 | 1.96 | 1.36 | 1.84 | 1.69 | 0.93 | 1.08 | 1.40 | spectrum | too regular / periodic (+2.6); spectrum too static over time (-1.3); too few events (-1.3) | 0.00 | 0.00 | 0.83 |
| 88 | drill | drill (exact) | 111 | **0.55** | 0.39 | 1.64 | 1.83 | 1.93 | 1.44 | 1.88 | 1.54 | 1.32 | 1.12 | 1.22 | spectrum | too tonal (+2.2); too smooth (no flutter / roughness) (-1.8); spectrum too static over time (-1.5) | 0.00 | 1.00 | - |
| 89 | car_pass | car_pass (exact) | 148 | **0.54** | 0.33 | 1.92 | 2.86 | 1.76 | 1.65 | 2.33 | 2.15 | 1.25 | 1.11 | 1.48 | modulation | too harmonic / buzzy (+3.0); too few events (-2.0); too regular / periodic (+1.9) | 0.00 | 0.00 | 0.00 |
| 90 | stream | stream (exact) | 174 | **0.52** | 0.23 | 2.62 | 4.50 | 3.00 | 2.41 | 3.30 | 1.98 | 1.29 | 1.47 | 2.07 | modulation | spectrum too peaky (-2.5); lacks highs (-1.4); lacks low end (-1.1) | 0.00 | 1.00 | - |
| 91 | washing_machine | washing_machine (exact) | 123 | **0.51** | 0.37 | 1.28 | 3.00 | 1.30 | 0.86 | 1.89 | 1.42 | 0.84 | 0.90 | 1.45 | modulation | too little slow movement (<8 Hz) (-1.0) | 0.00 | 0.00 | 0.00 |
| 92 | rain_on_umbrella | rain_on_surface (exact) | 36 | **0.51** | 0.28 | 1.98 | 3.62 | 1.57 | 1.96 | 2.27 | 2.11 | 1.26 | 1.05 | 1.79 | modulation | spectrum changes too much (+2.0); too rough / fluttery (+1.8) | 1.00 | 0.17 | 0.33 |
| 93 | footsteps_gravel | footsteps_gravel (exact) | 35 | **0.51** | 0.34 | 1.76 | 2.65 | 1.72 | 2.13 | 1.55 | 1.28 | 1.05 | 0.96 | 1.39 | envelope | spectrum too peaky (-1.5); level too jumpy (+1.4); too regular / periodic (+1.4) | 0.00 | 0.00 | 1.00 |
| 94 | glass_break | glass_shatter (exact) | 414 | **0.51** | 0.36 | 1.57 | 1.65 | 2.33 | 1.36 | 1.53 | 1.58 | 1.19 | 1.27 | 1.22 | spectrum | too harmonic / buzzy (+2.6); spectrum too peaky (-1.6); lacks highs (-1.0) | 0.00 | 1.00 | 1.00 |
| 95 | clock_alarm | alarm_clock (exact) | 102 | **0.50** | 0.29 | 1.27 | 2.71 | 1.44 | 1.18 | 1.47 | 1.06 | 1.06 | 0.94 | 2.01 | modulation | spectrum too peaky (-1.5); too rough / fluttery (+1.3); less pitched than real (-1.2) | 0.17 | 0.50 | 1.00 |
| 96 | thunder | thunder (exact) | 201 | **0.47** | 0.22 | 2.03 | 3.56 | 2.63 | 1.54 | 2.04 | 2.00 | 1.33 | 1.16 | 2.27 | spectrum | spectrum too peaky (-3.0); spectrum too static over time (-1.7); too harmonic / buzzy (+1.4) | 0.00 | 0.00 | 1.00 |
| 97 | night | crickets (near) | 174 | **0.46** | 0.33 | 1.94 | 2.34 | 1.88 | 1.35 | 2.14 | 2.30 | 0.99 | 1.27 | 0.98 | fine | too tonal (+5.4); too many partials (+3.5); too rough / fluttery (+1.1) | 0.00 | 0.67 | 0.33 |
| 98 | helicopter | helicopter (exact) | 63 | **0.46** | 0.30 | 1.21 | 2.90 | 1.01 | 1.10 | 1.75 | 1.11 | 0.68 | 0.81 | 1.75 | modulation | - | 0.83 | 0.83 | 1.00 |
| 99 | car_horn | car_horn (exact) | 161 | **0.43** | 0.32 | 1.50 | 2.29 | 1.60 | 1.35 | 1.42 | 1.77 | 0.89 | 0.92 | 1.20 | fine | too harmonic / buzzy (+1.7); too regular / periodic (+1.1); spectrum too static over time (-1.1) | 1.00 | 1.00 | 1.00 |
| 100 | shower | shower (exact) | 109 | **0.43** | 0.35 | 1.44 | 2.40 | 1.90 | 0.85 | 1.53 | 1.40 | 0.79 | 0.72 | 1.06 | spectrum | - | 0.00 | 0.00 | - |
| 101 | fireworks | fireworks (exact) | 191 | **0.43** | 0.31 | 1.23 | 1.81 | 1.25 | 0.86 | 1.41 | 1.47 | 0.64 | 0.88 | 1.59 | fine | spectrum too static over time (-1.2) | 0.83 | 0.33 | 1.00 |
| 102 | wind_gust | wind (exact) | 137 | **0.41** | 0.40 | 1.43 | 2.34 | 1.55 | 1.41 | 1.63 | 1.73 | 0.70 | 0.87 | 0.83 | fine | too few events (-1.6) | 0.00 | 0.00 | 0.50 |
| 103 | phone_vibrate | phone_vibrate (exact) | 37 | **0.41** | 0.27 | 1.68 | 3.03 | 2.24 | 1.89 | 1.36 | 1.45 | 0.98 | 0.75 | 1.40 | spectrum | spectrum too peaky (-1.4); too harmonic / buzzy (+1.1); too flat / compressed (-1.1) | 0.00 | 1.00 | - |
| 104 | wave_crash | waves (exact) | 181 | **0.40** | 0.26 | 1.74 | 3.79 | 1.51 | 2.42 | 1.91 | 1.34 | 0.89 | 1.09 | 1.45 | envelope | level too jumpy (+1.4) | 0.00 | 0.00 | 1.00 |
| 105 | explosion | explosion (exact) | 152 | **0.40** | 0.43 | 1.36 | 1.90 | 1.26 | 1.30 | 2.27 | 1.12 | 0.89 | 0.99 | 0.62 | modulation | too pitched (+1.7); low end booms too long (+1.5); too little slow movement (<8 Hz) (-1.1) | 0.67 | 0.67 | - |
| 106 | train | train (exact) | 181 | **0.39** | 0.32 | 1.52 | 2.97 | 1.45 | 1.49 | 2.21 | 1.36 | 0.84 | 0.94 | 1.02 | modulation | too many partials (+2.7); too regular / periodic (+2.1) | 0.17 | 0.67 | 0.83 |
| 107 | airplane | airplane (exact) | 103 | **0.38** | 0.27 | 1.56 | 3.70 | 1.81 | 2.38 | 1.37 | 1.30 | 1.15 | 1.07 | 1.35 | envelope | too harmonic / buzzy (+1.9); too regular / periodic (+1.2); level too jumpy (+1.2) | 0.33 | 0.00 | 1.00 |
| 108 | vacuum_cleaner | vacuum (exact) | 95 | **0.35** | 0.24 | 1.44 | 3.87 | 1.55 | 1.78 | 1.41 | 1.30 | 0.59 | 0.83 | 1.44 | envelope | spectrum too peaky (-1.0) | 0.50 | 0.00 | 1.00 |
| 109 | siren | siren (exact) | 125 | **0.34** | 0.30 | 1.28 | 2.85 | 1.47 | 1.41 | 1.29 | 1.25 | 0.88 | 1.00 | 1.01 | spectrum | too tonal (+1.5); too many partials (+1.0) | 1.00 | 1.00 | 1.00 |
| 110 | ocean | waves (exact) | 181 | **0.33** | 0.26 | 1.70 | 3.79 | 1.58 | 1.93 | 2.15 | 1.37 | 0.90 | 0.80 | 1.08 | modulation | lacks a harmonic series (real has one) (-1.2); level too steady (-1.0) | 0.83 | 0.00 | 1.00 |

### Not scored (no referent)

- basketball_bounce: too few usable open recordings (ball_bounce) (ast top1 0.00, clap top1 0.67)
- bird_chirp: animal call: no vocal classes in the corpus (ast top1 1.00, clap top1 0.33)
- bouncing_ball: too few usable open recordings (ball_bounce) (ast top1 0.00, clap top1 0.00)
- bowling_strike: too few usable open recordings (bowling) (ast top1 0.00, clap top1 0.00)
- click: designed UI sound (ast top1 0.00, clap top1 0.00)
- drone: designed tone (ast top1 -, clap top1 0.00)
- forest: birdsong-dominated: vocal classes are excluded (ast top1 -, clap top1 0.17)
- frog: animal call: no vocal classes in the corpus (ast top1 1.00, clap top1 0.83)
- glitch: designed digital artefact (ast top1 0.00, clap top1 0.17)
- heartbeat: body sound with no open recordings in FSD50K (7 clips) or ESC-50 (ast top1 1.00, clap top1 1.00)
- noise_sweep: designed transition (ast top1 1.00, clap top1 1.00)
- owl: animal call: no vocal classes in the corpus (ast top1 1.00, clap top1 0.33)
- ping_pong: too few usable open recordings (ping_pong) (ast top1 0.00, clap top1 0.00)
- riser: designed transition (ast top1 0.00, clap top1 0.00)
- room_cold: room tone: no labelled open recordings (ast top1 -, clap top1 0.00)
- sci_fi: designed (ast top1 -, clap top1 0.00)
- sub_drop: designed transition (ast top1 0.00, clap top1 1.00)
- swell: designed transition (ast top1 1.00, clap top1 0.00)
- tennis_hit: too few usable open recordings (tennis) (ast top1 0.00, clap top1 0.00)
- traffic_light_beep: too few usable open recordings (crossing_beep) (ast top1 0.17, clap top1 0.00)
- ui_pop: designed UI sound (ast top1 -, clap top1 0.00)
- vinyl: designed medium noise (ast top1 -, clap top1 0.17)
- whistle_blow: too few usable open recordings (whistle_sport) (ast top1 1.00, clap top1 0.50)

## Judges

- ast: mean 0.145 over 127 roles / textures
- ast_top1: mean 0.220 over 127 roles / textures
- clap_rank: mean 9.781 over 133 roles / textures
- clap_top1: mean 0.226 over 133 roles / textures
- esc_sim: mean 0.462 over 54 roles / textures
- esc_ratio: mean 0.583 over 54 roles / textures
- esc_top1: mean 0.667 over 54 roles / textures

| role | ast | ast top1 | clap rank | clap top1 | esc sim | esc ratio | esc top1 |
|---|---|---|---|---|---|---|---|
| car_door | 0.012 | 0.00 | 56.5 | 0.00 | - | - | - |
| footsteps_leaves | 0.028 | 0.00 | 39.7 | 0.00 | 0.418 | 0.60 | 0.83 |
| scissors_cut | 0.005 | 0.00 | 36.0 | 0.00 | - | - | - |
| clock_tick | 0.027 | 0.00 | 34.2 | 0.00 | 0.281 | 0.35 | 0.00 |
| footsteps_wood | 0.001 | 0.00 | 32.0 | 0.00 | 0.192 | 0.27 | 0.00 |
| keyboard_typing | 0.041 | 0.00 | 32.0 | 0.00 | 0.233 | 0.26 | 0.00 |
| book_close | 0.004 | 0.00 | 29.8 | 0.00 | - | - | - |
| whoosh | 0.025 | 0.00 | 26.3 | 0.00 | - | - | - |
| bed_creak | 0.007 | 0.00 | 25.0 | 0.00 | - | - | - |
| engine | 0.090 | 0.00 | 24.8 | 0.00 | 0.319 | 0.44 | 0.67 |
| sliding_door | 0.011 | 0.00 | 24.8 | 0.00 | - | - | - |
| footsteps | 0.001 | 0.00 | 24.7 | 0.00 | 0.288 | 0.41 | 0.17 |
| paper_rustle | 0.051 | 0.00 | 24.7 | 0.00 | - | - | - |
| branch_snap | 0.005 | 0.00 | 21.2 | 0.00 | - | - | - |
| footsteps_snow | 0.021 | 0.00 | 20.5 | 0.00 | 0.253 | 0.36 | 0.33 |
| mouse_click | 0.003 | 0.00 | 19.8 | 0.00 | 0.447 | 0.58 | 1.00 |
| chair_scrape | 0.010 | 0.00 | 17.3 | 0.00 | - | - | - |
| impact | 0.007 | 0.00 | 17.2 | 0.00 | - | - | - |
| light_switch | 0.000 | 0.00 | 17.2 | 0.00 | - | - | - |
| plastic_bag_rustle | 0.047 | 0.00 | 17.2 | 0.00 | - | - | - |
| lighter_flick | 0.000 | 0.00 | 16.8 | 0.00 | - | - | - |
| tape_pull | 0.000 | 0.00 | 16.2 | 0.00 | - | - | - |
| footsteps_gravel | 0.020 | 0.00 | 15.2 | 0.00 | 0.499 | 0.71 | 1.00 |
| lawn_mower | 0.011 | 0.00 | 15.0 | 0.00 | 0.160 | 0.22 | 0.00 |
| click | 0.000 | 0.00 | 14.8 | 0.00 | - | - | - |
| footsteps_metal | 0.002 | 0.00 | 14.5 | 0.00 | 0.176 | 0.25 | 0.17 |
| cabinet_close | 0.007 | 0.00 | 13.5 | 0.00 | - | - | - |
| bell | 0.003 | 0.00 | 13.3 | 0.00 | - | - | - |
| paper_tear | 0.001 | 0.00 | 12.2 | 0.00 | - | - | - |
| sci_fi | - | - | 11.2 | 0.00 | - | - | - |
| drone | - | - | 11.0 | 0.00 | - | - | - |
| bowling_strike | 0.005 | 0.00 | 10.8 | 0.00 | - | - | - |
| chopping | 0.001 | 0.00 | 10.2 | 0.00 | - | - | - |
| footsteps_water | 0.002 | 0.00 | 10.0 | 0.00 | 0.212 | 0.30 | 0.00 |
| ui_pop | - | - | 10.0 | 0.00 | - | - | - |
| rock_fall | 0.007 | 0.00 | 8.7 | 0.00 | - | - | - |
| washing_machine | 0.006 | 0.00 | 8.3 | 0.00 | 0.428 | 0.60 | 0.00 |
| door_open_creak | 0.012 | 0.00 | 8.2 | 0.00 | 0.336 | 0.44 | 0.67 |
| city_hum | 0.015 | 0.00 | 7.8 | 0.00 | - | - | - |
| coin_drop | 0.025 | 0.00 | 7.7 | 0.00 | - | - | - |
| car_pass | 0.005 | 0.00 | 7.5 | 0.00 | 0.054 | 0.08 | 0.00 |
| hooves | 0.001 | 0.00 | 7.5 | 0.00 | - | - | - |
| room_cold | - | - | 7.5 | 0.00 | - | - | - |
| doorbell | 0.045 | 0.00 | 6.7 | 0.00 | - | - | - |
| pouring_water | 0.129 | 0.00 | 6.5 | 0.00 | 0.415 | 0.46 | 0.50 |
| ping_pong | 0.083 | 0.00 | 6.3 | 0.00 | - | - | - |
| can_opening | 0.001 | 0.00 | 6.2 | 0.00 | 0.447 | 0.56 | 0.00 |
| skateboard_roll | 0.000 | 0.00 | 5.7 | 0.00 | - | - | - |
| shower | 0.116 | 0.00 | 5.3 | 0.00 | - | - | - |
| water_drop | 0.007 | 0.00 | 4.7 | 0.00 | 0.528 | 0.72 | 1.00 |
| dripping_tap | 0.012 | 0.00 | 4.2 | 0.00 | 0.527 | 0.72 | 1.00 |
| bow_shot | 0.003 | 0.00 | 4.0 | 0.00 | - | - | - |
| bottle_open_fizz | 0.000 | 0.00 | 3.8 | 0.00 | - | - | - |
| tennis_hit | 0.007 | 0.00 | 3.8 | 0.00 | - | - | - |
| fire | 0.004 | 0.00 | 3.7 | 0.00 | 0.232 | 0.28 | 0.00 |
| bouncing_ball | 0.037 | 0.00 | 3.5 | 0.00 | - | - | - |
| wind | 0.022 | 0.00 | 3.5 | 0.00 | 0.524 | 0.72 | 0.17 |
| hand_saw | 0.117 | 0.00 | 3.2 | 0.00 | 0.394 | 0.46 | 0.67 |
| wind_gust | 0.069 | 0.00 | 3.2 | 0.00 | 0.590 | 0.81 | 0.50 |
| gun_reload | 0.000 | 0.00 | 3.0 | 0.00 | - | - | - |
| riser | 0.001 | 0.00 | 3.0 | 0.00 | - | - | - |
| velcro_rip | 0.000 | 0.00 | 3.0 | 0.00 | - | - | - |
| wave_crash | 0.011 | 0.00 | 2.7 | 0.00 | 0.564 | 0.67 | 1.00 |
| thunder | 0.102 | 0.00 | 2.3 | 0.00 | 0.623 | 0.70 | 1.00 |
| camera_shutter | 0.058 | 0.17 | 58.0 | 0.00 | - | - | - |
| traffic_light_beep | 0.097 | 0.17 | 41.0 | 0.00 | - | - | - |
| match_strike | 0.036 | 0.17 | 21.5 | 0.00 | - | - | - |
| cup_set_down | 0.068 | 0.17 | 8.0 | 0.00 | - | - | - |
| arrow_hit | 0.012 | 0.00 | 4.3 | 0.17 | - | - | - |
| wood_creak | 0.052 | 0.17 | 4.2 | 0.00 | 0.357 | 0.47 | 1.00 |
| glitch | 0.001 | 0.00 | 2.7 | 0.17 | - | - | - |
| punch | 0.120 | 0.17 | 2.0 | 0.00 | - | - | - |
| forest | - | - | 1.8 | 0.17 | - | - | - |
| vinyl | - | - | 1.8 | 0.17 | - | - | - |
| traffic | 0.173 | 0.33 | 7.3 | 0.00 | - | - | - |
| boiling_water | 0.128 | 0.00 | 5.5 | 0.33 | - | - | - |
| airplane | 0.254 | 0.33 | 4.3 | 0.00 | 0.622 | 0.79 | 1.00 |
| cork_pop | 0.046 | 0.00 | 2.7 | 0.33 | - | - | - |
| body_fall | 0.009 | 0.00 | 2.2 | 0.33 | - | - | - |
| door_slam | 0.159 | 0.50 | 31.3 | 0.00 | - | - | - |
| rain_on_window | 0.331 | 0.50 | 15.0 | 0.00 | 0.491 | 0.60 | 0.67 |
| gunshot | 0.034 | 0.00 | 5.2 | 0.50 | - | - | - |
| vacuum_cleaner | 0.072 | 0.50 | 3.0 | 0.00 | 0.684 | 0.85 | 1.00 |
| hammer_nail | 0.018 | 0.00 | 2.7 | 0.50 | - | - | - |
| bath_filling | 0.039 | 0.00 | 1.8 | 0.50 | - | - | - |
| brushing_teeth | 0.011 | 0.00 | 1.8 | 0.50 | 0.493 | 0.60 | 0.83 |
| splash | 0.002 | 0.00 | 1.8 | 0.50 | 0.501 | 0.68 | 1.00 |
| coins_jingle | 0.318 | 0.67 | 35.7 | 0.00 | - | - | - |
| sword_clash | 0.526 | 0.67 | 11.8 | 0.00 | - | - | - |
| cutlery_clink | 0.321 | 0.67 | 11.7 | 0.00 | - | - | - |
| tap_running | 0.148 | 0.00 | 4.7 | 0.67 | - | - | - |
| microwave_beep | 0.351 | 0.67 | 3.8 | 0.00 | - | - | - |
| chest_open | 0.003 | 0.00 | 3.3 | 0.67 | 0.327 | 0.43 | 0.83 |
| clock_alarm | 0.177 | 0.17 | 2.3 | 0.50 | 0.563 | 0.70 | 1.00 |
| basketball_bounce | 0.009 | 0.00 | 1.7 | 0.67 | - | - | - |
| bicycle_bell | 0.009 | 0.00 | 1.7 | 0.67 | - | - | - |
| lever_pull | 0.021 | 0.00 | 1.7 | 0.67 | - | - | - |
| night | 0.267 | 0.00 | 1.3 | 0.67 | 0.693 | 0.91 | 0.33 |
| applause | 0.339 | 0.50 | 4.3 | 0.33 | 0.431 | 0.53 | 0.67 |
| fire_crackle | 0.042 | 0.17 | 1.8 | 0.67 | 0.503 | 0.61 | 1.00 |
| train | 0.108 | 0.17 | 1.7 | 0.67 | 0.608 | 0.70 | 0.83 |
| chainsaw | 0.080 | 0.17 | 1.3 | 0.67 | 0.543 | 0.64 | 1.00 |
| phone_ring | 0.624 | 0.83 | 13.2 | 0.00 | - | - | - |
| ocean | 0.205 | 0.83 | 2.0 | 0.00 | 0.696 | 0.82 | 1.00 |
| landing | 0.009 | 0.00 | 1.3 | 0.83 | 0.217 | 0.31 | 0.00 |
| frying_sizzle | 0.060 | 0.00 | 1.2 | 0.83 | - | - | - |
| swell | 0.260 | 1.00 | 12.2 | 0.00 | - | - | - |
| metal_clang | 0.683 | 1.00 | 8.8 | 0.00 | - | - | - |
| knock | 0.795 | 1.00 | 6.0 | 0.00 | 0.554 | 0.64 | 1.00 |
| church_bell | 0.378 | 1.00 | 3.0 | 0.00 | 0.382 | 0.44 | 1.00 |
| rain | 0.635 | 1.00 | 3.0 | 0.00 | 0.529 | 0.65 | 1.00 |
| drill | 0.034 | 0.00 | 1.0 | 1.00 | - | - | - |
| glass_break | 0.184 | 0.00 | 1.0 | 1.00 | 0.735 | 0.91 | 1.00 |
| phone_vibrate | 0.011 | 0.00 | 1.0 | 1.00 | - | - | - |
| sub_drop | 0.001 | 0.00 | 1.0 | 1.00 | - | - | - |
| stream | 0.110 | 0.00 | 1.0 | 1.00 | - | - | - |
| fireworks | 0.270 | 0.83 | 3.8 | 0.33 | 0.648 | 0.73 | 1.00 |
| rain_on_umbrella | 0.389 | 1.00 | 3.8 | 0.17 | 0.539 | 0.66 | 0.33 |
| shell_drop | 0.175 | 0.33 | 1.5 | 0.83 | - | - | - |
| sword_draw | 0.257 | 0.17 | 1.0 | 1.00 | - | - | - |
| owl | 0.422 | 1.00 | 11.3 | 0.33 | - | - | - |
| bird_chirp | 0.683 | 1.00 | 2.7 | 0.33 | 0.610 | 0.79 | 1.00 |
| explosion | 0.527 | 0.67 | 1.3 | 0.67 | - | - | - |
| whistle_blow | 0.701 | 1.00 | 2.3 | 0.50 | - | - | - |
| crickets | 0.571 | 0.50 | 1.0 | 1.00 | 0.608 | 0.80 | 1.00 |
| insects_buzz | 0.797 | 1.00 | 2.7 | 0.67 | 0.621 | 0.73 | 1.00 |
| helicopter | 0.396 | 0.83 | 1.7 | 0.83 | 0.576 | 0.73 | 1.00 |
| frog | 0.562 | 1.00 | 1.2 | 0.83 | 0.379 | 0.42 | 0.83 |
| toilet_flush | 0.289 | 1.00 | 1.2 | 0.83 | 0.539 | 0.59 | 1.00 |
| car_horn | 0.831 | 1.00 | 1.0 | 1.00 | 0.649 | 0.87 | 1.00 |
| heartbeat | 0.665 | 1.00 | 1.0 | 1.00 | - | - | - |
| noise_sweep | 0.421 | 1.00 | 1.0 | 1.00 | - | - | - |
| siren | 0.752 | 1.00 | 1.0 | 1.00 | 0.705 | 0.88 | 1.00 |

## Metric validation (real recordings only)

- (a) real vs real: combined_mean 1.076, combined_median 1.065, combined_p10 0.967, combined_p90 1.188
- (b) nearest class, b_rank_role_classes: dsp top1 0.727 top3 0.869 (n=99); dsp_floor top1 0.455 top3 0.737 (n=99); dsp_ceil top1 0.768 top3 0.828 (n=99); dsp_xkind top1 0.758 top3 0.889 (n=99); near top1 0.162 top3 0.333 (n=99); clap top1 0.949 top3 0.990 (n=99); clap_ceil top1 0.929 top3 0.990 (n=99); ast top1 0.899 top3 0.960 (n=99); dsp+clap top1 0.879 top3 0.949 (n=99); fused top1 0.929 top3 0.980 (n=99); fused_floor top1 0.869 top3 0.980 (n=99)
- (b) nearest class, b_rank_role_classes_6: dsp top1 0.465 top3 0.626 (n=99); dsp_floor top1 0.343 top3 0.556 (n=99); dsp_ceil top1 0.455 top3 0.636 (n=99); dsp_xkind top1 0.556 top3 0.697 (n=99); near top1 0.303 top3 0.485 (n=99); clap top1 0.909 top3 0.980 (n=99); clap_ceil top1 0.899 top3 0.970 (n=99); ast top1 0.818 top3 0.960 (n=99); dsp+clap top1 0.626 top3 0.889 (n=99); fused top1 0.838 top3 0.949 (n=99); fused_floor top1 0.768 top3 0.939 (n=99)
- (b) nearest class, b_rank_all_classes: dsp top1 0.617 top3 0.689 (n=167); dsp_floor top1 0.263 top3 0.491 (n=167); dsp_ceil top1 0.689 top3 0.766 (n=167); dsp_xkind top1 0.659 top3 0.719 (n=167); clap top1 0.844 top3 0.898 (n=167); clap_ceil top1 0.820 top3 0.892 (n=167); ast top1 0.743 top3 0.862 (n=167); dsp+clap top1 0.677 top3 0.784 (n=167); fused top1 0.802 top3 0.862 (n=167); fused_floor top1 0.659 top3 0.850 (n=167)
- (b) nearest class, b_rank_all_classes_6: dsp top1 0.347 top3 0.503 (n=167); dsp_floor top1 0.138 top3 0.323 (n=167); dsp_ceil top1 0.371 top3 0.569 (n=167); dsp_xkind top1 0.455 top3 0.563 (n=167); near top1 0.114 top3 0.234 (n=167); clap top1 0.772 top3 0.862 (n=167); clap_ceil top1 0.760 top3 0.862 (n=167); ast top1 0.671 top3 0.766 (n=167); dsp+clap top1 0.527 top3 0.701 (n=167); fused top1 0.749 top3 0.820 (n=167); fused_floor top1 0.557 top3 0.749 (n=167)
- (b) own class beats every other class against its own reference, b_beat_role_classes: dsp 0.778 (mean fraction of classes beaten 0.9820, n=99); clap 0.848 (mean fraction of classes beaten 0.9931, n=99); dsp+clap 0.889 (mean fraction of classes beaten 0.9969, n=99)
- (b) own class beats every other class against its own reference, b_beat_all_classes: dsp 0.653 (mean fraction of classes beaten 0.9625, n=167); clap 0.760 (mean fraction of classes beaten 0.9891, n=167); dsp+clap 0.802 (mean fraction of classes beaten 0.9888, n=167)
- (c) lowpass levels [8000.0, 4000.0, 2000.0, 1000.0]: mean score clean -> 1.10, 1.41, 2.01, 2.66, 3.24; strictly monotone in 0.96 of classes, last above clean in 1.00
- (c) hiss levels [30.0, 20.0, 10.0, 0.0]: mean score clean -> 1.10, 1.14, 1.21, 1.58, 2.53; strictly monotone in 0.50 of classes, last above clean in 0.99
- (c) stretch levels [1.25, 1.5, 2.0, 3.0]: mean score clean -> 1.10, 1.12, 1.18, 1.31, 1.55; strictly monotone in 0.40 of classes, last above clean in 0.91
- (c) noise levels [0.25, 0.5, 0.75, 1.0]: mean score clean -> 1.10, 1.48, 1.79, 2.16, 2.73; strictly monotone in 0.84 of classes, last above clean in 0.99

## Reference classes (clips after filtering)

| class | kind | clips | ESC-50 | FSD50K | floor(6) | ceiling |
|---|---|---|---|---|---|---|
| airplane | bed | 103 | 39 | 64 | 0.55 | 2.04 |
| alarm_clock | bed | 102 | 40 | 62 | 0.56 | 1.51 |
| applause | bed | 181 | 37 | 144 | 0.63 | 1.27 |
| bathtub | bed | 151 | 0 | 151 | 0.43 | 1.01 |
| bell | impact | 174 | 0 | 174 | 0.53 | 1.10 |
| bicycle_bell | impact | 105 | 0 | 105 | 0.54 | 1.58 |
| body_fall | event | 28 | 0 | 28 | 0.63 | 1.27 |
| boiling | bed | 80 | 0 | 80 | 0.51 | 1.35 |
| bow_arrow | event | 29 | 0 | 29 | 0.81 | 0.97 |
| branch_snap | event | 50 | 0 | 50 | 0.52 | 1.54 |
| brick | event | 41 | 0 | 41 | 0.54 | 1.53 |
| bubbles | bed | 189 | 0 | 189 | 0.45 | 0.95 |
| camera | event | 163 | 0 | 163 | 0.60 | 1.22 |
| can_opening | event | 56 | 40 | 16 | 0.55 | 1.31 |
| car_door | event | 88 | 0 | 88 | 0.50 | 1.26 |
| car_horn | event | 161 | 38 | 123 | 0.59 | 1.35 |
| car_pass | event | 148 | 0 | 148 | 0.62 | 1.77 |
| cardboard | event | 23 | 0 | 23 | 0.68 | 1.19 |
| ceramic_break | event | 65 | 0 | 65 | 0.71 | 1.12 |
| ceramic_drop | event | 31 | 0 | 31 | 0.67 | 0.89 |
| ceramic_hit | impact | 86 | 0 | 86 | 0.67 | 0.72 |
| ceramic_scrape | event | 26 | 0 | 26 | 0.74 | 1.21 |
| chainsaw | bed | 64 | 37 | 27 | 0.48 | 1.04 |
| chopping | impact | 36 | 0 | 36 | 0.46 | 0.89 |
| church_bell | bed | 106 | 40 | 66 | 0.49 | 1.61 |
| clock_tick | bed | 177 | 40 | 137 | 0.49 | 0.74 |
| coin_drop | event | 409 | 0 | 409 | 0.61 | 0.96 |
| coin_roll | event | 52 | 0 | 52 | 0.59 | 1.13 |
| coins_jingle | bed | 43 | 0 | 43 | 0.67 | 1.41 |
| cork_pop | event | 13 | 0 | 13 | 0.71 | 0.96 |
| crack | event | 92 | 0 | 92 | 0.51 | 1.55 |
| crackle | bed | 116 | 0 | 116 | 0.49 | 1.17 |
| creak | event | 238 | 38 | 200 | 0.55 | 0.83 |
| crickets | bed | 174 | 35 | 139 | 0.52 | 1.22 |
| crumple | event | 204 | 0 | 204 | 0.60 | 1.48 |
| crushing | event | 157 | 0 | 157 | 0.52 | 1.31 |
| cupboard | event | 99 | 0 | 99 | 0.58 | 0.99 |
| cutlery | bed | 214 | 0 | 214 | 0.55 | 1.07 |
| dishes | event | 238 | 0 | 238 | 0.60 | 0.92 |
| door_creak | event | 240 | 0 | 240 | 0.53 | 0.87 |
| doorbell | event | 103 | 0 | 103 | 0.65 | 1.48 |
| drawer | event | 137 | 0 | 137 | 0.52 | 1.26 |
| drill | event | 111 | 0 | 111 | 0.63 | 1.15 |
| drip | bed | 173 | 35 | 138 | 0.47 | 0.74 |
| engine | bed | 580 | 40 | 540 | 0.48 | 1.38 |
| engine_idle | bed | 143 | 0 | 143 | 0.47 | 1.40 |
| engine_rev | event | 164 | 0 | 164 | 0.53 | 1.35 |
| explosion | event | 152 | 0 | 152 | 0.65 | 1.24 |
| fan | bed | 58 | 0 | 58 | 0.48 | 1.79 |
| fill | event | 123 | 0 | 123 | 0.54 | 1.03 |
| fire | bed | 260 | 39 | 221 | 0.50 | 0.93 |
| fireworks | bed | 191 | 40 | 151 | 0.51 | 0.92 |
| fizz | event | 83 | 0 | 83 | 0.56 | 0.81 |
| footsteps | bed | 269 | 38 | 231 | 0.49 | 1.08 |
| footsteps_gravel | bed | 35 | 0 | 35 | 0.47 | 1.26 |
| footsteps_leaves | bed | 44 | 0 | 44 | 0.49 | 1.20 |
| footsteps_metal | bed | 15 | 0 | 15 | 0.68 | 1.04 |
| footsteps_snow | bed | 30 | 0 | 30 | 0.49 | 1.28 |
| footsteps_water | bed | 17 | 0 | 17 | 0.56 | 1.03 |
| footsteps_wood | bed | 113 | 0 | 113 | 0.48 | 1.33 |
| frying | bed | 94 | 0 | 94 | 0.41 | 1.31 |
| glass_break | event | 443 | 0 | 443 | 0.55 | 0.96 |
| glass_clink | impact | 472 | 0 | 472 | 0.42 | 0.81 |
| glass_drop | event | 105 | 0 | 105 | 0.62 | 0.90 |
| glass_hit | impact | 243 | 0 | 243 | 0.55 | 0.74 |
| glass_scrape | event | 31 | 0 | 31 | 0.68 | 1.09 |
| glass_shatter | event | 414 | 39 | 375 | 0.60 | 0.99 |
| gravel | bed | 43 | 0 | 43 | 0.50 | 0.97 |
| gun_reload | event | 15 | 0 | 15 | 1.10 | 1.53 |
| gunshot | event | 149 | 0 | 149 | 0.57 | 1.15 |
| hammer | impact | 132 | 0 | 132 | 0.51 | 0.92 |
| helicopter | bed | 63 | 36 | 27 | 0.62 | 1.80 |
| hiss | bed | 101 | 0 | 101 | 0.49 | 1.23 |
| hooves | bed | 62 | 0 | 62 | 0.68 | 1.06 |
| ice | event | 41 | 0 | 41 | 0.63 | 1.07 |
| insects | bed | 154 | 40 | 114 | 0.52 | 1.01 |
| keyboard | bed | 189 | 40 | 149 | 0.49 | 1.30 |
| keys_jangle | bed | 161 | 0 | 161 | 0.48 | 1.17 |
| knock | impact | 355 | 40 | 315 | 0.46 | 1.10 |
| lawn_mower | bed | 39 | 0 | 39 | 0.59 | 1.24 |
| light_switch | impact | 69 | 0 | 69 | 0.44 | 0.63 |
| lighter | event | 81 | 0 | 81 | 0.52 | 1.14 |
| marble_ball | event | 16 | 0 | 16 | 0.72 | 1.55 |
| match_strike | event | 69 | 0 | 69 | 0.53 | 1.16 |
| metal_break | event | 149 | 0 | 149 | 0.69 | 0.84 |
| metal_can | event | 43 | 0 | 43 | 0.76 | 1.20 |
| metal_drop | event | 72 | 0 | 72 | 0.61 | 0.96 |
| metal_hit | impact | 418 | 0 | 418 | 0.50 | 0.69 |
| metal_pipe | impact | 16 | 0 | 16 | 0.55 | 1.13 |
| metal_roll | bed | 15 | 0 | 15 | 0.79 | 1.14 |
| metal_scrape | event | 95 | 0 | 95 | 0.67 | 1.03 |
| microwave | event | 104 | 0 | 104 | 0.61 | 0.95 |
| microwave_beep | event | 49 | 0 | 49 | 0.61 | 1.08 |
| motor | bed | 76 | 0 | 76 | 0.50 | 0.82 |
| mouse_click | impact | 55 | 38 | 17 | 0.44 | 1.04 |
| packing_tape | event | 84 | 0 | 84 | 0.51 | 1.20 |
| paper_break | event | 39 | 0 | 39 | 0.80 | 1.46 |
| paper_crumple | event | 110 | 0 | 110 | 0.51 | 1.43 |
| paper_handle | event | 46 | 0 | 46 | 0.55 | 1.47 |
| paper_scrape | event | 39 | 0 | 39 | 0.67 | 1.04 |
| paper_tear | event | 163 | 0 | 163 | 0.49 | 1.28 |
| phone_ring | bed | 67 | 0 | 67 | 0.49 | 1.25 |
| phone_vibrate | bed | 37 | 0 | 37 | 0.55 | 1.68 |
| plank_drop | event | 13 | 0 | 13 | 0.78 | 1.47 |
| plastic_break | event | 122 | 0 | 122 | 0.76 | 0.92 |
| plastic_drop | event | 25 | 0 | 25 | 0.71 | 1.10 |
| plastic_hit | impact | 131 | 0 | 131 | 0.52 | 0.75 |
| plastic_rustle | event | 105 | 0 | 105 | 0.60 | 1.31 |
| plastic_scrape | event | 14 | 0 | 14 | 0.92 | 1.35 |
| plate | impact | 78 | 0 | 78 | 0.43 | 0.92 |
| pot_lid | event | 23 | 0 | 23 | 0.79 | 1.49 |
| pour | event | 224 | 40 | 184 | 0.55 | 1.03 |
| power_tool | event | 113 | 0 | 113 | 0.62 | 1.11 |
| printer | bed | 56 | 0 | 56 | 0.44 | 1.04 |
| punch | impact | 149 | 0 | 149 | 0.76 | 0.82 |
| rain | bed | 236 | 40 | 196 | 0.46 | 1.48 |
| rain_on_surface | bed | 36 | 0 | 36 | 0.46 | 1.66 |
| rain_on_window | bed | 26 | 0 | 26 | 0.53 | 1.48 |
| ratchet | event | 49 | 0 | 49 | 0.74 | 1.24 |
| rattle | bed | 203 | 0 | 203 | 0.53 | 0.78 |
| rattle_can | bed | 17 | 0 | 17 | 0.60 | 1.26 |
| rock_fall | event | 39 | 0 | 39 | 0.66 | 0.81 |
| rolling | bed | 24 | 0 | 24 | 0.70 | 1.02 |
| rubber | event | 21 | 0 | 21 | 0.84 | 1.08 |
| sand | bed | 36 | 0 | 36 | 0.65 | 1.23 |
| sawing | bed | 155 | 40 | 115 | 0.46 | 1.02 |
| scissors | event | 133 | 0 | 133 | 0.56 | 1.31 |
| scraping | event | 101 | 0 | 101 | 0.66 | 0.97 |
| shower | bed | 109 | 0 | 109 | 0.49 | 1.18 |
| siren | bed | 125 | 40 | 85 | 0.51 | 1.46 |
| skateboard | bed | 61 | 0 | 61 | 0.46 | 1.33 |
| slam | event | 254 | 0 | 254 | 0.51 | 1.11 |
| sliding_door | event | 144 | 0 | 144 | 0.55 | 1.28 |
| splash | event | 211 | 0 | 211 | 0.58 | 0.84 |
| spray | event | 30 | 0 | 30 | 0.61 | 0.87 |
| squeak | event | 294 | 0 | 294 | 0.56 | 0.81 |
| squeak_rub | event | 34 | 0 | 34 | 0.79 | 0.94 |
| steam | bed | 104 | 0 | 104 | 0.54 | 0.96 |
| stone_break | event | 31 | 0 | 31 | 0.96 | 0.96 |
| stone_drop | event | 32 | 0 | 32 | 0.72 | 0.89 |
| stone_hit | impact | 34 | 0 | 34 | 1.11 | 1.08 |
| stream | bed | 174 | 0 | 174 | 0.38 | 1.72 |
| sword_clash | impact | 13 | 0 | 13 | 0.71 | 1.47 |
| sword_draw | event | 13 | 0 | 13 | 0.95 | 0.94 |
| tap | impact | 302 | 0 | 302 | 0.52 | 0.67 |
| tap_running | bed | 259 | 0 | 259 | 0.46 | 0.97 |
| tear | event | 209 | 0 | 209 | 0.49 | 1.18 |
| thump | impact | 310 | 0 | 310 | 0.47 | 0.87 |
| thunder | event | 201 | 40 | 161 | 0.51 | 1.80 |
| toilet_flush | event | 215 | 40 | 175 | 0.47 | 1.32 |
| toothbrush | bed | 74 | 37 | 37 | 0.51 | 1.14 |
| traffic | bed | 152 | 0 | 152 | 0.52 | 1.66 |
| train | bed | 181 | 40 | 141 | 0.54 | 1.61 |
| trickle | bed | 167 | 0 | 167 | 0.45 | 0.96 |
| twig_snap | event | 25 | 0 | 25 | 0.65 | 1.51 |
| vacuum | bed | 95 | 40 | 55 | 0.47 | 1.82 |
| velcro | event | 44 | 0 | 44 | 0.54 | 1.51 |
| washing_machine | bed | 123 | 40 | 83 | 0.59 | 1.77 |
| waves | bed | 181 | 40 | 141 | 0.49 | 1.84 |
| whoosh | event | 179 | 0 | 179 | 0.70 | 1.25 |
| wind | bed | 137 | 23 | 114 | 0.57 | 1.32 |
| wood_break | event | 94 | 0 | 94 | 0.58 | 1.32 |
| wood_drop | event | 50 | 0 | 50 | 0.62 | 0.86 |
| wood_hit | impact | 325 | 0 | 325 | 0.51 | 1.02 |
| wood_roll | bed | 16 | 0 | 16 | 0.72 | 0.94 |
| wood_scrape | event | 23 | 0 | 23 | 0.64 | 0.89 |
| zipper | event | 58 | 0 | 58 | 0.51 | 1.12 |
