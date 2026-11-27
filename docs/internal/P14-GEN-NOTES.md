# P14 training-data notes (Part 1)

## 1a. Phrase audit

The rule: a phrase under a label says that label and nothing a different label
names better. `tests/test_phrase_audit.py` holds the per-role defining words
and fails on any phrase under two labels of one kind, a role phrase that says
another role's defining word (unless the role is a kind of it), a role phrase
that carries a level, length, side or mood word, a countable phrase that says a
count, and a bed or scene phrase that names a sound or a mood.

Why level, length and mood words matter: the sampler says those as separate
modifiers and sets the label from them. A phrase that already carries "big",
"fast" or "quiet" says something the label does not hold.

### Moved or removed

Roles (phrase -> what happened, why):

- whoosh: "fast whoosh(es)" removed (length word); "quick swoosh transition" -> "swoosh transition" (length);
  verb forms "a car zooming past" (car_pass), "an arrow flying by" (bow_shot) removed; added "something swooshes by".
- impact: "heavy impact(s)", "big hit(s)" removed (loud words); "slam hit" removed (door_slam); verb forms
  "a heavy object lands" -> "an object thuds down" (loud), "the logo slams in" -> "the logo hits" (door_slam).
- riser: "rising sweep" removed (says noise_sweep). noise_sweep: "noise riser" removed (says riser),
  "wind-like sweep" removed (wind).
- ui_pop: "soft pop(s)" removed (soft word).
- click: "tick(s)" (clock_tick), "tap(s)" (a tap is dripping_tap / tap_running in words), "switch click" and verb
  "a switch flips" (light_switch), "tiny tick" (length + clock_tick) removed.
- bell: "doorbell-like ding", "ding-dong" removed (doorbell).
- thunder: "distant storm rumble" removed (distance word).
- water_drop: "leaky tap drip", "dripping faucet", verb "a tap drips" removed (dripping_tap).
- bird_chirp: "seagulls", "gulls" (a gull call is a vocal animal call, not a chirp), "chirps" (crickets) removed.
- wind_gust: "howling wind", "whistling wind", "wind blowing", "wind howling" moved to the wind bed (they name a
  steady wind, not a gust); verb forms "the wind howls", "the wind picks up" -> "a gust of wind hits".
- splash: "big splash" removed (loud word).
- door_slam: "heavy door closing" (loud), "car door slam" (car_door) removed.
- knock: "tap on a door" (tap), "knock knock" (a count: two knocks) removed.
- footsteps: "feet on gravel" (footsteps_gravel), "heels clicking" (click), "walking on a wood floor"
  (footsteps_wood) removed.
- explosion: "big explosion(s)", "huge boom" removed (loud words).
- fireworks: "crackling fireworks" removed (crackle is fire_crackle).
- fire_crackle: "fire crackling up close" -> "a fire crackling" (distance word).
- coin_drop: "jingling coins", "coins jingling" removed (coins_jingle); "loose change" -> "loose change falling".
- metal_clang: verb "a hammer hits an anvil" -> "a blacksmith strikes the anvil" (hammer_nail).
- wood_creak: "creaking door", "creaky door", "old door creaking", verbs "the door creaks open",
  "a squeaky door opens" removed (door_open_creak).
- heartbeat: verb "my heart beats fast" -> "my heart beats" (length word). keyboard_typing: "a hacker types fast"
  -> "a hacker types" (length word).
- applause: "cheering applause", verb "the stadium cheers" removed (a cheer is a voice).
- engine: "car driving by" moved to car_pass; verbs "a car speeds by", "a car zooms off" removed (car_pass);
  added "a motor starts up".
- siren: verb "an ambulance speeds by" -> "an ambulance siren wails" (a pass-by is car_pass).
- church_bell: "big bell tolling" (loud), "bell ringing in the distance" (distance) removed.
- car_pass: "car whooshing past" (whoosh), "traffic passing" (traffic bed) removed; added "car driving by".
- bicycle_bell: "ring ring of a bike" removed (a count: two rings).
- can_opening: "opening a soda" -> "opening a soda can", verb likewise (a soda can be a bottle).
- frying_sizzle: "frying pan" removed (an object, not a sound; "a frying pan falls" is metal_clang).
- cutlery_clink: "cutlery in a drawer" removed (cabinet_close).
- microwave_beep: "microwave running", "microwave oven", "microwave humming" removed (the role is the beep);
  added "microwave oven beeping"; verb "someone heats food in the microwave" -> "the microwave beeps that the
  food is ready".
- cabinet_close: verbs "a cupboard door shuts" -> "a cupboard shuts" (door_slam word), "a drawer slides shut"
  -> "a drawer bumps shut" (sliding_door word).
- bottle_open_fizz: "fizzy drink", "carbonated drink", "sparkling water" removed (a drink, not an opening; a
  glass of it is pouring_water); "bottle cap" -> "bottle cap coming off"; added "bottle of sparkling water
  opening"; verb "a fizzy drink is opened" -> "a fizzy bottle is opened".
- sword_clash: "blade clang" removed (metal_clang). chest_open: "wooden chest creaking open" -> "lifting a chest
  lid" (wood_creak). lever_pull: "heavy lever" removed (loud), "throwing a switch" -> "throwing a lever"
  (light_switch). landing: "heavy landing" removed (loud).
- mouse_click: "double click" removed (a count). book_close: "book slammed shut" -> "book snapped shut"
  (door_slam). dripping_tap: "slow drip from a tap" -> "drip from a tap" (length). bath_filling: "bath tap
  running" -> "bath taps on" (tap_running). traffic_light_beep: verb "the walk signal ticks" -> "the walk signal
  beeps" (clock_tick). bed_creak: "bouncing on a bed" -> "jumping on a bed", verb likewise (bouncing_ball).

Beds:

- room_cold: "quiet room tone" -> "empty room tone" (soft word).
- wind: now "wind", "howling wind", "whistling wind", "wind blowing", "the wind howling", "wind ambience"
  (the steady-wind words moved here from wind_gust); "on an open plain" -> "on an open moor" ("plain" is a
  neutral mood word).
- fire: "crackling fire" phrases -> "a fire burning", "near a fire", "with a fire burning" (crackle is the
  fire_crackle sound; the bed is the fire itself).
- drone: "dark drone", "ominous drone" -> "low drone", "droning ambience"; "in a dark void" -> "in a void",
  "with a dark drone" -> "with a low drone", "in a dark corridor" -> "in a disused corridor" (mood words: the
  sampler says a mood of its own 40% of the time, so a bed must not say one).
- night: "on a warm night" -> "on a still night", "in the dark countryside" -> "out in the countryside at
  night", "on a dark road at night" -> "on a country road at night" (mood words).
- city_hum: "in a train station" removed (train). traffic: "at a crosswalk" -> "at a junction"
  (traffic_light_beep).

Moods, modifiers, counts, scenes:

- MOOD_WORDS calm: "quiet", "gentle" removed (soft level words). intense: "explosive" removed (explosion).
- MODS soft: "light" removed ("light" is a lamp, light_switch, and "a light tap" reads as a length).
- NUMBER_WORDS: "double" removed (an adjective, not a count people use for sounds); "several" now only 4 (it
  sat under 3, 4 and 5); "lots of" removed from 5 (it is 6 in the vague table, 1b).
- Scenes: beach "a sunny beach" -> "a beach in summer" (bright mood word), "beach with seagulls" -> "beach with
  birds"; haunted_house "a creepy old house" -> "a crumbling old house" (eerie); cabin_storm "a cozy cabin
  during a storm" -> "a log cabin during a storm" (warm); trailer "an epic intro" -> "a film intro" (intense).

Kept on purpose: "bird calls" (a bird call is a chirp in common use), "shot(s)" for gunshot (bow and tennis
shots are excluded by the stem), "kick" for punch, "cutting paper" for scissors_cut, "pouring tea / coffee"
for pouring_water, "drawer closing" for cabinet_close, "in a quiet house" and "in a big hall" as places (a
place word does not modify a sound, and `label()` reads the space from the text). "a horse neighing" stays in
UNSUPPORTED: `orb.unknowns` reads it as a horse's voice with no closest sound, so it adds nothing.

`compose` now places the timing words (Item.at start / middle / end, Item.after pause / right_after / with)
and raises ValueError past MAX_EVENTS instead of dropping events silently.

## 1d. Natural prompts (tools and first tranche)

`src/orb/natural_prompts.py`: glosses (ROLE_GLOSS 120, BED_GLOSS 13 + none, MOOD_GLOSS 10), 14 style cards,
51 purposes, the unsupported pool (UNSUPPORTED items the unknowns reader drops with no closest sound), the
sampler, writer rows and the text checks. Stored pair = (intent, text); the label is
`freetext.label(text, intent)` at build time, so a written text gets exactly the template path's label.

Sampler: class shares plain 30 %, vague / count_forms / long / framing / unsupported / soft_loud / duration /
timing 8 % each, repeats 6 % (rows also pick up secondary classes: a said length 12 %, a purpose 8 %, an
unsupported mention 4 %, a level 8 % per sound). Background said 55 % (bed by deficit), unspecified 30 %
(texture implied from the sounds), "no background" 15 %. Mood said 40 %, else implied. First role by deficit
half the time. A place (12 %) clears distant / close levels; a repeated role never gets distant / close,
because a distance word is read per clause by sound name.

Checks (`check_text`): length 4..700 chars; not an eval prompt (normalised); numbers (time expressions
equal the said length, no time without one; other numbers are counts, 1, or digits inside phrase tables;
vague words match a count; every count >= 2 said); unknowns (labels only from the row's unsupported list,
no closest sound); foreign sounds (`roles_named` after masking false friends such as "can you", "type of",
"wide shot", "thunder clap" must be within `may_say` of the intent roles); moods (no strong mood word of a
different mood); space (the place read is the row's, or one the said bed names; every distance range lands
on exactly the sounds that have distant / close).

Tranche: batches 1..34 (13,600 rows; 31..34 are the dev set), seed 1411, one balance across all batches:
role uses 225..728, said-bed uses 583..584. Smoke run on a 12-row batch (0900) with texts I wrote: 11/12
passed first time; the reject ("thunder clap" read as applause) became a false friend; readback 11/12 with a
deliberate swell -> riser confusion reported as such.

## 1b. Error classes (`src/orb/freetext_v11.py`)

The generator is switched: `freetext.GenMode.LEGACY` (default) is the v10 path bit for bit (digest of the
seeded v10 sample unchanged, `test_legacy_is_bit_for_bit`); `GenMode.V11` turns on the v11 rules (an
intensity word is a gain offset on the role's level, "together with" a counted run starts the second sound
with the run's first hit). The v11 source is `freetext_v11.sample_v11(rng, cls, balance)`; a class is a
mechanism on the natural-prompt intent, said by `say_natural` with the grown tables.

| class | share | mechanism |
|---|---|---|
| plain | 0.30 | v10-like intents said with the v11 tables |
| vague | 0.07 | one table `freetext.VAGUE_COUNTS`: a couple (of) / a pair of = 2, a few = 3, several = 4, many / lots of / a lot of / a burst of / a flurry of = 6 |
| count_forms | 0.09 | digits, number words, twice / three times, "x3", "knock knock knock", "one after another", STRIKES ("the bell strikes four") |
| repeats | 0.07 | the same role twice in a sequence with another sound between |
| long | 0.09 | 5..MAX_EVENTS different sounds over a bed (the cap is read from grammar) |
| framing | 0.08 | FRAMING clauses and FRAME_TEMPLATES (use, format, thanks, audience): no event |
| unsupported | 0.08 | voice / animal call / music said or negated, through `freetext.unsupported_events` (the one place Part 2 changes to an `unknown` event) |
| soft_loud | 0.08 | LEVEL_WORDS: one table, word -> direction and dB, per kind of sound (tone, boom, step, ...) |
| duration | 0.07 | DURATION_FORMS / DURATION_30 ("half a minute", "10s", "about 5 sec", "loop of 8 seconds") |
| timing | 0.07 | at the start / end / halfway, after a pause, right after, at the same moment (placed by `compose`) |

Every non-plain row passes `natural_prompts.check_text`; a row that fails is drawn again and the reason is
counted. Rejects per 4000 draws on the last build: 147 (clip length not said 25, count 4 not said 13,
"10" read as a count 13, count 3 not said 10, count 2 not said 8, mood word 5, length disagrees with 30 s 5,
rest single digits). `compose` raises instead of cutting at MAX_EVENTS. One test per class shows a prompt
with its label (`tests/test_freetext_modes.py::test_example_*`).

Fixes found while doing it: a fronted place / space / length / "no X, just ..." / purpose clause gets no frame
template and only "" or "...: " fillers (avoids "make me in the kitchen: ..."); fillers and suffixes that ask for
nothing ("can you make ") are filtered out; "on its own, no bed" became "on its own, nothing under it"
(the old wording read as bed_creak).

## 1c. Phrase tables (`src/orb/phrases_v11.py`, built by `scripts/build_phrases_v11.py`)

Candidates 5606 (written by me and by sonnet helpers given only the role glosses and the 1a rules), kept
4838 role phrases and 496 bed phrases after the 1a checks. Removed (counts): already in this role 98,
something ORB cannot make 38, names another role 70 (gunshot 21, engine 6, sliding_door 4, scissors_cut 4,
others 1..3), 8-9 words 22, distance word 14, loudness word 8, a number or clip length 7, plural on a
non-countable role 6, join / timing word 5, already said by another table 10, empty / case 3, reads as a
place 1. Sizes: roles 120 tables, 1302 -> 6140 phrases (min 6 -> 41); beds 13 tables, 196 -> 692 (min 10 ->
45). Every phrase is said once (`test_v11_tables_reach_forty_and_say_each_phrase_once`) and passes the 1a
checks (`test_v11_phrases_pass_the_phrase_checks`). The v10 tables are not touched (legacy path).

## 1e. The data build (`scripts/build_planner_data.py`, `scripts/mix_planner_data.py`)

    PYTHONPATH=src python scripts/build_planner_data.py --name v11 --out-dir ~/orb-work/p14/data \
        --grammar 100000 --legacy 120000 --v11 240000 --natural-dir ~/orb-work/gen/natural \
        --natural-train 1-30 --natural-dev 31-34 --val 1000 --jobs 4

Writes `v11_<source>.jsonl` + `.manifest.json` (rows, seed, class shares, token p50 / p99 / p99.9 / max /
share over 1024) for grammar, legacy, v11, natural, natural_dev and val_<source>, and `v11_data.json`
(sources, limits, leak check). Labels: grammar / legacy / v11 from their generators, natural from
`label(text, intent)` at build time (rows that fail `check_text` or the label are dropped and counted;
`--need-readback` keeps only readback-agreed rows). Specs go through `orb.api.spec_to_dict`. Limits come
from `orb.model.spec_tokenizer` when present (context, MAX_CAPTION_BYTES, check_caption), else max-len
1024; a row that does not fit stops the build with exit 2 and names it. Leak check (exit 3 on any hit):
train vs eval prompts after normalisation, val vs eval, dev vs eval, train vs dev, train vs val.

Smoke build on orb10 (748 natural rows from batches 1-2; tokens p50 / p99 / p99.9 / max): natural
198 / 512 / 565 / 569, grammar 277 / 550 / 565 / 575, legacy 149 / 337 / 380 / 417, v11 176 / 433 / 480 / 487;
0 % over 1024 in every source. Leak check: 3201 evaluation prompts from 12 files, 7748 train rows
(7744 unique), train_eval 0, val_eval 0, dev_eval 0, train_dev 0, train_val 0 (dev texts checked: 0, no dev
batch written yet).

The mix is picked at train time; `natural_dev` and `val_*` are refused in a training mix, a build whose
leak check failed is refused, `--drop-class` removes rows of a class (ablations).

Strict warm start: `orb.train.planner._init_from` prints every key as loaded / extended / skipped and raises
on anything not loaded unless the config's `init_allow` lists it. The position table is grown by
`scripts/remap_planner_vocab.py --ctx`, not by the trainer.

## 1f. GPU day (runbook section; configs `planner_v11_ft.json`, `planner_v11_big.json`)

Prerequisite: the frozen vocabulary (675 tokens, ctx 1536, MAX_CAPTION_BYTES 850, check_caption) merged
into this tree. The build and the remap read it from `orb.model.spec_tokenizer`; without it they fall back
(vocab 498, max-len 1024) and the configs' 1536 context does not apply.

0. Data (CPU box, before the GPU is up): the 1e build above, then

       python scripts/remap_planner_vocab.py --src weights/planner.pt --out runs/planner_v11_init.pt --ctx 1536
       python scripts/mix_planner_data.py --data ~/orb-work/p14/data/v11_data.json \
           --mix v11=240000,natural=x4,grammar=60000,legacy=60000 --out data/planner_v11_train.jsonl \
           --val val_v11=all,val_grammar=all,val_legacy=all --val-out data/planner_v11_val.jsonl

   Copy `runs/planner_v11_init.pt`, the two jsonl and `v11_natural_dev.jsonl` to the GPU box.
1. `python scripts/train_spec.py --config configs/planner_v11_ft.json --resume auto` (warm, d256 x 6,
   30k steps x 32: 3x the v10 rehearsal). Check the log: every init key "loaded", none extended.
2. Ablations, each the ft config with `--data <mix> --out runs/abl_<name> --max-steps 10000`:
   a. templates alone: `--mix v11=240000,grammar=60000,legacy=60000`;
   b. templates + natural: the main mix (the 10k-step point of run 1 can stand in);
   c. without each class: the main mix with `--drop-class <cls>` for vague, count_forms, repeats, long,
      framing, unsupported, soft_loud, duration, timing (9 runs, run in pairs if memory allows);
   d. natural weight: `natural=x2` and `natural=x8`.
   A class whose removal does not hurt dev on its own class rows is a finding (its share can go to others).
3. `python scripts/train_spec.py --config configs/planner_v11_big.json --resume auto` (from scratch,
   d384 x 8, ~15M parameters, 60k steps x 64) on the winning mix.
4. Selection, per run, best.pt:
   - development first: `python scripts/eval_spec.py --checkpoint runs/<run>/best.pt
     --data ~/orb-work/p14/data/v11_natural_dev.jsonl --n 2000` (free-running exact match; also by class
     from the manifest classes);
   - held-out second, as a tie-break and a regression guard: `--data data/heldout_v8.jsonl --n 2000`
     (no drop of more than 1 point against weights/planner.pt);
   - big ships only if it beats ft on dev and does not lose on held-out.
5. Blind sets, once, on the single winner only, after selection is closed:
   `python scripts/eval_freetext.py --planner <winner> --data <each blind file> --detail`. Report the
   numbers; no further run is picked or tuned on them.

CPU smoke (the 300 steps the brief allows, orb10): remap of the box's v9 checkpoint with `--ctx 1536`
(pos 1024 -> 1536), a 6496-row mix (v11 3000, natural x2 1496, grammar 1000, legacy 1000) from the test
build, `train_spec.py --config configs/planner_v11_ft.json --device cpu --max-steps 300 --batch-size 8`:
init "65 loaded, 0 allowed otherwise", loss 0.51 -> 0.10 by step 250, best.pt / last.pt written. This ran
on the fallback vocabulary (498 rows); with the frozen 675-token vocabulary the remap adds the new rows.

## 1g. Writer pilot fixes

**Checker.** Masked before the foreign-sound check: "Picture a ..." (sentence start or
"picture a/the/this ..."), "shot for a ...", "pickup asset", "picks up again/speed",
"onboarding/tutorial swipe", "toggle feedback/idea/state", "fist raps/knocks on" (becomes
"knuckles", so it still needs a knock), "landing" as a verb ("landing at the same moment",
"landing with a ...", "each landing", "one landing after another"; never after "feet"),
"wind/gust sweeps through". A said vinyl bed's crackle (unless a fire is named) and a said
hearth fire's crackle/embers are the bed's own words. A "Cheers!" sign-off at the end is
masked before the unknowns check. New rule: a total of sounds ("just those two sounds",
"three sounds in all") must be the intent's number of sounds. Tests: one per case, and one
per real mistake that must still be rejected.

**check_natural.** Writes `placemiss_NNNN.jsonl` (rejects whose wanted place is read as
none; still rejects). Drops rows whose `when` fields contradict (`when_conflict`: the very
end with a sound after it, the very start on a later sound, two firsts), counted apart:
344 of the 13,600 dumped rows (5 to 14 per batch). Prints the paste share per batch and per
style (descriptions and backgrounds found word for word, as `orch/writer_stats.py` counts
them), warning above 20 % of descriptions.

**Sampler (future dumps only).** "start" goes on the first sound, "end" on the last and only
when the last step is a single sound, "middle" on an inner one; a hearth fire bed is never
said with an outdoor place, and fire_crackle is never drawn with a said fire bed; a said mood
avoids `MOOD_CLASH` (violent sounds are never snug/relaxed, light ones never grim/spooky); the
style is drawn before the purpose and game_dev / video_editor / podcast / ui_designer take a
purpose of their trade.

**Proposed writer view for the next dump (not built).** `sound` and `background` describe the
thing in a register nobody types, one of several per role drawn per row, e.g. knock: "knuckle
on timber door, struck repeatedly" / "percussive rap, bare hand on a wooden panel"; whoosh:
"displaced air from a fast-moving object, passing"; vinyl: "surface noise of a worn LP:
broadband hiss with sparse impulsive ticks". `kind` becomes `"sustained"` / `"single"`,
`length` `"dur: short"` / `"dur: extended"`, `when` a structured order (`"order": 2,
"relation": "after #1" | "with #1" | "same instant as #1" | "after a gap, #1" | "no gap, #1"`,
`"position": "opening" | "midpoint" | "closing"`), so none of them is a phrase to copy.
