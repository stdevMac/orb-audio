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
