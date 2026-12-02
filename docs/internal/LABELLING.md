# LABELLING.md: which label is right for which wording

This is the law for every label: the training data builder writes Specs by it, the evaluation labels are written and checked by it, and the scorer treats as equal exactly the forms this file calls equal. The closed lists are frozen in `src/orb/semantics.py` (vocabulary sha256 `cff5f1c4…`); where this file and that file disagree on a list, the code is right and this file has a defect: report it.

Every example prompt in this file was invented for it. None comes from an evaluation file.

## 1. Principles

1. **A label says what the prompt asks for.** Never what the planner outputs, never what renders best today.
2. **A field is set only when the prompt's words say it.** Absent means normal. A noun that merely implies a size, a force or a pitch sets nothing.
3. **One canonical form in training data.** Where two Specs mean the same sound, the builder writes one of them (named below), and the scorer accepts both (section 4).

## 2. Which kind of event

Decide in this order, for each thing the prompt mentions:

1. **Nothing.** Filler, framing, the use the sound is for, quality wishes ("high quality", "for my game", "realistic", "please"). No event.
2. **`unknown` with its `kind`.** A sound ORB does not make (section 8).
3. **A named role.** The prompt names the sound a role is the sound of.
4. **`act`.** A physical action on an object or a material that no named role is the sound of.
5. Otherwise `unknown` with kind `other`.

## 3. Named role or `act`: the object decides

- **Named role** when the prompt's object is the role's own object, or no object is said. "knocking", "a knock on wood" → `knock`.
- **`act`** when the prompt names a different object.

| Prompt wording (invented) | Label |
|---|---|
| a knock on a window | act knock, obj pane |
| a cup breaking | act break, obj cup |
| a bottle smashing | act break, obj bottle |
| a window smashing | act break, obj pane |
| a plate shattering | act break, obj plate |
| glass shattering | `glass_break` |
| a door closes (not a slam) | act close, obj door |
| something hits a metal pipe | act hit, obj pipe, MAT metal |
| a clang | `metal_clang` |

- A named role is chosen by the **sound's name** ("a clang"). `act` is chosen by a **described action on a thing**.
- **Same object, different material → the legacy role plus MAT.** A knock on a metal door → `knock` MAT metal. A metal chair scraping → `chair_scrape` MAT metal. A metal door slamming → `door_slam` MAT metal.
- `impact` is the cinematic hit. A physical hit is `act hit`.

## 4. Material, object, surface

**Material (`MAT`).**
- Written when a material word describes the object: "a wooden door", "a glass bottle" → MAT glass, even though glass is the bottle's default. This is a pure copy rule: the word is there, so the field is there.
- Not written when the word is the role's own name: "glass breaking" for `glass_break`, "paper tearing", "metal clang", "wood creak", `footsteps_gravel`, `rain_on_window`, `velcro_rip`.
- An object that is not in `OBJECTS` but has one obvious material (a screw → metal): write act + material, no obj.

**Synonyms.** mug → cup. window → pane. fork, spoon, knife → cutlery. steel, iron, tin, aluminium → metal. cement, asphalt, pavement → concrete. cloth, cotton → fabric. tile, porcelain → ceramic. obj cup with MAT glass is a drinking glass. `marble` is always the glass toy, never the stone.

**Surface (`ON`).** `on` is the surface the thing lands on, moves over or is struck against; its values are the `MATERIALS` list. `rain_on_roof` is the generic "rain on a surface" role and takes `on`. Footsteps: the named surface roles come first (gravel, snow, wood, leaves, metal, water); any other surface is `footsteps` + `on`.

**Scorer canonicalisation** (the forms that count as equal):
- An act event whose (action, obj, material-or-default) is a `LEGACY_EXACT` address counts as the legacy role. The legacy role is the only form labels and the data builder write.
- A missing material on an act event with an object equals `OBJECT_MATERIAL[obj]`.
- A legacy-exact role with its own material equals the same role with no material.
- A legacy-exact role with a different material equals the act address with that material.

## 5. Action verbs

| Action | Verbs that map to it |
|---|---|
| hit | hit, strike, bang, whack, thump, pound |
| tap | tap, pat, flick, drum fingers |
| knock | knock, rap |
| drop | drop, fall, tumble (one object falling and landing) |
| bounce | bounce |
| place | put down, set down, lay |
| clink | clink, chink, tinkle, toast |
| break | break, shatter, smash |
| crack | crack, fracture, split |
| snap | snap in two |
| crush | crush, squash, flatten, stomp on |
| crumple | crumple, scrunch, ball up |
| tear | tear, rip |
| scrape | one stroke of something hard across a surface |
| scratch | scratch, scribble, claw: fine, light, repeated (writing with a pencil → act scratch, obj pencil, ON paper) |
| drag | drag, pull across, haul: heavy and long |
| slide | slide, push across, glide |
| rub | rub, wipe, polish, brush, sweep |
| squeak | squeak, squeal |
| creak | creak, groan |
| roll | roll |
| spin | spin, twirl |
| wobble | wobble, teeter, settle to rest |
| rattle | rattle, clatter, jingle, jangle |
| shake | shake (a container with things inside) |
| stir | stir |
| open | open |
| close | close, shut |
| rustle | rustle, swish of soft materials |
| lock | lock, unlock, latch, bolt, a key turning |

A verb outside the table maps to the nearest action whose sound matches. If none matches: `unknown`, kind `other`.

## 6. The level fields

Levels are `vlow`, `low`, `high`, `vhigh`. Absent is normal. **Intensifier rule:** very, extremely, really + a word → the v-level; slightly, a bit + a word → the plain level.

| Field | vlow | low | high | vhigh |
|---|---|---|---|---|
| FORCE | very soft, very quiet, barely audible, very gentle | soft, quiet, gentle, faint, subtle, light, delicate, low-volume | loud, hard, strong, powerful, forceful, booming, heavy (on an action or a sound) | very loud, violent, deafening, thunderous |
| SIZE | tiny, miniature, very small | small, little | big, large | huge, giant, massive, enormous |
| RATE | very slow | slow, unhurried | fast, quick, rapid, hurried | very fast, frantic, rapid-fire |
| PITCH | very deep | deep, low, low-pitched, bassy | high, high-pitched, shrill | very high, piercing |
| TONE | very muffled | dull, muffled, muted, damped, deadened | bright (on a sound noun), crisp, sharp, tinny | very bright, harsh |

**FORCE.** Intensity words set FORCE; the gain stays at the role's default. "heavy X" and "light X": if X is a thing, it is SIZE; if X is an action or a sound, it is FORCE. A SIZE word (tiny … enormous) on a sound noun with no thing noun is SIZE, not FORCE (section 16, S1). The full lists are `SIZE_WORDS` and `FORCE_WORDS` in `label-tables.json`. Old-schema labels keep the old intensity check; v3 labels write soft → FORCE low and loud → FORCE high.

**SIZE.** Nouns that imply a size do not set it (a boulder is not SIZE high).

**RATE.** For continuous-kind sounds and counted runs. Running footsteps → RATE high. A counted run with a speed word → RATE on every event of the run, and the spacing scaled (×2.0, ×1.5, ×0.6, ×0.4 for vlow, low, high, vhigh). A single hit-kind sound with quick, fast, short, brief or snappy → a shorter duration (×0.6) and no RATE. Slow or long on a single hit → a longer duration (×1.6). Length words change duration only.

**PITCH.** "low" is pitch unless the prompt is talking about volume.

**TONE.** "dark" and "warm" are mood words only. An adjective on one sound noun sets that sound's field; a word about the whole piece is mood. "muffled" together with a next-room place sets only the place.

## 7. Motion and pan

- `approach`: approaching, coming closer, arriving. `recede`: moving away, driving off, leaving. `pass_lr` / `pass_rl`: passing; an undirected "passes by" is written `pass_lr` and the label accepts both. `fade_in`, `fade_out`.
- `car_pass` and `whoosh` contain their motion: MOVE only when a direction is said.
- "a train goes by", "a helicopter flying over", "a jet flyover" → the role + MOVE `pass_lr`.
- Pan words ("on the left") set the P token.
- Motion is per event. A fade said of one event sound → that event's `fade_out` or `fade_in` (section 16, E9). A bed or the whole piece said to fade cannot be expressed; it sets nothing.

## 8. `unknown`: sounds ORB does not make

| kind | What it covers |
|---|---|
| voice | anything made with a person's mouth, throat or breath: speech, whisper, shout, scream, laugh, cry, cough, sneeze, breath, sigh, snore, singing, humming, whistling a tune, crowd chatter, cheering |
| animal | any animal sound other than the existing roles `bird_chirp` (songbirds, gulls), `crickets`, `frog`, `owl`, `insects_buzz`. Dog, cat, cow, sheep, rooster, pig, lion, wolf, monkey, elephant, crow, duck, parrot, whale, snake hiss, mosquito, horse neigh. Hooves are not a call: `hooves` is a role. |
| music | instruments, melodies, songs, beats. `bell`, `church_bell`, `bicycle_bell`, `doorbell` and chimes are roles, not music. |
| machine | a specific machine, vehicle or device with no role: printer, dishwasher, sewing machine, elevator, jackhammer |
| other | everything else: a laser, a magic spell |

- **A class word takes the most typical member we have.** "a power tool" → `drill` (accept `circular_saw`). "a vehicle" → `engine`. "an alarm" → `clock_alarm` (accept `siren`). The test: would a person hearing the role's sound accept this name for it? A moped, a truck, a tractor → `engine`.
- Radio static, white noise → `hiss`.
- A positive mention gives one `unknown` event per distinct unsupported sound; the label's count range is by section 16, B7.
- A negated mention ("no dogs") gives nothing.
- `unknown` carries only `kind`.
- A prompt with only unknown sounds, and no bed or place said, has bed `none`. A said bed or place wins (section 16, C2).

## 9. Counts

| Wording | Written | Accepted |
|---|---|---|
| a, one | 1 | [1, 1] |
| a couple, a pair, twice, double, "knock knock" | 2 | [2, 2] |
| a few, some, a bare plural of a countable hit | 3 | [2, 4] |
| several, a series of | 4 | [3, 6] |
| many, lots of, a burst, a flurry, a volley | 6 | [4, 8] |
| an exact number up to 16 | that number | exact |

- Continuous-kind sounds are not counted: one event, unless the prompt separates them in time. A role's kind is `ROLE_KIND` in `label-tables.json`, an act's is `ACTION_KIND` of its action.
- A gerund or a present verb with no count: section 16, B4 (`ONE_SHOT_VERBS` → [1, 1], `REPEAT_VERBS` → [2, 4]).
- "double click" → 2 `mouse_click` events.
- A Spec holds at most 16 events. Above 16, reduce the largest counts first. Never drop a named sound. A prompt with more than 16 distinct sounds: section 16, L3.

## 10. Beds

A bed is a continuous background.

- Said bed words → that bed.
- A sound said as weather or as background is the bed: "rain" → bed `rain`, not `rain_on_window`. But "a gust of wind" → a `wind_gust` event, and "waves" → a `wave_crash` event with home bed `ocean`.
- A place word sets the bed whose gloss it matches. Independently it sets the space, when the place is one of the 15 spaces.

**Bed glosses.**

| Bed | What it is |
|---|---|
| room_cold | quiet indoor room tone |
| wind | steady wind |
| city_hum | a daytime city; busy interiors with no bed of their own (mall, train station) |
| vinyl | record crackle |
| drone | a dark sustained tone: void, dungeon, crypt, haunted house, horror |
| rain | rain |
| fire | an indoor fireplace or hearth |
| sci_fi | a lab, a futuristic city, an alien base, "in space" |
| ocean, stream, forest, night, traffic | as named |
| office_hvac | an office; air-conditioning hum |
| server_room | a server room |
| airplane_cabin | inside a plane in flight |
| car_interior | inside a moving car |
| underwater | under water |
| spaceship | inside a spacecraft or a space station |
| desert_wind | a desert |
| blizzard | a blizzard |
| cafe | café, restaurant, diner, bar: objects only, no voices |
| kitchen | a kitchen |
| workshop | workshop, garage, factory floor |
| subway | a subway or metro |
| train_interior | inside a train carriage |
| harbor | a harbour or port |
| storm | a thunderstorm |
| cave | a cave |
| city_night | a city at night |
| campfire | an outdoor fire |

**The unsaid bed.** The builder writes the home bed of the first sound that has one; `none` when every sound is dry (or unknown); otherwise `room_cold`. An evaluation label may simply say the bed is unsaid, and the scorer then accepts `none`, `room_cold` and the home beds of the wanted sounds. Home beds of legacy roles come from `orb.freetext.HOME`. For the new roles:

| Home bed | Roles |
|---|---|
| room_cold | bubbles, drain, trickle, bottle_fill, blender, circular_saw, fan, hair_dryer, motor_hum, small_motor, electric_toothbrush, sand_pour, zipper, steam, spray, hand_clap, finger_snap, kettle_whistle, electric_buzz, electric_spark, and `act` |
| traffic | engine_rev |
| rain | hail, rain_on_roof |
| wind | wind_howl, wind_whistle |
| forest | trees_rustle |
| dry (no bed) | hiss |
| contributes nothing | unknown |

**Bed level (`BEDLVL`).** barely audible, very faint → vlow. light, gentle, soft, faint, quiet → low. heavy, loud, strong, pouring → high. torrential, deafening → vhigh. "in the background" sets nothing. Nouns that carry a level: drizzle → rain low; downpour → rain high; breeze → wind low; gale → wind high. "heavy rain" → rain + high. "a storm" → bed `storm`. A bed level needs a bed.

## 11. Mood, space, distance, duration

**Mood.** Checked only when the prompt says a mood word (the `MOOD_WORDS` table). "gentle", "quiet" and "bright" go to FORCE or TONE when they sit on one sound. Unsaid → not checked; the builder keeps its implied mood.

**Space and distance with a place.** Exactly what `orb.spacewords.read_space` reads: outdoors far is 32 m, very far 64 m, near 2 m; indoors far is 4×, very far 8×, near 0.5× the room's default distance, never under 0.5 m; "down the hall" is 9 m.

**Distance with no place (settled).** The legacy rule is the canonical form in training data: "distant" words are a −10 dB gain offset, "close" words +2 dB, "very far" is the same as far, and explicit metres with no place are neither labelled nor checked. The scorer accepts the equivalent form: effective level offset = (gain − role default) − 20·log10(d / 1 m) for a free-field DIST. "far" is an effective drop of at least 6 dB by either route; "near" is an effective rise of about +1 to +8 dB.

**Duration.** When said as a number ("3 seconds", "about 3 s"), within max(0.5 s, 10%). When said as a bound ("under 2 s", "2 s max", "at least 3 s", "between 2 and 4 s"), the range `[lo, hi]` of section 16, N3. Unsaid → not checked.

**Extra checks in schema v3.** `space` (unsaid → must be `none`), `distance` per sound, `order` (only with explicit sequence words, section 16 F1), `pan` per sound. Each is reported on its own and counts in `all` only where the label states it. Old-schema rows are unchanged.

## 12. Glosses

**The 27 new named roles.**

| Role | The sound |
|---|---|
| bubbles | bubbles rising through water; bubbling, gurgling in a liquid |
| drain | water going down a drain or plughole |
| trickle | a thin stream of water running |
| bottle_fill | a bottle or glass filling, the pitch rising |
| blender | a kitchen blender or food processor running |
| circular_saw | a powered saw cutting |
| fan | a room or desk fan |
| hair_dryer | a hair dryer |
| motor_hum | a steady electric motor or machine hum |
| small_motor | a small electric motor: a toy, a servo, a drone-sized motor |
| electric_toothbrush | an electric toothbrush or a similar small buzzing tool |
| engine_rev | an engine being revved |
| hail | hail falling |
| sand_pour | sand, grain, rice or gravel pouring |
| zipper | a zip being pulled |
| rain_on_roof | rain on a surface (takes `on`) |
| hiss | steady broadband hiss: static, white noise, a gas leak |
| steam | steam escaping |
| spray | a spray can, an aerosol, a spritz |
| wind_howl | wind howling |
| wind_whistle | wind whistling through a gap |
| trees_rustle | leaves and branches moving in wind |
| hand_clap | one clap of the hands |
| finger_snap | a finger snap |
| kettle_whistle | a kettle whistling |
| electric_buzz | mains hum, a buzzing lamp or transformer |
| electric_spark | an electric spark or zap |

The last five (hand_clap, finger_snap, kettle_whistle, electric_buzz, electric_spark) have no engine preset yet and render silence until one exists. They are still the right label.

**Confusable legacy roles.**

| Pair | How to choose |
|---|---|
| bell / church_bell / bicycle_bell / doorbell | `bell`: a small hand or desk bell, or a bell with no kind said. `church_bell`: a large tower bell, a toll. `bicycle_bell`: a bike bell. `doorbell`: a door chime or buzzer. |
| click / mouse_click / light_switch | `click`: a generic or interface click. `mouse_click`: a computer mouse. `light_switch`: a wall switch. |
| impact / punch / act hit | `impact`: a cinematic hit, a trailer boom. `punch`: a fist on a body. `act hit`: a physical thing struck. |
| wind_gust / wind_howl / wind_whistle | `wind_gust`: one gust (an event). `wind_howl`: sustained howling. `wind_whistle`: wind whistling through a gap. |
| whoosh / zipper | `whoosh`: something moving fast through air, "a zip past". `zipper`: a zip fastener. |
| applause / hand_clap | `applause`: many people clapping. `hand_clap`: one clap, or counted claps. |

## 13. The lists

The frozen lists are in `src/orb/semantics.py`: `ACTIONS` (30), `MATERIALS` (24, also the values of `on`), `OBJECTS` (49), `OBJECT_MATERIAL`, `LEVELS`, `MODIFIERS`, `MOTIONS`, `UNKNOWN_KINDS`, `LEGACY_EXACT` (10 pairs), `NEW_ROLES` (27), `NEW_TEXTURES` (18). Read them there; every name in a label must be in them.

- `ACTIONS`: hit, tap, knock, drop, bounce, place, clink, break, crack, snap, crush, crumple, tear, scrape, scratch, drag, slide, rub, squeak, creak, roll, spin, wobble, rattle, shake, stir, open, close, rustle, lock.
- `MATERIALS`: wood, metal, glass, ceramic, stone, plastic, cardboard, paper, rubber, ice, concrete, brick, fabric, leather, carpet, foil, grass, sand, gravel, dirt, mud, snow, leaves, water.
- `OBJECTS`: bottle, cup, plate, bowl, jar, vase, pan, pot, lid, tray, can, bucket, barrel, bin, coin, keys, chain, cutlery, dice, marble, ball, pebble, rock, block, stick, branch, plank, log, box, crate, door, gate, drawer, cabinet, table, chair, tile, pane, sheet, bar, pipe, wheel, pills, book, pencil, bag, lightbulb, cube, card.
- Default materials: glass — bottle, jar, marble, pane, lightbulb. ceramic — cup, plate, bowl, vase, tile. metal — pan, pot, lid, tray, can, bucket, bin, coin, keys, chain, cutlery, gate, sheet, bar, pipe. plastic — dice, wheel, pills, bag. wood — barrel, block, stick, branch, plank, log, crate, door, drawer, cabinet, table, chair, pencil. stone — pebble, rock. rubber — ball. cardboard — box. ice — cube. paper — book, card.
- `LEGACY_EXACT`: (knock, door, wood) → knock. (creak, —, wood) → wood_creak. (creak, door, wood) → door_open_creak. (drop, coin, metal) → coin_drop. (break, cup, glass) → glass_break. (rattle, coin, metal) → coins_jingle. (snap, branch, wood) → branch_snap. (tear, —, paper) → paper_tear. (rustle, bag, plastic) → plastic_bag_rustle. (rustle, —, paper) → paper_rustle.

## 14. When this file does not decide a case

Do not guess silently. Label by the nearest rule, mark the row (tag `rule_gap`), and report the case with an invented example. A class of case that keeps coming back is a defect in this file and gets a new rule.

## 15. Rulings on reported gaps (2026-11-27)

These settle six cases the scorer's author reported. They are part of the law. Every example is invented.

1. **A role's own object.** It is the noun in the role's name (`door_slam` → a door of a room or a house; `chair_scrape` → a chair; `coin_drop` → a coin; `car_door` → a car's door), or, for a role named after its sound, the object of its `LEGACY_EXACT` address (`knock` → a door). A role with neither (`metal_clang`, `impact`, `click`) has no own object and is chosen by the sound's name only.
   - "X door" where X is in `OBJECTS` names X: "a cabinet door shuts" → act close, obj cabinet. "a gate slams" → act close, obj gate, FORCE high.
   - "X door" where X is not in `OBJECTS` and no role is its sound ("a fridge door", "an oven door") → the door rule with obj door: closing → act close, obj door; slamming → `door_slam`. A material word is copied as usual.
   - A door that closes or shuts with no force word → act close, obj door. A door that slams, bangs shut or is slammed → `door_slam`. "slams" on another object → act close + FORCE high.
2. **Does the adjective describe the thing or the sound?** By position. An adjective directly before a thing noun describes the thing: big, small, heavy, light and their kin → SIZE ("a heavy box dropped" → act drop, obj box, SIZE high). An adjective before a sound or action noun, or an adverb on the verb, describes the sound → FORCE ("a heavy thud", "dropped heavily", "a light tap"), except a size word on a sound noun, which is SIZE (section 16, S1). Loud, quiet, soft, gentle and hard are about the sound wherever they sit ("a quiet box dropped" → FORCE low), with two exceptions: on a place they are that bed's bed_level (16 C10), and hard or soft directly before a surface noun describe the surface (16 E18).
3. **Intensifiers.** Strengtheners give the v-level: very, extremely, really, super, so, incredibly, insanely, ultra, extra, mega, crazy, way too, as … as possible. Weakeners and hedges give the plain level: slightly, a bit, a little, kind of, kinda, sort of, somewhat, fairly, pretty, quite, rather. "super quiet tapping" → FORCE vlow. "kinda loud" → FORCE high. A word in neither list gives the plain level and the row is tagged `rule_gap`.
4. **"warm" and "dark" never set TONE**, wherever they sit. They are read as mood by the `MOOD_WORDS` table, exactly as on any other prompt: "a warm crackle" → the crackle with no tone field, mood warm. ("bright", "gentle" and "quiet" on one sound noun stay FORCE or TONE, as section 11 says.)
5. **A soft or loud word on a v3 row is checked once, by FORCE.** The old gain-based intensity check runs on old-schema rows only and never on a v3 row. On a v3 row a gain offset alone does not satisfy a FORCE word, and a gain offset next to the right FORCE is not an error (gain is looked at only by the distance check, when the prompt says a distance for that sound).
6. **A place that is not one of the 15 spaces.** The label names the space that is nearest in size and in how hard its walls are, as a person would hear it: "in a garage" → hall or tunnel, "in a warehouse" → hall, "in a church" → cathedral, "in an office" → living_room, "in a shower" → bathroom, "in a park" → field. Where two spaces fit equally the label lists both and either passes. A size word on a named space keeps the space ("a big hall", "a small hall" → hall). A place with no near space ("on the moon") → space `none`, tag `rule_gap`. A place word that a label reads but `orb.spacewords.read_space` does not is a defect of that table: report the word; the table is extended (by the data package, with a test) so that the builder, the scorer and the labels read the same words.

## 16. Final rulings on the blind v3 findings (2026-11-27)

These settle every case the blind v3 labelers reported. They are part of the law and win over any earlier section they contradict. The reasons are in `docs/internal/labelling-rulings.md` (same letters). Every example is invented. Lists named in capitals are in `label-tables.json`.

**A. The alt test.**
- A1. Write an `alt` only when the prompt's own words can be read two ways and the second reading changes a scored check. The row's `note` names the two readings. No alt for safety, for what a planner might output, or for a place word `read_space` misses. One alt per prompt unless each further alt passes the same test.
- A2. An alt that gives `sounds` must also give `order` when the base has a non-empty `order` (`"order": []` = no sequence in this reading). The checker rejects it otherwise.

**B. Counts.**
- B1. A continuous-kind role (`ROLE_KIND`) with a bare plural, a gerund or no count → one event `[1, 1]`; this includes footsteps and "steps" (one walk) and gulls (`bird_chirp`). Count it only when the prompt counts or separates it in time ("three bursts of the motor", "3 wags" → `[3, 3]`). "many people running" → the count word's range on the run. An `act` takes its kind from `ACTION_KIND`.
- B2. "a bunch of", "a pile of" → `[3, 6]`.
- B3. "now and then", "occasionally" on a hit-kind sound → `[2, 4]`.
- B4. A gerund or present verb with no count on a hit-kind sound: a verb in `ONE_SHOT_VERBS` (a glass breaking, a door slamming, a balloon popping) → `[1, 1]`; a verb in `REPEAT_VERBS` (beeping, knocking, tapping, dripping) → `[2, 4]`; any other verb whose kind the sentence does not decide → `[1, 4]`, tag `rule_gap`. A continuous-kind role → B1. An unknown sound → B7.
- B5. "about N", "roughly N", "around N" → N ± 1, clipped to 1..16. "each way" → from the low to the high reading.
- B6. Repeated onomatopoeia ("tap tap tap"): hit-kind → count the repeats; continuous-kind → one event.
- B7. An unknown sound: `[1, 1]` unless counted; a count word ("many voices") → `[1, hi]` of the word; a bare plural or gerund of a call ("a dog barking", "wolves howling") → `[1, 4]`.
- B8. Strokes inside one continuous action ("stirring with about eight clinks") → one event of the action, plus an alt with the stroke count on the hit sound.
- B9. A tumble or clatter with no count → `[1, 8]`.
- B10. A creak per footstep in a counted run → `[1, steps]`.
- B11. An adjective of state ("a creaky staircase") → `[1, 4]` of the sound it implies when that sound is wanted, otherwise that sound in `optional`.
- B12. "a single deep knock three times" → the number: `[3, 3]`, tag `rule_gap`.
- B13. "one wave every N seconds" with no duration → the bare-plural range of the role's kind, tag `rule_gap`.
- B14. A plural object of a sound ("floorboards creaking", "windows rattle") is a bare plural: hit-kind `[2, 4]`, continuous-kind one event.
- B15. Parts of one event of one role ("thunder, a crack then a long roll") → one event `[1, 1]`, no `order`.

**C. Beds, places, spaces.**
- C1. A place that is not one of the 15 spaces → the nearest space (15.6), even when `read_space` misses the word; report the word. Never a second, no-space reading.
- C2. A said bed or place wins over section 8's bed `none` when every sound is unknown ("a wolf at night" → bed `night`).
- C3. A time word ("at night") beside a bed or room tone already said adds no bed; alone it gives its bed.
- C4. A place with no bed of its own (market, parking garage, bar, elevator, swamp, outer space) → the nearest gloss when one passes the listener test, else `"unsaid"`; never a list of guesses. A house or home (empty or not) → bed `"unsaid"`, space `living_room`.
- C5. Wind in or through trees → `trees_rustle`, plus an alt with bed `wind`. Wind in grass or reeds → bed `wind`. Two weather beds only when both are said.
- C6. Rain said on a surface (window, tent, tin roof, leaves) → `rain_on_window` or `rain_on_roof` with `on`; bed `"unsaid"` when rain is the whole scene. "heavy rain window" → `rain_on_window` FORCE high, plus an alt with bed `rain` at bed_level high that keeps the window sound.
- C7. A place noun that modifies a thing noun is not a place ("kitchen table"). "X room tone" → the room-tone bed, space X. A toy is a thing: "toy kitchen", "for the toy garage" → no bed, no space, no bed alt.
- C8. A setting after "like" ("like a space battle") sets nothing.
- C9. A gloss word used in another sense ("parking garage" against the workshop gloss) → by meaning.
- C10. A level word on a place ("a quiet room", "a loud bar") → bed_level of that place's bed, never FORCE. When the place gives no bed (`"unsaid"`), it sets nothing.
- C11. A trailing level word about the whole mix ("…, soft") → FORCE at that level on every wanted named sound, and bed_level at that level when a bed is said; no `null` beside them.
- C12. Distance said of a bed ("a far-away thunderstorm"): write the bed, plus an alt that adds the bed's event role (`BED_EVENT`: storm → `thunder`, ocean and harbor → `wave_crash`, fire and campfire → `fire_crackle`, wind → `wind_gust`, traffic → `car_pass`, rain → `rain_on_roof`) at distance far with the bare-plural count of its kind (hit `[2, 4]`, continuous `[1, 1]`). A bed not in `BED_EVENT`: nothing, tag `rule_gap`.
- C13. Relative places ("two rooms away", "through a closed window", "in the walls", "another room", "next door") → space `next_room`; "muffled" with them sets only the place. "upstairs", "downstairs" in a house with the listener's place unsaid → `["next_room", "living_room"]`.
- C14. Two beds said → both in `bed`.
- C15. "on a beach", "at the shore" are places (bed, space), never ON.

**D. Material, object, surface.**
- D1. A material said once for a thing that makes several sounds → MAT (and SIZE) on every event of that thing, no `null`. A material only implied is not written.
- D2. A surface said once → ON on every event landing on it in the same clause; events in a later clause take `[surface, null]`.
- D3. A material on the wearer or carrier is copied only when that thing is the sounding object of an `act` or of a role named after it. A material on footwear ("leather shoes", "rubber boots") sets nothing on footsteps; ON keeps the ground.
- D4. A surface named by a thing whose material is obvious but unsaid (a car roof, a faucet) → ON `[that material, null]`.
- D5. A material on a role named after its own object is written; when it is that object's own material (`ROLE_OWN_MATERIAL`: a wooden door slamming → `door_slam` MAT wood) the scorer treats it as the bare role. Another material ("a metal door slams") must match.
- D6. A role that contains its surface (a match struck on its box) → no ON.
- D7. A container as the landing place ("tossed in a bin") → obj the thrown thing; ON the container's material only when said.
- D8. A thing set down on a table → no ON unless the table's material is said. "marble counter", "marble floor" → ON stone.
- D9. Tool-in-vessel actions (stir, whisk, a spoon in a cup) → obj the vessel when said, else the tool, else none; the tool is never ON.
- D10. A sub-object not in `OBJECTS` (a deadbolt, a pen, a shutter) → the nearest object whose sound matches, else no obj. MAT only when said, or when the thing has one obvious material: the one a person names without a second choice (a screw → metal; a shutter → none). lino → plastic; a blackboard → no MAT.
- D11. A key turning in a lock → act lock, no obj unless a door is said; "the lock clunks shut" → that one lock event.
- D12. A role's object named loosely (a phone keyboard, a ping-pong ball) → the role when a listener would hear the role's sound, else act.

**E. Levels and modifiers.**
- E1. A negated level word ("not too loud", "not shrill") → `[opposite plain level, null]` in the same column: "not too loud" → FORCE `["low", null]`; "not shrill" → PITCH `["low", null]`.
- E2. "firm", "firmly", "solid" → FORCE high. "thin" → SIZE low, "thick" → SIZE high, on thing nouns.
- E3. Doubled words ("fast fast") → the v-level.
- E4. "fast" on a single hit → shorter duration, no RATE.
- E5. "shiny", "magic", "sparkle", "twinkle", "shimmer" have no field and no role. A magic sparkle or twinkle → `unknown` kind other, no alt, unless the words name a listed role's sound ("a magic chime" → `bell`; "a shimmering swell" → `swell`).
- E6. "-y" material adjectives (glassy, woody) → MAT by position.
- E7. A size word on the agent ("a giant monster stomping", "a tiny robot walking") → SIZE on its footsteps ("tiny" → vlow).
- E8. A level field that changes over time ("speeding up", "higher and higher") and a pan sweep set nothing. A movement toward or away → motion approach or recede, no distance; "rolling away to the right" → recede plus pan right.
- E9. A fade said of one event sound ("the rumble fades", "dies away", "gets louder", "swelling") → that event's motion `fade_out` or `fade_in`. Said of a bed or the whole piece → nothing. With a movement word ("fades as it drives off") → approach or recede.
- E10. Rain "light at first then heavy" → no bed_level.
- E11. A hedge with no level word ("shaking a little") → the plain low level of the verb's column.
- E12. "almost silent" → FORCE vlow (bed_level vlow on a bed).
- E13. "close mic", "close-miked" → distance near.
- E14. An adjective after a sound noun or after a comma is read as if before the noun it describes: a size word → SIZE (S1), another level word → FORCE; at the very end of the prompt, C11.
- E15. "far, then closer, then right over" → one event, motion approach; three events only when three sounds are separated in time.
- E16. "slowly", "slow" on a moving continuous source → RATE `["low", null]`.
- E17. "medium", "moderately" are hedges (`HEDGES`): plain level ("medium loud" → FORCE high).
- E18. "hard" or "soft" directly before a surface noun ("a hard floor", "soft grass") describe the surface: no FORCE; ON only when a material is said or the noun is one ("soft carpet" → ON carpet).
- S1. A `SIZE_WORDS` word on a sound noun or a role with no thing noun said, before or after it ("a big boom", "a tiny ping", "ding, small and cute") → SIZE. "heavy" and "light" on a sound stay FORCE.
- M1. A `MOOD_WORDS` word that is not a TONE value, on one sound noun ("a sparkly whoosh") → mood.

**F. Sequence.**
- F1. Sequence words: then, after, followed by, first, finally, ending with, at the end, just before, before, later, and timestamps. "while", "and", "as", "with" never order.
- F2. "X, Y, then Z" → X < Z and Y < Z, not X against Y.
- F3. An unknown sound may be in `order`.

**G. Roles, acts, unknown kinds.**
- G1. A bump or bare thud with no object → act hit; `impact` instead in a cinematic prompt (trailer, cinematic, epic, a boom). No alt. "slammed into a table" → act hit, FORCE high.
- G2. A verb missing from the action table (pick up, throw, scatter, spill) → the nearest action whose sound matches, else `unknown` other. clunk, clang, clack on a thing → act hit with the material said.
- G3. A verb whose table sense is not its sound ("wood settling") → the sound decides.
- G4. A part of a role's sound that is a different sound, described separately ("a chest opening, hinges creak") → its own event, plus an alt that drops it (B15 for parts of one role's own sound).
- G5. One event given both as a sound name and an action ("drop a sword … clang") → the act is the label, the named role the alt.
- G6. Game and interface cues: success, correct answer, achievement, level-up chime → `bell`; select, confirm, menu hover, pickup blip → `ui_pop`; error buzz, wrong-answer buzzer → `["glitch", "electric_buzz"]`; a cue named by an object or role ("coin pickup") → that role (`coin_drop`). Never `unknown` when one fits.
- G7. A role named after its sound with no object said ("chopping") → the role, no act alt.
- G8. "X crackling" for fire → `fire_crackle`, plus an alt with a fire or campfire bed.
- G9. Similes → the base sound only; a literal alt only when the simile names a sound ORB makes and the base sound is unknown.
- G10. Trigger clauses ("when the button is tapped") → no event.
- G11. "thudding shut" → act close; "slam" → `door_slam`.
- G12. An animal doing a non-vocal action (a cat knocking a cup off) → the action's sound only.
- G13. Imaginary creatures → `unknown` animal; a ghost → `unknown` other; a nearest-role alt only for the sound the prompt names.
- G14. "tv" → `unknown` voice when it speaks, music when music is said, else machine.
- G15. A grandfather clock chime or a clock striking → `["church_bell", "bell"]`. A train or steam whistle → `unknown` machine (`whistle_blow` is the blown sport whistle).
- G16. A horse and carriage → `hooves` and `unknown` machine; act roll, obj wheel, only when wheels are named.
- G17. "a car pulling up" → `engine`, motion approach (not `car_pass`); "on gravel" → ON gravel.
- G18. An aircraft "overhead" with no motion verb → no motion; "flying overhead", "passes overhead" → `["pass_lr", "pass_rl"]`.

**N. Other.**
- N1. ON only when the prompt says the surface the sound lands on, moves over or is struck against ("waves on rocks" → `wave_crash` ON stone). Any role may take ON by this test; a place is never ON.
- N2. A playback wish or a use clause ("loud enough for a small speaker", "for a phone notification") sets nothing, with no `rule_gap`.
- N3. Bound durations: "under N", "less than N", "no longer than N", "N max", "at most N" → `[0, N]`; "at least N", "N or more", "over N" → `[N, null]`; "between A and B" → `[A, B]`; "N seconds", "about N" → the number N.

**L. Long scenes (12 to 16 or more sounds).**
- L1. One wanted sound per distinct source the prompt says, each counted by section 9 and B. Sounds a scene only implies are not written, not even in `optional`.
- L2. `optional` holds only sounds said as a possibility ("maybe a dog"), B11 sounds that are not wanted, and over-limit sounds (L3).
- L3. More than 16 distinct sounds said: the first 16 in prompt order are `sounds`; each further named sound goes to `optional` as its role name; each further unknown sound is folded into a kept unknown sound of the same kind (its hi + 1), or left out when none of its kind is kept. Tag `over_limit`.
- L4. Lower bounds adding up to more than 16: lower the largest lower bound first, one at a time, never below 1, until they add up to 16; upper bounds stay. Tag `over_limit`.
- L5. `order` over many sounds: group the sounds by the sequence words and write the pairs between neighbouring groups only (every sound of group k before every sound of group k + 1). Sounds said with "while", "and", "as", "in the background" are in no pair.
- L6. A sound said as the background ("traffic in the background", "rain outside") is the bed, not an event. Two beds said → both (C14).
- L7. Duration only when said (N3). The scene's place gives one space for the whole row.

**W. Waiting lists.** Until a role, bed or word exists, label by G6, D10 or `unknown`; never invent a name. Roles: generic UI beep, robot beep, car lock beep, elevator ding, phone notification ding, level-up chime, menu hover, wrong-answer buzzer, magic sparkle, singing bowl, lightning strike, cannon, balloon pop, rubber stamp, rubbery stretch, windscreen wipers, candle blown out, rumble, clunk, clack, flame whoosh, stapler, spike trap, typewriter, carriage wheels, falling snow, ropes creaking, gravel under tyres, fizzing into a glass, waterfall, lake water lapping, wind chimes, train or steam whistle, grandfather clock chime. Beds: market, bar or cafe crowd, swamp, waterfall, lake shore. Words: deadbolt, pen, shoe, rope, shutter (objects); lino, slate (materials); pick up, throw, scatter, spill (actions); shiny, magic (mood). Outer space: space `["none"]`, tag `rule_gap`.
