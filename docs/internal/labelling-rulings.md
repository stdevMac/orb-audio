# Rulings on the blind v3 findings (final)

These rulings answer every finding of the blind v3 labelling (batches 01–16, 601 rows) and the orchestrator's review of the draft (`RULINGS-review.md`). They replace `labelling-rulings-draft.md`. They are law: `LABELLING.md` section 16 states them as rules, and section 16 wins over any earlier section it contradicts. All examples are invented; none comes from an evaluation file.

Each ruling gives the rule, its **reason**, and its **effect**:

- *law*: a labellers' rule only;
- *tables*: `label-tables.json` gains or changes a list;
- *scorer*: `src/orb/labelscore.py` or the checker changes;
- *read_space*: the planner's place reader changes.

A ruling marked **changed** differs from the draft; the list of changes is at the end. Where a list of values is the answer (two roles, `[low, null]`), it is because the rules give two readings that both pass; it is never "any of these" where one answer is possible.

## A. The alt test

**A1.** Write an `alt` only when the prompt's own words can be read two ways and the second reading changes a scored check. The row's `note` names the two readings (an alt itself has no `note` key). No alt for safety, for the planner's likely output, or for a word `read_space` misses (C1). One alt per prompt unless each further alt passes the same test. *Reason:* the alt class was the largest disagreement in every batch, and most of those alts were written for safety. *Effect:* law.

**A2.** An alt that replaces `sounds` must give `order` whenever the base has a non-empty `order`; `"order": []` says "this reading has no sequence". *Reason:* alt keys replace whole, so an alt without `order` inherits the base pairs, whose indices then point at the alt's own sounds (one merged row does this). *Effect:* scorer (a checker rule; done, with tests).

## B. Counts (section 9)

**B1.** A continuous-kind role (`ROLE_KIND` in `label-tables.json`) with a bare plural, a gerund or no count is one event, `[1, 1]`. That includes footsteps and "steps" (one walk is one event) and `bird_chirp` ("gulls"). A count is written only when the prompt counts, or when it separates the sound in time ("three bursts of the motor", "3 wags" of a toy's motor → `[3, 3]`). "many people running" puts the count on the walkers: one run each, so the run count takes the word's range. An `act` takes its kind from its action (`ACTION_KIND`). *Reason:* all third labelers who ruled on footsteps (06, 10, 12, 13) agree; the 15 proposal `[1, 4]` came from not knowing a role's kind, which the tables now print. *Effect:* law, plus tables (`ROLE_KIND`, `ACTION_KIND`).

**B2.** "a bunch of", "a pile of" → the "several" row `[3, 6]`. *Effect:* law.

**B3.** "now and then", "occasionally", "every now and then" on a hit-kind sound → `[2, 4]`. *Effect:* law.

**B4 (changed).** A gerund, or a verb in the present, with no count, on a hit-kind sound, by the kind of event:

- a one-shot event that ends itself → `[1, 1]`. The verbs: break, shatter, smash, crash, slam, pop, burst, explode, snap, crack (as a fracture), split, open, close, shut, drop, fall, land, splash, flush, tear, rip, strike (a match), flick (a lighter), zip, unzip, fire (one shot), set down, place;
- a repeatable hit or call → `[2, 4]`. The verbs: beep, knock, rap, tap, drip, click, clink, clap, bang, thud, thump, pound, hammer, chop, clatter, hoot, chirp, tweet, croak, ring (a bell), honk, squeak, creak;
- a continuous-kind role → B1;
- a verb in neither list whose kind the sentence does not decide → `[1, 4]`, tag `rule_gap`.

Unknown sounds follow B7, not this list. *Reason:* the three third-labeler answers (`[2, 4]`, `[1, 4]`, `[1, 1]`) were each right for one kind of verb; the review's split keeps all three where they belong. *Effect:* law, plus tables (`ONE_SHOT_VERBS`, `REPEAT_VERBS`).

**B5.** "about N", "roughly N", "around N" → N ± 1, clipped to [1, 16]. "each way" → from the low to the high reading. *Effect:* law.

**B6.** Onomatopoeia repeats ("tap tap tap"): on a hit-kind role, count the repeats; on a continuous-kind role, one event. *Effect:* law.

**B7.** An unknown sound: `[1, 1]` unless the prompt counts it. With a count word ("many voices") → `[1, hi]`, hi the top of the word's range; with a bare plural or a gerund of a call ("a dog barking", "wolves howling") → `[1, 4]`. *Reason:* the planner writes one unknown event per source more often than one per call, and the prompt does not separate the calls. *Effect:* law.

**B8.** Strokes inside one continuous action ("stirring with about eight clinks") → one event of the action, plus an alt with the stroke count on the hit sound. *Effect:* law.

**B9.** A tumble or clatter with no count ("bones tumbling down") → `[1, 8]`. *Effect:* law.

**B10.** A creak per footstep in a counted run → `[1, steps]`. *Effect:* law.

**B11.** An uncounted adjective of state ("a creaky staircase", "a creaky house") → `[1, 4]` of the sound it implies when that sound is wanted (the prompt is about it); otherwise that sound goes in `optional`. *Reason:* settles the 12–14 point "`[1, 4]` or one continuous event": a creak is hit-kind (`ACTION_KIND`), so it is never one continuous event. *Effect:* law.

**B12.** "a single deep knock three times" → the number wins: `[3, 3]`, tag `rule_gap`. *Effect:* law.

**B13.** "one wave every N seconds" with no duration → the role with the bare-plural range of its kind, tag `rule_gap`. *Effect:* law.

**B14 (new).** A plural on the object of a sound ("floorboards creaking", "ropes creaking", "windows rattle") is the bare plural of the sound: `[2, 4]` for a hit-kind sound, one event for a continuous-kind one (a rattle is continuous-kind, so "windows rattle" → act rattle, obj pane, `[1, 1]`). *Effect:* law.

**B15 (new).** Thunder "a crack then a long roll", and any wording that describes the parts of one event of one role → one event, `[1, 1]`, no `order`. *Reason:* the `thunder` role renders the crack and the roll as one event; "then" inside one source's own sound is not a sequence of sounds. *Effect:* law.

## C. Beds, places and spaces (sections 8, 10, 11, 15.6)

**C1.** A place word that is not one of the 15 spaces: label the nearest space the prompt means (15.6), even when `read_space` misses it, and report the word. Never a second, no-space reading for a missed word. *Effect:* law.

**C2.** A said bed or place wins over section 8's "bed none" when every sound is unknown ("a wolf at night" → bed `night`). Section 8's bed none is only for prompts that say no bed and no place. *Reason:* this settles the CONFLICT between third labeler 11 and third labelers 13 and 14 (who agree): a said word is never thrown away, and section 8 was written for prompts with no place. *Effect:* law.

**C3.** A time word ("at night", "at dusk") beside a bed or room tone that is already said adds no bed; alone, it gives its bed as in C2. *Effect:* law.

**C4.** A place with no bed of its own (market, parking garage, bar, elevator, swamp, outer space): the nearest gloss when one passes section 8's listener test, else `"unsaid"`. Never a list of guesses. A house or home, empty or not, has no bed of its own: `"unsaid"` (which accepts `room_cold`), space `living_room`. *Effect:* law.

**C5.** Wind in or through trees → `trees_rustle`, with an alt that has the wind bed. Wind in grass or reeds → the wind bed. Wind as weather beside another bed → both beds only when both are said. *Effect:* law.

**C6.** Rain said on a surface (a window, a tent, a tin roof, leaves) → `rain_on_window` or `rain_on_roof` with `on`; the bed stays `"unsaid"` when rain is the whole scene. "heavy rain window" → `rain_on_window` FORCE high, plus an alt with the rain bed at bed_level high that keeps the window sound. *Effect:* law.

**C7 (extended).** A place noun used as a modifier of a thing noun is not a place ("kitchen table"). "X room tone" is the room-tone bed with space X. "a quiet living room" is a place. A toy is a thing: "toy kitchen", "toy garage", "for the toy X" → no bed, no space, no bed alt. *Reason:* by A1 the words cannot honestly be read as a place a listener is in; this settles third labeler 16 (base unsaid, gloss bed in an alt) against labeler 16 A (no bed), for 16 A. *Effect:* law, and read_space (the guard).

**C8.** A setting after "like" ("like a space battle") sets nothing (G9). *Effect:* law.

**C9.** A gloss word used in another sense ("parking garage" against the workshop gloss "garage") → by meaning. *Effect:* law.

**C10 (changed).** "quiet", "loud" or another level word on a place ("a quiet room", "a loud bar") → bed_level of that place's bed, never FORCE. When the place gives no bed (bed `"unsaid"`), the level word sets nothing. *Reason:* settles the CONFLICT between third labeler 12 ("part of the room_cold gloss, sets nothing") and 14 ("the bed level"): bed_level is the only field that checks the loudness of the background, and the word is said; the review's amendment covers the case with no bed. *Effect:* law.

**C11.** A trailing level word at the end of the prompt ("…, soft") is about the whole mix: FORCE at that level on every wanted named sound, and bed_level at that level when a bed is said. No `null` beside it. *Reason:* the word is said once for everything; adding `null` would let a plan that ignores it pass. *Effect:* law.

**C12 (changed).** Distance said of a bed ("a far-away thunderstorm"): a bed has no distance. Write the bed, plus an alt that adds the bed's event role at distance far with the count of a bare plural of that role (`[2, 4]` for a hit-kind role, `[1, 1]` for a continuous-kind one). The event roles: storm → `thunder` `[2, 4]`; ocean, harbor → `wave_crash` `[2, 4]`; fire, campfire → `fire_crackle` `[1, 1]`; wind → `wind_gust` `[2, 4]`; traffic → `car_pass` `[2, 4]`; rain → `rain_on_roof` `[1, 1]` (kinds from `ROLE_KIND`). A bed not in this list: the distance sets nothing, tag `rule_gap`. *Effect:* law, plus tables (`BED_EVENT`).

**C13.** Relative places ("two rooms away", "through a closed window", "in the walls", "another room", "next door") → `next_room`; "muffled" with them sets only the place. "upstairs" or "downstairs" in a house when the prompt does not say where the listener is → `["next_room", "living_room"]` (two fit equally). *Effect:* law, and read_space.

**C14.** Two beds said ("rain" and "at night") → both in `bed`; either passes. *Effect:* law.

**C15 (new).** "on a beach", "at the shore" are places (bed and space), never ON. *Effect:* law (with N2).

## D. Material, object and surface (section 4)

**D1.** A material said once for a thing that makes several sounds: copy MAT, and SIZE, to every event of that thing, with no `null`. A material only implied is not written. *Effect:* law.

**D2.** A surface said once: ON on every event that lands on it in the same clause; events in a later clause take `[surface, null]`. *Effect:* law.

**D3 (changed).** A material on the wearer or carrier is copied only when that thing is the sounding object of an `act` or of a role named after it (a canvas backpack's zipper → no; a leather bag rustling → yes). A material on footwear ("leather shoes", "leather soles", "rubber boots") sets nothing on footsteps; ON keeps the ground. *Reason:* the footsteps roles have no object (15.1) and are named by their ground; the shoe is the walker's. This settles third labeler 15 ("leather or absent") for "absent", with the 12–14 proposal. *Effect:* law.

**D4.** A surface named by a thing whose material is obvious but unsaid (a car roof, a faucet) → that material in ON, `[m, null]`. *Effect:* law.

**D5.** A material on a role named after its own object equals the bare role when it is that object's own material: "a wooden door slams" → `door_slam` MAT wood, and a plan with a bare `door_slam` passes; a metal door still needs MAT metal. Labels write the material. The own materials are a table (`ROLE_OWN_MATERIAL` in `labelscore.py` and `label-tables.json`): the `OBJECT_MATERIAL` of the `OBJECTS` noun in the role's name, except `car_door` (metal) and `sliding_door` (none: glass or wood), plus roles whose object is not in `OBJECTS` but has one obvious material (section 4): `sword_draw`, `sword_clash`, `hammer_nail`, `shell_drop`, `bell`, `church_bell`, `bicycle_bell` → metal; and `metal_clang` → metal. *Effect:* scorer (done, with tests).

**D6.** A role that contains its surface (a match struck "on the box") → no ON. *Effect:* law.

**D7.** A container as the landing place ("tossed in a bin") → obj stays the thrown thing; ON is the container's material only when said. *Effect:* law.

**D8.** A thing set down on a table → ON unwritten unless the table's material is said. "marble counter", "marble floor" → ON stone (section 4's marble is the toy, for an object only). *Effect:* law.

**D9.** Tool-in-vessel actions (stir, whisk, a spoon in a cup): obj is the vessel when it is said, else the tool, else none; the tool is never ON. *Reason:* settles the CONFLICT with third labeler 15 (tool obj, vessel ON) for the 06–09 proposal: the sound of stirring is the vessel's (its wall rings, the liquid moves in it), ON is the surface a thing lands on or moves over, and the vessel is neither. *Effect:* law.

**D10 (extended).** A sub-object not in `OBJECTS` (a deadbolt, a pen, a shutter, shoes kicked off) → the nearest object in `OBJECTS` whose sound matches, else no obj. Its material is written only when said, or when it has one obvious material: the material a person would name without a second choice (a screw → metal; a shutter → none, since shutters are wood, metal or plastic). lino → plastic; blackboard → no MAT. *Reason:* answers third labeler 15's "typical material" test with one test. *Effect:* law.

**D11.** A key turning in a lock → act lock, no obj unless a door is said. A clunk that is the lock's own sound ("the lock clunks shut") is that one lock event. *Effect:* law.

**D12.** A role's object named loosely (a phone keyboard, a ping-pong ball as a ball) → the role when a listener would hear the role's sound, else act. *Effect:* law.

## E. Levels and modifiers (sections 6, 15.2, 15.3)

**E1 (changed).** A negated level word ("not too loud", "not shrill", "not too harsh") excludes its side and asks for nothing else: `[opposite plain level, null]` of that column ("not too loud" → FORCE `["low", null]`; "not shrill" → PITCH `["low", null]`). *Reason:* the review's amendment; it is also third labeler 16's "absent or the plain opposite". *Effect:* law.

**E2.** "firm", "firmly", "solid" → FORCE high. "thin" → SIZE low, "thick" → SIZE high, on thing nouns. The closed lists are printed in the tables. *Effect:* law, plus tables (`SIZE_WORDS`, `FORCE_WORDS`).

**E3.** Doubled words ("fast fast") → the v-level. *Effect:* law.

**E4.** "fast" on a single hit → shorter duration, no RATE. *Effect:* law.

**E5 (changed).** "shiny", "magic", "sparkle", "twinkle", "shimmer": no field and no role of their own. A magic sparkle or twinkle → `unknown` kind other, with no alt, unless the words name a sound a listed role makes ("a magic chime", "a bell twinkle" → `bell`; "a shimmering swell" → `swell`). Bed by section 8 and C2. *Reason:* settles the CONFLICT between third labeler 16 (no alt) and labeler 16 A (a bell or swell alt) by A1: "sparkle" names no listed sound, so a bell or swell would be a guess at the planner's output. *Effect:* law (W3 for the mood words).

**E6.** "-y" material adjectives (glassy, woody) → MAT by position. *Effect:* law.

**E7.** A size word on the agent ("a giant monster stomping", "a tiny robot walking") → SIZE on its footsteps, at the level of the word ("tiny" → vlow). *Effect:* law.

**E8 (changed).** A level field that changes over time ("speeding up", "builds from light to heavy", "higher and higher") sets nothing. A pan sweep sets nothing. A stated movement toward or away from the listener → motion approach or recede, no distance; "rolling away to the right" → recede plus pan right. A change of loudness is E9. *Effect:* law.

**E9 (changed).** Fades. Said of one event sound ("the rumble fades", "dies away", "fading out", "gets louder", "building slowly" of that sound) → that event's motion `fade_out` or `fade_in`, whether or not it is the only event. Said of the whole piece or of a bed → nothing. With a movement word ("fades into the distance as it drives off") → the movement (approach or recede). *Reason:* settles the CONFLICT of third labeler 15 (fade_out) with "a change over time sets nothing": `MOTIONS` has `fade_in` and `fade_out` per event and the render plays them as a 24 dB fade (`render/resolve.py` MOTION_DB); "sets nothing" was written for the level fields, which cannot change in time. The draft's "recede for a fade" is dropped: recede is a movement. *Effect:* law.

**E10.** Rain "light at first then heavy" → no bed_level. *Effect:* law.

**E11.** A hedge with no level word ("shaking a little") → the plain low level of the verb's column. *Effect:* law.

**E12.** "almost silent" → FORCE vlow, or bed_level vlow on a bed. *Effect:* law.

**E13.** "close mic", "close-miked" → distance near. *Effect:* law.

**E14 (changed).** An adjective after a sound noun or after a comma is read as if it stood before the noun it describes: a size word → SIZE (S1), another level word → FORCE; at the very end of the prompt, C11. *Effect:* law.

**E15.** "far, then closer, then right over" → one event with motion approach; three events only when three sounds are separated in time. *Effect:* law.

**E16 (new).** "slowly", "slow" on a moving continuous source (an engine driving off slowly) → RATE `["low", null]`. *Reason:* the word may be about the travel (no field) or the source (RATE); both readings are honest and RATE is the only field. Follows the review's lean over third labeler 13's RATE low alone. *Effect:* law.

**E17 (new).** "medium", "moderately", "medium-loud" are hedges (15.3): plain level ("medium loud" → FORCE high). *Effect:* law, plus tables (`HEDGES`).

**E18 (new).** "hard" and "soft" directly before a surface noun ("a hard floor", "soft carpet", "soft grass") describe the surface: no FORCE, and ON only if a material is said or the noun is one ("carpet" → ON carpet). Everywhere else hard and soft are FORCE (15.2). *Reason:* third labeler 16's proposal, agreed in the review; a surface's hardness is not the force of the sound. *Effect:* law, plus tables (a position note beside `FORCE_WORDS`).

**S1 (new; amends 15.2 and the brief's interim rule).** A size word (`SIZE_WORDS`: tiny, miniature, small, little, big, large, huge, giant, massive, enormous, and very small) on a sound noun or a role with no thing noun said, before or after it ("a big boom", "a tiny ping", "ding, small and cute") → SIZE on that sound. "heavy" and "light" on a sound stay FORCE. *Reason:* the render's SIZE control scales the sounding body of the event (`render/resolve.py` LEVEL_CONTROLS: ("event", "size") → the engine's `size`, 0.5 to 2.0), which is what "a small ding" asks for; FORCE is its loudness. One answer replaces the three accepted by third labeler 16 and the interim FORCE rule. *Effect:* law, plus tables (`SIZE_WORDS`).

**M1 (new).** A `MOOD_WORDS` word that is not a TONE value, on one sound noun ("a sparkly whoosh", "a playful pop") → mood. *Effect:* law.

## F. Sequence (section 11)

**F1.** Sequence words: then, after, followed by, first, finally, ending with, at the end, just before, before (the converse of after), later, and timestamps ("at 3 s, 5 s, 9 s"). "while", "and", "as", "with" never order. *Effect:* law.

**F2.** "X, Y, then Z": "then" orders everything before it against everything after it (X < Z, Y < Z), not X against Y. *Effect:* law.

**F3.** An unknown sound may appear in `order`. *Effect:* law.

## G. Roles, acts and unknown kinds (sections 2, 3, 5, 8)

**G1 (changed).** A bump or a bare thud with no object → act hit; `impact` instead when the prompt is cinematic (trailer, cinematic, epic, a boom). No alt. "slammed into a table" → act hit, FORCE high. *Reason:* A1: the context words decide the reading, so an alt is not needed; settles "bump: act hit or impact". *Effect:* law.

**G2.** Verbs missing from the action table (pick up, throw, scatter, scurry, spill) → the nearest action whose sound matches, else `unknown` other. clunk, clang and clack on a thing → act hit with the material said. *Effect:* law (W3).

**G3.** A verb whose table sense is not its sound ("wood settling") → the sound decides. *Effect:* law.

**G4 (clarified).** A part of a role's sound that is a different sound, described separately ("a chest opening, hinges creak") → its own event, plus an alt that drops it. Parts of the same role's own sound are one event (B15). *Effect:* law.

**G5.** One event given by both a sound name and an action ("drop a sword … clang") → the act is the label, the named role the alt. *Effect:* law.

**G6 (changed).** Game and interface cue names, by the listener test:

| Cue | Role |
|---|---|
| success, correct answer, achievement, level-up chime | `bell` |
| select, confirm, menu hover, pickup blip | `ui_pop` |
| error buzz, wrong-answer buzzer | `["glitch", "electric_buzz"]` (both pass: a digital fault and a buzz) |
| a cue named by an object or role ("coin pickup") | that role (`coin_drop`) |

Never `unknown` when one fits. *Reason:* the table answers "success sound: unknown or bell" with one answer each. *Effect:* law (W1).

**G7.** A role named after its sound with no object said ("chopping") → the role, no act alt. *Effect:* law.

**G8.** "X crackling" for fire → `fire_crackle`, with a fire or campfire bed as an alt. *Effect:* law.

**G9.** Similes ("like a drop of water on glass") → the base sound only; a literal alt only when the simile names a sound ORB makes and the base sound is unknown. *Effect:* law.

**G10.** Trigger clauses ("when the button is tapped") → no event. *Effect:* law.

**G11.** "thudding shut" → act close; "slam" gives `door_slam`. A clunk on its own → G2. *Effect:* law.

**G12.** An animal doing a non-vocal action (a cat knocking a cup off) → the action's sound only. *Effect:* law.

**G13.** Imaginary creatures → `unknown` animal; a ghost → `unknown` other; a nearest-role alt only for the sound the prompt names. *Effect:* law.

**G14.** "tv" → `unknown` voice when it speaks, music when music is said, otherwise machine. *Effect:* law.

**G15 (changed).** A grandfather clock chime or a clock striking → `["church_bell", "bell"]`. *Reason:* both pass the listener test, so the label is the list of both (two fit): the generator writes a clock tower's strike as `church_bell` (`freetext.STRIKES`), and `bell` is "a bell with no kind said" with a ring up to 8 s (`grammar.EVENT_PARAMS`). A train or steam whistle → `unknown` machine, and the sound goes to W1. *Reason:* `whistle_blow` is the blown sport whistle: its style is "shrill, trilling" and every phrase the generator writes for it is a referee's, coach's, pea or police whistle (`grammar.py`, `freetext.py`). *Effect:* law.

**G16 (new).** A horse and carriage → `hooves` for the horse and `unknown` machine for the carriage; an act (roll, obj wheel) only when the wheels are named. *Effect:* law.

**G17 (new).** "a car pulling up" → `engine` with motion approach (it arrives and stops; `car_pass` is a pass-by); "on gravel" → ON gravel (N2). *Effect:* law.

**G18 (new).** An aircraft "overhead" with no motion verb → the role with no motion; "flying overhead", "passes overhead" → `["pass_lr", "pass_rl"]` (section 7). *Reason:* principle 1.2: "overhead" says where, not that it moves. *Effect:* law.

## N. Other new points

**N1.** ON is written only when the prompt says the surface the sound lands on, moves over or is struck against ("waves on rocks" → `wave_crash` ON stone; "a pan clangs against the stove"). Any role may take ON by that test; a place is never ON (C15). *Effect:* law.

**N2.** A playback wish or a use clause ("loud enough for a small speaker", "for a phone notification") sets nothing, with no `rule_gap` (section 2.1). *Reason:* the review asked for `rule_gap` on the playback wish and the addendum says the loudness in a use clause needs none once it is law; they are the same case, and it is now law. *Effect:* law.

**N3.** Bound durations. The schema's `duration` now also holds a range `[lo, hi]`, scored as lo ≤ the plan's duration ≤ hi with no tolerance; `hi` may be `null` (no upper bound). "under N", "less than N", "no longer than N", "N max", "at most N" → `[0, N]`; "at least N", "N or more", "over N" → `[N, null]`; "between A and B" → `[A, B]`; "about N", "N seconds" → the number N (within max(0.5 s, 10%)). *Reason:* no single number can do what the review asks. With the number d, a plan passes within d ± max(0.5, 0.1 d). "under 1 sec" fits with d = 0.5, which passes 0 to 1 s exactly. "2 seconds max" does not fit: d = 1.5 passes 1.0 to 2.0 s and fails a 0.5 s sound the prompt allows, and any smaller d also passes values above nothing but fails more of the allowed ones. Third labeler 16's "bound minus 0.5" and labeler 16 A's 0.5 and 1.5 both fail allowed values above N = 1. So the range form is added: it is the only one by which every allowed value passes and none above the bound does. *Effect:* scorer (the range form, checked and scored; done, with tests).

## L. Long scenes: labels of 12 to 16 sounds

The top-up batches (17–19) are whole scenes with a dozen or more separate sounds. The rules for them, written before the labelers meet them:

**L1.** One wanted sound per distinct source the prompt says, each with its count by section 9 and B. Sounds of a scene that the prompt does not say are not written, not even in `optional`.

**L2.** `optional` holds only: a sound said as a possibility ("maybe a dog", "perhaps a car"), a B11 sound that is not wanted, and the over-limit sounds of L3.

**L3.** A plan holds at most 16 events (`MAX_EVENTS`). When a prompt says more than 16 distinct sounds, the first 16 in the order the prompt says them are `sounds`; every further named sound goes to `optional` as its role name; every further unknown sound is folded into a kept unknown sound of the same kind (that sound's hi + 1), or, when none of its kind is kept, left out. Tag `over_limit`.

**L4.** When the counts' lower bounds add up to more than 16, lower the largest lower bound first, one at a time, never below 1, until they add up to 16; the upper bounds stay as said. Tag `over_limit`. (This is section 9's "reduce the largest counts first", which the checker enforces: a label whose lower bounds add up to more than 16 is a defect.)

**L5.** `order` over many sounds: group the sounds by the sequence words (F1, F2) and write the pairs between neighbouring groups only (every sound of group k before every sound of group k + 1); the scorer's first-onset check makes the rest follow. A sound said with "while", "and", "as" or "in the background" is in no pair.

**L6.** Beds beside many events: one bed list by section 10 and C; a sound said as the background ("traffic in the background", "rain outside") is the bed, not an event. A scene that says two beds lists both (C14).

**L7.** Duration only when said (N3). A scene's place gives the space (15.6, C1) once for the whole row.

**Check of the format.** The checker accepts a label of 16 sounds with an order chain and optional over-limit sounds (test `test_long_scene_label`); it rejects lower bounds over 16, and it rejects an alt that replaces the sounds of an ordered base without restating `order` (A2).

## H. Format faults (already enforced)

**H1.** These stay defects: an `unknown` sound with any field but kind and count; an `optional` sound with `count`; `bed` as a bare string other than `"unsaid"`; `pan` as a list; an alt that replaces ordered sounds without `order` (A2); a duration that is neither a positive number nor `[lo, hi]` with 0 ≤ lo < hi (or hi `null`).

## W. Waiting for a new role, bed, space or vocabulary word

These stay lists; nothing here changes `src/orb/semantics.py`. Until they exist, label them by G6, D10 or `unknown`.

**W1. Roles.** UI and game cues: generic UI beep, robot beep, car lock beep, elevator ding, phone notification ding, level-up chime, menu hover, wrong-answer buzzer, magic sparkle or twinkle. Objects and events: singing bowl, lightning strike, cannon, balloon pop, rubber stamp, rubbery stretch, windscreen wipers, candle blown out, rumble, clunk, clack, flame whoosh, stapler, spike trap, typewriter, carriage wheels, falling snow, ropes creaking, gravel under tyres, fizzing into a glass, waterfall, lake water lapping, wind chimes, train or steam whistle, grandfather clock chime.

**W2. Beds.** market, bar or cafe crowd, swamp, waterfall, lake shore.

**W3. Vocabulary.** OBJECTS: deadbolt, pen, shoe, rope, shutter. MATERIALS: lino, slate. ACTIONS: pick up, throw, scatter, spill. `MOOD_WORDS`: shiny, magic.

**W4. Space.** outer space: `["none"]` with `rule_gap`.

## R. `read_space`

The pattern changes (optional article, bare place noun with the C7 guard, "on a … floor", relative places) are general and go ahead. The noun table is built from a place inventory written without the blind rows: the 15.6 examples, the bed glosses of section 10, and the generator's phrase tables (`freetext.TEXTURE_PLACES`). The blind set only measures the change. The results are in `docs/internal/read-space-results.md`.

## O. `"order": []` in an alt

Valid: it is how an alt says "this reading has no sequence" when the base has one (LABEL-SCHEMA, `alt`).

## Rulings that changed against the draft

| Ruling | Draft | Final |
|---|---|---|
| B4 | every uncounted gerund `[2, 4]` | by event kind: one-shot `[1, 1]`, repeatable `[2, 4]`, continuous one event, undecided `[1, 4]` + `rule_gap`; closed verb lists |
| B7 | count words only | adds gerunds and bare plurals of unknown calls → `[1, 4]` |
| C4 | — | adds: a house has no bed of its own |
| C7 | object modifiers only | adds: a toy place is a thing, no bed, no space, no alt |
| C10 | always bed_level | bed_level; nothing when the place gives no bed |
| C11 | FORCE and bed_level | the same, and no `null` beside them |
| C12 | an alt with thunder far | the alt's role and count from a bed-to-event table |
| C13 | relative places | adds "upstairs"/"downstairs" → `[next_room, living_room]` |
| D3 | wearer's material copied when it makes the sound | footwear material sets nothing |
| D5 | per-role own material from `OBJECT_MATERIAL` | the same, with the exceptions and additions listed (`car_door`, `sliding_door`, swords, nail, shell, bells, `metal_clang`) |
| D9 | obj the vessel | obj the vessel, else the tool; the tool is never ON |
| D10 | nearest object | adds the one-obvious-material test (a shutter has none) |
| E1 | plain low | `[opposite plain level, null]` |
| E5 | no field, `rule_gap`, a sparkle role if named | magic sparkle → `unknown` other with no alt unless a listed role's sound is named; no `rule_gap` |
| E8 | change over time sets nothing | the same for level fields; loudness changes go to E9 |
| E9 | a fade on the only event → recede | a fade on any one event → `fade_out` / `fade_in`; on the piece or a bed → nothing |
| E14 | after a comma: FORCE on a sound noun | size words → SIZE (S1), other words → FORCE |
| G1 | act hit with an `impact` alt | act hit, or `impact` in a cinematic context; no alt |
| G6 | the nearest UI role | a cue table; error buzz → `[glitch, electric_buzz]` |
| G15 | clock chime → `church_bell`; train whistle → `whistle_blow` if listed | clock chime → `[church_bell, bell]`; train or steam whistle → `unknown` machine (W1) |
| interim brief rule: size word before a sound noun → FORCE | — | SIZE (S1) |
| interim brief rule: change over time → nothing, `rule_gap` | — | E8, E9 (fades are motion; no `rule_gap`) |

New rulings: B14, B15, C15, E16, E17, E18, S1, M1, G16, G17, G18, N1, N2, N3, L1–L7.

## Section 17 addendum (2026-11-28): why, where proposals were opposite

| point | chosen | reason |
|---|---|---|
| REPEAT verb + off/on/open/shut (settler 13 vs others) | `[1, 1]` (17.1) | the particle makes a change of state; one state change is one event |
| article before a REPEAT verb (settler 09 vs settler 13) | the verb decides (17.2) | one test every labeler applies alike; the article does not count repeats |
| plural-named role, bare plural (settler 02) | `[1, 1]` (17.5) | the role's one event is already the plural sound |
| "now and then" on a continuous sound (labeler 18) | `[2, 4]` (17.10) | the words say separate returns of the sound |
| possible unknown: optional or left out (labeler 18) | optional unknown (17.29) | the scorer fails an unknown event that no sound takes |
| no-sudden-loud on the bed (settler 18 vs R2 18) | E1 on FORCE and bed_level (17.20) | the wish covers the whole scene |
| storm: wind bed (R1 15) | every bed said (17.35) | wind is said; L1 keeps every said source |
| container landed in (R2 16) | D7 for any container (17.44) | one rule for every container, as D7 is written |
| cue + simile (R1 08) | the cue (17.47) | G9: the simile adds nothing |
| whoosh, swell, noise_sweep kind (tables vs data) | hit (17.62) | each is one gesture; the data counts them |
| run roles (tables hit vs data uncounted) | continuous for 8 run roles; hit for the rest (17.62, 17.64) | a gallop or a drill run is one event; a flush or a scrape is not a run |
| rain on a tent (training readings vs C6) | `rain_on_roof` (17.63) | C6 already names tent as a roof surface; an umbrella is held, a tent is a roof |
| code vs act (data split) | role list `[R, "act"]` for blind labels; the role for training (17.66) | both render the same sound; the scorer takes either, training needs one target |
| unnamed object: `-` or nearest (data split) | `-` (17.67) | D10 maps a named thing; it does not invent one |
| `[R, act]` on a plain close; cupboard door; FORCE on slam; "shuts hard" (recheck a, data agent 2a, R1 17) | own sound word only; cupboard = cabinet; no FORCE for slam; shuts hard = act close FORCE high (17.68) | the training target (17.66) uses the role only when its word is said; the blind list must not ask for a sound the prompt never names |
| drinking glass vs glass_break (recheck b) | act break, obj cup, MAT glass (17.69) | glass_break is break pane in CODE_ACT; a cup is not a pane |
| time word in a bed alt (recheck c) | C3 holds in the alt (17.70) | the alt is the same scene read another way, not a new set of beds |
| E16 null scope, shared manner word (recheck d, settlers 13) | 17.17 unchanged; a word between two sounds applies to both (17.71) | 17.17 already limits E16 to travelling sources |
| E10 vs fade; one or two bed levels (recheck e) | E10; one plain field (17.72) | 17.19 already says one field, no null |
| singular call noun (recheck f, settler 13) | `[1, 1]`; plural, gerund, verb `[1, 4]` (17.73) | a noun said once is one sound; the verb or plural is what says repeats |
| relative place with and without a listener place (recheck g, R1 17, R1 18) | said: place + far; unsaid: next_room alone; café two spaces (17.74) | 17.33's rule and its example each cover one case; one label per case |
| bare waves with an ocean bed (recheck h, settler 13) | bed only unless counted, rate, ON or strike (17.75) | 17.54 is about the bed's gloss, whatever word gives it |
| container cases (recheck i, settler 13, R1 18) | D7 confirmed; 17.44's example fixed (17.76) | the example contradicted D7, which 17.44 says it follows |
| quiet room: unsaid vs vlow (17.22 vs 17.38) | plain room unsaid (17.77) | 17.38 is the newer, specific rule; vlow needs a bed to sit on |
| G8 scope, alt drop vs optional (recheck, data agent 2b, R1 18, R2 18) | fires only; drop = remove; fireplace alt stands (17.78) | readers split on "drops"; removal is what 17.36 and 17.37 say |
| said material on a role that owns it (17.65) | written (17.79) | the label records what is said; the scorer decides what counts |
| 17.3 strict vs loose; mapped verbs; mixed lists (settlers, R1 19) | strict, by the said verb (17.80) | one test every labeler applies alike; the gap is tagged, not guessed |
| single log settling (17.49) | B4 `[1, 4]` + rule_gap (17.81) | 17.49 was written for plural logs |
| "stopping", closer then stop (17.23) | no fade; approach kept (17.82) | 17.23 lists only "slowly stops" as a fade |
| debris scatter vs drops (17.6, B9) | scatter `[1, 8]`; read drops `[2, 4]` (17.83) | B9 already names debris |
| cue beeps: timer, robot, card reader (17.47, R1 17) | bell; unknown machine; ui_pop for interface confirms (17.84) | a beep confirming a user action is the UI cue the role is for |
| doubled sound word vs cue name (17.56 vs B6) | B6 count; cue name one (17.85) | 17.56 covers a cue word, B6 a sound word |
| far then closer (17.4 vs E15) | one event, approach (17.86) | the words describe one source moving |
| order across sentences, skipped groups, merged repeats (17.27, R1 19, R2 17, R2 18) | sequence word needed; neighbours only (17.87) | 17.27 as written; no pair the words do not say |
| deadbolt, pouch, paper, nail, trolley wheel, rubber soles (D10, D11, 17.42, R2 18, R1 19) | as listed (17.88) | each is D10 or D3 applied to a named thing |
| rusty (17.41) | nothing (17.89) | 17.41 maps to MATERIALS only |
| lake lapping (17.46) | unknown other `[1, 4]` (17.90) | no role or bed covers a lake |
| "slow" on a single hit (17.17) | duration only (17.91) | RATE needs a run |
| kitchen said of a room (17.34) | head place only (17.92) | one scene place |
| kept as labelled (recheck misc, R1 17–19, R2 17) | no change (17.93) | the labels already follow the law |
| stale and owed tags (settler 13, R1 17, R2 17) | add where owed; remove where decided (17.94) | tags must say what is still open, or the gap list is wrong |
| V2_RULES space gaps (data agent 2c, 97 phrases) | 91 stand, 6 change (17.95) | line 167 and C1 already decide the space of a place word |
| night clock time beside a said bed, outside an alt (settlers 17, 18) | C3 holds (17.96) | 17.39 maps a clock time to a time word; C3 governs every time word, as 17.70 does in an alt |
| sentence-initial "Then" after a sentence with no sequence word (R2 19) | pairs with the group before it (17.97) | the word "then" says the order; a sentence break does not cancel it |
| singular unknown gerund (R2 19) | B7 as written: calls `[1, 4]`, others `[1, 1]` (17.98) | B7 names calls only; "a robot whirring" is its own example |
| G4 alts: per part or one; combined alts (R2 19) | one G4 alt dropping all parts; no combined alts (17.99) | A1: one second reading per rule; per-part alts multiply readings the words do not offer |
| candle blown out, unknown kind (settler 17) | voice (17.100) | breath is listed under voice; one kind, not a hedge |
| far for a nearby named place vs inside the walls (settler 17) | named place far; inside own place none (17.101) | another place is away from the listener; the walls are part of the listener's place |
| compare ignoring tags vs 17.94 (orchestrator) | conform-compare and conform-merge keep tags (17.94; `adjudicate_labels.py`) | the tool must apply the law it serves |
| which named parts take G4 (settler 19) | parts the parent's sound makes; others are plain events (17.102) | G4's alt is the reading where the part is heard inside the parent; that reading needs the parent to make it |
| "then" with no new subject (settler 19) | same group and item, no pair (17.103) | 17.27 groups by subject; no new subject, no new group |
| sound noun with no role ("a tick", settler 19) | the generic role that makes it, with size (17.104) | unknown is for sounds no listed role makes |
