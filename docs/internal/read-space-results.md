# read_space v2: the place inventory and its measurement (2026-11-27)

`src/orb/spacewords.py` reads a place and a distance out of a free-text prompt before
planning (the planner has no space token). LABELLING 16 C1 says a place that is not one of
the 15 spaces gets the nearest space (15.6) even when `read_space` misses the word, so the
labels of blind v3 now name spaces the reader could not find. This change widens the reader.

## Disclosure

Category-level counts of blind v3 were seen while the change was designed: how many rows
are labelled a space, and the counts of read / missed / over-read / wrong per space, from
an earlier run of the same measurement. No prompt, label or id of blind v3 was read or
printed, and no noun was taken from a blind row. The numbers below are therefore not a
clean held-out estimate of the reader: they are a check that the inventory moves the reader
toward the final labels without new errors.

## The inventory (no blind row)

The noun table was written from three sources only:

- the examples of LABELLING 15.6 (the nearest-space table: a warehouse or garage is a hall,
  a cafe or lab a living room, a dungeon a cave, an airplane cabin the car, ...);
- the bed glosses of LABELLING section 10 (street, city, harbour, river, forest, ...);
- the generator's phrase tables (`freetext.TEXTURE_PLACES`, `freetext.SPACE_PLACES`).

| space | nouns added (beyond the old table) |
|---|---|
| hall | garage, workshop, factory, mall, train / railway / bus station |
| living_room | lab, laboratory, cafe, café, restaurant, diner, bar, den, cabin (not "plane cabin") |
| car | airplane / plane cabin, cockpit, train carriage |
| cave | dungeon, crypt, tomb (only after a place preposition, never bare: "for a dungeon crawler" is a purpose, not a place) |
| street | city, town, intersection, junction, road, highway, bus stop |
| forest | swamp, trail, clearing |
| field | hill, mountain, cliff, rooftop, countryside, campsite, picnic, graveyard, pond, river, riverside, brook, creek, waterfall, shore, coast, seaside, pier, harbour / harbor, lighthouse, ship deck |
| next_room | "N rooms away", "in / from another room", "through a (closed) window", "in / behind the walls", "inside the wall(s)" |

Pattern changes beside the nouns:

- the article is optional ("in old warehouse"), except before a noun that is also a common
  other word (`_NEEDS_DET`: wood, mine, plain, bath, park, home, hall, room, ...), so
  "carved in wood" and "in plain sight" are not places;
- outdoor nouns also take at / by / near / beside / next to / out in ("by the harbor");
- a floor names its room ("on the bathroom floor", "gym floor", "bathroom tiles");
- one or two free words between article and noun ("in a reactor room");
- a bare indoor noun with no preposition ("hospital corridor, footsteps"), not after "like a"
  ("sounds like a cave" stays a comparison) and only for unambiguous nouns;
- the C7 guard (LABELLING 16 C7): a place noun that modifies a thing is not a place
  ("kitchen timer", "garage door", "church bell", "office chair", "cafe sign", "house music",
  "room tone"), and "toy kitchen" is a toy. The thing list is `semantics.OBJECTS` (minus
  tile, can, block, bar) plus fixtures (sink, counter, clock, lamp, ...).

## Two rule sets, and why

`read_space(text, rules="legacy")` (the default) is the old table, byte for byte.
`read_space(text, rules=V2_RULES)` is the new one, and only `api.py` (the prompt path) uses it.

Any change to the default broke the generator: `freetext.label` reads its own sentences with
`read_space`, and the legacy digest test (tests/test_freetext_modes.py) pins those labels; on
9000 legacy generator texts the new rules read 1308 differently, because the generator's
`TEXTURE_PLACES` ("by the river", "in the city") are deliberately beds there, not spaces. The
phrase checks and the natural-prompt checks rely on the same old reading. `freetext.py` may
not be edited, so the old table stays the default and the new one is opt-in. The planner has
no space token, so the split creates no train / inference mismatch: the space is set on the
Spec only by `apply_space`, after planning. With the default the 9000 generator texts read 0
differently (checked on orb10).

## Measurement on the final blind v3 set (601 rows, 164 labelled a space)

A row "agrees" when the space read is one the label (or one of its alts) accepts; `none`
counts as a space.

| measure | old | v2 |
|---|---|---|
| reads a space | 64 | 118 |
| agrees with the label | 497 (82.7 %) | 546 (90.8 %) |
| missed (reads none, label a space only) | 100 | 48 |
| over-read (reads a space, label none only) | 1 | 2 |
| wrong space (reads a space, label another) | 3 | 5 |

56 rows read differently: 51 wrong to right, 1 right to right (another accepted space),
2 right to wrong, 2 wrong to wrong. New readings by space (rows, of which the label agrees):
kitchen 9/9, living_room 11/11, hall 7/7, next_room 7/6, field 6/5, corridor 5/5, cave 4/3,
street 3/2, forest 2/2, bathroom 1/1, stairwell 1/1.

Tests: tests/test_space.py (new: `test_prompt_reader_inventory_places`, invented prompts,
positives, the C7 negatives, and the legacy default unchanged), test_freetext,
test_natural_prompts, test_freetext_modes, test_labelscore, test_api: 190 passed, 2 skipped.

## Left out on purpose

basement, bunker, outer space, station alone, a bare "deck": each maps to more than one
space by 15.6 or names no space; they stay unread and LABELLING 16 C1 sends the labeler to
the nearest space by hand. 48 labelled spaces are still missed; most are places said in a
form the rules do not try (a place as a modifier of the scene, a place implied by the sound).
