# Blind v2 label audit (second labeller)

Audit of `data/freetext_blind_v2.jsonl` (200 prompts, sha256 `627878a5…51c5c2`, untouched).
The first labeller wrote both the prompts and the labels. This is an independent second pass.

- Per-row result: `data/freetext_blind_v2.audit.jsonl` (200 rows: index, prompt, my blind label, verdict, class, note)
- Proposed corrections: `data/freetext_blind_v2.fixes.jsonl` (27 rows, same schema as the set, matched by `prompt`)

## Method

1. I labelled all 200 prompts by reading them (roles with count ranges, accepted substitutes, tolerated
   extras, textures, intensity, duration) before opening any existing label. The scratch file was frozen
   and hashed before the comparison.
2. I then compared the two label sets in both directions with a re-implementation of
   `scripts/eval_freetext.py::_score_one` applied to labels instead of planner output.
3. Every difference was read and put in a class.

The planner was not run and no model output was read. The numbers below say how well two labellers
agree, not how the planner behaves.

## Agreement

"Forward" takes my first-choice answer for each prompt (required roles at my count, my first texture,
my intensity and duration) and scores it against the existing label. "Backward" does the reverse.

| Field | Forward (my answer on their label) | Backward (their answer on my label) |
|---|---|---|
| required roles present | 200 / 200 | 194 / 200 |
| roles with counts | 200 / 200 | 193 / 200 |
| extras | 200 / 200 | 200 / 200 |
| texture | 200 / 200 | 199 / 200 |
| intensity | 199 / 200 | 199 / 200 |
| duration | 200 / 200 | 200 / 200 |
| all | **199 / 200 (99.5 %)** | 191 / 200 (95.5 %) |

Exact-match view, which is stricter than what the scorer needs:

| | identical |
|---|---|
| set of required roles | 185 / 200 |
| count ranges, on rows with the same role set | 129 / 185 |
| first-choice texture | 175 / 200 |
| full texture list | 118 / 200 |
| intensity | 199 / 200 (17 rows carry one) |
| duration | 200 / 200 (13 rows carry one) |

Reading: the target of every label is right. Where the two labellers differ it is about how wide the
tolerance is, and the backward failures are mostly rows where my label was the stricter one.

## Classes

A row can carry more than one class.

| Class | Rows | Meaning |
|---|---|---|
| a | 0 | existing label wrong |
| b | 27 | prompt has another fair reading the label rejects: needs `accept`, `alt`, a wider list or count |
| c | 36 | my label was wrong or needlessly loose on reflection; existing label stands |
| d | 22 | the 120-role vocabulary cannot say part of the prompt |
| e | 18 | a vocal or music sound is in the prompt |

Verdicts: 137 agree outright, 36 keep the existing label after a difference, 27 propose a fix.

### Class d: vocabulary gaps (22 rows)

In every case the existing label already picks the closest role or expects nothing, which is right.
No fix needed in the labels; these are things the vocabulary itself is missing.

| Missing | Rows | What the label uses |
|---|---|---|
| generic beep / buzzer / warning tone | 67, 154, 155 | glitch, bell, clock_alarm via `any_of` or `accept` |
| electrical buzz (bulb) | 179 | nothing |
| key in a lock | 36 | click, optional |
| plain door close (not a slam) | 50 | door_slam |
| box / parcel thump | 47 | impact |
| gas ignition whump | 110 | optional whoosh / impact / fire_crackle |
| rain on canvas | 104 | rain bed |
| vehicle interiors (train, plane cabin, ship engine room, tractor) | 108, 173, 181, 191 | train, airplane, engine |
| keys jingling | 138 | coins_jingle |
| ball on a rim, ice axe on rock | 52, 56 | metal_clang |
| power-down | 158 | sub_drop / glitch / noise_sweep |
| pitch direction ("going up in pitch") | 23 | not expressible in a Spec |
| event-shaped rain ("then heavy rain") | 149 | rain bed only |
| confetti pop, hob knob, screen shake | 62, 111, 163 | ui_pop, click, impact |

### Class e: vocal or music mentions (18 rows)

Rows 166 to 178 name a dog, humming, talking, a violin, kids, wolves, a guitar, cows, a baby, sheep,
a harmonica, chanting and muzak. No label expects a sound for any of them. Row 154 ("three, two, one,
go") is covered for both readings.

One thing to decide: rows 42, 60, 69 and 103 list `bird_chirp` (and `frog` on 103) as tolerated
extras. Nothing expects them, but a planner that adds birdsong is not penalised. If animal calls are
banned at release, remove them from `optional` so the set penalises them.

## Proposed fixes (27 rows)

All are loosenings. Each fix row still passes the existing label's own answer.

| Rows | Problem | Fix |
|---|---|---|
| 44, 79, 114 | A sound the prompt describes as surrounding ("crickets all around", "waves folding onto the sand", "the crickets take over") is demanded as an event in every labelling, though the matching bed (night, ocean) is the same sound | add an `alt` with the bed and the event optional |
| 175 | "a windy hillside" accepts only the wind bed | add an `alt` with wind_gust events over no bed |
| 36, 39, 40, 43, 57, 76 | A surface-specific footsteps role is required and generic `footsteps` fails the row. Rows 168 and 196 accept the reverse direction, so the set is inconsistent | accept `footsteps` |
| 32, 33, 87 | Counted wind gusts or waves must sit on the wind / ocean bed; the events alone are what was asked | add `none` to texture |
| 97, 101 | Indoor machine and kitchen rows without `none`; rows 38, 41, 59, 145, 169 allow it | add `none` |
| 3, 6, 58, 115 | Gunfire with no place named; `drone` is allowed on row 88 for the same sound | add `drone` |
| 10 | "banged shut" for cupboards; car_door accepts door_slam on 8, 39, 116 | accept `door_slam` |
| 160 | "menu hover tick" | accept `mouse_click` for click |
| 117 | "a sweep upwards"; row 165 accepts whoosh for a sweep | add `whoosh` to `any_of` and optional |
| 55, 194 | "a few whacks", "rings and rings" capped at two events | widen to 1-4 |
| 23 | pitch direction cannot be said; a riser under the chimes is a fair attempt | `riser` optional |
| 149 | "then heavy rain" as an event | rain_on_window / rain_on_umbrella optional (as on 104, 109) |
| 172 | "passers-by" | `footsteps` optional |

## Where I was wrong (class c, 36 rows)

Kept for the record because it shows the direction of the disagreement. In most of the 36 I had
allowed something extra (an extra role, an extra bed, no bed in a named place, a wider count) that the
prompt does not ask for. In three rows I had required something the existing label rightly leaves
optional (40 saloon door, 53 shutter bang, 102 car horn). Row 32: I read "strong bursts" as loud; the lexicon
treats "a strong gust" as a plain wind_gust phrase, so intensity stays unscored.

## Duplicates

Against `freetext_eval.jsonl` (209), `freetext_blind.jsonl` (40) and `feedback_eval.jsonl` (7): no
prompt is repeated or closely paraphrased. The nearest pair scores 0.57 on token overlap ("a baby
giggling while the bath water runs" vs "baby crying while the phone rings"), which is a shared
template, not a duplicate. 49 of the 192 rows with a required role share their role set with a row in
an older set; all 49 are single-role rows. No multi-role combination is reused.

Inside the set, these pairs test the same thing twice:

| Rows | Prompts |
|---|---|
| 0, 151 | "three knocks on a hollow wooden door" / "three nocks on the dor" |
| 1, 141 | "the doorbell goes twice, nobody answers" / "dorbell ringing twise" |
| 29, 189 | "two strikes back to back at the bowling lanes" / "4-second strike at the bowling lane" |
| 134, 183 | "hot water thundering into an empty tub" / "ten-second clip of a tub being filled" |
| 120, 142 (and 80) | helicopter over rooftops / over the city / beyond the hills |
| 126, 146 | longboard down the street / skateboard on concrete |
| 16, 83 | distant explosions |
| 92, 182 | rain against a window |

The typo pairs (0/151, 1/141) are useful as a matched pair but should be reported as such, not as
two independent rows.

## Tag and role balance

| Tag | Rows | Fix proposed | Class d | Class e |
|---|---|---|---|---|
| sequence | 59 | 15 | 9 | 4 |
| counts | 45 | 8 | 2 | 1 |
| mixed_long | 44 | 10 | 7 | 3 |
| ui_game | 26 | 3 | 7 | 1 |
| synonyms | 24 | 2 | 1 | 0 |
| modifiers | 18 | 1 | 0 | 0 |
| scene | 14 | 2 | 3 | 1 |
| unsupported_mention | 14 | 2 | 2 | 13 |
| duration | 13 | 0 | 2 | 0 |
| typos | 12 | 1 | 1 | 0 |
| plain | 4 | 1 | 0 | 0 |
| word_order | 4 | 0 | 0 | 0 |

- `plain` and `word_order` have 4 rows each, the floor the test allows. One row is 25 points; their
  per-tag accuracy is not readable.
- The set is hard by construction: 64 of 200 rows carry `sequence` or `mixed_long`, 64 rows need three
  or more events, 34 rows need an exact count of two or more.
- Fixes cluster in `sequence` (15 of 59) and `mixed_long` (10 of 44): the longer the prompt, the more
  fair readings a single label rejects.
- 17 roles are required exactly once (arrow_hit, basketball_bounce, bow_shot, cabinet_close,
  clock_alarm, drill, dripping_tap, hammer_nail, mouse_click, noise_sweep, phone_ring,
  plastic_bag_rustle, punch, siren, sub_drop, tape_pull, velcro_rip); `bell` is required 8 times.
- 23 rows exclude a dry render (`none` not in the texture list) and 13 allow only `none`.
- 140 rows have an empty `optional` list, so on those rows any role beyond the required ones fails
  the row.

## How much of the 34 % is the labels

Not measured: the planner was not run. Bounds from the labels alone:

- No label points at the wrong sound (class a = 0), so no row is unpassable.
- The proposed fixes touch 27 rows. If the planner failed all 27 only for the reason fixed, the score
  would rise by 13.5 points. That is the ceiling.
- A fix only converts a row when the planner chose exactly the alternative reading and got every other
  field right. These rows are harder than average (20 of the 27 are counts, sequence or mixed_long),
  and the planner passes about one row in three overall. A conversion rate of 10 to 30 % gives 3 to 8
  rows.

Estimate: label strictness depresses the score by roughly **1.5 to 4 points** (34 % would read 35 to
38 %), with 13.5 points as the hard ceiling. The remaining ~60 points of failure are not explained by
the labels.

To replace the estimate with a number, re-score the existing planner output against the set with the
27 fix rows substituted. No new planner run is needed.

## Recommendations for the scorer

1. Report `present`, `counts`, `extras`, `texture` as separate headline numbers next to `all`. `all`
   is an AND of five checks and hides which one fails.
2. Report `extras` failures by the offending role. With 140 empty `optional` lists, one plausible
   added role fails a row; a table of the most common unlisted roles shows at once whether this is
   planner noise or label tightness.
3. Make family equivalences a scorer rule instead of per-row `accept`: generic `footsteps` for any
   `footsteps_*`, `door_slam` for `car_door` / `cabinet_close`, `click` / `mouse_click`. The set
   applies these on some rows and not others.
4. Make bed-or-event equivalence a rule: rain, fire, ocean / wave_crash, night / crickets, wind /
   wind_gust. Today each row needs a hand-written `alt`, and three rows lacked one.
5. Accept `none` for texture whenever the required events already carry the scene, or score texture
   as a separate soft field outside `all`.
6. For uncounted plurals ("a few", "rings and rings") allow up to 4; keep exact counts only on rows
   tagged `counts` with a number in the prompt.
7. Report matched pairs (typo vs clean prompt) as pairs.
8. Decide whether tolerated animal calls stay in `optional` (rows 42, 60, 69, 103).
