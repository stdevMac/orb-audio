# Label schema v3

How an evaluation label is written down. **Which** label is right for a wording is `LABELLING.md` (the law); this file is only the format, how it is scored and how it is checked. Code: `src/orb/labelscore.py`. Command: `scripts/eval_freetext.py`. Check: `scripts/check_labels.py <file>`.

Every example prompt here is invented. None comes from an evaluation file.

## A row

One JSON object per line.

| Key | Required | Value |
|---|---|---|
| `schema` | yes | `3` (a row without it is an old-schema row, scored by the old rules, unchanged) |
| `prompt` | yes | the prompt as typed |
| `tags` | yes | list of strings (`blind` puts the row in the test split) |
| `sounds` | yes | list of wanted sounds (below); may be empty (a bed-only prompt) |
| `optional` | no | sounds that may appear any number of times, or not at all; a role name is shorthand for `{"role": [name]}` |
| `bed` | yes | list of accepted beds (`"none"` = no bed), or `"unsaid"` (LABELLING section 10) |
| `bed_level` | no | accepted bed levels; `null` = absent. Unmentioned = `[null]` |
| `mood` | no | accepted moods; only when the prompt says a mood word |
| `duration` | no | when said: seconds, passing within max(0.5 s, 10%) ("about 3 s" → `3`); or a bound `[lo, hi]`, passing lo <= duration <= hi with no tolerance, `hi` `null` for no upper bound ("under 2 s", "2 s max" → `[0, 2]`; "at least 3 s" → `[3, null]`; "between 2 and 4 s" → `[2, 4]`; LABELLING 16 N3) |
| `space` | no | list of accepted spaces, one or more; only when a place is said. A place that is not one of the 15 names the nearest space, or both where two fit equally (`["hall", "tunnel"]`: either passes); no near space → `["none"]` and tag `rule_gap` (LABELLING 15.6). Unmentioned = must be `none` (reported, not in `all`) |
| `order` | no | list of `[i, j]`: sound i's first onset is before sound j's. Only with explicit sequence words (LABELLING 16 F1). Over many sounds, only the pairs between neighbouring groups (16 L5) |
| `alt` | no | list of whole other labellings: each replaces some of `sounds`, `optional`, `bed`, `bed_level`, `mood`, `duration`, `space`, `order`. A key it gives replaces the base key whole; a key it leaves out is the base's. **An alt that gives `sounds` must also give `order` when the base has a non-empty `order`** (the base pairs would index the alt's own sounds); `"order": []` says the reading has no sequence. The row's `note` names the readings; an alt has no `note` |
| `id` | no | the row's id in its prompt set (blind v3: `b3-001`...); `adjudicate_labels.py` matches two labelers' rows by it |
| `note`, `source`, `v3_note` | no | free text, never scored |

## A wanted sound

| Key | Required | Value |
|---|---|---|
| `role` | yes | list of accepted roles. `["unknown"]` alone for a sound ORB does not make |
| `count` | yes | `[lo, hi]` (LABELLING section 9) |
| `action` | with `act` | accepted actions |
| `obj` | no | accepted objects (`null` = no object) for `act` |
| `material` | no | accepted materials (`null` = none said) |
| `on`, `size`, `force`, `rate`, `pitch`, `tone`, `motion` | no | accepted values, `null` = absent. **Unmentioned = `[null]`: must be absent** |
| `kind` | with `unknown` | accepted kinds |
| `distance` | no | `"far"`, `"very_far"`, `"near"`, or metres (only with a `space`) |
| `pan` | no | `"left"` (pan <= -0.25), `"right"` (>= 0.25), `"center"` (within ±0.25) |
| `note` | no | free text |

Several roles in one sound replace the old `accept` and `any_of`: the sound is satisfied by events of any of them, and each event counts towards it.

## Examples

"three raps on a metal hatch, then a gull cries, far away by the harbour" (invented):

```json
{"schema": 3, "prompt": "...", "tags": ["count", "material", "order", "distance"],
 "sounds": [{"role": ["knock"], "material": ["metal"], "count": [3, 3]},
            {"role": ["bird_chirp"], "distance": "far", "count": [1, 1]}],
 "bed": ["harbor"], "order": [[0, 1]]}
```

"a cup drops onto tiles and a dog barks" (invented):

```json
{"schema": 3, "prompt": "...", "tags": ["act", "surface", "unknown"],
 "sounds": [{"role": ["act"], "action": ["drop"], "obj": ["cup"], "on": ["ceramic"], "count": [1, 1]},
            {"role": ["unknown"], "kind": ["animal"], "count": [1, 1]}],
 "bed": "unsaid"}
```

"a downpour" (invented): `{"schema": 3, ..., "sounds": [], "bed": ["rain"], "bed_level": ["high"]}`.

"a train goes by" (invented): `{"role": ["train"], "motion": ["pass_lr", "pass_rl"], "count": [1, 1]}`.

"a heavy box dropped, then a cabinet door shuts in a garage" (invented; LABELLING 15.1, 15.2, 15.6): sounds `[{"role": ["act"], "action": ["drop"], "obj": ["box"], "size": ["high"], "count": [1, 1]}, {"role": ["act"], "action": ["close"], "obj": ["cabinet"], "count": [1, 1]}]`, `"order": [[0, 1]]`, `"space": ["hall", "tunnel"]`.

"super quiet tapping by a warm fire" (invented; 15.3, 15.4): `{"role": ["act"], "action": ["tap"], "force": ["vlow"], "count": [2, 4]}`, bed `["fire"]`, mood `["warm"]`, no tone.

"a crackling hearth" (invented; LABELLING 17.37): sounds `[{"role": ["fire_crackle"], "count": [1, 1]}]`, bed `["fire"]`, `alt: [{"sounds": [], "bed": ["fire"]}]`.

"the cupboard door slams" (invented; LABELLING 17.66): `{"role": ["door_slam", "act"], "action": ["close"], "obj": ["door"], "count": [1, 1]}`.

"a knock, then one long creak" (invented) with a second reading of the creak as the door's: sounds `[knock, wood_creak]`, `"order": [[0, 1]]`, `alt: [{"sounds": [{"role": ["knock"], "count": [1, 1]}, {"role": ["door_open_creak"], "count": [1, 1]}], "order": [[0, 1]]}]`. Without the alt's `order` the checker reports a defect.

"a short ping, under 1 second" (invented): `"duration": [0, 1]`.

## What the checker rejects

Besides unknown keys and values outside the lists: a wanted sound without `count`; `count` on an optional sound; an `unknown` sound with any key but `kind`, `count`, `note`; counts whose lower bounds add up to more than `MAX_EVENTS` (16); `order` indices outside `sounds`; a bed level with bed `["none"]`; metres with no place; a duration that is neither a positive number nor a bound `[lo, hi]` (0 <= lo < hi) or `[lo, null]` (lo > 0); an alt that replaces `sounds` of a row with a non-empty `order` and gives no `order`. The label checker (`scripts/check_labels.py`) accepts an optional `{"role": ["unknown"], "kind": [...]}` with no count (LABELLING 17.29) and an over-limit `act` in `optional` as a full sound object with no count (17.30).

## How a row is scored

1. **Canonical address** of every event and every label role (LABELLING section 4): an act event's missing material is `OBJECT_MATERIAL[obj]`; an act address in `LEGACY_EXACT` is the legacy role; a legacy-exact role with its own material is the plain role, with another material the act address; a role named after its own object with that object's material (`labelscore.ROLE_OWN_MATERIAL`, LABELLING 16 D5: `door_slam` with wood) is the plain role, any other material stays (`door_slam` with metal). This holds for label sounds and plan events alike. An event is *eligible* for a sound when its address is one of the sound's (an `unknown` event: when its kind is accepted).
2. **Assignment.** Every eligible event counts for exactly one sound; with a choice, the assignment that satisfies the most sounds (count in range and every field accepted) wins, then the most counts in range, then the most events with accepted fields. Optional sounds take any number.
3. **Checks.** Always in `all`: `roles` (every wanted named sound's count in range), `extras` (no named event that no sound takes; an unknown event is never an extra), `texture` (the bed; `"unsaid"` accepts `none`, `room_cold` and the home beds of the wanted sounds), `bed_level`, `fields` (every assigned event's on/size/force/rate/pitch/tone/motion accepted by its sound), `unknown` (every unknown sound in range, and no unknown event left over; a label with no unknown sound fails on any unknown event). In `all` only where stated: `mood`, `duration` (a number within max(0.5 s, 10%), a bound with none), `space`, `distance`, `order`, `pan`. There is no `intensity` check on a v3 row: a soft or loud word is a `force` value and is checked once, by `fields`; a gain offset alone does not satisfy it, and a gain offset next to the right FORCE is not an error (LABELLING 15.5; gain is read only by `distance`). Reported, never in `all`: `present`, `counts`, `space` when unsaid, `resolve`.
4. **Distance.** With no place: effective offset = (gain − default) − 20·log10(distance / 1 m); far and very far pass at <= −6 dB, near between +1 and +8 dB. With a place: the target metres are `orb.spacewords.metres(space, word)`, in the Spec's space when it is one of the accepted ones, else in the label's first; an event's distance (or the space default) passes within a factor 2^0.6 (about ±50%).
5. **alt.** The base labelling and each alternative are scored; the first that passes, else the one with the most checks passing.
6. **resolve.** Per wanted named sound, how its first assigned event resolves (`orb.render.resolve.resolve_spec_report`): exact, family, nearest, none, or missing (no event). A plain legacy event counts as exact. The summary gives the share over all wanted sounds.

## Old-schema rows

Rows without `"schema": 3` keep the old keys (`roles`, `optional`, `accept`, `alt`, `any_of`, `texture`, `mood`, `intensity`, `duration`) and the old scorer verbatim; the only change is that an `unknown` event is neutral. Proof that nothing moved: planner v9 on all 8 existing label files gives byte-identical summaries and per-prompt verdicts before (226e110) and after, both when replanning and when rescoring the stored Specs (`--specs`); in git, `tests/test_labelscore.py` checks invented old rows against verdicts recorded from the 226e110 scorer.

## Commands

    python scripts/check_labels.py data/freetext_eval_v3labels.jsonl          # exit 1 on any defect
    python scripts/eval_freetext.py --data data/freetext_eval_v3labels.jsonl --planner weights/planner.pt --detail --by-tag
    python scripts/eval_freetext.py --data data/freetext_eval_v3labels.jsonl --specs earlier_out.jsonl --by-tag

## Tables the scorer reads (for the data builder: read the same ones)

From `orb.semantics`: `ACTIONS`, `OBJECTS`, `MATERIALS`, `LEVELS`, `MOTIONS`, `UNKNOWN_KINDS`, `OBJECT_MATERIAL`, `LEGACY_EXACT`, `ACT_ROLE`, `UNKNOWN_ROLE`, `NEW_ROLE_STYLE` (test only), and `ACTION_STYLE` through `grammar.event_style`. From `orb.freetext`: `HOME`, `DRY` (unsaid bed; read first, through `labelscore.home_bed`). From `orb.grammar`: `EVENT_STYLE`, `event_style`, `MOODS`, `SPACES`, `NO_SPACE`, `NO_BED`, `BED_CHOICES`, `MAX_EVENTS`. From `orb.score`: `EVENT_ROLES`, `TEXTURES`. From `orb.labelscore`: `ROLE_OWN_MATERIAL` (D5; the other section 16 lists in `labelscore.py` are for labelers only). Also `orb.spacewords.metres`, `orb.render.space.default_distance`, `orb.render.resolve.resolve_spec_report`. `orb.labelscore.NEW_ROLE_HOME` (home beds of the new roles, LABELLING section 10) is only a fallback for roles in neither `HOME` nor `DRY`; once the data package adds the new roles to `freetext.HOME` / `DRY` that is the one definition, and `tests/test_labelscore.py` fails if the two disagree on any role.
