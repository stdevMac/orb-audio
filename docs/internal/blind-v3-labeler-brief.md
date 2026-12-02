# Blind v3: brief for a labeler

*For the orchestrator: give each labeler exactly four files: this one, `docs/internal/LABELLING.md`, `docs/internal/LABEL-SCHEMA.md` and `label-tables.json` (every closed list, including `MOOD_WORDS`, the place words `read_space` reads and the section 16 lists `ROLE_KIND`, `ACTION_KIND`, `SIZE_WORDS`, `FORCE_WORDS`, `ONE_SHOT_VERBS`, `REPEAT_VERBS`, `HEDGES`, `BED_EVENT`, `ROLE_OWN_MATERIAL`; build it on orb10 with `python scripts/check_labels.py --tables label-tables.json`). Also give one batch of prompts: rows `{id, persona, writer, text}`, one persona per batch, at most 50 rows. Two labelers label every prompt independently; they never see each other's labels, any planner output, or any rendered audio. A third labeler settles the rows that differ. A labeler runs no code. The orchestrator runs `check_labels.py` on orb10 and sends back the `file:line: defect` lines for the labeler to fix.*

---

You turn each prompt into a label: what a correct plan for this prompt must contain. The label is the answer key the system is graded against, so it must say **what the prompt asks for**, nothing more and nothing less.

## What to do

1. For each input row, write one JSON line in schema v3 (`LABEL-SCHEMA.md`), in the same order: `"schema": 3`, `"id"` copied, `"prompt"` = the row's `text` copied exactly, `"tags": ["blind", "blind_v3", "persona:<persona>"]`. Do not copy `writer`.
2. Decide every sound by `LABELLING.md`, in its order: nothing → `unknown` with a kind → a named role → `act` → `unknown` other. Every closed value must come from the lists.
3. **A field is set only when the prompt's words say it.** Unmentioned fields mean "must be absent". When the wording honestly allows two readings, list both values (a field accepts a list; `null` in it accepts "absent"), or write an `alt` for a whole other reading. Do not widen a label for any other reason.
4. Counts are ranges from `LABELLING.md` sections 9 and 16 B; continuous sounds (`ROLE_KIND`) are one event.
5. Bed: the said bed, or `"unsaid"` when no bed or place word is said. `bed_level` only with a level word. `space` only when a place is said: one of the 15, or the nearest one for another place, both where two fit equally ("in a garage" → `["hall", "tunnel"]`), `["none"]` plus the tag `rule_gap` where none is near. `order` only with explicit sequence words. `distance` and `pan` per sound only when said.
6. Read `LABELLING.md` section 15 before you start; it settles the commonest doubts (all examples invented):
   - a role's own object is the noun in its name: "a cabinet door shuts" → act close, obj cabinet; a door that slams → `door_slam`, one that only closes → act close, obj door;
   - an adjective right before a thing noun is SIZE ("a heavy box dropped" → SIZE high); before a sound noun or on the verb it is FORCE ("a heavy thud"), except that a size word on a sound noun is SIZE (16 S1);
   - strengtheners (very, really, super, ...) give the v-level, hedges (kinda, a bit, medium, ...) the plain level; any other intensifier: plain level and tag `rule_gap`;
   - "warm" and "dark" are never TONE, only mood;
   - a soft or loud word is a FORCE value on that sound, nothing else, except on a place (bed_level, 16 C10) and hard or soft before a surface noun (the surface, 16 E18).
7. Then read `LABELLING.md` section 16 in full: it rules every case earlier labelers disagreed on, and replaces the interim rules of the first kit. The ones that come up most (all examples invented):
   - **alts (A1, A2):** an alt only when the prompt's own words read two ways and the second reading changes a check; never for safety. An alt that gives `sounds` restates `order` when the base has one (`[]` for none);
   - **counts (B1, B4, B7, B14):** look up the role's kind in `ROLE_KIND` (an act: `ACTION_KIND`). Continuous kind → one event. An uncounted gerund on a hit-kind sound: `ONE_SHOT_VERBS` → `[1, 1]`, `REPEAT_VERBS` → `[2, 4]`, else `[1, 4]` + `rule_gap`. An unknown call ("a dog barking") → `[1, 4]`. Never widen a count for safety;
   - **beds (C2, C4, C10, C12):** a said bed or place wins even when every sound is unknown; a place with no bed of its own → the nearest gloss that passes the listener test, else `"unsaid"`; one bed, not a list of guesses; a level word on a place is its bed_level; a far-away bed gets an alt with its `BED_EVENT` role at distance far;
   - **size and level words (E1, S1, E18, C11):** "a big boom", "ding, small and cute" → SIZE; "not too loud" → FORCE `["low", null]`; a trailing "…, soft" → FORCE low on every named sound and bed_level low on a said bed;
   - **change over time (E8, E9):** a level that changes sets nothing; a fade or a swell of one event is its motion `fade_out` / `fade_in`; a fade of a bed or the whole piece sets nothing. No `rule_gap` for these;
   - **unknown and cues (B7, E5, G6, G15):** a magic sparkle → `unknown` other, no alt; success chime → `bell`, select/confirm → `ui_pop`, error buzz → `["glitch", "electric_buzz"]`; a train whistle → `unknown` machine;
   - **mood:** only a word in `MOOD_WORDS`; a setting alone ("a haunted mill") is a bed, not a mood, unless its word is listed;
   - **order (F1, F2, L5):** only the section 16 F1 sequence words; "while" and "and" never order; in a long scene, only the pairs between neighbouring groups;
   - **duration (N3):** "under 2 s" → `[0, 2]`, "at least 3 s" → `[3, null]`, "about 3 s" → `3`;
   - **long scenes (L1–L7):** one sound per distinct source said; at most 16 wanted sounds (the rest in `optional`, tag `over_limit`); lower bounds add up to at most 16; nothing a scene only implies.
8. Hand back your file; the orchestrator returns the `check_labels.py` defects; fix every one.
9. Use `note` for anything you were unsure of: which rule you used and why. Notes are read when settling; they are never scored.

Do not look at the system's output for these prompts, do not discuss labels with the other labeler, and do not edit the prompts. If `LABELLING.md` does not decide a case, follow its section 14 and say so in `note`.

## The third labeler

You get `differ.jsonl` from `scripts/adjudicate_labels.py compare`: each row has the prompt, the two labels (`a`, `b`), the classes of their disagreement and any defects. Write one settled label per row by `LABELLING.md` (it may be `a`, `b`, or neither), with a `note` naming the rule that decided it. Hand back a file of the settled rows only; `adjudicate_labels.py merge` builds the final file.

## Commands (orchestrator; on orb10 only, in the ruler tree, with the box venv)

    python scripts/check_labels.py --tables label-tables.json                    # once, for the labelers
    python scripts/check_labels.py A.jsonl B.jsonl
    python scripts/adjudicate_labels.py compare A.jsonl B.jsonl --out adj/       # report.json, agree.jsonl, differ.jsonl, classes.tsv
    python scripts/adjudicate_labels.py merge adj/agree.jsonl C.jsonl --order A.jsonl --out data/freetext_blind_v3.jsonl
    python scripts/adjudicate_labels.py classes data/freetext_blind_v3.jsonl     # vs blind-v3-plan.md
    python scripts/check_labels.py data/freetext_blind_v3.jsonl

## Disagreement classes to expect (and what each says about LABELLING.md)

`adjudicate_labels.py` sorts every difference into classes and writes their counts to `classes.tsv`. A class that keeps coming back is a finding about `LABELLING.md`, to be fixed there, not per row. The classes expected before any labelling, from writing the scorer and relabelling the old sets:

| Class | Typical cause |
|---|---|
| named role vs act | an object close to a role's own object; settled by 15.1 (the noun in the role's name), so a recurrence now means a labeler missed 15.1 or a role name is ambiguous |
| role choice | two roles that both fit a word (a class word, section 8: which member is "most typical") |
| unknown vs named | a sound at the edge of the role list (a whistle kettle vs a whistled tune; a buzzing fly vs `insects_buzz`) |
| number of sounds | one continuous sound or two separated ones (section 9 "unless the prompt separates them in time") |
| count range | vague plurals on continuous-kind roles, "a few" vs "some" vs a bare plural |
| force / size set by one only | "heavy", "light" on a thing vs on a sound (settled by position, 15.2) |
| force / pitch / tone one step apart | an intensifier in neither 15.3 list (rows tagged `rule_gap`) |
| tone vs mood | "bright" on one sound or on the whole piece ("warm" and "dark" are settled: mood only, 15.4) |
| motion / pan / distance set by one only | "in the distance" vs "faraway"; "from the left" (pan) vs "moving left" (motion) |
| bed unsaid vs said | a place word that matches a bed gloss loosely (a "porch", a "garden", a "barn") |
| space differs | which space is "nearest" for a place not among the 15 (15.6 gives examples, not a table), and whether two fit equally |
| order differs | "and" read as a sequence, or "while" read as order |
| optional differs | sounds a scene implies but does not say |
| alt differs | one labeler wrote a second reading, the other did not |
