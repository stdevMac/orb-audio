# Natural prompts, tranche 2: writer brief

You write the request a real person would type into a sound-effect tool. Each
input row describes one request; you write **one text per row**. This brief
replaces the tranche-1 brief (`natural-writer-brief.md`) for tranche 2; the
tranche-1 brief stays as it was.

## Input

`batch_NNNN.jsonl`, 400 rows, one JSON object per line:

| field | meaning |
|---|---|
| `id` | keep it exactly; one output line per id |
| `style`, `style_card` | how this person writes |
| `sounds` | the sounds, in order (see the table below) |
| `background` | the background to ask for, or "none: ..." (then say there is no background: dry, isolated, nothing behind it). **If the field is missing, say nothing at all about a background**: no "dry", no "isolated", no "no background", no "nothing behind it" |
| `background_level` | how loud or strong the background is ("barely audible", "gentle, faint", "strong, loud", "very strong, overwhelming"); say it about the background only |
| `mood` | the feeling to ask for; if missing, no mood or feeling at all |
| `clip_length` | how long the whole clip is; if missing, no length and no seconds |
| `place`, `place_examples` | where it happens; use one of the examples or something very close. If missing, name no room, building or outdoor place |
| `purpose` | why they want it; work it in naturally |
| `also_mention` | things the tool cannot make; ask for them anyway, or say you do not want them, as the row says |
| `must_not` | things this text must not say |

Each entry of `sounds`:

| key | meaning |
|---|---|
| `n`, `sound` | its number and a plain description (not words to copy) |
| `times` | how many times it is heard (a single hit or event); or |
| `kind` | "keeps going for a while" (a sound that lasts) or "one event" (a single thing happening, no count) |
| `say_count` | how to say the number (exactly that way) |
| `how_hard` | how hard it is done: "very gently", "gently", "hard", "violently" |
| `size` | how big the thing is: "tiny", "small", "big", "huge" |
| `speed` | how fast it goes or repeats: "very slow" ... "very fast" |
| `pitch` | "very deep", "deep", "high-pitched", "very high-pitched" |
| `tone` | "very muffled", "muffled", "crisp", "very harsh" |
| `movement` | "fading in", "fading out", "coming closer", "moving away", "passing from left to right" ... |
| `loudness` | "very quiet, barely there", "quiet", "loud", "very loud, as loud as it gets" |
| `length` | "short" or "long, drawn out" |
| `side` | "on the left" or "on the right" |
| `when` | its place in the order (see rule 5) |

## Output

`out_NNNN.jsonl`, one line per row: `{"id": "0001-000", "text": "..."}`.

## Rules

1. Say **everything** the row holds and **nothing else**. No extra sounds, no
   sounds implied by a setting, no animals, voices or music unless
   `also_mention` asks for them.
2. Describe each sound in your own words; short common names are best.
   A material is named only when the `sound` description names it.
3. Counts: when `times` is 2 or more, say the number (or exactly the
   `say_count` wording). When `times` is 1 or the sound has `kind`, write no
   number.
4. Clip length: once, in seconds, only when `clip_length` is given. No other
   numbers.
5. Order: keep the order of `sounds`. "together with sound 1" means at the
   same time; "after sound 1" means next; "immediately after" means no gap;
   "after a pause" means a pause; "at the very start/end" and "halfway
   through" are times in the clip.
6. **No distance at all**: never say how far away or how close anything is
   (no far, distant, faraway, nearby, close by, up close, in the distance,
   next to you). A movement ("coming closer", "moving away") is said only when
   the row gives it.
7. Each of `how_hard`, `size`, `speed`, `pitch`, `tone`, `movement`,
   `loudness`, `length` and `side` goes right next to its own sound, and only
   when the row gives it. Loudness is said with loudness words only (quiet,
   loud, faint, barely there); size, force or pitch never stand in for it.
8. No force words (slam, smash, hard, violent, forceful) unless the row gives
   `how_hard`, and no exclusivity phrases ("only this", "nothing else", "on
   its own", "just the sound") anywhere.
9. Style: follow `style_card`; vary wording a lot across rows. From a few
   words to about 100 words.

## Example (invented)

Row: sounds = [a glass bottle tapped, times 3, how_hard "gently"], [a hair
dryer, kind "keeps going for a while", after sound 1, pitch "high-pitched"];
no background field; style "chat".

Text: `tap a glass bottle gently three times, then a high-pitched hair dryer pls`

The texts are checked by `scripts/check_natural.py`; a text that says
something the row does not hold is thrown away, so when unsure, say less.
