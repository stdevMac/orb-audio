# Natural prompts: writer brief

You write the request a real person would type into a sound-effect tool. Each
input row describes one request; you write **one text per row**.

## Input

`batch_NNNN.jsonl`, 400 rows, one JSON object per line:

| field | meaning |
|---|---|
| `id` | keep it exactly; one output line per id |
| `style`, `style_card` | how this person writes (see below) |
| `sounds` | the sounds, in order. Each has `n`, `sound` (a plain description, not words to copy), and either `times` (how many times it is heard) or `kind` ("keeps going for a while" or "one event"). Optional: `say_count` (how to say the number), `loudness`, `length`, `side`, `when` |
| `background` | the background to ask for, or "none: ..." (then say there is no background: dry, isolated, nothing behind it). If the field is missing, say nothing about a background |
| `mood` | the feeling to ask for; if missing, give no mood or feeling at all |
| `clip_length` | how long the whole clip is; if missing, say no length and no seconds |
| `place`, `place_examples` | where it happens; use one of the examples or something very close ("in a cathedral", "in the hallway"). If missing, name no room, building or outdoor place |
| `purpose` | why they want it; work it in naturally |
| `also_mention` | things the tool cannot make; ask for them anyway, or say you do not want them, as the row says |
| `must_not` | things this text must not say |

## Output

`out_NNNN.jsonl`, one line per row: `{"id": "0001-000", "text": "..."}`.
Nothing else on the line, no extra keys, no lines without an id.

## Rules

1. Say **everything** the row holds and **nothing else**. No extra sounds, no
   sound effects implied by a setting ("a busy kitchen" brings dishes), no
   animals, voices or music unless `also_mention` asks for them.
2. Describe each sound in your own words. The `sound` text is a description
   for you, not a phrase to paste. Short common names are best ("a door
   slam", "a doorbell", "rain on the window").
3. Counts: when `times` is 2 or more, say the number naturally: "three
   knocks", "knock knock knock", "twice", "x3", "a couple of" (only when
   `say_count` asks for a vague word, and then use exactly that word). When
   `times` is 1, do not write a number ("a knock", not "one knock").
4. Clip length: when `clip_length` is given say it once, as a number of
   seconds ("10 seconds", "a ten-second clip", "10s"). No other durations
   anywhere, and no numbers except the counts and the clip length.
5. Order: keep the order of `sounds`. "together with sound 1" means at the
   same time ("while", "over", "with"); "after sound 1" means next ("then",
   "followed by"); "immediately after" means no gap ("right after"); "after a
   pause" means a pause ("a beat later", "after a pause"); "at the very
   start/end" and "halfway through" are times in the clip.
6. Loudness: "quiet", "loud", "very loud", "barely there" as given. "far away"
   and "right up close" go in the **same clause** as that sound ("a bell far
   away, then footsteps"), never on their own.
7. Style: follow `style_card`. Vary your wording a lot across rows; do not
   reuse the same sentence frame.
8. Length: at least a few words, at most about 100 words.

## Example

Row: sounds = [knocking, times 3, say_count "repeat the word"], [a door
creaking open on old hinges, after sound 1]; background "steady rainfall";
mood "on edge"; style "chat".

Text: `knock knock knock, then an old door creaks open... rain outside, make it tense pls`

The texts are checked by a program (`scripts/check_natural.py`); a text that
says something the row does not hold is thrown away, so when unsure, say less.
