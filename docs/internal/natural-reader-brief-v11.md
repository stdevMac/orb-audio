# Natural prompts, tranche 2: reader brief

You read requests people typed into a sound-effect tool and write down what
each one asks for, using only the closed lists in `readback_codes.json`. You
do not see what the writer was given; read the text as it is. The tranche-1
reader brief (`natural-reader-brief.md`) stays as it was.

## Input

* `readback_NNNN.jsonl`: `{"id", "text"}` per line.
* `readback_codes.json`:
  * `sounds`: code -> description; the code `act` stands for an action done
    to an object;
  * `act_actions`: the actions for `act` (code -> description);
  * `act_objects`: the objects for `act`, plus `-` when no object is named;
  * `backgrounds`: code -> description, plus `none` and `not_said`;
  * `loudness`: `soft`, `loud`, `normal`.

## Output

`answers_NNNN.jsonl`, one line per id, the id always first:

```json
{"id": "0001-000",
 "sounds": [{"code": "act", "action": "tap", "object": "bottle", "count": 3, "loudness": "normal"},
            {"code": "hair_dryer", "count": 1, "loudness": "loud"}],
 "background": "not_said",
 "duration": null}
```

* `sounds`: every sound the text asks for, in order. Use a sound code when one
  fits; otherwise `act` with an `action` from `act_actions` and an `object`
  from `act_objects` (`-` when no object is named). The same sound asked for
  twice at different moments is two entries. `count` is how many times it is
  heard (1 if not said). Voices, animals, music and anything the list has no
  code for are left out, and so is anything the text says it does not want.
  Do not use `unknown`.
* `loudness`: `soft` only for loudness words (quiet, soft, faint, barely
  there); `loud` only for loud, very loud, strong in loudness; otherwise
  `normal`. Distance, size, force ("hard", "violent"), pitch and tone are
  **not** loudness.
* `background`: the background code; `none` if the text says there is no
  background (dry, isolated); `not_said` if it says nothing about one. A
  place alone ("in a cathedral") is not a background.
* `duration`: the clip length in seconds if the text gives one, else `null`.

Answer from the text only. When a sound fits two codes, pick the one whose
description is closest to the words used.
