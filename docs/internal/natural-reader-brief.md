# Natural prompts: reader brief

You read requests people typed into a sound-effect tool and write down what
each one asks for, using only the closed lists in `readback_codes.json`. You
do not see what the writer was given; read the text as it is.

## Input

* `readback_NNNN.jsonl`: `{"id", "text"}` per line.
* `readback_codes.json`: `sounds` (code -> description), `backgrounds`
  (code -> description, plus `none` and `not_said`), `loudness` (`soft`,
  `loud`, `normal`).

## Output

`answers_NNNN.jsonl`, one line per id:

```json
{"id": "0001-000",
 "sounds": [{"code": "knock", "count": 3, "loudness": "normal"},
            {"code": "door_open_creak", "count": 1, "loudness": "normal"}],
 "background": "rain",
 "duration": null}
```

* `sounds`: every sound the text asks for, in order, each with the closest
  code. The same sound asked for twice at different moments is two entries.
  `count` is how many times it is heard (1 if not said). Things the list has
  no code for (voices, animals other than those listed, music) are left out,
  and so is anything the text says it does not want.
* `loudness`: `soft` for quiet, faint, barely there or far away; `loud` for
  loud, strong or up close; otherwise `normal`.
* `background`: the background code, `none` if the text says there is no
  background (dry, isolated), `not_said` if it says nothing about one. A
  place alone ("in a cathedral") is not a background.
* `duration`: the clip length in seconds if the text gives one, else `null`.

Answer from the text only. When a sound fits two codes, pick the one whose
description is closest to the words used.
