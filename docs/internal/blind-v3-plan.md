# Blind v3: the plan for 600 prompts

For the orchestrator. Writers get `blind-v3-writer-brief.md` (common part + one persona) and a count; they never see this file. The class shares are steered only by the persona and its tasks; they are checked after labelling with `python scripts/adjudicate_labels.py classes <final.jsonl>`.

## Writers

- Each persona is written by **at least two different writers** (split the count), so no persona is one person's style. 24+ writers in all.
- A writer writes for one persona only, and has seen nothing of this project (no vocabulary, no `LABELLING.md`, no eval or training prompts, no planner output). A model used as a writer must be a fresh agent with only the brief in its context.
- Hand-back: plain text, one prompt per line. The orchestrator drops exact duplicates and empty lines and keeps the count (asks the writer for the missing ones; never writes them).

## Counts per persona and expected classes

Classes overlap (a prompt can be in several); "plain" is one sound with nothing said about it. Expected share = what the persona's tasks should produce naturally, as a share of that persona's prompts.

| # | Persona | Prompts | objects + materials | surfaces | modifiers | movement | long scene (> 8 sounds) | counts | cannot make | plain single |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | game developer | 70 | 30% | 20% | 20% | 25% | 10% | 15% | 10% | 15% |
| 2 | film editor | 55 | 30% | 15% | 25% | 20% | 15% | 10% | 10% | 10% |
| 3 | podcast maker | 45 | 10% | 5% | 30% | 10% | 15% | 5% | 15% | 20% |
| 4 | app designer | 45 | 20% | 5% | 50% | 10% | 0% | 15% | 5% | 30% |
| 5 | teacher | 45 | 30% | 10% | 10% | 5% | 5% | 10% | 30% | 35% |
| 6 | meditation maker | 40 | 5% | 10% | 45% | 15% | 5% | 0% | 5% | 15% |
| 7 | foley hobbyist | 60 | 60% | 35% | 45% | 25% | 10% | 30% | 0% | 5% |
| 8 | child | 40 | 15% | 5% | 25% | 10% | 5% | 15% | 35% | 30% |
| 9 | broken English | 45 | 20% | 10% | 20% | 10% | 5% | 15% | 15% | 30% |
| 10 | in a hurry | 50 | 10% | 5% | 10% | 5% | 10% | 10% | 10% | 55% |
| 11 | theatre sound designer | 55 | 20% | 10% | 25% | 45% | 15% | 15% | 15% | 10% |
| 12 | toy maker | 50 | 25% | 5% | 40% | 10% | 0% | 15% | 15% | 25% |
| | **all** | **600** | **24%** | **12%** | **29%** | **17%** | **8%** | **14%** | **13%** | **22%** |

(The "all" row is the count-weighted mean, rounded.)

## Acceptance of the set

- After labelling, `classes` on the final file should be within about half to twice each expected share in the "all" row. A class far below (especially surfaces, long scenes, counts) gets a top-up batch: more prompts from the persona with the highest share for it, never prompts written by anyone who has seen the vocabulary.
- Every row is tagged `blind` and `blind_v3`, plus the persona (`persona:<name>`) and the classes from `adjudicate_labels.py classes` (the orchestrator adds the class tags after adjudication, from the final labels, so `--by-tag` reports them).
- `scripts/check_labels.py` passes on the final file.
