# Evaluation

> **Note:** this is a planning document. Gates G1–G3 are the ones the shipped
> v1 is measured against; G4–G6 (reward model, DPO, critic) describe stages
> that are implemented but not used by the shipped path. See
> [RESULTS.md](../RESULTS.md) for the actual numbers.

Every gate is a number and a command. No gate is "it sounds good". Latency is not a gate; a 5-minute render is acceptable.

## Baselines

Run all four on every prompt set:

1. **Retrieval**: nearest of 10k pre-rendered scores by caption embedding. The bar. If the planner cannot beat retrieval, it is not earning its parameters.
2. **Hand-written**: a human sound designer writes the score. The ceiling of the score representation.
3. **DSP-only**: ORB without the detail model. Isolates the detail model's contribution.
4. **Stable Audio Open Small**: open-domain reference. Wins on timbre, loses on timing and editability.

## Prompt sets

| set | n | purpose |
|---|---|---|
| `agent-100` | 100 | realistic agent requests, held out |
| `film-12` | 12 | 15–60 s cuts with cue sheets |
| `roles-340` | 340 | 10 prompts × 34 roles |
| `beds-60` | 60 | 8–60 s functional music |
| `textures-40` | 40 | 8 characters × 5 |
| `adversarial-50` | 50 | ambiguous, contradictory, timing-critical |
| `detail-2000` | 2000 | paired (DSP, real) clips for the detail model |
| `human-200` | 200 | never seen by any model or tuner |

## Gates

### G0 — renderer contract (week 1)

- a hand-written 12 s score renders without error
- peak ≤ 0.99, no DC > 0.001, no click at boundaries
- event apex error < 10 ms
- deterministic: same score + seed → identical bytes
- earshot `critique` on the cue: no "major" fixes

### G1 — events (week 2)

- 95% of 340 renders pass `earshot sfx check`
- apex error p95 < 10 ms, duration error p95 < 5 ms
- pitch accuracy < 5 cents for tonal roles
- blind A/B vs earshot forge v2: ORB ≥ 40%

### G2 — music (week 2)

- 70% of 60 beds rated "usable under voice" by 3 listeners
- no masking: dialogue at −18 LUFS over the bed at −24 LUFS, STOI drop < 0.02
- key/tempo accuracy 100% (they are in the score)
- no seams at loop points

### G3 — detail model v1 (week 7, go/no-go)

Trained on whoosh and impact only, 5M params.

- blind A/B vs real designed SFX: **≥ 35%** (chance is 50%; 35% means "close, not fooling")
- earshot realness score improves by ≥ 0.15 over DSP-only
- apex error does not regress (p95 < 10 ms)
- no new artifacts: clicks, comb ring, cut tails

If this fails, the quality thesis fails. Pivot before spending the next 15 weeks.

### G4 — detail model v2 (week 10)

20M params, all roles.

- blind A/B vs real: **≥ 40%** on the 10 core roles
- 34-role earshot audit pass ≥ 95%
- no timing regression
- spectral balance within 2 dB of the reference profile in 1/3 octaves

### G5 — planner SFT (weeks 11–14)

- 95% schema validity on `agent-100` (grammar mask should make this 100%)
- 60% win vs retrieval on `agent-100`
- 80% of requested roles present
- 90% of events within 50 ms of a requested cue
- best-of-8 improves win rate by ≥ 5% over greedy

### G6 — reward model (week 15)

- held-out match AUC > 0.85
- realness AUC > 0.80
- sync head MAE < 20 ms
- rank correlation with human preference > 0.6 on 200 pairs

### G7 — DPO (week 17)

- 60% win vs SFT on `agent-100`, 3 listeners, 200 pairs
- no regression on `roles-340` (within 2%)
- KL to SFT < 0.05

### G8 — GRPO + search (week 20)

- +10% over DPO on `agent-100`
- local search adds +5% over best-of-8 alone
- no reward hacking: model-free measurements do not degrade
- human A/B confirms the gain on 100 fresh prompts

### G9 — ship (week 22)

- shipped params < 100M
- fp16 artifact < 400 MB
- no network calls at inference
- ≤5 min per 30 s cue on one GPU
- license audit: every shipped weight and sample traced to a compatible license

## Human protocol

- 3 listeners, blind, loudness-matched, randomized order.
- 200 pairs per gate, 20% repeated for consistency.
- Listeners hear the prompt and the two clips, not the model names.
- Report win rate with a 95% bootstrap interval. Do not ship on a point estimate.
- One listener is a smoke test, not evidence. The earshot README says the same; take it seriously.

## Film protocol

For each of the 12 cuts:

1. Agent gets the cut, the cue sheet, and the brief.
2. Agent produces a score, renders, runs the critic, revises up to 3 times.
3. Earshot `critique` scores the result.
4. A human rates sync, mix, and "would ship".

Metrics: earshot score, human ship rate, number of revisions, wall-clock time.

## Detail-model protocol

The detail model is evaluated as a paired transformation, not in isolation:

1. Take 500 held-out real clips.
2. Fit a score to each, render DSP-only and DSP+detail.
3. Blind A/B: real vs DSP-only, real vs DSP+detail.
4. Report both win rates and the delta. The delta is the detail model's contribution.
5. Check timing: onset, apex, tail must not move.

## What we do not measure

- FAD. Dominated by dataset statistics at this scale and rewards the wrong things.
- CLAP alone. Useful auxiliary, but it may be the thing we train against. Never the only gate.
- "Looks good in a notebook." Every gate runs from a script in `eval/`.

## Logging

Every run writes:

```
eval/runs/<date>-<stage>/
  config.json
  prompts.jsonl
  scores.jsonl
  renders/            # only for the human set
  report.md           # numbers + the exact commands
```

The report is the artifact. If a number cannot be reproduced from the report, it does not exist.

## Role quality harness

Every renderer change is measured against one harness: `scripts/eval_quality.py`.
It renders every role × seed in isolation (no texture, no bed) and scores each
clip with model-free metrics plus, optionally, three learned judges. The
metrics live in `src/orb/eval/quality.py` (pure NumPy/SciPy, no torch at import
time); the judges import torch/transformers lazily so the harness runs on a
numpy-only box with `--judges none`.

### Metrics

| metric | meaning |
|---|---|
| `ringing_frac` | fraction of energy in narrow spectral lines that persist > 300 ms (the "clanky" detector). A bell rings; a noisy role that rings is a bug. Tonal roles are flagged `tonal`. |
| `n_lines` | number of persistent spectral lines. |
| `max_prominence_db` | the most prominent line, dB above its neighbourhood (±1/3 octave ∪ ±8 bins, peak's own ±2 bins excluded), capped at 120 dB. |
| `above_6k` / `above_12k` | fraction of energy above 6 kHz / 12 kHz (fizz / brightness). |
| `rolloff_95` | frequency below which 95% of the energy lies. |
| `lufs` | BS.1770-4 integrated loudness (K-weighting + gating), per-channel mean squares summed (G=1.0 for L/R). |
| `true_peak_dbtp` | true peak, 4× oversampled, in dBTP. |
| `onset_ms` | first sample above −60 dB re peak, minus the scheduled event time, in ms. |
| `dc` | DC offset. |
| `n_clicks` | count of sample-to-sample jumps > 10× the local RMS of the derivative *and* > 1% of the clip peak. |
| `ast` | max AudioSet label probability over the role's labels (MIT AST). |
| `clap_rank` | rank of the correct role text among all role texts (1 = best; laion CLAP). |
| `esc_sim` | CLAP cosine similarity to the centroid of the matching ESC-50 class. |
| `esc_ceiling` | that ESC-50 class's own ceiling: mean leave-one-out cosine of the real clips to their class centroid. |
| `esc_ratio` | `esc_sim` / `esc_ceiling` — how close the render is to the class centroid, relative to real clips. |

### Running

```bash
# model-free only (no torch, no weights) — the fast smoke test
python scripts/eval_quality.py --roles thunder,keyboard_typing,church_bell \
    --seeds 0-1 --judges none --out /tmp/q1

# full run with the learned judges (needs torch + ESC-50-master)
python scripts/eval_quality.py --judges ast,clap,esc --esc-dir ESC-50-master \
    --jobs 6 --out runs/quality
```

`--roles` is a comma list or `all` (default); `--seeds` is a range `0-5` or a
list `0,2,4`; `--jobs` parallelises rendering. Outputs are `scorecard.json`
(per role: per-seed + mean of every metric) and `scorecard.md` (one row per
role). ESC-50 CLAP embeddings are cached in `<out>/../esc_cache.npz` (override
with `--cache`) so later runs skip re-embedding the dataset.

### Comparing two runs

```bash
python scripts/eval_quality.py --judges ast,clap,esc --esc-dir ESC-50-master \
    --out runs/quality-new --compare runs/quality-old/scorecard.json
```

`--compare` adds before → after columns to the table and a `Regressions`
section. A role regresses when: AST down > 20% relative, CLAP rank worse by
> 1, ESC similarity down > 0.03, `ringing_frac` up > 50% relative *and*
> 0.02 absolute, mean clicks rise by ≥ 1, or onset worse by > 1 ms. The command
exits non-zero if any role regressed, so it can gate CI.

### On the remote box

The judges need more RAM than a laptop: run the full `--judges ast,clap,esc`
command on the GPU box (the Mac runs `--judges none` only). The model-free
metrics are identical everywhere, so a `--judges none` run is a valid smoke
test for renderer changes; the judges add the learned-quality signal.
