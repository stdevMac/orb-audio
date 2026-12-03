# Model card — ORB v2

Published on the Hugging Face Hub as
[marcosmaceo/orb-planner](https://huggingface.co/marcosmaceo/orb-planner)
(Apache-2.0) and [marcosmaceo/orb-detail](https://huggingface.co/marcosmaceo/orb-detail)
(CC BY-NC-4.0). The planner's training data and held-out sets are
[marcosmaceo/orb-planner-data](https://huggingface.co/datasets/marcosmaceo/orb-planner-data).

## Artifacts

| file | params | bytes | license | what |
|---|---|---|---|---|
| `weights/planner.pt` | 15,033,216 | 61.2 MB | Apache-2.0 | caption or plain text → v2 Spec (v11 big EMA, 675 vocab) |
| `site/assets/planner/planner.q8.bin` | 15,033,216 | 15.1 MB | Apache-2.0 | row-wise int8 browser export (48/48 parity vs torch) |
| `weights/planner_v9.pt` | 5,114,880 | 20.5 MB | Apache-2.0 | previous v9 planner (468 vocab, 120 roles), kept for comparison |
| `weights/detail.pt` | 9,064,387 | 36.3 MB | CC BY-NC-4.0 | high-band detail residual, detail v6 (separate download) |

All checkpoints are plain `torch.save` dicts (`model`/`generator` + `config`), no optimizer state, no pretrained weights. `weights/manifest.json` records the SHA-256 of each file. Safetensors copies for the Hub are produced by `scripts/to_safetensors.py`.

The detail weights are **not** part of the open-source release: they were trained on ESC-50 (CC BY-NC 3.0) and are published separately under non-commercial terms (CC BY-NC-4.0). See `weights/README.md`.

## Planner (v11)

- **Architecture:** 8-layer decoder-only transformer, `d=384`, 6 heads, `ctx=1536`, tied token embeddings, **15,033,216 params**. Byte-level prompt input with **675 frozen v11 tokens**: 147 roles (120 legacy + 27 new), 31 ambience beds (13 legacy + 18 new), 8 acoustic rooms + outdoor spaces + distance, compositional `act` events (`action/object/material/on` + `force/size/tone/rate/pitch`), and explicit `unknown` refusals.
- **Training:** `configs/planner_v11_big.json`, 60,000 steps × batch 64 on 414,240 leak-checked `build4b` rows (v11 240k + natural ×4 54,240 + grammar 60k + legacy 60k) with GPU EMA (`ema.pt`), zero external audio, zero pretrained weights.
- **Constrained decoding:** `SpecGrammar` masks every decode step so every output Spec is structurally valid (0 decode failures).
- **Dev & held-out results:**
  - `v11_natural_dev` (1,664): CE `0.0303` (ppl `1.031`), exact **67.2%** (vs v9 `4.8%`), roles `91.2%`, `n_events 94.1%`, texture `99.3%`, `bed_level 99.8%`, mood `98.9%`, space `99.8%`, semantics `82.8%`, `0` decode failures.
  - `heldout_v8` (500): exact **78.6%** (`mean |t| err 11.0 ms`, `mean |dur| err 12.9 ms`).
- **One-shot blind evaluations** (scored once on the selected winner; never tuned on):
  - `data/freetext_blind.jsonl` (40): pass **72.5%**, present `90.0%`, counts `97.2%`.
  - `data/freetext_blind_v2.jsonl` (200): pass **50.0%**, present `79.5%`, counts `92.5%`, duration `92.3%`, typos `91.7%`.
  - `data/freetext_blind_v3.jsonl` (649, 0 defects): pass **14.5%**, present `60.4%`, counts `84.4%`, `bed_level 94.0%`, mood `93.1%`, space `80.2%`, unknown `74.1%`, fields `70.3%`.
- **Previous planners:** kept in `weights/` as `planner_v9.pt` (468 vocab), `planner_v8.pt` (395), `planner_v7.pt` (394), `planner_v6.pt` (358), `planner_v5.pt` (352).

## Detail model

**Routing (v0.3): the detail model is skipped for the physically modelled roles
and the scene beds.** All 37 natural/foley/everyday roles and the five scene
beds (ocean, stream, forest, night, traffic) are rendered by DSP only, with or
without `--detail`. `render_stems` puts them in a separate `dsp_only` stem;
`apply_detail_routed` runs the detail model on the rest of the mix and adds the
DSP-only stem back unchanged. A cue that uses only the original ten roles and
eight noise beds takes exactly the old path (bit-identical), and a cue made only
of physical models comes back exactly as the DSP render. Reason: the detail
model learned to restore degraded ESC-50 clips; on a clean physical model it can
only add risk (the one G1 near-miss it ever had was a foley cue; see below).


- Detail v6 (`configs/detail_v6.json`): complex-STFT U-Net, base 64, 4 levels, bilinear resize-conv upsampling, 9.06M params.
- Input: `(2, 513, T)` real/imag STFT of the DSP render; no noise channel.
- Residual is a smoothed mask (kernel 9×3) restricted to bins above 2 kHz, tapered off between 8 and 9.5 kHz, and gated by the input frame energy and a quiet-frame gate (30 dB, 10 dB ramp), so it cannot move the onset or the low band or lift silence.
- Losses: band-energy 2.0, reconstruction 0.05, envelope 0.2, overshoot 1.0, idempotence 5.0; no adversarial loss. Released checkpoint: step 1250 of 1500, batch 8, one H100 80GB, about 2 minutes.
- Training data: ESC-50 folds 1–4 (1599 pairs) degraded to a 40-band mel envelope + lowpass 2–6 kHz. **ESC-50 is CC BY-NC.** The harness weights are for research; retrain on CC0 audio before commercial release.
- No-noise gate (`scripts/eval_detail_artifacts.py`, fold 5, 400 clips): **PASS**. Tonal prominence 2.20 dB (< 6.0), periodicity 0.006 (≤ 0.2), residual periodicity 0.252 (≤ 0.3) on the original 24 cues, energy ratio above 10 kHz and 12 kHz 1.000× (≤ 1.25), quiet-frame rise +0.063 dB (≤ 0.5), onset F1 **0.749** (identity 0.749), MR-STFT improvement **+0.84%**.
- With the 8 natural/foley cues in the gate (32 cues): v6-era routing failed G1 by a hair (residual periodicity 0.304 vs 0.30 on footsteps over gravel, seed 2, with a wind bed). With the v0.3 routing those cues bypass the detail model and the 32-cue gate **passes**: prominence 2.69 dB, output periodicity 0.026, residual 0.268, HF 1.000×, quiet rise +0.063 dB, MR-STFT +0.84%. Same weights.
- The 10% MR-STFT restoration gate is **not met**. v5 (step 4000) reached 1.4% but failed the no-noise gate with tonal stripes from its `ConvTranspose2d` upsampling; v6 trades that for a cleaner, more conservative residual. It is a subtle texture stage, not a restoration model.

## End-to-end

- Caption → Spec → deterministic compiler → DSP render → optional detail → WAV.
- 50 held-out cues (measured with planner v5): **94% exact Spec** (sampling; 96.6% over 500), **100% audit pass**, max peak 0.983, max |DC| 1.5e-4, no clipping. The event stem has no energy before the first event (−77.6 dB); the full mix carries the texture bed from the first sample unless the Spec sets `"texture": "none"` (`"bed_db"` moves the bed level, default −40 dB relative to the events).
- 13-cue demo in `artifacts/demo/` (12/13 exact Spec; all 13 pass the audit).

## Intended use

- Generating SFX cues, ambience beds, room/distance-spatialized audio, counted sequences, and game-audio variation/loop packs (`orb export` + `runtime/orb-audio.js`) from plain text, structured captions, or editable JSON Specs, including by software agents through `orb-mcp`.
- Research on small, structured, controllable, pure-DSP audio generation.

**Honest capability boundaries / out of scope:**
- Multi-sentence narrative scripts with complex relative timing, causal ordering, or per-event spatial panning remain challenging (`freetext_blind_v3` full-row pass is 14.5%, while individual fields like present 60.4%, counts 84.4%, space 80.2%, bed level 94.0%, and unknown refusal 74.1% are much stronger) and are future work.
- Voices, speech, and vocal animals (barking, meowing, laughter, shouting, walla): intentionally excluded; the v11 planner emits explicit `unknown` refusals rather than hallucinating unrelated sounds.
- Music generation and studio-recorded sample imitation.

## What is not here

- Music (deferred).
- A CC0 detail dataset and a generative objective that passes the 10% MR-STFT gate.
- Voices and vocal animals (no speech, no walla, no vocal animal calls).
- Unproved engine candidates: engine rows in `src/orb/render/resolve_table.tsv` stay `candidate` (falling back to their measured stand-in or silence) until they beat the incumbent on real recordings.

## License

Code: Apache-2.0. Planner weights: trained from scratch on synthetic data. Detail weights: trained from scratch, but on the ESC-50 research harness — treat as non-commercial until retrained on CC0 audio.
