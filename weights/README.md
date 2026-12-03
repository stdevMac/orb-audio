# Weights

## What is here

| File | License | Size | Notes |
|---|---|---|---|
| `planner.pt` | **Apache-2.0** | 58 MB | caption or plain text → Spec, 15.03M params (`d384 × 8 × 6 heads`, `ctx=1536`), 675-token frozen v11 vocab: 147 roles, 31 beds, 8 acoustic rooms, compositional `act` events (`action/object/material/on` + modifiers), and explicit unknown-sound refusals (v11 big EMA, step 60000; trained from scratch on 414,240 leak-checked `build4b` rows) |
| `planner_v9.pt` | **Apache-2.0** | 20 MB | previous planner (5.11M params, 468-token vocab, 120 roles and 13 textures; v9 step 59000), kept for comparison and as a backup; it cannot decode v11 roles, beds, or `act` events |
| `planner_v8.pt` | **Apache-2.0** | 20 MB | previous planner (395 tokens, 47 roles), kept for comparison and as a backup; it cannot decode the v2 roles |
| `planner_v7.pt` | **Apache-2.0** | 20 MB | previous planner (394 tokens, grammar captions only), kept for comparison and as a backup |
| `planner_v6.pt` | **Apache-2.0** | 20 MB | previous planner (358 tokens, 16 roles), kept for comparison; it cannot decode the everyday roles or scene beds |
| `planner_v5.pt` | **Apache-2.0** | 20 MB | previous planner (352 tokens, 10 roles), kept for comparison; it cannot decode the natural/foley roles |
| `detail.pt` | **CC BY-NC-4.0** | 36 MB | optional texture stage (detail v6, 9.06M params), **not distributed** |
| `manifest.json` | — | — | SHA-256 and parameter counts |

`planner.pt` is trained from scratch on procedurally generated data. No
pretrained weights, no external audio, no human labels.

## Why the detail model is not here

The detail model was trained on [ESC-50](https://github.com/karolpiczak/ESC-50),
which is **CC BY-NC 3.0**. A model trained on that data cannot be redistributed
under Apache-2.0, so it is published separately under non-commercial terms
(CC BY-NC-4.0):

- Hugging Face: `marcosmaceo/orb-detail` (CC BY-NC-4.0, research only)

The DSP path is a complete cue without it. If you have the file, drop it at
`weights/detail.pt` and the web demo and `--detail` flag will pick it up.

## Formats

The `.pt` files are plain `torch.save` dicts:

- planner: `{"model": state_dict, "config": {...}, "step": int}`
- detail: `{"generator": state_dict, "config": {...}, "step": int}`

Safetensors copies for the Hub are generated with:

```bash
python scripts/to_safetensors.py
```

`orb.api.load_planner` and `load_detail` accept either format.

## Regenerating

```bash
python scripts/package_artifacts.py --out weights   # from artifacts/final
python scripts/to_safetensors.py                    # Hub copies
```

Verify the hashes against `manifest.json`:

```bash
shasum -a 256 weights/planner.pt
```
