#!/usr/bin/env python3
"""The role quality harness: render every role x seed and score it.

Model-free metrics (``orb.eval.quality``) are always computed. The learned
judges — AST (AudioSet label probability), CLAP (zero-shot rank of the correct
role text) and ESC (CLAP similarity to the matching ESC-50 class centroid) —
are optional and import torch/transformers lazily, so the harness runs on a
numpy-only box with ``--judges none``.

Usage::

    python scripts/eval_quality.py --roles thunder,keyboard_typing,church_bell \
        --seeds 0-1 --judges none --out /tmp/q1

    python scripts/eval_quality.py --judges ast,clap,esc --esc-dir ESC-50-master \
        --jobs 6 --out runs/quality

    python scripts/eval_quality.py --judges ast,clap,esc --esc-dir ESC-50-master \
        --out runs/quality-new --compare runs/quality-old/scorecard.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

from orb.eval.quality import regressions

SR = 48000

# Metric columns in scorecard order. Judge columns are inserted only when the
# corresponding judge ran. The esc judge adds two derived columns on top of
# ``esc_sim``: ``esc_ratio`` (esc_sim / esc_ceiling) and ``esc_ceiling``.
JUDGE_COLS = {"ast": "ast", "clap": "clap_rank", "esc": "esc_sim"}
ESC_EXTRA_COLS = ["esc_ratio", "esc_ceiling"]
# Top-1 columns (1.0 = the judge's first choice is this role's class), one per judge:
# ast_top1  - the most probable AudioSet label is one of the role's labels
# clap_top1 - the role's own text is the best match among all the roles' texts
# esc_top1  - the role's ESC-50 class has the nearest centroid of all 50 classes
TOP1_COLS = {"ast": "ast_top1", "clap": "clap_top1", "esc": "esc_top1"}
NUMPY_COLS = [
    "ringing_frac",
    "n_lines",
    "max_prominence_db",
    "above_6k",
    "above_12k",
    "rolloff_95",
    "lufs",
    "true_peak_dbtp",
    "onset_ms",
    "dc",
    "n_clicks",
]

# Decimal places per column in the markdown table.
PRECISION = {
    "ast": 3,
    "clap_rank": 1,
    "esc_sim": 3,
    "esc_ratio": 3,
    "esc_ceiling": 3,
    "ast_top1": 2,
    "clap_top1": 2,
    "esc_top1": 2,
    "ringing_frac": 3,
    "n_lines": 1,
    "max_prominence_db": 1,
    "above_6k": 3,
    "above_12k": 3,
    "rolloff_95": 0,
    "lufs": 2,
    "true_peak_dbtp": 2,
    "onset_ms": 2,
    "dc": 4,
    "n_clicks": 1,
}


# -- argument parsing ---------------------------------------------------------


def parse_seeds(spec: str) -> list[int]:
    """``0-5`` -> [0..5], ``0,2,4`` -> [0,2,4], ``3`` -> [3]."""
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def parse_roles(spec: str, all_roles: list[str]) -> list[str]:
    if spec.strip().lower() in ("", "all"):
        return list(all_roles)
    roles = [r.strip() for r in spec.split(",") if r.strip()]
    unknown = [r for r in roles if r not in all_roles]
    if unknown:
        raise SystemExit(f"unknown roles: {unknown}")
    return roles


# -- rendering ----------------------------------------------------------------


def _render_job(job: tuple[str, int]) -> tuple[str, int, np.ndarray, dict]:
    role, seed = job
    from orb.eval.quality import measure, render_role
    from orb.score import TEXTURES

    if role in TEXTURES:  # a texture bed alone, 6 s, no events
        from orb.api import render_spec

        x = render_spec({"duration": 6.0, "texture": role, "mood": "calm", "events": []}, seed=seed)
        x = np.asarray(x, dtype=np.float32).mean(axis=1)
    else:
        x = render_role(role, seed, SR)
    m = measure(x, SR, role)
    return role, seed, x, m


def render_all(roles: list[str], seeds: list[int], jobs: int) -> dict[tuple[str, int], tuple[np.ndarray, dict]]:
    work = [(r, s) for r in roles for s in seeds]
    if jobs > 1 and len(work) > 1:
        try:
            mp.set_start_method("fork")
        except RuntimeError:
            pass
        with mp.Pool(jobs) as pool:
            results = pool.map(_render_job, work)
    else:
        results = [_render_job(w) for w in work]
    return {(r, s): (x, m) for r, s, x, m in results}


# -- judges -------------------------------------------------------------------
#
# Each judge imports torch/transformers lazily and returns a dict
# {(role, seed): float} (the esc judge also returns per-role ceilings). They
# are only called when the judge is requested, so a numpy-only box never
# touches torch. The CLAP model is loaded once and shared by clap and esc.
# Models run on the GPU when there is one (same numbers, minutes instead of hours).


def _device():
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _to(batch, dev):
    return {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in batch.items()}


def _ast_judge(audio: dict[tuple[str, int], np.ndarray], roles: list[str], table: dict) -> tuple[dict, dict]:
    import torch
    from scipy.signal import resample_poly
    from transformers import ASTForAudioClassification, AutoFeatureExtractor

    am = "MIT/ast-finetuned-audioset-10-10-0.4593"
    dev = _device()
    model = ASTForAudioClassification.from_pretrained(am).eval().to(dev)
    fe = AutoFeatureExtractor.from_pretrained(am)
    lab = {v: k for k, v in model.config.id2label.items()}

    keys = list(audio)
    xs = [resample_poly(audio[k], 1, 3).astype("float32") for k in keys]  # 48k -> 16k
    probs = []
    with torch.no_grad():
        for i in range(0, len(xs), 16):
            batch = xs[i : i + 16]
            logits = model(**_to(fe(batch, sampling_rate=16000, return_tensors="pt"), dev)).logits
            probs.append(torch.sigmoid(logits).cpu())
    P = torch.cat(probs).numpy()

    del model
    out: dict[tuple[str, int], float] = {}
    top1: dict[tuple[str, int], float] = {}
    for i, (role, seed) in enumerate(keys):
        labels = [l for l in table[role][2] if l in lab]
        if not labels:
            out[(role, seed)] = top1[(role, seed)] = float("nan")
            continue
        out[(role, seed)] = float(max(P[i, lab[l]] for l in labels))
        top1[(role, seed)] = float(int(P[i].argmax()) in {lab[l] for l in labels})
    return out, top1


def _load_clap():
    """Load the laion CLAP model + processor once (shared by both CLAP judges)."""
    import torch
    from transformers import ClapModel, ClapProcessor

    cm = ClapModel.from_pretrained("laion/clap-htsat-unfused").eval().to(_device())
    cp = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
    return cm, cp


def _clap_embed(cm, cp, xs: list[np.ndarray]):
    """Normalise and embed a list of audio arrays with the shared CLAP model."""
    import torch

    def nrm(a):
        a = getattr(a, "pooler_output", a)
        return a / a.norm(dim=-1, keepdim=True)

    out = []
    with torch.no_grad():
        for i in range(0, len(xs), 16):
            batch = _to(cp(audio=xs[i : i + 16], sampling_rate=SR, return_tensors="pt"), cm.device)
            out.append(nrm(cm.get_audio_features(**batch)).cpu())
    return torch.cat(out)


def _clap_judge(audio: dict[tuple[str, int], np.ndarray], roles: list[str], table: dict, clap) -> dict[tuple[str, int], float]:
    import torch

    cm, cp = clap

    def nrm(a):
        a = getattr(a, "pooler_output", a)
        return a / a.norm(dim=-1, keepdim=True)

    keys = list(audio)
    E = _clap_embed(cm, cp, [audio[k] for k in keys])

    texts = ["the sound of " + table[r][3] for r in roles]
    with torch.no_grad():
        T = nrm(cm.get_text_features(**_to(cp(text=texts, return_tensors="pt", padding=True), cm.device))).cpu()

    sims = (E @ T.T).numpy()
    out: dict[tuple[str, int], float] = {}
    for i, (role, seed) in enumerate(keys):
        j = roles.index(role)
        out[(role, seed)] = float(int((sims[i] > sims[i, j]).sum()) + 1)
    return out


def _leave_one_out_ceiling(E: np.ndarray) -> float:
    """Mean leave-one-out cosine of normalised embeddings ``E`` (n, d) to their
    own class centroid (each clip's centroid excludes itself)."""
    E = np.asarray(E)
    n = E.shape[0]
    if n <= 1:
        return float("nan")
    total = E.sum(0)
    sims = []
    for i in range(n):
        c = total - E[i]
        c = c / (np.linalg.norm(c) + 1e-12)
        sims.append(float(E[i] @ c))
    return float(np.mean(sims))


def _esc_judge(
    audio: dict[tuple[str, int], np.ndarray],
    roles: list[str],
    table: dict,
    esc_dir: str,
    cache_path: str,
    clap,
) -> tuple[dict[tuple[str, int], float], dict[str, float], dict[tuple[str, int], float]]:
    """CLAP similarity to the matching ESC-50 class centroid, plus per-class
    realism ceilings (mean leave-one-out cosine of the real clips).

    Returns ``(esc_sim, esc_ceiling, esc_top1)``: ``esc_sim`` maps (role, seed)
    -> cosine to the class centroid; ``esc_ceiling`` maps role -> the class's
    ceiling; ``esc_top1`` is 1.0 where that class is the nearest of all 50.
    """
    import csv

    from scipy.signal import resample_poly

    cm, cp = clap

    # Load the ESC-50 meta and audio once.
    meta = list(csv.DictReader(open(os.path.join(esc_dir, "meta", "esc50.csv"))))
    by_cat: dict[str, list[str]] = {}
    for m in meta:
        by_cat.setdefault(m["category"], []).append(m["filename"])

    cache: dict[str, np.ndarray] = {}
    if os.path.exists(cache_path):
        with np.load(cache_path, allow_pickle=False) as z:
            cache = {k: z[k] for k in z.files}

    classes = sorted(by_cat)  # all 50: the top-1 column ranks the role's class among every class
    centroids: dict[str, np.ndarray] = {}
    ceilings: dict[str, float] = {}
    dirty = False
    for c in classes:
        if c not in cache:
            import soundfile as sf

            xs = []
            for fn in by_cat.get(c, []):
                x, _ = sf.read(os.path.join(esc_dir, "audio", fn), dtype="float32")
                xs.append(resample_poly(x, 160, 147).astype("float32"))  # 44.1k -> 48k
            if not xs:
                continue
            cache[c] = _clap_embed(cm, cp, xs).numpy()
            dirty = True
        e = cache[c]
        m_ = e.mean(0)
        m_ = m_ / (np.linalg.norm(m_) + 1e-12)
        centroids[c] = m_
        ceilings[c] = _leave_one_out_ceiling(e)
    if dirty:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        np.savez(cache_path, **cache)

    keys = list(audio)
    E = _clap_embed(cm, cp, [audio[k] for k in keys]).numpy()
    esc_sim: dict[tuple[str, int], float] = {}
    esc_top1: dict[tuple[str, int], float] = {}
    esc_ceiling: dict[str, float] = {}
    names = sorted(centroids)
    C = np.stack([centroids[c] for c in names]) if names else np.zeros((0, E.shape[1]))
    for i, (role, seed) in enumerate(keys):
        c = table[role][1]
        if c is None or c not in centroids:
            esc_sim[(role, seed)] = esc_top1[(role, seed)] = float("nan")
            continue
        esc_sim[(role, seed)] = float(E[i] @ centroids[c])
        esc_top1[(role, seed)] = float(names[int((C @ E[i]).argmax())] == c)
        esc_ceiling[role] = ceilings[c]
    return esc_sim, esc_ceiling, esc_top1


# -- scorecard ----------------------------------------------------------------


def _mean_metrics(seed_metrics: dict[str, dict]) -> dict:
    keys = [k for k in seed_metrics[next(iter(seed_metrics))] if k != "tonal"]
    mean: dict = {}
    for k in keys:
        vals = [seed_metrics[s][k] for s in seed_metrics if seed_metrics[s].get(k) is not None]
        if vals and all(isinstance(v, (int, float)) and not (isinstance(v, float) and np.isnan(v)) for v in vals):
            mean[k] = float(np.mean(vals))
        else:
            mean[k] = None
    return mean


def _fmt(v, nd: int = 3) -> str:
    if v is None:
        return "—"
    if isinstance(v, float) and np.isnan(v):
        return "—"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def _write_markdown(path: str, scorecard: dict, before: dict | None) -> None:
    roles = scorecard["meta"]["roles"]
    judges = scorecard["meta"]["judges"]
    cols: list[str] = []
    for j in ("ast", "clap", "esc"):
        if j in judges:
            cols.append(JUDGE_COLS[j])
            if TOP1_COLS[j] in scorecard["meta"].get("columns", []):
                cols.append(TOP1_COLS[j])
            if j == "esc":
                cols += ESC_EXTRA_COLS
    cols += NUMPY_COLS

    def cell_value(cur: dict, c: str):
        # esc_ceiling is a per-role value, not a per-seed mean.
        return cur.get("esc_ceiling") if c == "esc_ceiling" else cur.get("mean", {}).get(c)

    lines: list[str] = []
    lines.append("# Role quality scorecard")
    lines.append("")
    lines.append(f"roles: {', '.join(roles)}")
    lines.append(f"seeds: {scorecard['meta']['seeds']}")
    lines.append(f"judges: {', '.join(judges) if judges else 'none'}")
    lines.append("")

    header = ["role"] + (["tonal"] if before is None else []) + cols
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")

    for role in roles:
        cur = scorecard["roles"][role]
        row = [role]
        if before is None:
            row.append("✓" if cur.get("tonal") else "")
        for c in cols:
            v = cell_value(cur, c)
            nd = PRECISION.get(c, 3)
            if before is not None and role in before.get("roles", {}):
                bv = cell_value(before["roles"][role], c)
                cell = f"{_fmt(bv, nd)} → {_fmt(v, nd)}"
            else:
                cell = _fmt(v, nd)
            row.append(cell)
        lines.append("| " + " | ".join(row) + " |")

    if before is not None:
        lines.append("")
        lines.append("## Regressions")
        lines.append("")
        all_regs: list[str] = []
        for role in roles:
            if role not in before.get("roles", {}):
                continue
            regs = regressions(before["roles"][role], scorecard["roles"][role])
            if regs:
                all_regs.append(f"- **{role}**: " + "; ".join(regs))
        if all_regs:
            lines.extend(all_regs)
        else:
            lines.append("_none_")
        lines.append("")

    Path(path).write_text("\n".join(lines) + "\n")


# -- main ---------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description="Role quality harness")
    ap.add_argument("--roles", default="all", help="comma-separated roles, or 'all'")
    ap.add_argument("--seeds", default="0-5", help="seed range '0-5' or list '0,2,4'")
    ap.add_argument("--judges", default="ast,clap,esc", help="comma-separated subset of ast,clap,esc, or 'none'")
    ap.add_argument("--esc-dir", default=None, help="path to ESC-50-master (needed for the esc judge)")
    ap.add_argument("--jobs", type=int, default=1, help="multiprocessing render workers")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--compare", default=None, help="old scorecard.json to compare against")
    ap.add_argument("--cache", default=None, help="ESC embedding cache path (default: <out>/../esc_cache.npz)")
    args = ap.parse_args()

    from orb.eval.quality import TONAL_ROLES, role_table

    table = role_table()
    all_roles = list(table)
    if args.roles.strip().lower() == "textures":
        # The texture beds as their own run (their own CLAP candidate set), judged
        # with the labels of their reference class in orb.eval.refmap.
        from orb.eval import refmap
        from orb.score import TEXTURES

        table, roles = {}, [t for t in TEXTURES if t != "none"]
        for t in roles:
            refs = [refmap.REF_CLASSES[r] for r, _ in refmap.TEXTURE_REFS.get(t, [])]
            esc = next((c.esc[0] for c in refs if c.esc), None)
            table[t] = (6.0, esc, [a for c in refs for a in c.ast], t.replace("_", " "))
    else:
        roles = parse_roles(args.roles, all_roles)
    seeds = parse_seeds(args.seeds)
    judges = [] if args.judges.strip().lower() in ("", "none") else [j.strip() for j in args.judges.split(",") if j.strip()]
    unknown_judges = [j for j in judges if j not in JUDGE_COLS]
    if unknown_judges:
        raise SystemExit(f"unknown judges: {unknown_judges} (choose from ast,clap,esc)")
    if "esc" in judges and not args.esc_dir:
        raise SystemExit("--esc-dir is required when the esc judge is enabled")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.cache or str(out_dir.parent / "esc_cache.npz")

    print(f"rendering {len(roles)} roles x {len(seeds)} seeds = {len(roles) * len(seeds)} clips", flush=True)
    rendered = render_all(roles, seeds, args.jobs)
    audio = {k: v[0] for k, v in rendered.items()}
    metrics = {k: v[1] for k, v in rendered.items()}

    # judges
    judge_results: dict[str, dict] = {}
    esc_ceiling: dict[str, float] = {}
    top1: dict[str, dict] = {}
    # One model in memory at a time: AST runs and is freed before CLAP loads.
    if "ast" in judges:
        import gc

        print("running AST judge", flush=True)
        judge_results["ast"], top1["ast"] = _ast_judge(audio, roles, table)
        gc.collect()
    clap = None
    if "clap" in judges or "esc" in judges:
        print("loading CLAP model", flush=True)
        clap = _load_clap()
    if "clap" in judges:
        print("running CLAP judge", flush=True)
        judge_results["clap"] = _clap_judge(audio, roles, table, clap)
        top1["clap"] = {k: float(v == 1.0) for k, v in judge_results["clap"].items()}
    if "esc" in judges:
        print("running ESC judge", flush=True)
        judge_results["esc"], esc_ceiling, top1["esc"] = _esc_judge(audio, roles, table, args.esc_dir, cache_path, clap)

    # assemble per-role, per-seed metrics
    scorecard: dict = {
        "meta": {"roles": roles, "seeds": seeds, "judges": judges, "sr": SR, "columns": [TOP1_COLS[j] for j in top1]},
        "roles": {},
    }
    for role in roles:
        entry: dict = {"tonal": role in TONAL_ROLES, "seeds": {}}
        if "esc" in judges:
            entry["esc_ceiling"] = esc_ceiling.get(role)
        for seed in seeds:
            m = dict(metrics[(role, seed)])
            for jname, jcol in JUDGE_COLS.items():
                if jname in judge_results:
                    m[jcol] = judge_results[jname].get((role, seed))
                if jname in top1:
                    m[TOP1_COLS[jname]] = top1[jname].get((role, seed))
            if "esc" in judges:
                ceil = entry.get("esc_ceiling")
                sim = m.get("esc_sim")
                if ceil is not None and sim is not None and not (isinstance(sim, float) and np.isnan(sim)) and ceil > 0:
                    m["esc_ratio"] = sim / ceil
            entry["seeds"][str(seed)] = m
        entry["mean"] = _mean_metrics(entry["seeds"])
        scorecard["roles"][role] = entry

    json_path = out_dir / "scorecard.json"
    json_path.write_text(json.dumps(scorecard, indent=2, sort_keys=True))

    before = None
    if args.compare:
        before = json.loads(Path(args.compare).read_text())
    _write_markdown(str(out_dir / "scorecard.md"), scorecard, before)

    print(f"wrote {json_path}", flush=True)
    print(f"wrote {out_dir / 'scorecard.md'}", flush=True)

    # exit non-zero if any regression
    if before is not None:
        n_regs = 0
        for role in roles:
            if role in before.get("roles", {}):
                n_regs += len(regressions(before["roles"][role], scorecard["roles"][role]))
        if n_regs:
            print(f"{n_regs} regression(s) found", flush=True)
            return 1
        print("no regressions", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
