#!/usr/bin/env python3
"""Distance of every role to real recordings (``orb.eval.refdist``).

Score roles (the usual run)::

    python scripts/eval_refdist.py --roles all --seeds 0-5 --jobs 8 --out runs/refdist
    python scripts/eval_refdist.py --roles knock,rain_on_window --seeds 0-5 --out /tmp/r \
        --compare runs/refdist/refdist.json
    python scripts/eval_refdist.py --wav-dir renders/ --family liquid_pour --out /tmp/r   # any wavs

writes ``refdist.json`` and ``refdist.md`` into ``--out``. ``--embed`` adds the
CLAP / AST embedding term (torch). ``--textures`` also scores the 13 beds.
With ``--wav-dir`` and no ``--family``, each sub-directory (or file name
prefix) names the role / family its wavs belong to.

Build the reference cache (once, on the box that holds the corpus)::

    python scripts/eval_refdist.py --build features --refs ~/orb-work/refs --jobs 8
    python scripts/eval_refdist.py --build embed    --refs ~/orb-work/refs
    python scripts/eval_refdist.py --build index    --refs ~/orb-work/refs

and check the metric against real recordings only::

    python scripts/eval_refdist.py --validate --jobs 8 --out runs/refdist-validate

The cache directory is ``REFS/cache`` (or ``--cache`` / ``$ORB_REFS_CACHE``).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from orb.eval import refdist, refmap  # noqa: E402

SR = refdist.SR
AST_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"
CLAP_ID = "laion/clap-htsat-unfused"


def parse_seeds(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


# -- the corpus ---------------------------------------------------------------


def corpus(refs: Path) -> tuple[list[dict], dict[str, list[int]]]:
    """Every reference clip on disk and, per reference class, its clips (before the purity check)."""
    clips: list[dict] = []
    member: dict[str, list[int]] = {n: [] for n in refmap.REF_CLASSES}
    esc = refs / "ESC-50-master"
    if (esc / "meta/esc50.csv").exists():
        by_cat: dict[str, list[str]] = {}
        for name, rc in refmap.REF_CLASSES.items():
            for cat in rc.esc:
                assert cat not in refmap.ESC_VOCAL
                by_cat.setdefault(cat, []).append(name)
        with open(esc / "meta/esc50.csv", newline="") as fh:
            for r in csv.DictReader(fh):
                if r["category"] in by_cat:
                    for name in by_cat[r["category"]]:
                        member[name].append(len(clips))
                    clips.append(
                        {"key": f"esc:{r['filename']}", "path": str(esc / "audio" / r["filename"]),
                         "group": f"esc:{r['src_file']}", "src": "esc50", "license": "CC-BY-NC (ESC-50)"}
                    )
    man = refs / "fsd50k/manifest.jsonl"
    if man.exists():
        with open(man) as fh:
            for line in fh:
                it = json.loads(line)
                if not it.get("bytes"):
                    continue
                for name in it["classes"]:
                    if name in member:
                        member[name].append(len(clips))
                clips.append(
                    {"key": f"fsd:{it['id']}", "path": str(refs / "fsd50k/clips" / f"{it['id']}.wav"),
                     "group": f"fsd:{it['uploader']}", "src": "fsd50k", "license": it["license"]}
                )
    return clips, member


# -- embeddings (torch, lazy) -------------------------------------------------


def _threads():
    import torch

    torch.set_num_threads(min(8, int(os.environ.get("OMP_NUM_THREADS", "8"))))
    return torch


def ast_embed(xs: list[np.ndarray], progress=None) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """AST pooled embedding (n, 768), label probabilities (n, 527) and the label names."""
    torch = _threads()
    from scipy.signal import resample_poly
    from transformers import ASTForAudioClassification, AutoFeatureExtractor

    model = ASTForAudioClassification.from_pretrained(AST_ID).eval()
    fe = AutoFeatureExtractor.from_pretrained(AST_ID)
    labels = [model.config.id2label[i] for i in range(len(model.config.id2label))]
    E, P = [], []
    with torch.no_grad():
        for i in range(0, len(xs), 8):
            batch = [resample_poly(x, 1, 3).astype("float32") for x in xs[i : i + 8]]
            inp = fe(batch, sampling_rate=16000, return_tensors="pt")
            pooled = model.audio_spectrogram_transformer(**inp).pooler_output
            E.append(pooled.numpy())
            P.append(torch.sigmoid(model.classifier(pooled)).numpy())
            if progress and (i // 8) % 50 == 0:
                progress(f"ast {i}/{len(xs)}")
    del model
    return np.concatenate(E).astype(np.float32), np.concatenate(P).astype(np.float16), labels


def clap_embed(xs: list[np.ndarray], progress=None) -> np.ndarray:
    """CLAP audio embedding, L2-normalised (n, 512)."""
    torch = _threads()
    from transformers import ClapModel, ClapProcessor

    model = ClapModel.from_pretrained(CLAP_ID).eval()
    proc = ClapProcessor.from_pretrained(CLAP_ID)
    out = []
    with torch.no_grad():
        for i in range(0, len(xs), 8):
            inp = proc(audio=xs[i : i + 8], sampling_rate=SR, return_tensors="pt")
            e = model.get_audio_features(**inp)
            e = getattr(e, "pooler_output", e)
            out.append((e / e.norm(dim=-1, keepdim=True)).numpy())
            if progress and (i // 8) % 50 == 0:
                progress(f"clap {i}/{len(xs)}")
    del model
    return np.concatenate(out).astype(np.float32)


def _load_for_embed(path: str) -> np.ndarray:
    try:
        x, sr = refdist.load_wav(path)
        return refdist.clip_for_embedding(x, sr)
    except Exception:
        return np.zeros(SR // 10, np.float32)


def used_first(refs: Path) -> set[str]:
    """Keys of the clips in a class that some role, bed or engine family is scored against."""
    used = {c for v in list(refmap.ROLE_REFS.values()) + list(refmap.TEXTURE_REFS.values()) for c, _ in v}
    used |= set(refmap.FAMILY_REFS.values())
    clips, member = corpus(refs)
    return {clips[i]["key"] for n in used for i in member.get(n, [])}


def build_embed(
    cache: Path, jobs: int, chunk: int = 256, models: tuple[str, ...] = ("ast", "clap"), first: set[str] | None = None,
    shard: tuple[int, int] = (0, 1),
) -> None:
    """AST + CLAP embeddings of every reference clip, in resumable chunks (``cache/embed_parts``).

    ``embed.npz`` holds the embedding of every model whose parts are complete,
    so a CLAP-only build is usable while the (much slower) AST pass is still
    running. The AST label probabilities are written for whatever clips have
    them (NaN rows for the rest): the purity check works on those. Clips whose
    key is in ``first`` are embedded before the others.

    ``shard = (i, n)`` embeds only every n-th clip still to do, starting at i,
    so n processes can share one pass. A shard run writes parts only; a later
    run without a shard (any model list, e.g. ``clap`` once it is complete)
    assembles ``embed.npz``.
    """
    import multiprocessing as mp

    clips = json.loads((cache / "clips.json").read_text())["clips"]
    parts = cache / "embed_parts"
    parts.mkdir(exist_ok=True)
    log = lambda s: print(s, flush=True)  # noqa: E731
    t0 = time.time()
    def done_keys(model: str) -> set:
        have: set = set()
        for p in sorted(parts.glob(f"{model}_*.npz")):
            with np.load(p) as z:
                have.update(str(k) for k in z["keys"])
        return have

    # Parts are keyed by clip, not by position, so they survive a change of
    # the corpus: only clips nobody has embedded yet are computed.
    for model in models:  # one model in memory at a time
        tmp = parts / f"tmp_{model}_{os.getpid()}.npz"
        have = done_keys(model)
        todo = [c for c in clips if c["key"] not in have]
        if first:
            todo.sort(key=lambda c: c["key"] not in first)  # stable: the used classes first
        todo = todo[shard[0] :: shard[1]]
        log(f"{model}: {len(have)} clips cached, {len(todo)} to do" + (f" (shard {shard[0]}/{shard[1]})" if shard[1] > 1 else ""))
        for a in range(0, len(todo), chunk):
            part = todo[a : a + chunk]
            keys = [c["key"] for c in part]
            with mp.get_context("fork").Pool(min(jobs, 4)) as pool:
                xs = pool.map(_load_for_embed, [c["path"] for c in part], chunksize=16)
            if model == "ast":
                e, probs, labels = ast_embed(xs)
                lab_tmp = cache / f"ast_labels.{os.getpid()}.tmp"
                lab_tmp.write_text(json.dumps(labels))
                os.replace(lab_tmp, cache / "ast_labels.json")
                np.savez(tmp, keys=np.array(keys), e=e, probs=probs)
            else:
                np.savez(tmp, keys=np.array(keys), e=clap_embed(xs))
            os.replace(tmp, parts / f"{model}_k{int(time.time() * 1000):013d}.npz")
            log(f"{model} {min(a + chunk, len(todo))}/{len(todo)}  {time.time() - t0:.0f} s")
    if shard[1] > 1:
        log("shard run: parts written, embed.npz left to a run without --shard")
        return
    out: dict = {}
    order = [c["key"] for c in clips]
    for model in ("ast", "clap"):
        rows: dict = {}
        prob: dict = {}
        want = set(order)
        for p in sorted(parts.glob(f"{model}_*.npz")):
            # Read each array once and copy the rows out: z["e"][i] re-reads the whole array per key, and a
            # view keeps that copy alive, which ran out of memory on an 8 GB box at 14k clips.
            with np.load(p) as z:
                e = z["e"]
                pr = z["probs"] if model == "ast" else None
                for i, k in enumerate(z["keys"]):
                    k = str(k)
                    if k not in want:  # a clip pruned from the corpus
                        continue
                    rows[k] = e[i].copy()
                    if pr is not None:
                        prob[k] = pr[i].copy()
        if model == "ast" and prob:
            nan = np.full(len(next(iter(prob.values()))), np.nan, np.float16)
            out["probs"] = np.stack([prob.get(k, nan) for k in order])
        if any(k not in rows for k in order):
            log(f"{model}: {sum(k not in rows for k in order)} clips missing, embedding left out of embed.npz")
            continue
        out[model] = np.stack([rows[k] for k in order])
    if out:
        np.savez(cache / "embed_tmp.npz", **out)
        os.replace(cache / "embed_tmp.npz", cache / "embed.npz")
    log(f"embeddings written: {sorted(out)}")


# -- index --------------------------------------------------------------------


def purity(cache: Path, member: dict[str, list[int]]) -> tuple[dict[str, list[int]], dict]:
    """Drop clips the AST judge hears as speech / music or as nothing like their class."""
    p = cache / "embed.npz"
    if not p.exists():
        return member, {"checked": False}
    with np.load(p) as z:
        if "probs" not in z.files:  # CLAP-only build: the AST pass has not finished
            return member, {"checked": False}
        P = z["probs"].astype(np.float32)
    labels = json.loads((cache / "ast_labels.json").read_text())
    ix = {n: i for i, n in enumerate(labels)}
    seen = np.isfinite(P[:, 0])  # clips the AST pass has reached
    P = np.nan_to_num(P)
    rank = (-P).argsort(1).argsort(1)  # 0 = most probable label
    speech, music = ix["Speech"], ix["Music"]
    out, report = {}, {"checked": True, "clips_checked": int(seen.sum()), "clips": int(len(seen)), "classes": {}}
    for name, ids in member.items():
        known = [ix[a] for a in refmap.REF_CLASSES[name].ast if a in ix]
        keep, off, why = [], [], {"speech": 0, "music": 0, "off_class": 0, "unchecked": 0}
        for c in ids:
            best_p = float(P[c, known].max()) if known else 1.0
            best_r = int(rank[c, known].min()) if known else 0
            if not seen[c]:
                why["unchecked"] += 1
                keep.append(c)
            elif P[c, speech] >= 0.5:
                why["speech"] += 1
            elif P[c, music] >= 0.5 and best_p < 0.1:
                why["music"] += 1
            elif known and best_p < 0.05 and best_r > 20:
                off.append(c)
            else:
                keep.append(c)
        # A class that would lose over 40 % of its checked clips this way has AudioSet labels that do not
        # describe it (can openings, cork pops, reloads): there the off-class rule says nothing and is skipped.
        checked = len(ids) - why["unchecked"]
        skipped = len(off) > 0.4 * max(1, checked)
        if skipped:
            back = set(keep) | set(off)
            keep = [c for c in ids if c in back]
        else:
            why["off_class"] = len(off)
        out[name] = keep
        report["classes"][name] = {"before": len(ids), "after": len(keep), **why, "off_class_skipped": len(off) if skipped else 0}
    return out, report


def build_index(refs: Path, cache: Path) -> None:
    clips, member = corpus(refs)
    cached = json.loads((cache / "clips.json").read_text())["clips"]
    assert [c["key"] for c in clips] == [c["key"] for c in cached], "the corpus changed: rebuild the features"
    member, report = purity(cache, member)
    classes = {n: {"kind": refmap.REF_CLASSES[n].kind, "clips": ids} for n, ids in member.items() if ids}
    index = refdist.build_index(cache, classes, min_clips=refmap.MIN_CLIPS, log=lambda s: print(s, flush=True))
    counts = {n: e["n_clips"] for n, e in index["classes"].items()}
    res = refmap.resolve(counts)
    src = {}
    for n, e in index["classes"].items():
        k = [clips[c]["src"] for c in e["clips"]]
        src[n] = {"esc50": k.count("esc50"), "fsd50k": k.count("fsd50k")}
    res["sources"] = src
    res["kinds"] = {n: e["kind"] for n, e in index["classes"].items()}
    (cache / "refmap_resolved.json").write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    (cache / "purity.json").write_text(json.dumps(report, indent=1))
    m = [e["match"] for e in res["roles"].values()]
    print(f"{len(index['classes'])} reference classes; roles: {m.count('exact')} exact, {m.count('near')} near, {m.count('none')} none")


# -- scoring ------------------------------------------------------------------


def _render(name: str, seed: int) -> np.ndarray:
    from orb.score import TEXTURES

    if name in TEXTURES:
        from orb.api import render_spec

        return render_spec({"duration": 6.0, "texture": name, "mood": "calm", "events": []}, seed=seed).mean(1).astype("float32")
    from orb.eval.quality import render_role

    return render_role(name, seed, SR)


_JOB: dict = {}


def _score_job(job):
    name, kind, seeds, paths, want_audio = job
    t0 = time.time()
    if paths is None:
        clips = [_render(name, s) for s in seeds]
    else:
        clips = [refdist.to_mono48(*refdist.load_wav(p)) for p in paths]
    t1 = time.time()
    feats = [refdist.clip_features(c, SR, kind) for c in clips]
    X = np.concatenate(feats) if feats else np.zeros((0, refdist.D), np.float32)
    audio = [refdist.clip_for_embedding(c, SR) for c in clips] if want_audio else None
    return name, X, len(clips), audio, round(t1 - t0, 3), round(time.time() - t1, 3)


def score_all(store, targets: list[tuple[str, str, list[str] | None]], seeds: list[int], jobs: int, embed: bool) -> dict:
    """``targets``: (label, family, wav paths or None to render). -> results dict."""
    import multiprocessing as mp

    results, excluded, work = {}, {}, []
    for label, family, paths in targets:
        ref, match, why = refdist.resolve_family(family, store)
        if ref is None:
            excluded[label] = why
            continue
        results[label] = {"family": family, "match": match, "_ref": ref}
        work.append((label, store.info(ref)["kind"], seeds, paths, embed))
    if jobs > 1 and len(work) > 1:
        with mp.get_context("fork").Pool(min(jobs, 8)) as pool:
            done = pool.map(_score_job, work, chunksize=1)
    else:
        done = [_score_job(w) for w in work]
    E = {}
    if embed and done:
        flat = [a for d in done for a in d[3]]
        have = store.embeddings() or {}  # only the models the reference cache has
        embs = {}
        if "ast" in have:
            embs["ast"] = ast_embed(flat)[0]
        if "clap" in have:
            embs["clap"] = clap_embed(flat)
        i = 0
        for d in done:
            E[d[0]] = {m: v[i : i + d[2]] for m, v in embs.items()}
            i += d[2]
    for name, X, n, _, t_render, t_feat in done:
        r = results[name]
        out = store.score(r.pop("_ref"), X, n_clips=n, E=E.get(name))
        r.update(out)
        r["seconds"] = {"render": t_render, "analyse": t_feat}
    return {"results": results, "excluded": excluded}


def _wav_targets(wav_dir: Path, family: str | None, store) -> list[tuple[str, str, list[str]]]:
    wavs = sorted(str(p) for p in wav_dir.rglob("*.wav"))
    if family:
        return [(family, family, wavs)]
    known = sorted(
        set(refmap.ROLE_REFS) | set(refmap.TEXTURE_REFS) | set(refmap.FAMILY_REFS) | set(refmap.REF_CLASSES),
        key=len, reverse=True,
    )
    groups: dict[str, list[str]] = {}
    for w in wavs:
        p = Path(w)
        sub = p.parent.name if p.parent != wav_dir else ""
        name = sub if sub in known else next(
            (k for k in known if p.stem == k or p.stem.startswith((k + "_", k + "-", k + "."))), None
        )
        if name is None:
            print(f"skipping {w}: no role / family in its name", file=sys.stderr)
            continue
        groups.setdefault(name, []).append(w)
    return [(n, n, ps) for n, ps in sorted(groups.items())]


def _f(v, nd=2):
    return "-" if v is None else f"{v:.{nd}f}"


def write_report(out: Path, data: dict, old: dict | None) -> None:
    res = data["results"]
    def rank_key(n):  # the ranking score: fused, or the signal score where there is no embedding
        v = res[n].get("fused")
        return -(v if v is not None else (res[n]["combined"]["score"] or 0))

    order = sorted(res, key=rank_key)
    L = ["# Distance to real recordings", ""]
    m = data["meta"]
    L.append(f"{len(res)} scored, {len(data['excluded'])} excluded; seeds {m['seeds']}; code {m.get('commit', '?')}.")
    L.append("")
    L.append(
        "Scores are in floor units: 1.0 = what a held-out set of real recordings of the same class gets. "
        "`ceil` is what real recordings of *other* classes get against this class. `typ` is the clip-level "
        "typicality (1.0 = a typical real clip) and `near` the distance from each rendered item to its nearest "
        "real items (1.0 = what a real item gets; it does not depend on how many clips were rendered). "
        "`clap` / `ast` are the embedding terms in the same units. **`fused`** is the ranking score, the table is "
        "sorted by it, worst first: the signal distance and the CLAP distance, each over its own ceiling, weighted "
        "1 : 2, so 1.0 = as far from the class as real recordings of a different sound, and `real` is where a "
        "held-out set of real recordings of the class sits on it. `was` / `d` compare `fused` with the last run "
        "(a `*` marks rows compared on `combined` because one side has no embedding)."
    )
    L.append("")
    head = "| # | role | reference | n ref | fused | real | combined | ceil | spectrum | envelope | modulation | fine | typ | near | clap | ast |"
    if old:
        head += " was | d |"
    L.append(head + " what is off |")
    L.append("|" + "---|" * (head.count("|") ))
    for i, n in enumerate(order, 1):
        r = res[n]
        c = r["components"]
        emb = r.get("embedding", {})
        row = (
            f"| {i} | {n} | {r['ref']} ({r['match']}) | {r['n_ref_clips']} | **{_f(r.get('fused'))}** | {_f(r.get('fused_real'))} | {_f(r['combined']['score'])} | {_f(r['combined']['ceiling'])} | "
            + " | ".join(_f(c[k]["score"]) for k in refdist.COMPONENTS)
            + f" | {_f(r['typicality'])} | {_f((r.get('nearest') or {}).get('score'))} | {_f(emb.get('clap', {}).get('score'))} | {_f(emb.get('ast', {}).get('score'))} |"
        )
        if old:
            o = old.get("results", {}).get(n)
            # recomputed from the old run's parts, so runs written with another definition of fused compare
            of = refdist.fused_score(o["combined"], (o.get("embedding") or {}).get("clap"))[0] if o else None
            if of is not None and r.get("fused") is not None:
                row += f" {_f(of)} | {r['fused'] - of:+.2f} |"
            elif o and o["combined"]["score"] is not None and r["combined"]["score"] is not None:
                row += f" {_f(o['combined']['score'])}* | {r['combined']['score'] - o['combined']['score']:+.2f}* |"
            else:
                row += " - | - |"
        says = "; ".join(f"{x['says']} ({x['z']:+.1f})" for x in r["reasons"]) or "-"
        L.append(row + f" {says} |")
    L.append("")
    for k in refdist.COMPONENTS:
        worst = sorted(res, key=lambda n: -(res[n]["components"][k]["score"] or 0))[:15]
        L.append(f"**Worst on {k}:** " + ", ".join(f"{n} {_f(res[n]['components'][k]['score'])}" for n in worst))
        L.append("")
    if data["excluded"]:
        L.append("## Not scored")
        L.append("")
        for n, why in sorted(data["excluded"].items()):
            L.append(f"- {n}: {why}")
        L.append("")
    (out / "refdist.md").write_text("\n".join(L) + "\n")


def _commit() -> str:
    import subprocess

    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return os.environ.get("ORB_COMMIT", "unknown")


# -- validation ---------------------------------------------------------------


def _time_stretch(x: np.ndarray, factor: float) -> np.ndarray:
    """Time-stretch by ``factor`` (>1 = longer) without changing pitch (WSOLA).

    Waveform-similarity overlap-add works in the time domain, so attacks stay
    sharp: a phase vocoder smears them by the same amount at every factor,
    which would test the vocoder and not the stretch.
    """
    n, tol = 1024, 512
    hs = n // 2
    ha = hs / factor
    w = np.hanning(n + 1)[:-1]
    xp = np.concatenate([np.zeros(tol), x.astype(np.float64), np.zeros(n + 2 * tol)])
    frames = max(1, int((len(x) - n) / ha))
    y = np.zeros(frames * hs + n)
    pos = tol  # where the last frame was taken from
    y[:n] += xp[pos : pos + n] * w
    for j in range(1, frames):
        want = xp[pos + hs : pos + hs + n]  # the natural continuation of the last frame
        c = int(round(j * ha)) + tol
        if c + n + tol > len(xp) or len(want) < n:
            break
        region = xp[c - tol : c + n + tol]
        pos = c - tol + int(np.argmax(np.correlate(region, want, mode="valid")))
        y[j * hs : j * hs + n] += xp[pos : pos + n] * w
    return y.astype(np.float32)


def _degrade(x: np.ndarray, what: str, level: float, rng) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt

    if what == "lowpass":
        return sosfiltfilt(butter(8, level, fs=SR, output="sos"), x).astype(np.float32)
    if what == "hiss":
        rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
        return (x + rng.standard_normal(len(x)) * rms * 10 ** (-level / 20)).astype(np.float32)
    if what == "stretch":
        return _time_stretch(x, level)
    if what == "noise":  # noise with the clip's own spectrum, mixed in at constant power
        Xf = np.fft.rfft(x.astype(np.float64))
        y = np.fft.irfft(np.abs(Xf) * np.exp(1j * rng.uniform(0, 2 * np.pi, len(Xf))), len(x))
        return (np.sqrt(1 - level) * x + np.sqrt(level) * y).astype(np.float32)
    raise ValueError(what)


DEGRADATIONS = {
    "lowpass": (8000.0, 4000.0, 2000.0, 1000.0),
    "hiss": (30.0, 20.0, 10.0, 0.0),
    "stretch": (1.25, 1.5, 2.0, 3.0),
    "noise": (0.25, 0.5, 0.75, 1.0),
}


def _degrade_job(job):
    name, cache = job
    store = refdist.get_store(cache)
    e = store.info(name)
    kind = e["kind"]
    rng = np.random.default_rng(sum(map(ord, name)))
    clips = e["clips"]
    groups = [store.clips[c].get("group", str(c)) for c in clips]
    held, rest = refdist._split(rng, clips, groups, 10)
    held = held[:10]
    ref = refdist.make_ref(store.items(kind, rest), store.scale(name))
    floor = np.maximum(store.floor(name, len(held)), 1e-3)
    audio = [refdist.to_mono48(*refdist.load_wav(store.clips[c]["path"])) for c in held]

    def score(xs):
        feats = [refdist.clip_features(x, SR, kind) for x in xs]
        raw = refdist.raw_distance(ref, np.concatenate(feats), kind)[0]
        return [float(v) for v in raw / floor]

    out = {"clean": score(audio)}
    for what, levels in DEGRADATIONS.items():
        out[what] = [score([_degrade(x, what, lv, rng) for x in audio]) for lv in levels]
    return name, out


def validate(store, cache: Path, out: Path, jobs: int, degradations: bool = True) -> None:
    import multiprocessing as mp

    rng = np.random.default_rng(1)
    names = sorted(store.index["classes"])
    res = refmap.resolve({n: store.info(n)["n_clips"] for n in names})
    role_classes = sorted({e["ref"] for g in ("roles", "textures") for e in res[g].values() if e["ref"]})
    report: dict = {"n_classes": len(names), "n_role_classes": len(role_classes)}
    C = len(refdist.COMPONENTS)

    # (a) real against real: fresh splits, scored with the stored floor
    a = {}
    for n in names:
        e = store.info(n)
        groups = [store.clips[c].get("group", str(c)) for c in e["clips"]]
        scale = store.scale(n)
        vals = []
        for _ in range(16):
            held, rest = refdist._split(rng, e["clips"], groups, 6)
            raw = refdist.raw_distance(refdist.make_ref(store.items(e["kind"], rest), scale), store.items(e["kind"], held), e["kind"])[0]
            vals.append(raw / np.maximum(store.floor(n, len(held)), 1e-3))
        a[n] = [float(v) for v in np.nanmean(np.stack(vals), axis=0)]
    A = np.array(list(a.values()))
    report["a_real_vs_real"] = {
        "combined_mean": float(np.nanmean(A[:, C])), "combined_median": float(np.nanmedian(A[:, C])),
        "combined_p10": float(np.nanquantile(A[:, C], 0.1)), "combined_p90": float(np.nanquantile(A[:, C], 0.9)),
        "components_mean": {k: float(np.nanmean(A[:, i])) for i, k in enumerate(refdist.COMPONENTS)},
        "per_class": {n: round(v[C], 3) for n, v in a.items()},
    }
    print("(a)", {k: round(v, 3) for k, v in report["a_real_vs_real"].items() if isinstance(v, float)}, flush=True)

    # (b) a held-out set must be closest to its own class
    emb = store.embeddings() or {}
    full_ref = {n: store.ref(n) for n in names}
    scales = {n: store.scale(n) for n in names}
    clip_sets = {n: set(store.info(n)["clips"]) for n in names}

    def rank_run(cands: list[str], n_held: int | None = None, near: bool = True) -> dict:
        """``n_held``: score only that many of the held-out clips (6 = the size of a rendered set)."""
        # fused: the ranking score of refdist (ceiling units, CLAP weighted); fused_floor: the mean of the two
        # terms in floor units (what `fused` was before); *_ceil: one term over its ceiling
        hits = {m: {} for m in ("dsp", "dsp_floor", "dsp_ceil", "dsp_xkind", "near", "clap", "clap_ceil", "ast", "dsp+clap", "fused", "fused_floor")}
        wf = np.array(refdist.FUSED_W) / sum(refdist.FUSED_W)
        sig_g = store.sigma_global
        conf = {}
        r2 = np.random.default_rng(2)
        for x in cands:
            e = store.info(x)
            groups = [store.clips[c].get("group", str(c)) for c in e["clips"]]
            held, rest = refdist._split(r2, e["clips"], groups, max(5, int(0.4 * len(e["clips"]))))
            if n_held:
                held = held[:n_held]
            hs = set(held)
            d = {m: {} for m in hits}
            for y in cands:
                ey = store.info(y)
                if y != x and refdist.overlap(e["clips"], ey["clips"]) >= 0.2:
                    continue
                if y == x:
                    ref_clips = rest
                    ref = refdist.make_ref(store.items(ey["kind"], rest), scales[y])
                elif hs & clip_sets[y]:
                    ref_clips = [c for c in ey["clips"] if c not in hs]
                    ref = refdist.make_ref(store.items(ey["kind"], ref_clips), scales[y])
                else:
                    ref_clips, ref = ey["clips"], full_ref[y]
                raw = refdist.raw_distance(ref, store.items(ey["kind"], held), ey["kind"])[0][C]
                d["dsp"][y] = raw
                d["dsp_floor"][y] = raw / max(store.floor(y, len(held))[C], 1e-3)
                if ey["kind"] == e["kind"]:
                    d["dsp_xkind"][y] = raw
                else:  # every candidate analysed the way the held-out class is (impact / event / bed)
                    Xy = store.items(e["kind"], ref_clips)
                    if len(Xy) >= 8:
                        ref_x = refdist.make_ref(Xy, refdist.class_scale(Xy, sig_g[e["kind"]]))
                        d["dsp_xkind"][y] = refdist.raw_distance(ref_x, store.items(e["kind"], held), e["kind"])[0][C]
                for m in ("clap", "ast"):
                    if m in emb:
                        d[m][y] = float(np.mean(refdist.cosine_to_centroid(emb[m][ref_clips], emb[m][held])))
                # the same numbers in floor units, as distance() reports them
                if near and ey.get("near_floor"):
                    d["near"][y] = store.nearest(y, store.near_set(ey["kind"], held)[0], exclude=held) / max(ey["near_floor"], 1e-3)
                if "clap" in emb and "clap" in ey.get("emb", {}):
                    cn = d["clap"][y] / max(ey["emb"]["clap"]["floor"], 1e-4)
                    d["fused_floor"][y] = 0.5 * (d["dsp_floor"][y] + cn)
                    d["dsp_ceil"][y] = raw / max(ey["ceiling"][C], 1e-3)
                    d["clap_ceil"][y] = d["clap"][y] / max(ey["emb"]["clap"]["ceiling"], 1e-4)
                    d["fused"][y] = wf[0] * d["dsp_ceil"][y] + wf[1] * d["clap_ceil"][y]
            if "clap" in emb:
                ys = list(d["dsp"])
                rk = lambda v: np.argsort(np.argsort([v[y] for y in ys]))  # noqa: E731
                both = rk(d["dsp"]) + rk(d["clap"])
                d["dsp+clap"] = {y: float(b) + 1e-3 * d["dsp"][y] for y, b in zip(ys, both)}
            for m in hits:
                if d[m] and x in d[m]:
                    order = sorted(d[m], key=d[m].get)
                    hits[m][x] = order.index(x) + 1
                    if m == "dsp":
                        conf[x] = order[:3]
        out = {}
        for m, h in hits.items():
            if h:
                r = np.array(list(h.values()))
                out[m] = {"top1": float(np.mean(r == 1)), "top3": float(np.mean(r <= 3)), "n": len(r)}
        out["rank_dsp"] = hits["dsp"]
        out["nearest_dsp"] = conf
        return out

    def beat_run(cands: list[str]) -> dict:
        """Against the reference of X: does a held-out real X set score better than equal-sized real sets of every other class?"""
        r2 = np.random.default_rng(2)
        sig_g = store.sigma_global
        per = {}
        for x in cands:
            e = store.info(x)
            kind = e["kind"]
            groups = [store.clips[c].get("group", str(c)) for c in e["clips"]]
            held, rest = refdist._split(r2, e["clips"], groups, max(5, int(0.4 * len(e["clips"]))))
            Xr = store.items(kind, rest)
            ref = refdist.make_ref(Xr, refdist.class_scale(Xr, sig_g[kind]))
            own = {"dsp": refdist.raw_distance(ref, store.items(kind, held), kind)[0][C]}
            if "clap" in emb:
                own["clap"] = float(np.mean(refdist.cosine_to_centroid(emb["clap"][rest], emb["clap"][held])))
            beat = {m: [] for m in ("dsp", "clap", "dsp+clap")}
            lost = []
            for y in names:
                ey = store.info(y)
                if y == x or refdist.overlap(e["clips"], ey["clips"]) >= 0.2:
                    continue
                oc = [c for c in ey["clips"] if c not in clip_sets[x]]
                pick = [int(c) for c in r2.permutation(oc)[: len(held)]]
                Xo = store.items(kind, pick)
                if not len(Xo):
                    continue
                rd = refdist.raw_distance(ref, Xo, kind)[0][C] / max(own["dsp"], 1e-6)
                beat["dsp"].append(rd > 1)
                if "clap" in emb:
                    rc = float(np.mean(refdist.cosine_to_centroid(emb["clap"][rest], emb["clap"][pick]))) / max(own["clap"], 1e-6)
                    beat["clap"].append(rc > 1)
                    beat["dsp+clap"].append(0.5 * (rd + rc) > 1)  # both terms in units of the class's own held-out distance
                    if 0.5 * (rd + rc) <= 1:
                        lost.append(y)
                elif rd <= 1:
                    lost.append(y)
            per[x] = {m: (bool(all(b)), float(np.mean(b))) for m, b in beat.items() if b}
            per[x]["lost_to"] = lost[:8]
        out = {}
        for m in ("dsp", "clap", "dsp+clap"):
            v = [p[m] for p in per.values() if m in p]
            if v:
                out[m] = {"beats_all": float(np.mean([a for a, _ in v])), "mean_frac_beaten": float(np.mean([f for _, f in v])), "n": len(v)}
        out["per_class"] = per
        return out

    report["b_rank_all_classes"] = rank_run(names, near=False)
    report["b_rank_role_classes"] = rank_run(role_classes)
    report["b_rank_role_classes_6"] = rank_run(role_classes, n_held=6)
    report["b_rank_all_classes_6"] = rank_run(names, n_held=6)
    for k in ("b_rank_all_classes", "b_rank_role_classes", "b_rank_role_classes_6", "b_rank_all_classes_6"):
        print("(b)", k, {m: v for m, v in report[k].items() if m not in ("rank_dsp", "nearest_dsp")}, flush=True)
    report["b_beat_all_classes"] = beat_run(names)
    report["b_beat_role_classes"] = beat_run(role_classes)
    for k in ("b_beat_all_classes", "b_beat_role_classes"):
        print("(b)", k, {m: v for m, v in report[k].items() if m != "per_class"}, flush=True)
    (out / "validation_ab.json").parent.mkdir(parents=True, exist_ok=True)
    (out / "validation_ab.json").write_text(json.dumps(report, indent=1))

    if not degradations:  # (c) re-analyses about 170 clips per class: by far the slow part
        (out / "validation.json").write_text(json.dumps(report, indent=1))
        return

    # (c) degrading real clips must move the score up, step by step
    pick =[n for n in role_classes if store.info(n)["n_clips"] >= 40]
    with mp.get_context("fork").Pool(min(jobs, 8)) as pool:
        deg = dict(pool.map(_degrade_job, [(n, str(cache)) for n in pick], chunksize=1))
    c_rep: dict = {"classes": len(pick), "by_degradation": {}}
    for what, levels in DEGRADATIONS.items():
        seqs = np.array([[deg[n]["clean"][C]] + [lv[C] for lv in deg[n][what]] for n in pick])
        mono = np.all(np.diff(seqs, axis=1) > 0, axis=1)
        up = seqs[:, -1] > seqs[:, 0]
        c_rep["by_degradation"][what] = {
            "levels": list(levels), "mean_score": [float(v) for v in seqs.mean(0)],
            "median_score": [float(v) for v in np.median(seqs, 0)],
            "strictly_monotone_frac": float(mono.mean()), "last_above_clean_frac": float(up.mean()),
            "steps_up_frac": float((np.diff(seqs, axis=1) > 0).mean()),
            "not_monotone": [n for n, ok in zip(pick, mono) if not ok],
        }
        print("(c)", what, {k: v for k, v in c_rep["by_degradation"][what].items() if k != "not_monotone"}, flush=True)
    c_rep["per_class"] = deg
    report["c_degradations"] = c_rep
    out.mkdir(parents=True, exist_ok=True)
    (out / "validation.json").write_text(json.dumps(report, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roles", default="all")
    ap.add_argument("--textures", action="store_true", help="also score the texture beds")
    ap.add_argument("--seeds", default="0-5")
    ap.add_argument("--out", default="runs/refdist")
    ap.add_argument("--compare", default=None, help="an older refdist.json")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--wav-dir", default=None)
    ap.add_argument("--family", default=None, help="with --wav-dir: every wav is this role / family")
    ap.add_argument("--embed", action="store_true", help="add the CLAP / AST embedding term")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--refs", default="~/orb-work/refs")
    ap.add_argument("--build", choices=["features", "embed", "index"], default=None)
    ap.add_argument("--embed-models", default="ast,clap", help="with --build embed: which passes to run (parts are resumable)")
    ap.add_argument("--shard", default="0/1", help="with --build embed: I/N, embed every N-th clip left to do from I (parallel passes)")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--no-degradations", action="store_true", help="with --validate: skip (c), the slow part")
    a = ap.parse_args()

    refs = Path(a.refs).expanduser()
    cache = Path(a.cache or os.environ.get("ORB_REFS_CACHE") or refs / "cache").expanduser()
    jobs = max(1, min(a.jobs, 8))
    if a.build == "features":
        clips, _ = corpus(refs)
        print(f"{len(clips)} clips", flush=True)
        t = time.time()
        refdist.build_features(cache, clips, jobs)
        print(f"features in {time.time() - t:.0f} s")
        return
    if a.build == "embed":
        si, sn = (int(v) for v in a.shard.split("/"))
        if not 0 <= si < sn:
            raise SystemExit(f"--shard {a.shard}: want I/N with 0 <= I < N")
        build_embed(cache, jobs, models=tuple(m for m in a.embed_models.split(",") if m in ("ast", "clap")),
                    first=used_first(refs), shard=(si, sn))
        return
    if a.build == "index":
        build_index(refs, cache)
        return

    store = refdist.get_store(cache)
    out = Path(a.out)
    if a.validate:
        validate(store, cache, out, jobs, degradations=not a.no_degradations)
        return

    seeds = parse_seeds(a.seeds)
    if a.wav_dir:
        targets = _wav_targets(Path(a.wav_dir), a.family, store)
    else:
        from orb.score import EVENT_ROLES, TEXTURES

        roles = list(EVENT_ROLES) if a.roles.strip().lower() in ("", "all") else [r.strip() for r in a.roles.split(",") if r.strip()]
        bad = [r for r in roles if r not in EVENT_ROLES and r not in TEXTURES]
        if bad:
            raise SystemExit(f"unknown roles: {bad}")
        if a.textures:
            roles += [t for t in TEXTURES if t not in roles]
        targets = [(r, r, None) for r in roles]
    t0 = time.time()
    data = score_all(store, targets, seeds, jobs, a.embed)
    data["meta"] = {
        "seeds": seeds, "commit": _commit(), "cache": str(cache), "wav_dir": a.wav_dir, "embed": bool(a.embed),
        "wall_seconds": round(time.time() - t0, 1), "components": list(refdist.COMPONENTS),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "refdist.json").write_text(json.dumps(data, indent=1))
    old = json.loads(Path(a.compare).read_text()) if a.compare else None
    write_report(out, data, old)
    res = data["results"]
    def rank(n):  # fused is the ranking score; the signal score stands in where there is no embedding
        v = res[n].get("fused")
        return v if v is not None else (res[n]["combined"]["score"] or 0)

    for n in sorted(res, key=lambda n: -rank(n))[:10]:
        print(f"{n:22s} {rank(n)}", "; ".join(x["says"] for x in res[n]["reasons"]))
    print(f"{len(res)} scored, {len(data['excluded'])} excluded -> {out / 'refdist.md'} ({data['meta']['wall_seconds']} s)")


if __name__ == "__main__":
    main()
