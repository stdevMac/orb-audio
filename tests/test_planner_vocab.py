"""Token names and the name-based vocabulary remap (scripts/remap_planner_vocab.py).

The planner's token ids move when roles or textures are added; names do not.
A remapped checkpoint must keep every old token's row exactly, and so give the
very same logits on an old-vocabulary prompt once the ids are mapped.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from orb.grammar import MOODS  # noqa: E402
from orb.model import spec_tokenizer as st  # noqa: E402
from orb.model.planner import Planner  # noqa: E402
from orb.model.vocab_remap import id_map, names_of, remap_checkpoint, remap_rows, v9_names  # noqa: E402
from orb.score import EVENT_ROLES, TEXTURES  # noqa: E402

SMALL = dict(d=32, layers=2, heads=2, ctx=96, dropout=0.0)


def test_token_names_match_the_id_constants():
    names = st.token_names()
    assert len(names) == st.VOCAB_SIZE == len(set(names))
    assert names[65] == "byte:65" and names[st.PAD] == "pad" and names[st.SEP] == "sep"
    assert names[st.SPEC] == "spec" and names[st.S] == "s" and names[st.DIGIT + 7] == "digit:7"
    assert names[st.HEX + 10] == "hex:a" and names[st.GAIN + 15] == "gain:15"
    for i, t in enumerate(TEXTURES):
        assert names[st.tex_token(i)] == f"tex:{t}"
    for i, m in enumerate(MOODS):
        assert names[st.MOODVAL + i] == f"mood:{m}"
    for i, r in enumerate(EVENT_ROLES):
        assert names[st.ROLEVAL + i] == f"role:{r}"
    assert names[st.NOBED] == "nobed"


def test_v9_layout_is_frozen():
    v9 = v9_names()
    assert len(v9) == 468 == len(set(v9))
    assert v9[st.ROLEVAL] == "role:whoosh" and v9[461] == "role:bouncing_ball"
    assert v9[462:] == ["tex:ocean", "tex:stream", "tex:forest", "tex:night", "tex:traffic", "nobed"]
    # Tokens are only ever added: every v9 name still exists.
    assert not set(v9) - set(st.token_names())


def _grown(old: list[str]) -> list[str]:
    """A layout with two new roles (which moves the extended textures and no-bed) and two new families."""
    i = old.index("tex:ocean")
    return old[:i] + ["role:new_a", "role:new_b"] + old[i:] + ["tex:new_bed", "space", "space:hall", "dist:4"]


def _ckpt(names: list[str]) -> dict:
    torch.manual_seed(0)
    model = Planner(len(names), **SMALL)
    return {"model": {k: v.clone() for k, v in model.state_dict().items()}, "step": 7, "optimizer": {"x": 1},
            "config": {"model": SMALL}}


@pytest.mark.parametrize("new_fn", [_grown, lambda old: st.token_names()])
def test_remap_keeps_every_old_row(new_fn):
    old = v9_names()
    new = new_fn(old)
    ckpt = _ckpt(old)
    emb0 = ckpt["model"]["tok_emb.weight"].clone()
    report = remap_checkpoint(ckpt, new, old, noise=0.02, seed=0)
    emb = ckpt["model"]["tok_emb.weight"]
    assert emb.shape == (len(new), SMALL["d"]) and ckpt["model"]["head.weight"].shape == emb.shape
    assert torch.equal(ckpt["model"]["head.weight"], emb)
    assert ckpt["vocab"] == len(new) and ckpt["token_names"] == new and "optimizer" not in ckpt
    for i, j in id_map(old, new).items():
        assert torch.equal(emb[j], emb0[i]), old[i]
    assert report["kept"] == len(old) and not report["dropped"]
    # The checkpoint now names its own rows.
    assert names_of(ckpt) == new


def test_new_rows_start_from_their_family():
    old = v9_names()
    new = _grown(old)
    w = torch.randn(len(old), 16)
    out, report = remap_rows(w, old, new, noise=0.0)
    roles = [i for i, n in enumerate(old) if n.startswith("role:")]
    texs = [i for i, n in enumerate(old) if n.startswith("tex:")]
    gains = [i for i, n in enumerate(old) if n.startswith("gain:")]
    assert torch.allclose(out[new.index("role:new_a")], w[roles].mean(0), atol=1e-6)
    assert torch.allclose(out[new.index("tex:new_bed")], w[texs].mean(0), atol=1e-6)
    assert torch.allclose(out[new.index("space:hall")], w[texs].mean(0), atol=1e-6)  # spaces from textures
    assert torch.allclose(out[new.index("dist:4")], w[gains].mean(0), atol=1e-6)  # distances from gains
    assert set(report["fresh"]) == {"role<-role", "tex<-tex", "struct<-struct", "space<-tex", "dist<-gain"}
    noisy, _ = remap_rows(w, old, new, noise=0.02, generator=torch.Generator().manual_seed(0))
    assert not torch.equal(noisy[new.index("role:new_a")], noisy[new.index("role:new_b")])


def test_remapped_model_gives_the_old_logits():
    old = v9_names()
    new = _grown(old)
    ckpt = _ckpt(old)
    m_old = Planner(len(old), **SMALL)
    m_old.load_state_dict(ckpt["model"])
    remap_checkpoint(ckpt, new, old, seed=1)
    m_new = Planner(len(new), **SMALL)
    m_new.load_state_dict(ckpt["model"])
    m_old.eval(), m_new.eval()
    # A caption and the start of a spec that uses an extended texture and no-bed ids, which move.
    tok = st.SpecTokenizer()
    ids_old = tok.prompt("three knocks by the ocean") + [st.SPEC, st.DUR] + [st.DIGIT] * 5 + [
        st.TEX, old.index("tex:ocean"), st.MOOD, st.MOODVAL, st.EVENTS, st.EVENT, st.ROLEVAL + 5, st.T,
        st.TEX, old.index("nobed")]
    m = id_map(old, new)
    ids_new = [m[i] for i in ids_old]
    assert ids_new != ids_old
    with torch.no_grad():
        lo, _ = m_old(torch.tensor([ids_old]))
        ln, _ = m_new(torch.tensor([ids_new]))
    cols = torch.tensor([m[i] for i in range(len(old))])
    assert torch.allclose(ln[0][:, cols], lo[0], atol=1e-5, rtol=0)
    assert (ln[0][:, cols].argmax(-1) == lo[0].argmax(-1)).all()


def test_unknown_layout_needs_names():
    ckpt = _ckpt(v9_names()[:-1])
    with pytest.raises(ValueError, match="token_names"):
        names_of(ckpt)
