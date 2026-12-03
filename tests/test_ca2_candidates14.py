"""CPU tests for experiments/ca2/candidates14.py: every generation-0 candidate passes the bench's leak checks on stub
items, supersede replaces a planted restatement through its real write path, and each family's mechanism does what
its docstring says on a toy."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")  # CI installs neither transformers nor the [pretrained] extra

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from ca2 import baselines14 as BL  # noqa: E402
from ca2 import bench14 as B  # noqa: E402
from ca2 import candidates14 as C  # noqa: E402

TESTS = ("t1", "t3", "t4", "t5", "t6", "fc")


@pytest.fixture(scope="module")
def syn(tmp_path_factory):
    root = tmp_path_factory.mktemp("syn14c")
    B.write_synthetic(root, TESTS, 4)
    return root


CASES = [(c, t) for c in C.ALL for t in c.tests]


@pytest.mark.parametrize("cls,test", CASES, ids=[f"{c.label()}-{t}" for c, t in CASES])
def test_candidate_passes_leak_checks(syn, cls, test):
    r = B.leak_check(cls(), B.load_items(syn / test, "dev"), test)
    assert r["ok"], r


def test_hypotheses_and_hashes():
    for c in C.ALL:
        h = c.hypothesis()
        assert h and "\n" not in h and h.endswith(".")
    assert len({B.code_hash(c) for c in C.ALL}) == len(C.ALL)


def _t1(index=0):
    t, s, r = B.synthetic_item("t1", "dev", index)
    return B.DictSource(t, s), r


def test_supersede_replaces_planted_restatements():
    """Synthetic T1: the early blocks' pools carry the entity, the late blocks' the value. With a budget of one entry
    per entity, supersede keeps exactly each entity's latest statement; keep-latest does not."""
    for index in range(4):
        src, rec = _t1(index)
        lab = rec["labels"]
        st_idx, ents = lab["statements"], lab["entity"]
        latest = {e: j for j, e in zip(st_idx, ents)}
        cand = C.Supersede(key_tap=1, val_tap=4, th_key=0.6, th_val=0.9)
        store = B.run_write(cand, src, st_idx, len(latest))
        assert sorted(store.idx.tolist()) == sorted(latest.values())
        ops = [o.op for o in store.log]
        assert ops.count("evict") == len(st_idx) - len(latest)    # one replacement per restatement
        q = B.QueryView(src)
        s, _ = cand.read(store, q)
        assert int(store.idx[int(torch.as_tensor(s).argmax())]) == lab["current"]
        kl = B.run_write(BL.KeepLatest(), src, st_idx, len(latest))
        assert sorted(kl.idx.tolist()) != sorted(latest.values())
    # with value matching switched off (th_val below every cosine) nothing is superseded: keep-latest
    src, rec = _t1(0)
    st_idx = rec["labels"]["statements"]
    a = B.run_write(C.Supersede(key_tap=1, val_tap=4, th_key=0.6, th_val=-2.0), src, st_idx, 6).idx.tolist()
    b = B.run_write(BL.KeepLatest(), src, st_idx, 6).idx.tolist()
    assert a == b


def test_supersede_tail_values_and_gate_eviction():
    src, rec = _t1(1)
    st_idx = rec["labels"]["statements"]
    s1 = B.run_write(C.Supersede(key_tap=1, val_tap=4, val_from="tail", th_key=0.6, th_val=0.9), src, st_idx, 6)
    assert len(s1) <= 6
    s2 = B.run_write(C.SupersedeGate(key_tap=1, val_tap=4, th_key=2.0, th_val=0.9, tau=16), src, st_idx, 3)
    # no supersession (th_key > 1): the store holds the 3 most novel admitted under least-novel eviction
    nov = src.get("nov16")
    sc = {j: float(nov[int(src.spans[j, 0]):int(src.spans[j, 1])].mean()) for j in st_idx}
    assert len(s2) == 3 and set(s2.idx.tolist()) <= set(st_idx)
    ex = [s2._entries[int(i)]["nov"] for i in s2.idx]
    assert ex == pytest.approx([sc[int(i)] for i in s2.idx], abs=1e-3)


def test_write_gate_keeps_the_most_novel():
    t, s, r = B.synthetic_item("t5", "dev", 0)
    src = B.DictSource(t, s)
    n = src.n
    nov = t["nov64"].clone()
    span_mean = torch.tensor([float(nov[int(a):int(b)].mean()) for a, b in t["spans"].tolist()])
    st = B.run_write(C.WriteGate(tau=64), src, list(range(n)), 5)
    want = sorted(span_mean.topk(5).indices.tolist())
    assert sorted(st.idx.tolist()) == want


def test_context_tag_uses_the_tag_after_a_content_hit():
    t, s, r = B.synthetic_item("t3", "dev", 0)
    lab = r["labels"]
    D = t["tag"].shape[-1]
    scene_vec = torch.eye(D)[:4] * 3
    for j, sc in zip(lab["statements"], lab["scene"]):
        t["tag"][j, 4] = scene_vec[sc]
    T = s["T"]
    a, b = s["q_rows"]
    t["deep"][a:b] = scene_vec[lab["queried_scene"]] + 0.01
    t["q_mean"] = torch.zeros(D)
    src = B.DictSource(t, s)
    c = C.ContextTag(band=4, cue="qstate", lam=10.0, k=10)
    st = B.run_write(c, src, lab["statements"], len(lab["statements"]))
    sc, _ = c.read(st, B.QueryView(src))
    top = int(st.idx[int(sc.argmax())])
    assert lab["scene"][lab["statements"].index(top)] == lab["queried_scene"]
    c0 = C.ContextTag(band=4, cue="qstate", lam=0.0, k=10)
    sc0, _ = c0.read(st, B.QueryView(src))
    assert torch.allclose(sc0[sc0 > -5], st.retriever(B.QueryView(src))[sc0 > -5])


def test_comparator_agreement_by_hand():
    t, s, r = B.synthetic_item("t4", "dev", 0)
    src = B.DictSource(t, s)
    lab = r["labels"]
    c = C.Comparator(tap=4, contrast="all", centre="store")
    st = B.run_write(c, src, lab["statements"], len(lab["statements"]))
    q = B.QueryView(src)
    sc, g = c.read(st, q)
    rr = st.feat("pool", block=4)
    m = rr.mean(0)
    cos = B.unit(rr - m) @ B.unit(q.last[4] - m)
    top = int(st.retriever(q).argmax())
    others = torch.cat([cos[:top], cos[top + 1:]])
    assert g == pytest.approx(float(cos[top] - others.mean()), abs=1e-5)
    _, gz = C.Comparator(tap=4, contrast="z").read(st, q)
    assert np.isfinite(gz)


def test_separation_slots_dense_and_sparse():
    src, rec = _t1(2)
    st_idx = rec["labels"]["statements"]
    for cls in (C.Separation, C.SeparationDense):
        for th in (-1.0, 0.5, 2.0):
            st = B.run_write(cls(th=th, dense_tap=1), src, st_idx, 5)
            assert len(st) <= 5
    # th above every cosine: each span opens a slot until the store is full, then collides (5 slots used)
    st = B.run_write(C.SeparationDense(th=2.0, dense_tap=1), src, st_idx, 5)
    assert len(st) == 5
    # th below every cosine: every span is merged into the first slot: one entry, the latest statement
    st = B.run_write(C.SeparationDense(th=-2.0, dense_tap=1), src, st_idx, 5)
    assert st.idx.tolist() == [st_idx[-1]]


def test_what_heads_rerank_and_fit(syn):
    t, s, r = B.synthetic_item("t6", "dev", 0)
    src = B.DictSource(t, s)
    c = C.WhatHeads(heads="0.1,1.0", k=5, lam=1.0)
    st = B.run_write(c, src, list(range(src.n)), src.n)
    sc, _ = c.read(st, B.QueryView(src))
    assert (sc > -5).sum() == 5
    fit = B.fit_row(C.WhatHeads, {}, B.load_items(syn / "t6", "dev"), "t6")
    assert fit["how"] == "own fit" and len(fit["params"]["heads"].split(",")) == 3


# ----------------------------------------------------------------------------------------------- generation 1
def _event_toy(planted="nov16", q_scene=1, scenes=((6, 0), (10, 1)), statements=(9, 12), n=14):
    """Filler 0 … 5 (signal constant 0.1), scene sentences with a high signal, statements of one form after them."""
    E = 8
    e = torch.eye(E)
    lens = [3] * n
    starts = [1 + 3 * j for j in range(n)]
    spans = torch.tensor([[a, a + l] for a, l in zip(starts, lens)])
    T = starts[-1] + lens[-1]
    g = torch.Generator().manual_seed(0)
    emb = B.unit(torch.randn(n, E, generator=g) * 0.3 + e[4])
    for k, j in enumerate(statements):                             # one form; later ones lean to the question's e6
        emb[j] = B.unit(e[7] + 0.05 * (k + 1) * e[6])
    sig = {k: torch.full((T + 4,), 0.1) for k in ("nov4", "nov16", "nov64", "surprisal")}
    for j, c in scenes:
        emb[j] = e[c]
        a, b = spans[j].tolist()
        if planted in sig:
            sig[planted][a:b] = 5.0
    t = {"spans": spans, "emb": emb, "q_emb": B.unit(e[q_scene] + 0.05 * e[7] + 0.05 * e[6]), "idf_mean": torch.full((n,), 0.1),
         "rglru": torch.full((2, T + 4), 0.1), "pool": torch.randn(3, n, E, generator=g),
         "q_last": torch.randn(3, E, generator=g), "q_pool": torch.randn(3, E, generator=g), **sig}
    if planted == "idf_mean":
        for j, _ in scenes:
            t["idf_mean"][j] = 5.0
    return B.DictSource(t, {"doc_end": T, "q_rows": [T, T + 4], "qn": 4, "n_foot": 0, "n_blocks": 3}), list(statements)


def _top(c, src, off):
    st = B.run_write(c, src, off, len(off))
    s, g = c.read(st, B.QueryView(src))
    return int(st.idx[int(torch.as_tensor(s).argmax())]), st, g


def test_event_tag_picks_the_planted_scene_sentence():
    src, off = _event_toy()
    c = C.EventTag(tau=16, mode="quant", th=0.9)
    top, st, _ = _top(c, src, off)
    assert c.found == [6, 10] and top == 12                        # tagged with scene B, which the question names
    assert torch.allclose(st.extra("tag")[0], src.get("emb")[6]) and st.extra("cnt").tolist() == [1, 2]
    src2, _ = _event_toy(q_scene=0)
    assert _top(C.EventTag(tau=16), src2, off)[0] == 9
    c4 = C.EventTag(tau=4, mode="z", th=0.9)                       # the planted signal is on τ = 16 only
    _top(c4, src, off)
    assert c4.found == []


def test_gated_slow_tag_limits_and_state_variant():
    src, off = _event_toy()
    t_small = _top(C.GatedSlowTag(tau=16, tau_s=0.05), src, off)
    t_ev = _top(C.EventTag(tau=16), src, off)
    assert t_small[0] == t_ev[0] == 12
    assert torch.allclose(t_small[1].extra("tag"), t_ev[1].extra("tag"), atol=1e-6)    # τ_s → 0: the last event
    _, st, _ = _top(C.GatedSlowTag(tau=16, tau_s=1e6), src, off)
    e = src.get("emb")
    assert torch.allclose(st.extra("tag")[1], (e[6] + e[10]) / 2, atol=1e-4)            # τ_s → ∞: the mean of events
    c = C.GatedSlowState(tau=16, block=1, cue="qpool")
    top, st, _ = _top(c, src, off)
    assert c.found == [6, 10] and top in off and st.extra("tag").shape == (2, 8)


def test_scene_gate_scores_the_top_statements_scene():
    src, off = _event_toy(statements=(9, 12))
    _, _, g_match = _top(C.SceneGate(tau=16), src, off)
    src2, _ = _event_toy(q_scene=2)                                # the question's scene is in no scene sentence
    _, _, g_miss = _top(C.SceneGate(tau=16), src2, off)
    assert g_match > g_miss
    src3, _ = _event_toy(scenes=())                                # no event: no tag
    assert _top(C.SceneGate(tau=16), src3, off)[2] == -2.0


def test_stand_ins_share_the_rule_with_another_signal():
    src, off = _event_toy(planted="surprisal")
    c = BL.SceneTagSurprisal()
    assert _top(c, src, off)[0] == 12 and c.found == [6, 10]
    assert _top(C.EventTag(tau=16), src, off)[1].extra("cnt").tolist() == [0, 0]
    src_r, _ = _event_toy(planted="idf_mean")
    r = BL.SceneTagRarity()
    assert _top(r, src_r, off)[0] == 12 and r.found == [6, 10]
