"""CPU tests for experiments/ca2/baselines14.py: every baseline passes the bench's leak checks on stub items for each
test it is a row of, and the write and read rules do what their one-line descriptions say on hand-built toys."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")  # CI installs neither transformers nor the [pretrained] extra

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from ca2 import baselines14 as BL  # noqa: E402
from ca2 import bench14 as B  # noqa: E402

TESTS = ("t1", "t3", "t4", "t5", "t6", "fc")


@pytest.fixture(scope="module")
def syn(tmp_path_factory):
    root = tmp_path_factory.mktemp("syn14b")
    B.write_synthetic(root, TESTS, 4)
    return root


CASES = [(c, t) for c in BL.ALL for t in c.tests]


@pytest.mark.parametrize("cls,test", CASES, ids=[f"{c.label()}-{t}" for c, t in CASES])
def test_baseline_passes_leak_checks(syn, cls, test):  # oracle-label rows get their labels from the bench
    r = B.leak_check(cls(), B.load_items(syn / test, "dev"), test)
    assert r["ok"], r


def test_every_test_has_rows_and_hypotheses():
    for t in TESTS:
        assert len([c for c in BL.ALL if t in c.tests]) >= 4, t
    assert all(c.hypothesis() for c in BL.ALL)
    assert len({c.label() for c in BL.ALL}) == len(BL.ALL)
    assert all(c.role in ("baseline", "reference", "chance") for c in BL.ALL)


# ----------------------------------------------------------------------------------------------- toy item
def toy(n=10, emb=None, words=None, ents=None, q_emb=None, q_words=(), idf=None, scores=None):
    E = 4
    spans = torch.tensor([[2 * j + 1, 2 * j + 3] for j in range(n)])
    T = 2 * n + 1
    emb = emb if emb is not None else B.unit(torch.randn(n, E, generator=torch.Generator().manual_seed(0)))
    words = words or [[j] for j in range(n)]
    ents = ents or [[] for _ in range(n)]
    t = {"spans": spans, "emb": emb, "back_emb": emb, "win_emb": emb, "idf_mean": torch.tensor(
        scores if scores is not None else [0.0] * n, dtype=torch.float32), "q_emb": q_emb if q_emb is not None
        else emb[0], "surprisal": torch.zeros(T + 3), "q_words_flat": torch.tensor(list(q_words), dtype=torch.long),
        "q_widf_flat": torch.tensor([1.0] * len(q_words))}
    t["words_flat"], t["words_off"] = B._flat(words)
    t["widf_flat"] = torch.tensor([1.0 if idf is None else idf.get(w, 1.0) for x in words for w in x])
    t["ents_flat"], t["ents_off"] = B._flat(ents)
    return B.DictSource(t, {"doc_end": T, "q_rows": [T, T + 3], "qn": 3, "n_foot": 0})


def kept(cls, src, offered, budget, rec=None, **kw):
    return B.run_write(cls(**kw), src, offered, budget, rec).idx.tolist()


def test_write_rules_on_a_toy():
    src = toy()
    off = [1, 2, 4, 5, 7, 9]
    assert kept(BL.KeepLatest, src, off, 3) == [5, 7, 9]
    assert kept(BL.EarliestFirst, src, off, 3) == [1, 2, 4]
    assert kept(BL.UniformStride, src, off, 3) == [1, 4, 7]
    r1, r2 = kept(BL.RandomEvict, src, off, 3), kept(BL.RandomEvict, src, off, 3)
    assert r1 == r2 and len(r1) == 3 and set(r1) <= set(off)
    assert kept(BL.Rarity, toy(scores=[5, 1, 9, 0, 3, 8, 2, 7, 6, 4]), list(range(10)), 3) == [2, 5, 7]


def test_dedup_replaces_near_duplicates():
    e = torch.eye(4)
    emb = torch.stack([e[0], e[1], B.unit(e[0] + 0.05 * e[2]), e[3], B.unit(e[1] + 0.05 * e[3])])
    src = toy(n=5, emb=emb)
    assert kept(BL.BgeDedup, src, list(range(5)), 5, th=0.9) == [2, 3, 4]       # 2 replaces 0, 4 replaces 1
    assert kept(BL.BgeDedup, src, list(range(5)), 5, th=0.999) == [0, 1, 2, 3, 4]
    assert kept(BL.BgeDedup, src, list(range(5)), 2, th=0.999) == [3, 4]        # keep-latest otherwise


def test_entity_repeat_and_form_detector():
    src = toy(n=5, ents=[[1], [2], [1, 2], [3], [3]])
    assert kept(BL.EntityRepeat, src, list(range(5)), 2) == [2, 4]
    e = torch.eye(4)
    emb = torch.stack([e[0], e[1], e[0], e[2], e[1]])
    assert kept(BL.FormDetector, toy(n=5, emb=emb), list(range(5)), 2) == [2, 4]


def _read(cls, src, offered, **kw):
    c = cls(**kw)
    st = B.run_write(c, src, offered, len(offered))
    s, g = c.read(st, B.QueryView(src))
    return st, s, g


def test_lexical_bm25_and_gates_by_hand():
    words = [[1, 2], [2, 3, 3], [4], [1, 5, 6, 7]]
    src = toy(n=4, words=words, q_words=(1, 3))
    _, s, _ = _read(BL.Lexical, src, [0, 1, 2, 3])
    assert s.tolist() == [0.5, 0.5, 0.0, 0.5]
    _, s, g = _read(BL.BM25, src, [0, 1, 2, 3])
    avg = np.mean([2, 3, 1, 4])
    bm = lambda f, L: f * 2.2 / (f + 1.2 * (0.25 + 0.75 * L / avg))  # noqa: E731
    assert s.tolist() == pytest.approx([bm(1, 2), bm(2, 3), 0.0, bm(1, 4)])
    assert g == pytest.approx(max(s.tolist()))
    e = torch.eye(4)
    emb = torch.stack([B.unit(e[0] + 0.2 * e[1]), B.unit(e[0] + 0.5 * e[1]), e[2], e[3]])
    src2 = toy(n=4, emb=emb, q_emb=e[0], words=words, q_words=(1, 3))
    _, c, g = _read(BL.GateMargin, src2, [0, 1, 2, 3])
    assert g == pytest.approx(float(c[0] - c[1]))
    _, _, g = _read(BL.GateLexical, src2, [0, 1, 2, 3])
    assert g == 0.5                                                # the top span (0) holds word 1 of {1, 3}
    _, _, g = _read(BL.Retriever, src2, [0, 1, 2, 3])
    assert g == pytest.approx(float(emb[0] @ e[0]))


def test_scene_hop_neighbours_and_latest_ties():
    e = torch.eye(4)
    # spans: 0 scene A, 1 statement, 2 scene B, 3 statement, 4 filler, 5 statement; the question describes scene B
    emb = torch.stack([e[0], B.unit(e[3] + 0.1 * e[0]), e[1], B.unit(e[3] + 0.1 * e[2]), e[2],
                       B.unit(e[3] + 0.11 * e[0])])
    src = toy(n=6, emb=emb, q_emb=B.unit(e[1] + 0.1 * e[3]))
    st, s, _ = _read(BL.SceneHop, src, [1, 3, 5])
    assert int(st.idx[int(s.argmax())]) == 3                       # the statement after scene B
    st, s, _ = _read(BL.Neighbours, src, [1, 3, 5], m=1)
    assert int(st.idx[int(s.argmax())]) in (1, 3)
    c = BL.SceneHop()
    stn = B.run_write(BL.Retriever(), src, [1, 3, 5], 3)
    with pytest.raises(PermissionError):
        stn.archive                                                # only rows declaring uses_archive
    st, s, _ = _read(BL.FullLatestTies, src, [1, 3, 5], eps=0.05)
    assert int(st.idx[int(s.argmax())]) == 5                       # 1, 3, 5 are near-ties; the latest wins
    st, s, _ = _read(BL.FullRetriever, src, [1, 3, 5])
    assert c.uses_archive and not BL.FullRetriever.uses_archive


def test_fifo_equals_keep_latest():
    """FIFO eviction and keep-latest-k are one rule: the store after the stream is the last k admitted."""
    src = toy(n=12)
    for b in (1, 3, 5):
        assert kept(BL.KeepLatest, src, list(range(12)), b) == list(range(12 - b, 12))


# ----------------------------------------------------------------------------------------------- follow-up rows
def test_lexical_dedup_replaces_restatements():
    words = [[1, 2, 3, 10], [4, 5, 6, 11], [1, 2, 3, 12], [7, 8, 9, 13], [4, 5, 6, 14]]
    src = toy(n=5, words=words)
    assert kept(BL.LexicalDedup, src, list(range(5)), 5, th=0.5) == [2, 3, 4]   # Jaccard 3/5 = 0.6 > 0.5
    assert kept(BL.LexicalDedup, src, list(range(5)), 5, th=0.7) == [0, 1, 2, 3, 4]
    assert kept(BL.LexicalDedup, src, list(range(5)), 2, th=0.7) == [3, 4]


def _scene_toy():
    e = torch.eye(6)
    # 0 scene A, 1 filler, 2 statement, 3 scene B, 4 filler, 5 statement, 6 scene A again, 7 filler, 8 statement
    stmt = B.unit(e[5] + 0.1 * e[4])
    emb = torch.stack([e[0], B.unit(e[3] + e[4]), stmt, e[1], B.unit(e[3] - e[4]), stmt, B.unit(e[0] + 0.3 * e[2]),
                       B.unit(e[3] - 0.9 * e[4]), stmt])          # 7 nearly repeats 4: an exact-ish repeat, excluded
    return toy(n=9, emb=emb, q_emb=B.unit(e[1] + 0.05 * e[5])), [2, 5, 8]


def test_scene_tag_gap_mode_and_oracle():
    src, off = _scene_toy()
    st, s, _ = _read(BL.SceneTag, src, off, mode="gap")
    assert int(st.idx[int(s.argmax())]) == 5                       # the statement after scene B
    assert st.extra("cnt").tolist() == [2, 2, 2]
    rec = {"labels": {"scene_spans": {"0": [0, 6], "1": [3]}}}
    c = BL.SceneTagOracle()
    sto = B.run_write(c, src, off, 3, rec)
    so, _ = c.read(sto, B.QueryView(src))
    assert int(sto.idx[int(so.argmax())]) == 5 and BL.SceneTagOracle.role == "reference"


def test_scene_tag_form_rule_finds_repeated_frames():
    src, off = _scene_toy()
    c = BL.SceneTag(mode="form", th=0.9)
    B.run_write(c, src, off, 3)
    assert c.found == [6]                                          # scene A re-entered: cos 0.96 to span 0
    c2 = BL.SceneTag(mode="form", th=0.99)
    B.run_write(c2, src, off, 3)
    assert c2.found == []


def test_new_entity_first_and_regex():
    src = toy(n=6, ents=[[1], [], [1], [2], [2, 3], []])
    t = dict(src._t)
    t["ent14_flat"], t["ent14_off"] = B._flat([[1], [], [], [2], [3], []])
    src = B.DictSource(t, src.struct)
    assert kept(BL.NewEntityFirst, src, list(range(6)), 2) == [0, 3]
    assert kept(BL.NewEntityFirst, src, list(range(6)), 5) == [0, 3, 4]
    assert kept(BL.NewEntityFirstRegex, src, list(range(6)), 5) == [0, 3, 4]


def test_latest_match_takes_the_latest_full_match():
    words = [[1, 3], [2], [1, 3, 9], [1], [1, 3]]
    src = toy(n=5, words=words, q_words=(1, 3))
    st, s, _ = _read(BL.LatestMatch, src, list(range(5)), th=1.0)
    assert int(st.idx[int(s.argmax())]) == 4
    st, s, _ = _read(BL.LatestMatch, src, [0, 1, 2, 3], th=0.5)
    assert int(st.idx[int(s.argmax())]) == 3                       # coverage 0.5 ≥ 0.5 × 1
