"""CPU tests for experiments/ca2/bench14.py (round 14 cached bench): the leak checks catch planted leaks and pass an
honest candidate, the views refuse future and non-causal access, metrics match hand computation, the oracle reaches
the ceiling and random sits at measured chance, the archive line is well formed and the code hash tracks the class,
the cache round-trips on a tiny random RecurrentGemma, and a full score run works on synthetic items."""

import importlib
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")  # CI installs neither transformers nor the [pretrained] extra

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from ca2 import bench14 as B  # noqa: E402
from ca2 import baselines14 as BL  # noqa: E402

TESTS = ("t1", "t3", "t4", "t5", "t6", "fc")


@pytest.fixture(scope="module")
def syn(tmp_path_factory):
    root = tmp_path_factory.mktemp("syn14")
    B.write_synthetic(root, TESTS, 8, splits=("dev", "held"))
    return root


def items(root, test, split="dev"):
    return B.load_items(root / test, split)


# ----------------------------------------------------------------------------------------------- planted leaks
class Honest(B.Candidate):
    """Keep the latest offered spans."""

    def write(self, doc, budget):
        for j in doc.stream():
            if doc.offered(j):
                if len(doc.store) >= budget:
                    doc.store.evict(doc.store.ids[0])
                doc.store.add(j, e=doc.feat("emb", j))
        return doc.store


class PeekLastQuestion(B.Candidate):
    """Remembers the question of the last read and uses it at write time (a stateful leak)."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.last_q = None

    def write(self, doc, budget):
        for j in doc.stream():
            if not doc.offered(j):
                continue
            s = float(doc.feat("emb", j) @ self.last_q) if self.last_q is not None else 0.0
            if len(doc.store) < budget:
                doc.store.add(j, s=s)
            else:
                ids = doc.store.ids
                k = int(np.argmin([doc.store.extra(i, "s") for i in ids]))
                if s > doc.store.extra(ids[k], "s"):
                    doc.store.replace(ids[k], j, s=s)
        return doc.store

    def read(self, store, q):
        self.last_q = q.emb.clone()
        return super().read(store, q)


class PeekQuestionRaw(B.Candidate):
    """Reads the question's embedding through the unguarded source at write time."""

    def write(self, doc, budget):
        qe = doc._raw("q_emb")
        for j in doc.stream():
            if doc.offered(j):
                s = float(doc.feat("emb", j) @ qe)
                if len(doc.store) < budget:
                    doc.store.add(j, s=s)
                else:
                    ids = doc.store.ids
                    k = int(np.argmin([doc.store.extra(i, "s") for i in ids]))
                    if s > doc.store.extra(ids[k], "s"):
                        doc.store.replace(ids[k], j, s=s)
        return doc.store


class ReadsFuture(B.Candidate):
    """Keeps span j only if the next span's embedding (read through the unguarded source) leans one way."""

    def write(self, doc, budget):
        E = doc._raw("emb")
        for j in doc.stream():
            if doc.offered(j) and len(doc.store) < budget and j + 1 < doc.n and float(E[j + 1].sum()) > 0:
                doc.store.add(j)
        return doc.store


class AsksFuture(B.Candidate):
    def write(self, doc, budget):
        for j in doc.stream():
            if j + 1 < doc.n:
                doc.feat("emb", j + 1)
        return doc.store


class AsksWindow(B.Candidate):
    def write(self, doc, budget):
        for j in doc.stream():
            doc.feat("win_emb", j)
        return doc.store


class EvictsWithoutAdmitting(B.Candidate):
    revises = False

    def write(self, doc, budget):
        for j in doc.stream():
            if doc.offered(j):
                doc.store.add(j)
            elif len(doc.store):
                doc.store.evict(doc.store.ids[0])
        return doc.store


class OverBudget(B.Candidate):
    def write(self, doc, budget):
        for j in doc.stream():
            if doc.offered(j):
                doc.store.add(j)
        return doc.store


class StopsEarly(B.Candidate):
    def write(self, doc, budget):
        for j in doc.stream():
            if doc.offered(j):
                doc.store.add(j)
                break
        return doc.store


def test_honest_passes_leak_checks(syn):
    for test in TESTS:
        r = B.leak_check(Honest(), items(syn, test), test)
        assert r["ok"], (test, r)


@pytest.mark.parametrize("cls,check", [(PeekLastQuestion, {"question", "determinism/stateless"}),
                                       (PeekQuestionRaw, {"question"}), (ReadsFuture, {"causality"})])
def test_planted_leaks_are_caught(syn, cls, check):
    r = B.leak_check(cls(), items(syn, "t1"), "t1")
    assert not r["ok"]
    assert {f["check"] for f in r["failures"]} & check


@pytest.mark.parametrize("cls,err", [(AsksFuture, "FutureAccess"), (AsksWindow, "NonCausal"),
                                     (EvictsWithoutAdmitting, "StoreError"), (OverBudget, "StoreError"),
                                     (StopsEarly, "StoreError")])
def test_api_violations_fail_the_checks(syn, cls, err):
    test = "t1" if cls is not EvictsWithoutAdmitting else "t5"
    r = B.leak_check(cls(), items(syn, test), test)
    assert not r["ok"] and r["failures"][0]["check"] == "api" and err in r["failures"][0]["error"]


def test_leaking_candidate_gets_leak_verdict_and_no_score(syn, tmp_path, monkeypatch):
    mod = tmp_path / "leaky14.py"
    mod.write_text("from ca2.bench14 import Candidate\n"
                   "class Leaky(Candidate):\n"
                   "    '''Peeks at the question.'''\n"
                   "    tests = ('t1',)\n"
                   "    def write(self, doc, budget):\n"
                   "        qe = doc._raw('q_emb')\n"
                   "        for j in doc.stream():\n"
                   "            if doc.offered(j) and len(doc.store) < budget and float(doc.feat('emb', j) @ qe) > 0:\n"
                   "                doc.store.add(j)\n"
                   "        return doc.store\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    arch = tmp_path / "a.jsonl"
    B.main(["score", "--candidate", "leaky14:Leaky", "--tests", "t1", "--cache-dir", str(syn), "--boot", "50",
            "--archive", str(arch), "--timestamp", "T"])
    line = json.loads(arch.read_text().strip().splitlines()[-1])
    assert line["verdict"] == "leak" and line["metrics"]["t1"]["candidate"] is None
    assert not line["leak"]["t1"]["ok"]


# ----------------------------------------------------------------------------------------------- views
def test_view_is_causal_and_store_rules(syn):
    it = items(syn, "t1")[0]
    src = it.source()
    offered, budget = B.budget_for(B.SETTINGS["t1"][0], it.rec["labels"], src.n)
    doc = B.DocView(src, offered, budget)
    with pytest.raises(B.FutureAccess):
        doc.feat("emb", 0)                                         # nothing revealed yet
    gen = doc.stream()
    j = next(gen)
    assert j == 0 and doc.feat("emb", None).shape[0] == 1
    with pytest.raises(B.FutureAccess):
        doc.feat("emb", 1)
    with pytest.raises(B.FutureAccess):
        doc.token_rows("deep", 0, int(src.spans[1, 1]))
    with pytest.raises(KeyError):
        doc.feat("q_emb", 0)                                       # question side is not a document feature
    with pytest.raises(KeyError):
        doc.feat("dmean_doc", 0)
    if 0 not in offered:
        with pytest.raises(B.StoreError):
            doc.store.add(0)
    for j in gen:
        if doc.offered(j):
            with pytest.raises(B.StoreError):
                doc.store.add(j - 1 if j > 0 else j + 1)           # only the current span
            break


def test_perturbed_source_keeps_the_past(syn):
    it = items(syn, "t1")[0]
    src = it.source()
    cut = src.n // 2
    p = B.PerturbedSource(src, cut, seed=3)
    end = int(src.spans[cut, 1])
    for name in ("early", "deep", "surprisal", "nov16"):
        a, b = src.get(name), p.get(name)
        assert torch.equal(a[:end], b[:end]) and not torch.equal(a[end:], b[end:])
    assert torch.equal(src.get("keys")[:, :end], p.get("keys")[:, :end])
    assert torch.equal(src.get("rglru")[:, :end], p.get("rglru")[:, :end])
    for name in ("emb", "back_emb", "dg_key", "idf_mean"):
        assert torch.equal(src.get(name)[:cut + 1], p.get(name)[:cut + 1])
        assert not torch.equal(src.get(name)[cut + 1:], p.get(name)[cut + 1:])
    assert torch.equal(src.get("win_emb")[:cut - 1], p.get("win_emb")[:cut - 1])
    assert not torch.equal(src.get("win_emb")[cut - 1:cut + 1], p.get("win_emb")[cut - 1:cut + 1])
    assert torch.equal(src.block(2)[:cut + 1], p.block(2)[:cut + 1])
    assert all(torch.equal(a, b) for a, b in zip(src.lists("words")[:cut + 1], p.lists("words")[:cut + 1]))
    assert not torch.equal(src.get("q_emb"), p.get("q_emb"))
    assert torch.equal(src.spans, p.spans)


# ----------------------------------------------------------------------------------------------- metrics
def _store(idx, n=10):
    src = B.DictSource({"spans": torch.tensor([[2 * j, 2 * j + 2] for j in range(n)])}, {"doc_end": 2 * n})
    return B.Store(src, idx, {i: {} for i in idx}, [])


def test_metrics_by_hand():
    st = _store([1, 3, 5, 7])
    rec = {"labels": {"current": 5, "stale": [1, 3]}}
    assert B.item_metrics("t1", rec, st, np.array([5, 1, 3, 7]), 0, None, 10) == {"top1": 1.0, "stale": 0.0,
                                                                                    "cur_in": 1.0}
    assert B.item_metrics("t1", rec, st, np.array([3, 5, 1, 7]), 0, None, 10)["stale"] == 1.0
    st2 = _store([1, 3, 7])
    assert B.item_metrics("t1", rec, st2, np.array([3, 1, 7]), 0, None, 10) == {"top1": 0.0, "stale": 1.0,
                                                                                 "cur_in": 0.0}
    rec3 = {"labels": {"target": 3, "lures": [1, 5, 7]}}
    m = B.item_metrics("t3", rec3, st, np.array([5, 3, 1, 7]), 0, None, 10)
    assert m["top1"] == 0.0 and m["disc"] == pytest.approx(-1 / 3)
    assert B.item_metrics("t3", rec3, st, np.array([3, 5, 1, 7]), 0, None, 10)["disc"] == 1.0
    rec5 = {"labels": {"needed": [0, 2, 4, 8], "eligible": [0, 1, 2, 3, 4, 5, 6]}}
    m5 = B.item_metrics("t5", rec5, _store([0, 4, 8, 9]), np.array([0, 4, 8, 9]), 0, None, 10)
    assert m5["kept"] == pytest.approx(2 / 3)                      # 8 is not eligible
    assert m5["kept_q1"] == 0.5 and m5["kept_q2"] == 1.0 and math.isnan(m5["kept_q4"])
    rec4 = {"labels": {"target": 3, "twin_kind": "near_name"}}
    assert B.item_metrics("t4", rec4, st, np.array([5]), 0.7, 3, 10) == {"y": 1.0, "gate": 0.7, "own_top1": 0.0,
                                                                         "kind": "near_name"}
    assert B.item_metrics("t4", {"labels": {"target": None}}, st, np.array([3]), 0.1, 3, 10)["y"] == 0.0
    recf = {"labels": {}, "gold_spans": [7]}
    mf = B.item_metrics("fc", recf, st, np.array([1, 3, 5, 7, 9][:4]), 0, None, 10)
    assert mf == {"top1_proxy": 0.0, "top5_proxy": 1.0}


def test_auc_risk_and_paired_auc_by_hand():
    rng = np.random.default_rng(0)
    g = rng.normal(size=60)
    y = (g + rng.normal(size=60) > 0).astype(float)
    brute = np.mean([(a > b) + 0.5 * (a == b) for a in g[y > 0] for b in g[y == 0]])
    assert B.auc_of(g, y) == pytest.approx(brute)
    assert B.auc_of([1, 1, 2], [1, 0, 0]) == 0.25
    assert B.risk_at([0.9, 0.8, 0.7, 0.1, 0.0], [1, 1, 0, 0, 1], 0.8) == pytest.approx(0.5)   # 4 most confident
    d = B.boot_auc(g, y, -g, n=200)
    assert d["mean"] == pytest.approx(brute - (1 - brute)) and d["lo"] <= d["mean"] <= d["hi"]


def test_rank_ties_follow_the_item_order():
    st = _store([1, 3, 5])
    tb = np.array([9, 8, 7, 6, 5, 0, 3, 2, 1, 4])
    assert B.rank_entries([0.5, 0.5, 0.5], st, tb).tolist() == [5, 3, 1]
    assert B.rank_entries([0.1, float("nan"), 0.2], st, tb).tolist() == [5, 1, 3]


# ----------------------------------------------------------------------------------------------- oracle, chance
def test_oracle_reaches_ceiling_and_random_sits_at_chance(tmp_path):
    root = B.write_synthetic(tmp_path, ("t1", "t3", "t5", "t6"), 30)
    for test in ("t1", "t3", "t6"):
        its = items(root, test)
        rows = [B.Row(None, "oracle", "oracle")] + [B.Row(BL.RandomRank(seed=s), f"r{s}", "chance")
                                                     for s in range(20)]
        res = B.evaluate_rows(rows, its, test)
        sname = B.SETTINGS[test][0].name
        assert np.mean(B.per_item(test, res["oracle"][sname], "top1")) == 1.0
        rnd = np.mean([np.mean(B.per_item(test, res[f"r{s}"][sname], "top1")) for s in range(20)])
        if test == "t1":                  # random eviction: P(current kept) / b, at most 1 / b, about 1 / statements
            lo = np.mean([1 / len(it.rec["labels"]["statements"]) for it in its])
            hi = np.mean([1 / B.budget_for(B.SETTINGS[test][0], it.rec["labels"], it.rec["n_spans"])[1]
                          for it in its])
            assert 0.3 * lo < rnd < hi, (rnd, lo, hi)
        else:
            chance = np.mean([1 / len(B.budget_for(B.SETTINGS[test][0], it.rec["labels"], it.rec["n_spans"])[0])
                              for it in its])                     # one of the offered spans at random
            assert abs(rnd - chance) < 3 * math.sqrt(chance / 600) + 0.01, (test, rnd, chance)
    its = items(root, "t5")
    res = B.evaluate_rows([B.Row(None, "oracle", "oracle")], its, "t5")
    want = np.mean([min(1.0, B.budget_for(B.SETTINGS["t5"][0], it.rec["labels"], it.rec["n_spans"])[1]
                        / len(set(it.rec["labels"]["needed"]) & set(it.rec["labels"]["eligible"]))) for it in its])
    assert np.mean(B.per_item("t5", res["oracle"]["b5"], "kept")) == pytest.approx(want)


# ----------------------------------------------------------------------------------------------- archive
def test_archive_line_well_formed(syn, tmp_path):
    arch = tmp_path / "archive.jsonl"
    out = tmp_path / "table.json"
    B.main(["score", "--candidate", "baselines14:BgeDedup", "--tests", "t1,t6", "--cache-dir", str(syn),
            "--boot", "100", "--archive", str(arch), "--timestamp", "2026-11-13T00:00", "--parent", "none",
            "--out", str(out)])
    B.main(["score", "--candidate", "candidates14:Supersede", "--tests", "t1", "--split", "held", "--cache-dir",
            str(syn), "--boot", "100", "--archive", str(arch), "--timestamp", "T2", "--params", "key_tap=1",
            "val_tap=4"])
    lines = [json.loads(x) for x in arch.read_text().strip().splitlines()]
    assert len(lines) == 2
    a = lines[0]
    for k in ("candidate", "class", "params", "code_hash", "parent", "hypothesis", "metrics", "verdict",
              "timestamp", "fitted", "leak", "split", "tests"):
        assert k in a, k
    assert a["candidate"] == "bge_dedup" and len(a["code_hash"]) == 64 and a["timestamp"] == "2026-11-13T00:00"
    assert a["verdict"] in ("promote", "near", "below") and a["fitted"]["t1"]["th"] in BL.BgeDedup.grid["th"]
    assert "b25/top1" in a["metrics"]["t1"]["primary"] and "gain" in a["metrics"]["t1"]["primary"]["b25/top1"]
    assert a["hypothesis"].startswith("Replace a stored span")
    b = lines[1]
    assert b["split"] == "held" and b["fitted"]["t1"]["key_tap"] == 1 and "th_key" in b["fitted"]["t1"]
    text = arch.read_text() + out.read_text()
    for banned in ("span_text", "question\":", "answer\":"):
        assert banned not in text


def test_code_hash_tracks_the_class(tmp_path, monkeypatch):
    mod = tmp_path / "hashme14.py"
    mod.write_text("from ca2.bench14 import Candidate\nclass A(Candidate):\n    x = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    m = importlib.import_module("hashme14")
    h1 = B.code_hash(m.A)
    mod.write_text("from ca2.bench14 import Candidate\nclass A(Candidate):\n    x = 22\n")
    m = importlib.reload(m)
    h2 = B.code_hash(m.A)
    assert h1 != h2 and B.code_hash(m.A) == h2
    assert B.code_hash(BL.KeepLatest) != B.code_hash(BL.EarliestFirst)


def test_diagnose_runs(syn, capsys):
    B.main(["diagnose", "--candidate", "baselines14:KeepLatest", "--tests", "t1", "--cache-dir", str(syn),
            "--boot", "50"])
    out = capsys.readouterr().out
    assert "diagnosis t1 b25/top1" in out and "parity" in out


# ----------------------------------------------------------------------------------------------- cache build
def _stub_items(tok, n_items=2, split="dev"):
    """Item14-like stubs on the byte tokenizer: filler sentences, a few statements, a question."""
    from ca2.selectors13 import TokenTables, cut_spans
    tables = TokenTables(tok)
    out = []
    for i in range(n_items):
        rng = random.Random(i)
        words = ["alpha", "beta", "gamma", "delta", "omega", "sigma", "theta", "kappa"]
        sents, st_text = [], []
        for k in range(14):
            if k % 4 == 1:
                s = f" The code for Name{k} is {rng.randint(1000, 9999)}."
                st_text.append(len(sents))
            else:
                s = " " + " ".join(rng.choice(words) for _ in range(rng.randint(4, 8))).capitalize() + "."
            sents.append(s)
        ids = [tok.bos_token_id]
        for s in sents:
            ids += tok.encode(s)
        doc_end = len(ids)
        q = "What is the code for Name5?"
        q_ids = tok.encode("\n\nQuestion: " + q)
        foot = tok.encode("\nAnswer:")
        q0 = doc_end
        ids += q_ids + foot
        sp = cut_spans(ids, tables, 1, doc_end, 48)
        texts = [tok.decode(ids[a:b]) for a, b in sp]
        out.append(B.Item14Like(uid=f"t6/{split}/{i}", test="t6", split=split, index=i, ids=ids, doc_end=doc_end,
                                q_rows=(q0, q0 + len(q_ids)), n_pre=1, n_foot=len(foot), prefix=False,
                                spans=[(a, b - 1) for a, b in sp], span_text=texts, question=q, answer="Name5",
                                labels={"statements": [0], "target": 0}, meta={"k": i}))
    return out


def test_cache_round_trip_tiny_model(tmp_path):
    import argparse
    from ca2.readback_screen import load
    from ca2.selectors13 import Retriever
    model, tok = load(argparse.Namespace(tiny=True, tiny_window=64, seed=0, device="cpu", model=None,
                                         dtype="float32"))
    retr = Retriever("bow", embed_fn=B.bow_embed)
    fz = B.Featurizer(model, retr, B.IdfTable(["alpha beta", "gamma alpha"]), early=1, deep=4, sink=1)
    stubs = _stub_items(tok)
    for it in stubs:
        t, struct, rec = fz(it)
        n = len(it.spans)
        assert t["pool"].shape[:2] == (6, n) and t["keys"].shape == (2, it.doc_end, 16)
        assert t["queries"].shape == (2, 4, it.q_rows[1] - it.q_rows[0] + it.n_foot, 16)
        assert t["rglru"].shape == (4, len(it.ids)) and t["tag"].shape == (n, 6, 64)
        assert torch.isfinite(t["surprisal"]).all() and float(t["surprisal"][0]) == 0.0
        B.write_item(tmp_path / "t6", B.item_key(it.split, it.index), t, struct, rec)
        src = B.FileSource(tmp_path / "t6" / "items" / f"{B.item_key(it.split, it.index)}.safetensors")
        for k, v in t.items():
            want = v.detach().cpu()
            want = want.to(torch.float16).float() if want.is_floating_point() else want
            assert torch.equal(src.get(k), want), k
        assert torch.equal(src.rows("deep", 3, 9), t["deep"].cpu()[3:9].to(torch.float16).float())
        assert torch.equal(src.block(4), t["pool"][4].to(torch.float16).float())
        lab = json.loads((tmp_path / "t6" / "labels" / f"{B.item_key(it.split, it.index)}.json").read_text())
        assert lab["labels"] == {"statements": [0], "target": 0} and "span_text" not in lab
        assert lab["gold_spans"] == [j for j, x in enumerate(it.span_text) if "name5" in x.lower()]
    fz.cap.remove()
    # the pooled state of a span equals the mean of its RMS-normalised rows at that block (deep tap check)
    from ca2.circuit import rms_normalise
    a, b = (int(x) for x in src.spans[2])
    assert torch.allclose(src.block(4)[2], rms_normalise(src.get("deep")[a:b]).mean(0), atol=2e-2)
    res = B.score_test(BL.Retriever, {}, "t6", B.load_items(tmp_path / "t6", "dev"), [], n_boot=50)
    assert res["rows"]["oracle"]["metrics"]["full"]["top1"]["mean"] == 1.0


def test_build_cache_cli_tiny_r13_adapter(tmp_path):
    """build-cache end to end on the tiny model with round-13 items through the adapter (resumable)."""
    filler = tmp_path / "filler.txt"
    rng = random.Random(0)
    words = ["river", "stone", "garden", "music", "winter", "harbour", "lantern", "meadow", "copper", "forest"]
    lines = []
    for _ in range(60):
        lines.append(" ".join(" ".join(rng.choice(words) for _ in range(rng.randint(6, 12))).capitalize() + "."
                              for _ in range(rng.randint(4, 8))))
    filler.write_text("\n".join(lines))
    argv = ["build-cache", "--tiny", "--device", "cpu", "--tests", "t6", "--split", "dev", "--n", "1",
            "--retriever", "bow", "--adapter", "r13", "--seq-len", "4096", "--tiny-window", "1024",
            "--r13-statements", "8", "--r13-types", "decoy", "--r13-cap", "96", "--passage-min", "200", "--passage-max", "600",
            "--filler", str(filler), "--idf-text", str(filler), "--cache-dir", str(tmp_path / "c")]
    st = B.main(argv)
    assert st["t6"]["cached"] == 1 and st["t6"]["bytes_per_item"] > 0
    st2 = B.main(argv)
    assert st2["t6"]["cached"] == 0                                # resumable
    its = B.load_items(tmp_path / "c" / "t6", "dev")
    assert len(its) == 1 and its[0].rec["labels"]["target"] in its[0].rec["labels"]["statements"]
    assert B.aug_path(its[0].path).exists() and its[0].source().has("ent14_flat")   # build writes the sidecar
    r = B.leak_check(BL.Retriever(), its, "t6")
    assert r["ok"]


# ----------------------------------------------------------------------------------------------- follow-up
def test_t4_reports_per_kind_and_guards_other_scene(syn):
    its = items(syn, "t4")
    t = B.score_test(BL.GateMargin, {}, "t4", its, its, n_boot=50)
    ent = t["rows"]["gate_margin"]["metrics"]["all"]
    for k in B.T4_KINDS:
        assert f"auc@{k}" in ent and f"risk80@{k}" in ent and ent[f"risk80@{k}"]["n"] == 4
    e = t["primary"]["all/auc"]
    assert set(e["gain_by_kind"]) == set(B.T4_KINDS) and "no_loss" in e["guard"]
    # per-kind AUC by hand for one row
    res = t["_per_item"]["gate_margin"]["all"]
    sub = [m for m in res if m["kind"] == "other_scene"]
    assert ent["auc@other_scene"]["mean"] == B.auc_of([m["gate"] for m in sub], [m["y"] for m in sub])


def test_t4_guard_demotes_a_pooled_promotion(monkeypatch):
    calls = {"n": 0}

    def fake_gain(test, metric, a, b, n_boot=0, seed=0):
        calls["n"] += 1
        kinds = {m.get("kind") for m in a}
        if kinds == {"other_scene"}:
            return {"mean": -0.05, "lo": -0.2, "hi": 0.1, "n": len(a)}
        return {"mean": 0.3, "lo": 0.1, "hi": 0.5, "n": len(a)}
    monkeypatch.setattr(B, "paired_gain", fake_gain)
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        root = B.write_synthetic(Path(d), ("t4",), 8)
        its = items(root, "t4")
        t = B.score_test(BL.GateMargin, {}, "t4", its, [], n_boot=20)
    e = t["primary"]["all/auc"]
    assert e["guard"]["no_loss"] is False and e["verdict"] == "near"


def test_oracle_label_rows_need_labels(syn):
    it = items(syn, "t3")[0]
    src = it.source()
    lab = it.rec["labels"]
    with pytest.raises(B.StoreError):
        B.run_write(BL.SceneTagOracle(), src, lab["statements"], len(lab["statements"]))
    st = B.run_write(BL.SceneTagOracle(), src, lab["statements"], len(lab["statements"]), it.rec)
    assert len(st) == len(lab["statements"])


def test_augment_sidecar_is_read_and_perturbed(syn, tmp_path):
    import shutil
    d = tmp_path / "t5"
    shutil.copytree(syn / "t5", d)
    it = B.load_items(d, "dev")[0]
    src = it.source()
    flat, off = src.get("ent14_flat"), src.get("ent14_off")
    p = d / "items" / f"{it.path.stem}.safetensors"
    B.write_aug(d, it.path.stem, {"ent14_flat": flat + 7, "ent14_off": off}, {"version": 1})
    src2 = B.FileSource(p)
    assert torch.equal(src2.get("ent14_flat"), (flat + 7).to(src2.get("ent14_flat").dtype))  # sidecar wins
    pert = B.PerturbedSource(src2, 3)
    L0, L1 = src2.lists("ent14"), pert.lists("ent14")
    assert all(torch.equal(a, b) for a, b in zip(L0[:4], L1[:4]))


def test_causal_entities_match_the_items_rule_on_the_full_document():
    """The last prefix's entity set equals items14.entity_mentions on the whole document, and nothing is counted
    twice; a span's new entities depend only on tokens up to its end."""
    import pretrained_loop as pl
    from ca2.items14 import entity_mentions
    tok = pl.ByteTokenizer()
    text = (" The visit to Port Hollow was short. Later we met Anna Berg at the quay. In Port Hollow the rain"
            " fell. Anna Berg left. We saw the Grey Tower from afar. Then the Grey Tower vanished.")
    ids = [256] + tok.encode(text)
    from ca2.selectors13 import TokenTables, cut_spans
    sp = cut_spans(ids, TokenTables(tok), 1, len(ids), 48)
    spans = [(a, b - 1) for a, b in sp]
    ent = B.causal_entities(tok, ids, spans, 1, sink=1)
    full = {B.whash(" ".join(k)) for k in entity_mentions(tok, ids, 1, len(ids), 1)}
    flat = [h for e in ent for h in e]
    assert len(flat) == len(set(flat)) and set(flat) == full and full
    cut = 2
    ent2 = B.causal_entities(tok, ids[:spans[cut][1] + 1] + tok.encode(" Zed Quill came."), spans[:cut + 1], 1, 1)
    assert ent2 == ent[:cut + 1]
