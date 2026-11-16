"""Round 14 bench baselines (plan §2 right-hand column, §4, §5 "bench baselines"), all through the candidate API of
``bench14.py`` so they pass the same leak checks. None is a candidate: they are the one-line policies a circuit part
must beat at equal budget.

Write rules (streaming; ``doc.store`` is the store):
  keep_all          every offered span (unbudgeted tests; the ``full_*`` references on T1).
  keep_latest       admit every offered span, evict the oldest when full. FIFO eviction is the same rule (the store
                    after the stream is the last k admitted), so there is one row for both.
  earliest_first    admit while there is room, then nothing (FIFO without eviction).
  random_evict      admit every offered span, evict a uniformly random entry when full (seed + n).
  uniform_stride    admit every s-th offered span, s = ⌈offered / budget⌉.
  bge_dedup         an incoming span whose bge cosine to a stored span exceeds θ replaces it; otherwise admitted
                    with keep-latest eviction. θ from dev.
  top-score         keep the budget's highest-scoring spans by a causal per-span score (an incoming span replaces
                    the lowest stored one when it scores higher): rarity (mean corpus IDF of its words), surprisal
                    (mean over the span), the RG-LRU write strength (mean), "repeats an entity already seen" (count
                    of its entities met in earlier spans), the form detector (max bge cosine to any earlier span:
                    spans that repeat a template).
Read rules (the default is the bge-small cosine; gates are the top score unless stated):
  retriever         cos(question, span)            latest_ties   among spans within ε of the top cosine, the latest
  content_ordinal   cos + λ · position / n          window        cos(question, ±2-sentence window of the span)
  position          the span's position (recency)   bm25          BM25 of the question's words (corpus IDF)
  lexical           IDF-weighted coverage of the question's content words in the span
  scene_hop         (archive) "retrieve the scene sentence, take the next statement": a stored entry scores the best
                    cosine of the archive spans between the previous stored entry and itself
  neighbours        (archive) the best cosine over the spans i − m … i + m of the archive
Gates on T4 (the selector is the retriever's top-1 for every gate): the top-1 score (``retriever``), the top-1 − top-2
margin, the lexical coverage of the top span, the BM25 maximum, and the position of the top span.
Oracles are computed by the bench from the labels (never through this API).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ca2.bench14 import Candidate, DocView, QueryView, Store  # noqa: E402

ALL_TESTS = ("t1", "t3", "t4", "t5", "t6", "fc")


# =============================================================================================== write rules
def w_keep_all(doc: DocView) -> None:
    for j in doc.stream():
        if doc.offered(j):
            doc.store.add(j)


def w_keep_latest(doc: DocView, budget: int) -> None:
    st = doc.store
    for j in doc.stream():
        if doc.offered(j):
            if len(st) >= budget:
                st.evict(st.ids[0])
            st.add(j)


def w_earliest(doc: DocView, budget: int) -> None:
    for j in doc.stream():
        if doc.offered(j) and len(doc.store) < budget:
            doc.store.add(j)


def w_random_evict(doc: DocView, budget: int, seed: int) -> None:
    rng = np.random.default_rng(seed * 1000003 + doc.n)
    st = doc.store
    for j in doc.stream():
        if doc.offered(j):
            if len(st) >= budget:
                ids = st.ids
                st.evict(ids[int(rng.integers(len(ids)))])
            st.add(j)


def w_stride(doc: DocView, budget: int) -> None:
    s = max(1, math.ceil(doc.n_offered / max(budget, 1)))
    r = 0
    for j in doc.stream():
        if doc.offered(j):
            if r % s == 0 and len(doc.store) < budget:
                doc.store.add(j)
            r += 1


def w_top_score(doc: DocView, budget: int, score) -> None:
    """Keep the budget's highest scores; ``score(doc, j, state)`` sees span j and a state dict it may update."""
    st = doc.store
    state: dict = {}
    for j in doc.stream():
        s = float(score(doc, j, state))
        if not doc.offered(j):
            continue
        if len(st) < budget:
            st.add(j, score=s)
            continue
        ids = st.ids
        vals = [st.extra(i, "score") for i in ids]
        k = int(np.argmin(vals))
        if s > vals[k]:
            st.replace(ids[k], j, score=s)


def w_dedup(doc: DocView, budget: int, th: float) -> None:
    st = doc.store
    for j in doc.stream():
        if not doc.offered(j):
            continue
        e = doc.feat("emb", j)
        ids = st.ids
        if ids:
            c = torch.stack([st.extra(i, "emb") for i in ids]) @ e
            k = int(c.argmax())
            if float(c[k]) > th:
                st.replace(ids[k], j, emb=e)
                continue
        if len(st) >= budget:
            st.evict(ids[0])
        st.add(j, emb=e)


# ---- causal span scores
def s_rarity(doc, j, state):
    return float(doc.feat("idf_mean", j))


def s_surprisal(doc, j, state):
    return float(doc.feat("surp_mean", j))


def s_rglru(doc, j, state):
    return float(doc.feat("rglru_mean", j))


def s_entity_repeat(doc, j, state):
    seen = state.setdefault("seen", set())
    es = set(doc.ents(j).tolist())
    c = len(es & seen)
    seen |= es
    return c


def s_form(doc, j, state):
    e = doc.feat("emb", j)
    prev = state.get("embs")
    s = float((prev @ e).max()) if prev is not None else -1.0
    state["embs"] = e[None] if prev is None else torch.cat([prev, e[None]])
    return s


# =============================================================================================== read rules
def r_retriever(store: Store, q: QueryView) -> torch.Tensor:
    return store.retriever(q)


def r_latest_ties(store: Store, q: QueryView, eps: float) -> torch.Tensor:
    c = store.retriever(q)
    if store.m == 0:
        return c
    pos = store.positions()[:, 0].float() / max(store.T, 1)
    near = c >= c.max() - eps
    return c + near.float() * (10.0 + pos)


def r_ordinal(store: Store, q: QueryView, lam: float) -> torch.Tensor:
    return store.retriever(q) + lam * store.positions()[:, 0].float() / max(store.T, 1)


def r_window(store: Store, q: QueryView) -> torch.Tensor:
    return store.feat("win_emb") @ q.emb if store.m else torch.zeros(0)


def r_position(store: Store, q: QueryView) -> torch.Tensor:
    return store.positions()[:, 0].float()


def _qmap(q: QueryView) -> dict[int, float]:
    w, idf = q.words.tolist(), q.word_idf.tolist()
    return {h: v for h, v in zip(w, idf)}


def r_lexical(store: Store, q: QueryView) -> torch.Tensor:
    qm = _qmap(q)
    tot = sum(qm.values()) or 1.0
    return torch.tensor([sum(v for h, v in qm.items() if h in set(store.words(k).tolist())) / tot
                         for k in range(store.m)], dtype=torch.float32)


def r_bm25(store: Store, q: QueryView, k1: float = 1.2, b: float = 0.75) -> torch.Tensor:
    qm = _qmap(q)
    docs = [store.words(k).tolist() for k in range(store.m)]
    if not docs:
        return torch.zeros(0)
    avg = max(np.mean([len(d) for d in docs]), 1e-9)
    out = []
    for d in docs:
        tf: dict[int, int] = {}
        for h in d:
            tf[h] = tf.get(h, 0) + 1
        s = 0.0
        for h, idf in qm.items():
            f = tf.get(h, 0)
            if f:
                s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(d) / avg))
        out.append(s)
    return torch.tensor(out, dtype=torch.float32)


def r_scene_hop(store: Store, q: QueryView) -> torch.Tensor:
    if store.m == 0:
        return torch.zeros(0)
    arc = store.archive.feat("emb") @ q.emb                       # every span of the document
    out, prev = [], -1
    for i in store.idx.tolist():
        seg = arc[prev + 1:i]
        out.append(float(seg.max()) if seg.numel() else -1.0)
        prev = i
    return torch.tensor(out) + 1e-3 * store.retriever(q)           # the statement's own cosine breaks ties


def r_neighbours(store: Store, q: QueryView, m: int) -> torch.Tensor:
    arc = store.archive.feat("emb") @ q.emb
    n = arc.shape[0]
    return torch.tensor([float(arc[max(0, i - m):min(n, i + m + 1)].max()) for i in store.idx.tolist()])


def _top(store: Store, q: QueryView) -> tuple[int, torch.Tensor]:
    c = store.retriever(q)
    return int(c.argmax()), c


# =============================================================================================== classes
class _Baseline(Candidate):
    role = "baseline"
    revises = False


class KeepLatest(_Baseline):
    """Keep the latest k offered spans (FIFO eviction); read by the retriever."""
    name = "keep_latest"
    tests = ("t1", "t5")

    def write(self, doc, budget):
        w_keep_latest(doc, budget)
        return doc.store


class EarliestFirst(_Baseline):
    """Keep the first k offered spans; read by the retriever."""
    name = "earliest_first"
    tests = ("t1", "t5")

    def write(self, doc, budget):
        w_earliest(doc, budget)
        return doc.store


class RandomEvict(_Baseline):
    """Admit every offered span; when full, evict a random entry; read by the retriever."""
    name = "random_evict"
    tests = ("t1", "t5")
    params = {"seed": 0}

    def write(self, doc, budget):
        w_random_evict(doc, budget, self.p["seed"])
        return doc.store


class UniformStride(_Baseline):
    """Keep every s-th offered span; read by the retriever."""
    name = "uniform_stride"
    tests = ("t1", "t5")

    def write(self, doc, budget):
        w_stride(doc, budget)
        return doc.store


class BgeDedup(_Baseline):
    """Replace a stored span when the incoming span's bge cosine to it exceeds θ (from dev); keep-latest otherwise."""
    name = "bge_dedup"
    tests = ("t1",)
    params = {"th": 0.9}
    grid = {"th": [0.8, 0.85, 0.9, 0.93, 0.96, 0.98]}

    def write(self, doc, budget):
        w_dedup(doc, budget, self.p["th"])
        return doc.store


class ContentOrdinal(_Baseline):
    """Keep-latest store read by cosine + λ · position (λ from dev)."""
    name = "content_ordinal"
    tests = ("t1",)
    params = {"lam": 0.1}
    grid = {"lam": [0.01, 0.03, 0.1, 0.3, 1.0]}

    def write(self, doc, budget):
        w_keep_latest(doc, budget)
        return doc.store

    def read(self, store, q):
        s = r_ordinal(store, q, self.p["lam"])
        return s, float(s.max()) if len(s) else 0.0


class LatestTies(_Baseline):
    """Keep-latest store read by "the latest among the spans within ε of the top cosine" (ε from dev)."""
    name = "latest_ties"
    tests = ("t1",)
    params = {"eps": 0.02}
    grid = {"eps": [0.005, 0.01, 0.02, 0.05, 0.1]}

    def write(self, doc, budget):
        w_keep_latest(doc, budget)
        return doc.store

    def read(self, store, q):
        s = r_latest_ties(store, q, self.p["eps"])
        return s, float(store.retriever(q).max()) if store.m else 0.0


class FullRetriever(_Baseline):
    """Unbudgeted reference: every offered span stored, read by the retriever."""
    name = "full_retriever"
    tests = ("t1",)
    role = "reference"
    unbudgeted = True

    def write(self, doc, budget):
        w_keep_all(doc)
        return doc.store


class FullLatestTies(LatestTies):
    """Unbudgeted reference: every offered span stored, "take the latest among near-ties" (plan §4 T1)."""
    name = "full_latest_ties"
    tests = ("t1",)
    role = "reference"
    unbudgeted = True

    def write(self, doc, budget):
        w_keep_all(doc)
        return doc.store


class PositionOnly(_Baseline):
    """Position-only rule: keep the latest spans and rank by recency; on T4 the gate is the top span's position."""
    name = "position_only"
    tests = ALL_TESTS

    def write(self, doc, budget):
        w_keep_latest(doc, budget)
        return doc.store

    def read(self, store, q):
        if store.m == 0:
            return torch.zeros(0), 0.0
        k, _ = _top(store, q)
        return r_position(store, q), float(store.positions()[k, 0]) / max(store.T, 1)


class _TopScore(_Baseline):
    tests = ("t5", "t1")
    score = None

    def write(self, doc, budget):
        w_top_score(doc, budget, type(self).score)
        return doc.store


class Rarity(_TopScore):
    """Keep the spans with the highest mean corpus IDF (token rarity)."""
    name = "rarity"
    score = staticmethod(s_rarity)


class Surprisal(_TopScore):
    """Keep the spans with the highest mean surprisal under the model."""
    name = "surprisal"
    score = staticmethod(s_surprisal)


class RgLru(_TopScore):
    """Keep the spans with the highest mean RG-LRU write strength."""
    name = "rglru_gate"
    score = staticmethod(s_rglru)


class EntityRepeat(_TopScore):
    """Keep the spans that repeat the most entities already seen."""
    name = "entity_repeat"
    score = staticmethod(s_entity_repeat)


class FormDetector(_TopScore):
    """Form detector: keep the spans most similar (bge) to an earlier span, i.e. repeated templates."""
    name = "form_detector"
    score = staticmethod(s_form)


class Retriever(_Baseline):
    """bge-small over every offered span; on T4 the gate is the top-1 cosine."""
    name = "retriever"
    tests = ("t3", "t4", "t6", "fc")

    def write(self, doc, budget):
        w_keep_all(doc)
        return doc.store


class WindowRetriever(Retriever):
    """bge-small on each span's ±2-sentence window."""
    name = "window_retriever"
    tests = ("t3", "t6")

    def read(self, store, q):
        s = r_window(store, q)
        return s, float(s.max()) if len(s) else 0.0


class SceneHop(Retriever):
    """Retrieve the scene sentence from the archive, take the next stored statement (reference: reads the archive)."""
    name = "scene_hop"
    tests = ("t3",)
    uses_archive = True

    def read(self, store, q):
        s = r_scene_hop(store, q)
        return s, float(s.max()) if len(s) else 0.0


class Neighbours(Retriever):
    """A stored span scores the best cosine over its archive neighbours i ± m (m from dev; reads the archive)."""
    name = "neighbours"
    tests = ("t3",)
    uses_archive = True
    params = {"m": 2}
    grid = {"m": [1, 2, 3]}

    def read(self, store, q):
        s = r_neighbours(store, q, self.p["m"])
        return s, float(s.max()) if len(s) else 0.0


class BM25(Retriever):
    """BM25 of the question's content words (corpus IDF); on T4 the gate is the BM25 maximum."""
    name = "bm25"
    tests = ("t3", "t4", "t6", "fc")

    def read(self, store, q):
        s = r_bm25(store, q)
        return s, float(s.max()) if len(s) else 0.0


class Lexical(Retriever):
    """IDF-weighted coverage of the question's content words in the span; ranking by it (T3, T6, fc)."""
    name = "lexical"
    tests = ("t3", "t6", "fc")

    def read(self, store, q):
        s = r_lexical(store, q)
        return s, float(s.max()) if len(s) else 0.0


class GateMargin(Retriever):
    """T4 gate: the retriever's top-1 − top-2 cosine margin."""
    name = "gate_margin"
    tests = ("t4",)

    def read(self, store, q):
        c = store.retriever(q)
        if len(c) < 2:
            return c, 0.0
        v = c.topk(2).values
        return c, float(v[0] - v[1])


class GateLexical(Retriever):
    """T4 gate: lexical presence (IDF-weighted coverage) of the question's content words in the retriever's top
    span."""
    name = "gate_lexical"
    tests = ("t4",)

    def read(self, store, q):
        if store.m == 0:
            return torch.zeros(0), 0.0
        k, c = _top(store, q)
        return c, float(r_lexical(store, q)[k])


class RandomRank(_Baseline):
    """Chance row: random eviction at write, a random score per entry and a random gate at read (seeded per item)."""
    name = "random"
    tests = ALL_TESTS
    role = "chance"
    params = {"seed": 0}

    def write(self, doc, budget):
        w_random_evict(doc, budget, self.p["seed"])
        return doc.store

    def read(self, store, q):
        g = torch.Generator().manual_seed(int(self.p["seed"]) * 7 + store.n * 131 + store.T)
        s = torch.rand(store.m + 1, generator=g)
        return s[:store.m], float(s[-1])


# =============================================================================================== follow-up rows
def jaccard(a: torch.Tensor, b: torch.Tensor) -> float:
    sa, sb = set(a.tolist()), set(b.tolist())
    return len(sa & sb) / len(sa | sb) if sa | sb else 0.0


class LexicalDedup(_Baseline):
    """Replace a stored span when the incoming span's content-word Jaccard similarity to it exceeds θ (from dev); keep-
    latest otherwise."""
    name = "lexical_dedup"
    tests = ("t1",)
    params = {"th": 0.6}
    grid = {"th": [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]}

    def write(self, doc, budget):
        st = doc.store
        for j in doc.stream():
            if not doc.offered(j):
                continue
            w = doc.words(j)
            ids = st.ids
            if ids:
                sims = [jaccard(w, doc.words(i)) for i in ids]
                k = int(np.argmax(sims))
                if sims[k] > self.p["th"]:
                    st.replace(ids[k], j)
                    continue
                if len(st) >= budget:
                    st.evict(ids[0])
            st.add(j)
        return st


class SceneTag(_Baseline):
    """Tag each stored statement at write with the scene sentence(s) before it, then return the statement whose tag
    best matches the question.

    Modes (from dev): "gap" tags a statement with the bge embeddings of the (at most K) archived spans since the
    previous offered span, the stretch where its scene was set or re-entered; "form" finds scene sentences by a
    label-free repeated-form rule (a non-offered span whose best bge cosine to an earlier non-offered span at least
    three spans back lies in [θ, 0.97): frames repeat across visits; exact repeats, which are filler, are excluded) and
    tags a statement with the latest one found by then. Read: the best tag cosine, ties by the statement's cosine.
    """
    name = "scene_tag"
    tests = ("t3",)
    params = {"mode": "gap", "th": 0.6, "K": 64}
    grid = {"mode": ["gap", "form"], "th": [0.5, 0.6, 0.7, 0.8]}

    def _tags(self, doc, budget):
        """Yields (j, tag matrix (K, E), count) for every offered span; also records the scene sentences found."""
        K = int(self.p["K"])
        gap: list[torch.Tensor] = []
        non: list[torch.Tensor] = []
        cur = None
        self.found: list[int] = []
        for j in doc.stream():
            e = doc.feat("emb", j)
            if doc.offered(j):
                rows = gap[-K:] if self.p["mode"] == "gap" else ([cur] if cur is not None else [])
                tag = torch.zeros(K, e.shape[0])
                if rows:
                    tag[:len(rows)] = torch.stack(rows)
                yield j, tag, len(rows)
                gap = []
                continue
            gap.append(e)
            if self.p["mode"] == "form" and len(non) > 3:
                c = torch.stack(non[:-2]) @ e
                c = c[c < 0.97]
                if c.numel() and float(c.max()) >= self.p["th"]:
                    cur = e
                    self.found.append(j)
            non.append(e)

    def write(self, doc, budget):
        for j, tag, cnt in self._tags(doc, budget):
            doc.store.add(j, tag=tag, cnt=cnt)
        return doc.store

    def read(self, store, q):
        if store.m == 0:
            return torch.zeros(0), 0.0
        T = store.extra("tag")                                     # (m, K, E)
        cnt = store.extra("cnt").long()
        c = T @ q.emb
        mask = torch.arange(T.shape[1])[None] < cnt[:, None]
        best = torch.where(mask, c, torch.full_like(c, -2.0)).max(1).values
        s = best + 1e-3 * store.retriever(q)
        return s, float(s.max())


class SceneTagOracle(SceneTag):
    """Reference: SceneTag with the true scene sentences (labels, scene sentences only): each statement is tagged with
    the latest scene sentence before it."""
    name = "scene_tag_oracle"
    role = "reference"
    oracle_labels = ("scene_spans",)
    params = {"K": 1}
    grid = {}

    def write(self, doc, budget):
        scen = {int(j) for v in doc.oracle["scene_spans"].values() for j in v}
        cur = None
        for j in doc.stream():
            e = doc.feat("emb", j)
            if j in scen:
                cur = e
            if doc.offered(j):
                tag = torch.zeros(1, e.shape[0])
                if cur is not None:
                    tag[0] = cur
                doc.store.add(j, tag=tag, cnt=int(cur is not None))
        return doc.store


class NewEntityFirst(_Baseline):
    """Keep, earliest first up to the budget, the spans that introduce a capitalised entity not met before in the
    document (the items' entity rule, ``items14.entity_mentions``, run causally on the prefix)."""
    name = "new_entity_first"
    tests = ("t5",)
    requires = ("ent14_flat",)

    def _new(self, doc, j, seen):
        return len(doc.ents14(j)) > 0

    def write(self, doc, budget):
        seen: set = set()
        for j in doc.stream():
            if doc.offered(j) and len(doc.store) < budget and self._new(doc, j, seen):
                doc.store.add(j)
        return doc.store


class NewEntityFirstRegex(NewEntityFirst):
    """The same rule with the cache's own regex entity extractor (capitalised runs not at a sentence start, per span
    text): needs no augment-cache."""
    name = "new_entity_first_regex"
    requires = ()

    def _new(self, doc, j, seen):
        es = set(doc.ents(j).tolist())
        new = bool(es - seen)
        seen |= es
        return new


class LatestMatch(Retriever):
    """Reference for FactConsolidation (fact lines are numbered in order): among the spans whose content-word coverage
    of the question is at least θ × the best coverage, the latest."""
    name = "latest_match"
    tests = ("fc",)
    role = "reference"
    params = {"th": 1.0}
    grid = {"th": [1.0, 0.75, 0.5]}

    def read(self, store, q):
        cov = r_lexical(store, q)
        if store.m == 0:
            return cov, 0.0
        mx = float(cov.max())
        ok = (cov >= self.p["th"] * mx) & (cov > 0)
        pos = store.positions()[:, 0].float() / max(store.T, 1)
        s = torch.where(ok, 10.0 + pos, store.retriever(q))
        return s, mx


# =============================================================================================== event-tag rule
# The tagging rule shared by EventTag (candidates14, novelty signal) and its one-line stand-ins below: a non-offered
# span is an event when its signal exceeds a causal running threshold over the signals of the earlier non-offered
# spans; a stored statement is tagged with a vector carried from the events before it. The rows differ only in the
# event signal, so a difference between EventTag and the stand-ins is the novelty gate's alone.
SIGNALS = {"nov4": "nov4_mean", "nov16": "nov16_mean", "nov64": "nov64_mean", "surp": "surp_mean",
           "rarity": "idf_mean", "rglru": "rglru_mean"}
WARM = 5                                                           # earlier non-offered spans before any event


def is_event(hist: list[float], x: float, mode: str, th: float) -> bool:
    """mode "quant": x above the th-quantile of the earlier signals; "z": x above their mean + th · SD."""
    if len(hist) < WARM:
        return False
    h = np.asarray(hist)
    if mode == "quant":
        return x > float(np.quantile(h, th))
    return x > float(h.mean() + th * h.std())


def event_tag_write(doc: DocView, signal: str, mode: str, th: float, tau_s: float | None = None,
                    vector=None) -> list[int]:
    """Stream the document; admit every offered span with extras ``tag`` (the carried vector) and ``cnt`` (events so
    far). ``tau_s`` None: the tag is the vector of the most recent event (EventTag). Otherwise the gated slow bank
    over events, num = a·num + g·v, den = a·den + g, a = exp(−1/τ_s) per event, tag = num/den. ``vector(doc, j)``:
    the vector carried (default the span's bge embedding; it is called for every span, so it may keep causal
    running statistics). Returns the event spans found."""
    st = doc.store
    hist: list[float] = []
    found: list[int] = []
    num, den, cur = None, 0.0, None
    a = math.exp(-1.0 / tau_s) if tau_s else 0.0
    vec = vector or (lambda d, j: d.feat("emb", j))
    for j in doc.stream():
        v = vec(doc, j)
        if doc.offered(j):
            if tau_s is None:
                tag = cur if cur is not None else torch.zeros_like(v)
            else:
                tag = num / den if den > 0 else torch.zeros_like(v)
            st.add(j, tag=tag, cnt=len(found))
            continue
        x = float(doc.feat(SIGNALS[signal], j))
        if is_event(hist, x, mode, th):
            found.append(j)
            cur = v
            num = v.clone() if num is None else a * num + v
            den = a * den + 1.0
        hist.append(x)
    return found


def tag_scores(store: Store, cue: torch.Tensor, q: QueryView) -> torch.Tensor:
    """cos(cue, tag) for tagged entries (−2 for untagged), ties by the statement's own cosine."""
    if store.m == 0:
        return torch.zeros(0)
    T = store.extra("tag")
    cnt = store.extra("cnt").long()
    c = B_unit(T) @ B_unit(cue)
    c = torch.where(cnt > 0, c, torch.full_like(c, -2.0))
    return c + 1e-3 * store.retriever(q)


def B_unit(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)


EVENT_GRID = {"mode": ["quant", "z"], "th": [0.8, 0.9, 0.95, 0.98]}
Z_TH = {0.8: 1.0, 0.9: 1.5, 0.95: 2.0, 0.98: 3.0}                  # th read as SDs in "z" mode


def ev_th(mode: str, th: float) -> float:
    return Z_TH.get(th, th) if mode == "z" else th


class SceneTagSignal(_Baseline):
    """Tag each stored statement with the bge embedding of the most recent event span (signal above a running dev-fit
    threshold) before it; return the statement whose tag best matches the question."""
    name = "scene_tag_signal"
    tests = ()                                                     # a template: the rows below fix the signal
    params = {"signal": "surp", "mode": "quant", "th": 0.9}
    grid = EVENT_GRID

    def write(self, doc, budget):
        self.found = event_tag_write(doc, self.p["signal"], self.p["mode"], ev_th(self.p["mode"], self.p["th"]))
        return doc.store

    def read(self, store, q):
        s = tag_scores(store, q.emb, q)
        return s, float(s.max()) if len(s) else 0.0


class SceneTagSurprisal(SceneTagSignal):
    """Stand-in for the novelty gate: events are spans of high mean surprisal (threshold from dev); the scene tag rule
    is EventTag's."""
    name = "scene_tag_surprisal"
    tests = ("t3",)
    params = {**SceneTagSignal.params, "signal": "surp"}


class SceneTagRarity(SceneTagSignal):
    """Stand-in for the novelty gate: events are spans of high mean token rarity (corpus IDF; threshold from dev);
    EventTag's tag rule."""
    name = "scene_tag_rarity"
    tests = ("t3",)
    params = {**SceneTagSignal.params, "signal": "rarity"}


class SceneTagRgLru(SceneTagSignal):
    """Stand-in for the novelty gate: events are spans of high mean RG-LRU write strength (threshold from dev);
    EventTag's tag rule."""
    name = "scene_tag_rglru"
    tests = ("t3",)
    params = {**SceneTagSignal.params, "signal": "rglru"}


ALL = [RandomRank, KeepLatest, EarliestFirst, RandomEvict, UniformStride, BgeDedup, ContentOrdinal, LatestTies, FullRetriever,
       FullLatestTies, PositionOnly, Rarity, Surprisal, RgLru, EntityRepeat, FormDetector, Retriever,
       WindowRetriever, SceneHop, Neighbours, BM25, Lexical, GateMargin, GateLexical, LexicalDedup, SceneTag,
       SceneTagOracle, NewEntityFirst, NewEntityFirstRegex, LatestMatch, SceneTagSurprisal, SceneTagRarity,
       SceneTagRgLru]
