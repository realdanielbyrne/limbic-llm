"""Round 14 generation-0 candidates (plan §5), one small class per seed, each through ``bench14.Candidate``.

Every candidate reads with the plain bge-small retriever unless its family is a read-side part, so a difference from
its stand-in comes from the part under test alone. Thresholds marked "from dev" are fitted by the bench (``grid``).

  Supersede        T1    key match high and value match low → the incoming span replaces that entry
  SupersedeGate    T1    Supersede, evicting the least novel entry instead of the oldest
  WriteGate        T5,T1 keep the most novel spans (deep state against the fast band at τ)
  ContextTag       T3    context-tag cosine as a second stage after a content hit
  Comparator       T4    round 13's agreement score on the retriever's top-1
  Separation       T1    superposed slot store keyed by the dentate code (or, as its ablation, the dense key)
  WhatHeads        T6    the retriever's top 20 re-ranked by a few of the model's own heads (from dev)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ca2.bench14 import Candidate, DocView, FitContext, QueryView, Store, unit  # noqa: E402
from ca2.baselines14 import EVENT_GRID, ev_th, event_tag_write, tag_scores  # noqa: E402


def _z(x: torch.Tensor) -> torch.Tensor:
    if x.numel() < 2:
        return x - x.mean() if x.numel() else x
    return (x - x.mean()) / x.std().clamp_min(1e-6)


class _RunningMean:
    """Causal running mean of the vectors seen so far (every span, offered or not)."""

    def __init__(self) -> None:
        self.s, self.n = None, 0

    def push(self, x: torch.Tensor) -> None:
        self.s = x.clone() if self.s is None else self.s + x
        self.n += 1

    def get(self) -> torch.Tensor:
        return self.s / max(self.n, 1)


# =============================================================================================== supersede
class Supersede(Candidate):
    """An incoming statement whose key (pooled early state) matches a stored entry while its value (pooled deep state)
    does not, is a restatement of that entity with a new value, so it replaces that entry; otherwise it is admitted
    with keep-latest eviction.

    Key and value come from different taps (``key_tap``, ``val_tap``); both are centred by the causal running mean of
    every span's state so far. ``val_from`` = "pool" (the span's mean) or "tail" (the mean of its last three tokens at
    the early or deep tap, where the value words sit). Replacement needs cos_key > ``th_key`` and cos_val < ``th_val``
    (from dev); the best key match is the entry replaced.
    """
    tests = ("t1",)
    params = {"key_tap": 5, "val_tap": 20, "val_from": "pool", "th_key": 0.7, "th_val": 0.95, "evict": "oldest",
              "tau": 16}
    grid = {"th_key": [0.3, 0.5, 0.6, 0.7, 0.8, 0.9], "th_val": [0.8, 0.9, 0.95, 0.98, 1.01]}

    def _taps(self, doc: DocView) -> tuple[int, int]:
        st = doc.struct()
        nb = int(st.get("n_blocks", 26))
        return min(int(self.p["key_tap"]), nb - 1), min(int(self.p["val_tap"]), nb - 1)

    def _value(self, doc: DocView, j: int, vt: int) -> torch.Tensor:
        if self.p["val_from"] == "tail":
            st = doc.struct()
            name = "early" if abs(vt - st.get("early_tap", 5)) <= abs(vt - st.get("deep_tap", 20)) else "deep"
            x = doc.tokens(name, j)[-3:]
            x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
            return x.mean(0)
        return doc.feat("pool", j, block=vt)

    def _evict_one(self, st, doc: DocView) -> None:
        ids = st.ids
        if self.p["evict"] == "least_novel":
            k = int(np.argmin([st.extra(i, "nov") for i in ids]))
            st.evict(ids[k])
        else:
            st.evict(ids[0])

    def write(self, doc: DocView, budget: int):
        st = doc.store
        kt, vt = self._taps(doc)
        mk, mv = _RunningMean(), _RunningMean()
        nov_name = f"nov{int(self.p['tau'])}_mean"
        for j in doc.stream():
            k = doc.feat("pool", j, block=kt)
            v = self._value(doc, j, vt)
            mk.push(k)
            mv.push(v)
            if not doc.offered(j):
                continue
            kc, vc = unit(k - mk.get()), unit(v - mv.get())
            extra = {"k": k, "v": v}
            if self.p["evict"] == "least_novel":
                extra["nov"] = float(doc.feat(nov_name, j))
            ids = st.ids
            if ids:
                K = unit(torch.stack([st.extra(i, "k") for i in ids]) - mk.get())
                V = unit(torch.stack([st.extra(i, "v") for i in ids]) - mv.get())
                ck, cv = K @ kc, V @ vc
                b = int(ck.argmax())
                if float(ck[b]) > self.p["th_key"] and float(cv[b]) < self.p["th_val"]:
                    st.replace(ids[b], j, **extra)
                    continue
            if len(st) >= budget:
                self._evict_one(st, doc)
            st.add(j, **extra)
        return st


class SupersedeGate(Supersede):
    """Supersede with the write gate as the eviction rule: when the store is full and no entry is superseded, the least
    novel entry (deep state against the fast band at τ) is evicted instead of the oldest."""
    params = {**Supersede.params, "evict": "least_novel"}
    grid = {**Supersede.grid, "tau": [4, 16, 64]}


# =============================================================================================== write gate
class WriteGate(Candidate):
    """Spans whose deep state is novel against recent context (1 − cosine to the fast filter band at τ, round 13's
    novelty) carry new content, so keeping the most novel spans keeps the first mentions that are needed later.

    Score = the span's mean (or max) per-token novelty at τ ∈ {4, 16, 64} (from dev); the store keeps the budget's
    highest scores (an incoming span replaces the lowest stored one when it scores higher).
    """
    tests = ("t5", "t1")
    revises = False
    params = {"tau": 16, "agg": "mean"}
    grid = {"tau": [4, 16, 64], "agg": ["mean", "max"]}

    def _score(self, doc: DocView, j: int) -> float:
        if self.p["agg"] == "mean":
            return float(doc.feat(f"nov{int(self.p['tau'])}_mean", j))
        return float(doc.tokens(f"nov{int(self.p['tau'])}", j).max())

    def write(self, doc: DocView, budget: int):
        st = doc.store
        for j in doc.stream():
            if not doc.offered(j):
                continue
            s = self._score(doc, j)
            if len(st) < budget:
                st.add(j, score=s)
                continue
            ids = st.ids
            vals = [st.extra(i, "score") for i in ids]
            k = int(np.argmin(vals))
            if s > vals[k]:
                st.replace(ids[k], j, score=s)
        return st


# =============================================================================================== context
class ContextTag(Candidate):
    """A statement's context tag (the slow filter bands at its last token, which still hold the scene set 50-1,000
    tokens earlier) matches the question's description of the scene, so after a content hit the tag picks the
    statement of the described scene among same-form lures.

    Every offered statement is stored. Stage 1: the retriever's top ``k`` (the content hit: the target and its lures
    share the form). Stage 2: cos(cue, tag of band ``band``) z-scored within those k, added with weight ``lam``.
    Cues: "qstate" the question rows' centred RMS-normalised deep states (the scene in other words), "tag" round 13's
    tag at the question's last row (same band), "qfast" the question's fastest band. Bands: 3 = τ 256, 4 = τ 1,024,
    5 = τ 4,096 (from dev).
    """
    tests = ("t3",)
    params = {"band": 4, "cue": "qstate", "lam": 1.0, "k": 4}
    grid = {"band": [3, 4, 5], "cue": ["qstate", "tag", "qfast"], "lam": [0.5, 1.0, 3.0]}

    def write(self, doc: DocView, budget: int):
        for j in doc.stream():
            if doc.offered(j):
                doc.store.add(j)
        return doc.store

    def _cue(self, q: QueryView) -> torch.Tensor:
        if self.p["cue"] == "tag":
            return q.bands[int(self.p["band"])]
        if self.p["cue"] == "qfast":
            return q.bands[0]
        x = q.rows("deep")
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        return x.mean(0) - q.mean

    def read(self, store: Store, q: QueryView):
        c = store.retriever(q)
        if store.m == 0:
            return c, 0.0
        k = min(int(self.p["k"]), store.m)
        top = c.topk(k).indices
        tags = store.feat("tag")[top, int(self.p["band"])]
        ctx = unit(tags) @ unit(self._cue(q))
        s = c - 10.0
        s[top] = c[top] + self.p["lam"] * _z(ctx) * float(c[top].std().clamp_min(1e-3) if k > 1 else 1.0)
        return s, float(c.max())


# =============================================================================================== comparator
class Comparator(Candidate):
    """When the recalled entry is the answer, the question's deep state agrees with that entry's pooled state more than
    with the other entries (round 13's comparator, AUC 0.74-0.84 in isolation), so the agreement score rejects wrong
    recalls better than the retriever's own score.

    The selector is the retriever's top-1 (fixed by the bench on T4). Gate a = cos(d, r_top) − mean cos(d, r_j) over
    the contrast set, d = the question's last row at block ``tap`` (RMS-normalised), r = the entries' pooled states
    at that block, both centred (``centre``: "bank" the bank's running mean at the question, deep tap only; "store"
    the stored entries' mean). Contrast: "all" other entries, "topk" the retriever's ranks 2 … k, "z" the top cosine
    z-scored against all others.
    """
    tests = ("t4",)
    params = {"tap": 20, "contrast": "all", "k": 5, "centre": "store"}
    grid = {"tap": [5, 11, 20], "contrast": ["all", "topk", "z"], "centre": ["store", "bank"]}

    def write(self, doc: DocView, budget: int):
        for j in doc.stream():
            if doc.offered(j):
                doc.store.add(j)
        return doc.store

    def read(self, store: Store, q: QueryView):
        c = store.retriever(q)
        if store.m < 2:
            return c, 0.0
        nb = q.last.shape[0]
        tap = min(int(self.p["tap"]), nb - 1)
        r = store.feat("pool", block=tap)
        d = q.last[tap]
        deep_tap = store.struct().get("deep_tap", 20)
        m = q.mean if (self.p["centre"] == "bank" and tap == deep_tap) else r.mean(0)
        cos = unit(r - m) @ unit(d - m)
        top = int(c.argmax())
        others = torch.cat([cos[:top], cos[top + 1:]])
        if self.p["contrast"] == "topk":
            order = c.argsort(descending=True).tolist()[1:int(self.p["k"])]
            others = cos[order]
        if self.p["contrast"] == "z":
            a = (cos[top] - others.mean()) / others.std().clamp_min(1e-6) if others.numel() > 1 else cos[top]
        else:
            a = cos[top] - others.mean()
        return c, float(a)


# =============================================================================================== separation
class Separation(Candidate):
    """In a store of a fixed number of superposed slots, sparse dentate codes keep different entities in different
    slots (pattern separation) while restatements of one entity fall into the same slot and overwrite its pointer,
    so the slots end up holding each entity's latest statement; dense keys collide.

    S = budget slots. A slot holds the running sum of the keys written into it and a pointer to the latest span
    written there (the stored entry). An offered span goes to the slot whose summed key is most similar if that
    cosine exceeds ``th`` (from dev), else to a free slot, else (store full) to the most similar slot anyway. Keys:
    "dg" the pooled dentate code (round 13's DentateGate on the early tap), "dense" the centred pooled state at
    block ``dense_tap`` (the ablation). Read: the retriever over the pointers.
    """
    tests = ("t1",)
    params = {"key": "dg", "th": 0.5, "dense_tap": 5}
    grid = {"th": [0.3, 0.5, 0.7, 0.8, 0.9, 0.93, 0.95, 0.96, 0.97, 0.98, 0.99]}   # pooled codes: cos ≈ 0.9–0.98

    def write(self, doc: DocView, budget: int):
        st = doc.store
        slots: list[list] = []                                     # [key sum, pointer]
        mean = _RunningMean()
        nb = int(doc.struct().get("n_blocks", 26))
        for j in doc.stream():
            if self.p["key"] == "dense":
                x = doc.feat("pool", j, block=min(int(self.p["dense_tap"]), nb - 1))
                mean.push(x)
            if not doc.offered(j):
                continue
            key = doc.feat("dg_key", j) if self.p["key"] == "dg" else unit(x - mean.get())
            if slots:
                sims = unit(torch.stack([s[0] for s in slots])) @ unit(key)
                b = int(sims.argmax())
                if float(sims[b]) > self.p["th"] or len(slots) >= budget:
                    slots[b][0] = slots[b][0] + key
                    st.replace(slots[b][1], j)
                    slots[b][1] = j
                    continue
            slots.append([key.clone(), j])
            st.add(j)
        return st


class SeparationDense(Separation):
    """Ablation of Separation: the same superposed slots keyed by the dense centred pooled early state instead of the
    sparse dentate code."""
    params = {**Separation.params, "key": "dense"}


# =============================================================================================== what
class WhatHeads(Candidate):
    """A few of the model's own attention heads, chosen on dev and calibrated against a content-free (null) query, re-
    rank the retriever's top 20 better than its cosine alone (QRHead).

    Uses the cached pre-rotary keys of the document and the cached queries of the question and foot rows only (no
    new forward pass): per head (layer index ``l`` among the attention layers, head ``h``), an entry scores the max
    over its tokens of the mean over the question rows of q·k/√d, minus the same with the foot rows ("Answer:", the
    same for every item) as the null query. The heads' scores are z-scored within the top ``k`` and added to the
    z-scored cosine with weight ``lam``. ``fit`` picks the three best single heads on dev, then ``lam``.
    """
    tests = ("t6",)
    params = {"heads": "0.0", "k": 20, "lam": 1.0}

    def write(self, doc: DocView, budget: int):
        for j in doc.stream():
            if doc.offered(j):
                doc.store.add(j)
        return doc.store

    def _heads(self) -> list[tuple[int, int]]:
        out = []
        for s in str(self.p["heads"]).split(","):
            if s:
                a, b = s.split(".")
                out.append((int(a), int(b)))
        return out

    def read(self, store: Store, q: QueryView):
        c = store.retriever(q)
        if store.m == 0:
            return c, 0.0
        k = min(int(self.p["k"]), store.m)
        top = c.topk(k).indices
        Q = q.queries                                              # (L, H, R, hd)
        qn = q.qn
        hs = self._heads()
        tot = torch.zeros(k)
        for e, i in enumerate(top.tolist()):
            K = store.tokens("keys", i)                            # (L, len, hd)
            for (li, h) in hs:
                d = K.shape[-1]
                s_q = (Q[li, h, :qn] @ K[li].T / math.sqrt(d)).mean(0).max()
                s_0 = (Q[li, h, qn:] @ K[li].T / math.sqrt(d)).mean(0).max() if Q.shape[2] > qn else 0.0
                tot[e] += float(s_q - s_0)
        s = c - 10.0
        s[top] = _z(c[top]) + self.p["lam"] * _z(tot)
        return s, float(c.max())

    def fit(self, ctx: FitContext):
        it = ctx.items[0].source()
        L, H = it.get("queries").shape[:2]
        it.release()
        singles = [{"heads": f"{l}.{h}", "lam": 100.0} for l in range(L) for h in range(H)]
        vals = ctx.evaluate_many(singles)
        best = [singles[i]["heads"] for i in np.argsort(vals)[::-1][:3]]
        heads = ",".join(best)
        lams = [0.25, 0.5, 1.0, 2.0]
        v2 = ctx.evaluate_many([{"heads": heads, "lam": x} for x in lams])
        return {"heads": heads, "lam": lams[int(np.argmax(v2))]}


# =============================================================================================== generation 1 (T3, T4)
class EventTag(Candidate):
    """Scene-setting sentences are events, spans whose deep state mismatches recent context (round 13's novelty against
    the fast band at τ), so tagging each statement with the bge embedding of the most recent event before it tags it
    with its scene.

    Parent: ContextTag (generation 0). Event: a non-offered span whose mean novelty at τ ∈ {4, 16, 64} exceeds a
    causal running threshold over the earlier non-offered spans ("quant": the th-quantile; "z": mean + k·SD, k = 1,
    1.5, 2, 3 for th = 0.8 … 0.98); from dev. Read: cos(question embedding, tag), ties by the statement's own cosine.
    The tagging rule is the stand-ins' (``baselines14.scene_tag_surprisal`` / ``_rarity`` / ``_rglru``) with the
    event signal swapped, by construction: the comparison isolates the signal.
    """
    tests = ("t3",)
    params = {"tau": 16, "mode": "quant", "th": 0.9}
    grid = {"tau": [4, 16, 64], **EVENT_GRID}

    def _write(self, doc, tau_s=None, vector=None):
        self.found = event_tag_write(doc, f"nov{int(self.p['tau'])}", self.p["mode"],
                                     ev_th(self.p["mode"], self.p["th"]), tau_s, vector)
        return doc.store

    def write(self, doc: DocView, budget: int):
        return self._write(doc)

    def read(self, store: Store, q: QueryView):
        s = tag_scores(store, q.emb, q)
        return s, float(s.max()) if len(s) else 0.0


class GatedSlowTag(EventTag):
    """A slow context written only at events and carried unchanged through filler (round 13's gated slow bank, on span
    embeddings) tags each statement with its scene, more robustly than the last event alone.

    Parent: ContextTag. num = a·num + g·e_j, den = a·den + g, tag = num/den at the statement; g = 1 on events (the
    EventTag gate), 0 otherwise; a = exp(−1/τ_s) with τ_s counted in events ({0.5, 1, 2, 4}; small τ_s → EventTag);
    e_j the bge embedding of span j. Read as EventTag.
    """
    params = {**EventTag.params, "tau_s": 1.0}
    grid = {"tau": [4, 16, 64], "mode": ["quant", "z"], "th": [0.9, 0.95], "tau_s": [0.5, 1.0, 2.0, 4.0]}

    def write(self, doc: DocView, budget: int):
        return self._write(doc, tau_s=float(self.p["tau_s"]))


class GatedSlowState(EventTag):
    """The same event-gated slow context built from the model's own pooled deep states, matched against the model's
    state at the question, is the fully model-internal scene tag (expected to fail on the paraphrased scene
    description).

    Parent: ContextTag. Vector = the span's pooled RMS-normalised state at ``block`` minus the causal running mean of
    every span's pooled state; the gated recursion of GatedSlowTag. Cue: "qlast" the last question row's state at
    that block, "qpool" the question rows' mean, both minus the stored entries' mean pooled state.
    """
    params = {"tau": 16, "mode": "quant", "th": 0.9, "tau_s": 1.0, "block": 20, "cue": "qlast"}
    grid = {"tau": [16, 64], "th": [0.9, 0.95], "tau_s": [1.0, 4.0], "block": [5, 11, 20], "cue": ["qlast", "qpool"]}

    def _block(self, nb: int) -> int:
        return min(int(self.p["block"]), nb - 1)

    def write(self, doc: DocView, budget: int):
        b = self._block(int(doc.struct().get("n_blocks", 26)))
        mean = _RunningMean()

        def vec(d, j):
            x = d.feat("pool", j, block=b)
            mean.push(x)
            return x - mean.get()
        return self._write(doc, tau_s=float(self.p["tau_s"]), vector=vec)

    def read(self, store: Store, q: QueryView):
        if store.m == 0:
            return torch.zeros(0), 0.0
        b = self._block(q.last.shape[0])
        m = store.feat("pool", block=b).mean(0)
        cue = (q.last[b] if self.p["cue"] == "qlast" else q.pool[b]) - m
        s = tag_scores(store, cue, q)
        return s, float(s.max())


class SceneGate(Candidate):
    """Whether a recall is right on the other-scene kind is a context-match question, not a content-match one: the
    agreement between the question and the scene tag of the retriever's top-1 statement rejects recalls from the
    wrong scene.

    Parent: Comparator. The selector is the retriever's top-1 (fixed by the bench). Tags from EventTag ("event") or
    GatedSlowTag ("gslow"), with their gate parameters (from dev). Gate = cos(question embedding, tag of the top-1);
    −2 when the top-1 has no tag yet.
    """
    tests = ("t4",)
    params = {"tagger": "event", "tau": 16, "mode": "quant", "th": 0.9, "tau_s": 1.0}
    grid = {"tagger": ["event", "gslow"], "tau": [4, 16, 64], "th": [0.8, 0.9, 0.95]}

    def write(self, doc: DocView, budget: int):
        self.found = event_tag_write(doc, f"nov{int(self.p['tau'])}", self.p["mode"],
                                     ev_th(self.p["mode"], self.p["th"]),
                                     float(self.p["tau_s"]) if self.p["tagger"] == "gslow" else None)
        return doc.store

    def read(self, store: Store, q: QueryView):
        c = store.retriever(q)
        if store.m == 0:
            return c, 0.0
        top = int(c.argmax())
        if int(store.extra("cnt")[top]) == 0:
            return c, -2.0
        t = store.extra("tag")[top]
        return c, float(unit(t) @ unit(q.emb))


ALL = [Supersede, SupersedeGate, WriteGate, ContextTag, Comparator, Separation, SeparationDense, WhatHeads, EventTag,
       GatedSlowTag, GatedSlowState, SceneGate]
