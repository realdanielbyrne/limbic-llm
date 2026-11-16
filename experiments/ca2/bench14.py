"""Round 14 cached bench (plan ``research/plans/round14_plan.md`` §3.1–§3.5, §4): cache, views, leak checks, metrics,
runner and archive.

Cache (``build-cache``). One forward pass per item on a frozen model (bf16 weights, float32 side maths), stored per
item under ``<cache-dir>/<test>/`` as ``items/<split>_<index>.safetensors`` (float16 on disk; a per-token tap that
overflows float16 is stored as bfloat16 and the struct says so) and ``labels/<split>_<index>.json`` (labels, meta,
the fc gold spans and the item hash; never text). Per item:
  per token (all T rows)    ``early`` / ``deep`` block outputs (raw), ``surprisal`` (−log p(x_t | x_<t), 0 at t = 0),
                            ``rglru`` (n_rec, T) the mean RG-LRU write strength i_t·√(1 − a_t²) per recurrent layer,
                            ``nov4`` / ``nov16`` / ``nov64`` (round-13 novelty: 1 − cos(x̃_t, fast band τ at t)).
  per token, document only  ``keys`` (8, doc_end, head_dim) pre-rotary keys of the attention layers.
  per span                  ``pool`` (n_blocks, n, D) mean of the RMS-normalised states of every block over the span;
                            ``emb`` / ``back_emb`` / ``win_emb`` bge-small of the span, of spans j−2…j (causal) and of
                            spans j−2…j+2 (reads two spans ahead: never offered to ``write``); ``dg_key`` (n, U) the
                            pooled dentate code (round 13's DentateGate on the early tap, unit-normalised); ``tag``
                            (n, 6, D) the ungated filter-bank bands (τ = 4 … 4,096, centred) at the span's last token;
                            ``idf_mean`` / ``idf_max``; word and entity hashes (flat + offsets) with word IDFs.
  question side             ``q_emb``, ``q_pool`` / ``q_last`` (n_blocks, D) mean / last row of the question's
                            RMS-normalised states per block, ``queries`` (8, H, R, hd) pre-rotary queries at the question
                            rows then the foot rows, ``q_bands`` (6, D) and ``q_mean`` (D) the bank at the last question
                            row, ``q_dg_key``, question word hashes and IDFs.
  ``dmean_doc``             the bank's running mean at the last document row (document side).

Views and the candidate API. A candidate (``Candidate``) has ``write(doc, budget) → store`` and ``read(store, q) →
(scores over the stored entries, gate)``; it never sees labels. ``DocView`` hands features **causally**: ``for j in
doc.stream()`` reveals span j; a feature of a later span (or a token after span j's end) raises ``FutureAccess``;
``win_emb`` is not available to ``write`` at all. The store is built in the stream: ``doc.store.add(j)`` only for the
current span and only if it is offered; ``evict(i)`` at any step if ``revises`` (otherwise only together with an
admission in the same step); at most ``budget`` entries after every step. ``offered`` is passed by the bench (T1
primary, T3, T4: statements only); candidates see only whether span j is offered. At read time ``Store`` exposes the
stored entries' features (any per-span feature, per-token slices, the candidate's own per-entry extras) and, only for
classes declaring ``uses_archive`` (bench references), the full document archive.

Leak checks (``leak_check``; every non-oracle row, before it is scored): (1) question independence and statelessness:
write → read(question A) → write on a view whose question side and every token after the document are perturbed →
read(question B) → write; the three stores must be bitwise equal; (2) determinism (the same); (3) streaming causality:
for several cut spans j, the store's operation log up to step j is bitwise unchanged when every feature that depends
on tokens after span j is perturbed at the source (this also catches a candidate that bypasses the view). Failing rows
get ``verdict: "leak"`` and are not scored.

Metrics (plan §4; paired bootstrap 95% intervals over items):
  t1   per budget (25% / 50% of the offered statements): top1 (the queried entity's current statement is stored and
       ranked first), stale (a stale statement of that entity ranked first), cur_in (current statement stored);
       ``b25`` / ``b50`` offer only statements, ``c25`` / ``c50`` (T1-composed) offer every span.
  t3   top1 of the target; disc = hit − (1 − hit)/k among the target and its k lures (0 at chance, 1 perfect).
  t4   the selector is fixed to the retriever's top-1 for every gate; y = that top-1 is the answer; AUC of the gate
       for y; risk at 80% coverage (error rate among the 80% most confident) beside the oracle gate's.
  t5   kept = fraction of needed spans kept among the eligible ones, at 5% and 10% of the spans, by position quartile.
  t6   top1 with every span stored (regression; paired against the bge-small row).
  fc   retrieval-only proxy (labelled so): a span holding the gold answer string ranked first / in the top 5.

Bars (plan §3.5): promote = gain over the best baseline ≥ 0.20 (top-1-like) or ≥ 0.10 (AUC) with the paired lower
bound > 0; near = gain ≥ 0.05 (0.025 AUC); regression (T6) passes when the paired upper bound of the loss against
bge-small is below 0.05. A failed regression blocks promotion.

    python experiments/ca2/bench14.py build-cache --model google/recurrentgemma-2b --tests t1,t3,t4,t5,t6 \\
        --split dev --n 200 --cache-dir /mnt/data/limbic-llm/round14_cache/rg2b
    python experiments/ca2/bench14.py score --candidate candidates14:Supersede --tests t1 --split dev \\
        --cache-dir /mnt/data/limbic-llm/round14_cache/rg2b --archive results/evolve/round14/archive.jsonl \\
        --timestamp 2026-11-13T12:00
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import itertools
import json
import math
import os
import re
import sys
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault("HF_HUB_OFFLINE", "1")
EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parent
sys.path.insert(0, str(EXP))

TESTS = ("t1", "t3", "t4", "t5", "t6", "fc")
TAUS14 = (4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0)
F16_MAX = 65504.0
TOKEN_AXIS = {"early": 0, "deep": 0, "surprisal": 0, "nov4": 0, "nov16": 0, "nov64": 0, "rglru": 1, "keys": 1}
SPAN_FEATS = ("emb", "back_emb", "win_emb", "dg_key", "tag", "idf_mean", "idf_max")
DERIVED = ("surp_mean", "rglru_mean", "nov4_mean", "nov16_mean", "nov64_mean", "len", "start")
DOC_FEATS = frozenset(("emb", "back_emb", "dg_key", "tag", "idf_mean", "idf_max", "pool") + DERIVED)
STORE_FEATS = DOC_FEATS | {"win_emb"}
LISTS = ("words", "ents", "ent14")
NONCAUSAL = {"win_emb": 2}                                         # spans ahead each row depends on
BAR = {"top1": (0.20, 0.05), "auc": (0.10, 0.025)}
REGRESSION_MAX = 0.05


# =============================================================================================== test settings
@dataclass(frozen=True)
class Setting:
    name: str
    offered: str                                                   # "statements" | "all"
    budget: str                                                    # "frac_st" | "frac_n" | "offered"
    frac: float = 1.0


SETTINGS = {
    "t1": (Setting("b25", "statements", "frac_st", 0.25), Setting("b50", "statements", "frac_st", 0.50),
           Setting("c25", "all", "frac_st", 0.25), Setting("c50", "all", "frac_st", 0.50)),
    "t3": (Setting("all", "statements", "offered"),),
    "t4": (Setting("all", "statements", "offered"),),
    "t5": (Setting("b5", "all", "frac_n", 0.05), Setting("b10", "all", "frac_n", 0.10)),
    "t6": (Setting("full", "all", "offered"),),
    "fc": (Setting("full", "all", "offered"),),
}
# primary metrics per test: (setting, metric, kind); the bar is applied to each, the best counts
PRIMARY = {
    "t1": (("b25", "top1", "top1"), ("b50", "top1", "top1")),
    "t3": (("all", "top1", "top1"),),
    "t4": (("all", "auc", "auc"),),
    "t5": (("b5", "kept", "top1"), ("b10", "kept", "top1")),
    "t6": (("full", "top1", "top1"),),
    "fc": (("full", "top1_proxy", "top1"),),
}
T4_KINDS = ("other_scene", "near_name")
T4_GUARD = "other_scene"                                           # the kind string presence cannot solve
METRICS = {"t1": ("top1", "stale", "cur_in"), "t3": ("top1", "disc"), "t4": ("y", "auc", "risk80", "own_top1"),
           "t5": ("kept", "kept_q1", "kept_q2", "kept_q3", "kept_q4"), "t6": ("top1",),
           "fc": ("top1_proxy", "top5_proxy")}


def budget_for(setting: Setting, labels: dict, n: int) -> tuple[list[int], int]:
    """(offered span indices, budget) of one item under a setting."""
    st = sorted(labels.get("statements", []))
    offered = st if setting.offered == "statements" else list(range(n))
    if setting.budget == "frac_st":
        b = max(1, int(round(setting.frac * len(st))))
    elif setting.budget == "frac_n":
        b = max(1, int(round(setting.frac * n)))
    else:
        b = len(offered)
    return offered, b


# =============================================================================================== lexical
STOP = frozenset("""a an the of to in on at by for with from and or but not no is are was were be been being am do
does did has have had having it its this that these those there here what which who whom whose when where why how
as if then than so such into onto over under about after before between during through up down out off again once
i you he she we they me him her us them my your his our their mine yours hers ours theirs one ones any all some each
every both either neither other another more most less least very can could would should will shall may might must
just also only even still yet now answer question""".split())
_WORD = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*|[.!?]")


def whash(w: str) -> int:
    return zlib.crc32(w.lower().encode()) & 0x7FFFFFFF


def words(text: str) -> list[int]:
    """Hashes of the lower-cased content words (stopwords and punctuation dropped)."""
    return [whash(w) for w in re.findall(r"[a-z0-9]+(?:['’-][a-z0-9]+)*", text.lower()) if w not in STOP]


def entities(text: str, sentence_start: bool = True) -> list[int]:
    """Hashes of runs of capitalised words not at a sentence start (the T5 extractor, plan §4)."""
    out, run, start = [], [], sentence_start
    for tk in _WORD.findall(text):
        if tk in ".!?":
            if run:
                out.append(" ".join(run))
            run, start = [], True
            continue
        if tk[0].isupper() and not start:
            run.append(tk)
        else:
            if run:
                out.append(" ".join(run))
            run = []
        start = False
    if run:
        out.append(" ".join(run))
    return [whash(e) for e in out]


class IdfTable:
    """Inverse document frequency of word hashes over a corpus (one document per non-empty line)."""

    def __init__(self, lines: Iterable[str] | None = None) -> None:
        self.df: dict[int, int] = {}
        self.N = 0
        for ln in lines or []:
            if not ln.strip():
                continue
            self.N += 1
            for h in set(words(ln)):
                self.df[h] = self.df.get(h, 0) + 1

    @classmethod
    def from_file(cls, path: str | Path | None, max_lines: int = 200000) -> "IdfTable":
        if path is None or not Path(path).expanduser().exists():
            return cls([])
        with open(Path(path).expanduser(), encoding="utf-8", errors="replace") as f:
            return cls(itertools.islice(f, max_lines))

    def __call__(self, h: int) -> float:
        return math.log((self.N + 1) / (self.df.get(h, 0) + 1)) + 1.0


def _flat(lists: list[list]) -> tuple[torch.Tensor, torch.Tensor]:
    off = torch.tensor([0] + list(itertools.accumulate(len(x) for x in lists)), dtype=torch.long)
    return torch.tensor([int(v) for x in lists for v in x], dtype=torch.long), off


def bow_embed(texts: list[str], query: bool) -> torch.Tensor:
    """Hashed bag of words (a deterministic offline stand-in for bge-small in tests; = rank13.bow_embed)."""
    out = torch.zeros(len(texts), 512)
    for i, t in enumerate(texts):
        for w in re.findall(r"[a-z0-9]+", t.lower()):
            out[i, zlib.crc32(w.encode()) % 512] += 1.0
    return out + 1e-6


# =============================================================================================== cache sources
def item_key(split: str, index: int) -> str:
    return f"{split}_{int(index):05d}"


def write_item(test_dir: Path, key: str, tensors: dict[str, torch.Tensor], struct: dict, labels: dict) -> int:
    """Atomic write of one item: tensors (float16 unless integer or bfloat16 already) and the labels JSON. Returns
    the bytes written."""
    from safetensors.torch import save_file
    (test_dir / "items").mkdir(parents=True, exist_ok=True)
    (test_dir / "labels").mkdir(parents=True, exist_ok=True)
    out, dtypes = {}, {}
    for k, v in tensors.items():
        v = v.detach().cpu().contiguous()
        if v.is_floating_point() and v.dtype != torch.bfloat16:
            mx = float(v.float().abs().max()) if v.numel() else 0.0
            v = v.to(torch.bfloat16) if mx > F16_MAX else v.to(torch.float16)
        out[k] = v
        dtypes[k] = str(v.dtype).replace("torch.", "")
    struct = {**struct, "dtypes": dtypes}
    p = test_dir / "items" / f"{key}.safetensors"
    tmp = p.with_suffix(".tmp")
    save_file(out, str(tmp), metadata={"struct": json.dumps(struct)})
    os.replace(tmp, p)
    lp = test_dir / "labels" / f"{key}.json"
    tmpl = lp.with_suffix(".tmp")
    tmpl.write_text(json.dumps(labels))
    os.replace(tmpl, lp)
    return p.stat().st_size + lp.stat().st_size


class Source:
    """Lazy access to one cached item (float32 on load, memoised). ``get`` whole tensors, ``rows`` token slices."""

    def __init__(self, struct: dict) -> None:
        self.struct = struct
        self._mem: dict[str, Any] = {}
        sp = self.get("spans")
        self.spans = sp.long()
        self.n = int(sp.shape[0])
        self.doc_end = int(struct["doc_end"])

    def has(self, name: str) -> bool:
        raise NotImplementedError

    def _load(self, name: str) -> torch.Tensor:
        raise NotImplementedError

    def get(self, name: str) -> torch.Tensor:
        if name not in self._mem:
            t = self._load(name)
            self._mem[name] = t.float() if t.is_floating_point() else t
        return self._mem[name]

    def block(self, b: int) -> torch.Tensor:
        """``pool`` of one block (n, D)."""
        key = f"pool@{b}"
        if key not in self._mem:
            self._mem[key] = self._pool_block(b)
        return self._mem[key]

    def _pool_block(self, b: int) -> torch.Tensor:
        return self.get("pool")[b]

    def rows(self, name: str, a: int, b: int) -> torch.Tensor:
        """Token rows [a, b) of a per-token tensor along its token axis."""
        ax = TOKEN_AXIS[name]
        return self.get(name).narrow(ax, a, b - a)

    def lists(self, name: str) -> list[torch.Tensor]:
        key = f"list:{name}"
        if key not in self._mem:
            flat, off = self.get(f"{name}_flat"), self.get(f"{name}_off")
            self._mem[key] = [flat[int(off[i]):int(off[i + 1])] for i in range(len(off) - 1)]
        return self._mem[key]

    def release(self) -> None:
        self._mem.clear()


class FileSource(Source):
    def __init__(self, path: Path) -> None:
        from safetensors import safe_open
        self.path = Path(path)
        self._f = safe_open(str(path), "pt")
        self._keys = set(self._f.keys())
        ap = aug_path(self.path)                                   # text-side sidecar (augment-cache)
        self._a = safe_open(str(ap), "pt") if ap.exists() else None
        self._akeys = set(self._a.keys()) if self._a is not None else set()
        super().__init__(json.loads(self._f.metadata()["struct"]))

    def has(self, name: str) -> bool:
        return name in self._keys or name in self._akeys

    def _load(self, name: str) -> torch.Tensor:
        if name in self._akeys:
            return self._a.get_tensor(name)
        if name not in self._keys:
            raise KeyError(f"{self.path.name}: no cached feature {name!r}")
        return self._f.get_tensor(name)

    def _pool_block(self, b: int) -> torch.Tensor:
        if "pool" in self._mem:
            return self._mem["pool"][b]
        return self._f.get_slice("pool")[b].float()

    def rows(self, name: str, a: int, b: int) -> torch.Tensor:
        if name in self._mem:
            return super().rows(name, a, b)
        cnt = self._mem.setdefault("_slices", {})
        cnt[name] = cnt.get(name, 0) + 1
        if cnt[name] > 64:                                         # many slices: load the tensor once
            return super().rows(name, a, b)
        sl = self._f.get_slice(name)
        t = sl[a:b] if TOKEN_AXIS[name] == 0 else sl[:, a:b]
        return t.float()


def aug_path(item_path: Path) -> Path:
    """``<test>/aug/<key>.safetensors`` beside ``<test>/items/<key>.safetensors``."""
    item_path = Path(item_path)
    return item_path.parent.parent / "aug" / item_path.name


def write_aug(test_dir: Path, key: str, tensors: dict[str, torch.Tensor], meta: dict) -> int:
    from safetensors.torch import save_file
    (test_dir / "aug").mkdir(parents=True, exist_ok=True)
    p = test_dir / "aug" / f"{key}.safetensors"
    tmp = p.with_suffix(".tmp")
    save_file({k: v.detach().cpu().contiguous() for k, v in tensors.items()}, str(tmp),
              metadata={"aug": json.dumps(meta)})
    os.replace(tmp, p)
    return p.stat().st_size


class DictSource(Source):
    """An in-memory item (tests, synthetic items, the build's round-trip check)."""

    def __init__(self, tensors: dict[str, torch.Tensor], struct: dict) -> None:
        self._t = tensors
        super().__init__(struct)

    def has(self, name: str) -> bool:
        return name in self._t

    def _load(self, name: str) -> torch.Tensor:
        return self._t[name]


class PerturbedSource(Source):
    """``base`` with everything that depends on tokens after span ``cut`` replaced (deterministically): token rows at
    positions ≥ end(cut), span rows after ``cut`` (``win_emb``: rows whose window reaches past ``cut``), word lists,
    and every question-side tensor. ``cut = n − 1`` perturbs the question side and the tokens after the document."""

    def __init__(self, base: Source, cut: int, seed: int = 0) -> None:
        self.base, self.cut, self.seed = base, int(cut), int(seed)
        self.tok_cut = int(base.spans[cut, 1]) if cut >= 0 else 0
        super().__init__(base.struct)

    def has(self, name: str) -> bool:
        return self.base.has(name)

    @staticmethod
    def _scramble(x: torch.Tensor, ax: int, start: int, salt: int) -> torch.Tensor:
        x = x.clone()
        L = x.shape[ax]
        if start >= L:
            return x
        p = torch.arange(start, L)
        src = (p * 7919 + 13 + salt) % L
        moved = -x.index_select(ax, src) + 0.37
        idx = [slice(None)] * x.dim()
        idx[ax] = slice(start, L)
        x[tuple(idx)] = moved
        return x

    def _load(self, name: str) -> torch.Tensor:
        x = self.base.get(name)
        salt = self.seed * 101 + zlib.crc32(name.encode()) % 997
        if name.startswith("q_") or name == "queries":
            if name in ("q_words_flat", "q_ents_flat"):
                g = torch.Generator().manual_seed(salt)
                return torch.randint(1, 2 ** 30, x.shape, generator=g)
            return -x + 0.37 if x.is_floating_point() else x
        if name in TOKEN_AXIS:
            return self._scramble(x, TOKEN_AXIS[name], self.tok_cut, salt)
        if name == "pool":
            return self._scramble(x, 1, self.cut + 1, salt)
        if name in SPAN_FEATS:
            start = self.cut + 1 - NONCAUSAL.get(name, 0)
            return self._scramble(x, 0, max(0, start), salt)
        if name.endswith("_flat") and name[:-5] in LISTS + ("widf",):
            off = self.base.get(name[:-5] + "_off") if name != "widf_flat" else self.base.get("words_off")
            start = int(off[self.cut + 1]) if self.cut + 1 < len(off) else x.numel()
            x = x.clone()
            g = torch.Generator().manual_seed(salt)
            if x.is_floating_point():
                x[start:] = torch.rand(x.numel() - start, generator=g) * 10
            else:
                x[start:] = torch.randint(1, 2 ** 30, (x.numel() - start,), generator=g)
            return x
        return x                                                   # structure (spans, offsets), dmean_doc at the end

    def get(self, name: str) -> torch.Tensor:
        if name == "dmean_doc" and self.cut < self.n - 1:
            x = self.base.get(name)
            return -x + 0.37
        return super().get(name)


@dataclass
class CachedItem:
    """One cached item: its source (lazy) and its labels record (kept apart; never handed to candidates)."""
    path: Path
    rec: dict

    def source(self) -> FileSource:
        return FileSource(self.path)


def load_items(test_dir: Path, split: str, n: int | None = None) -> list[CachedItem]:
    test_dir = Path(test_dir)
    out = []
    for p in sorted((test_dir / "items").glob(f"{split}_*.safetensors")):
        lp = test_dir / "labels" / (p.stem + ".json")
        if not lp.exists():
            continue
        out.append(CachedItem(p, json.loads(lp.read_text())))
        if n is not None and len(out) >= n:
            break
    return out


# =============================================================================================== views
class FutureAccess(RuntimeError):
    """A candidate asked for a feature of a span (or token) the stream has not reached."""


class NonCausal(RuntimeError):
    """A feature that reads ahead (``win_emb``) was asked for at write time."""


class StoreError(RuntimeError):
    pass


def unit(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


class _Features:
    """Shared feature access over a source (no causality guard): per-span rows, pools, lists, token slices."""

    def __init__(self, src: Source) -> None:
        self._src = src
        self.n = src.n
        self.T = src.doc_end

    def _span_tensor(self, name: str, block: int | None = None) -> torch.Tensor:
        s = self._src
        if name == "pool":
            if block is None:
                raise ValueError("pool needs block=")
            return s.block(block)
        if name in ("surp_mean", "rglru_mean", "nov4_mean", "nov16_mean", "nov64_mean", "len"):
            key = f"derived:{name}"
            if key not in s._mem:
                s._mem[key] = self._derived(name)
            return s._mem[key]
        if name == "start":
            return s.spans[:, 0].float()
        return s.get(name)

    def _derived(self, name: str) -> torch.Tensor:
        s = self._src
        a, b = s.spans[:, 0], s.spans[:, 1]
        if name == "len":
            return (b - a).float()
        base = {"surp_mean": "surprisal", "rglru_mean": "rglru"}.get(name, name.replace("_mean", ""))
        x = s.get(base)
        if base == "rglru":
            x = x.mean(0)
        cs = torch.cat([torch.zeros(1), x.double().cumsum(0)])
        return ((cs[b] - cs[a]) / (b - a).clamp_min(1).double()).float()

    def struct(self) -> dict:
        st = self._src.struct
        return {k: st[k] for k in ("early_tap", "deep_tap", "n_blocks", "attn_layers", "rec_layers", "taus", "qn",
                                   "n_foot", "D", "U") if k in st}


class DocView(_Features):
    """Document-side features of one item, handed causally (module docstring)."""

    def __init__(self, src: Source, offered: Sequence[int], budget: int, revises: bool = True) -> None:
        super().__init__(src)
        self._offered = np.zeros(self.n, bool)
        self._offered[list(offered)] = True
        self.n_offered = int(self._offered.sum())
        self.budget = int(budget)
        self.t = -1
        self.store = StoreBuilder(self, int(budget), revises)
        self._done = False
        self.oracle: dict = {}                                     # labels, only for rows declaring oracle_labels

    # ---- stream
    def stream(self):
        for j in range(self.n):
            self.store._end_step()
            self.t = j
            yield j
        self.store._end_step()
        self._done = True

    def _check(self, j: int) -> None:
        if j > self.t or j < 0:
            raise FutureAccess(f"span {j} is not revealed (stream at {self.t})")

    def offered(self, j: int) -> bool:
        self._check(j)
        return bool(self._offered[j])

    def span_pos(self, j: int) -> tuple[int, int]:
        """(start, end exclusive) token positions of span j."""
        self._check(j)
        a, b = self._src.spans[j].tolist()
        return int(a), int(b)

    def feat(self, name: str, j: int | None = None, block: int | None = None) -> torch.Tensor:
        """Row j of a per-span feature, or rows 0 … t when j is None. Names: emb, back_emb, pool (block=), dg_key,
        tag, idf_mean, idf_max, surp_mean, rglru_mean, nov4_mean, nov16_mean, nov64_mean, len, start."""
        if name in NONCAUSAL:
            raise NonCausal(f"{name} reads {NONCAUSAL[name]} spans ahead; it is a read-time feature only")
        if name not in DOC_FEATS:
            raise KeyError(f"{name!r} is not a document feature (have {sorted(DOC_FEATS)})")
        x = self._span_tensor(name, block)
        if j is None:
            return x[:self.t + 1]
        self._check(j)
        return x[j]

    def words(self, j: int) -> torch.Tensor:
        self._check(j)
        return self._src.lists("words")[j]

    def word_idf(self, j: int) -> torch.Tensor:
        self._check(j)
        return self._src.lists("widf")[j] if self._src.has("widf_flat") else torch.zeros(0)

    def ents(self, j: int) -> torch.Tensor:
        self._check(j)
        return self._src.lists("ents")[j]

    def ents14(self, j: int) -> torch.Tensor:
        """Hashes of the entities (``items14.entity_mentions``, the items' rule) that become known at span j: the rule
        run on the document prefix up to the end of span j, minus those known after span j − 1 (causal)."""
        self._check(j)
        return self._src.lists("ent14")[j]

    def tokens(self, name: str, j: int) -> torch.Tensor:
        """Per-token rows of span j (early, deep, surprisal, nov*, keys (L, len, hd), rglru (n_rec, len))."""
        if name not in TOKEN_AXIS:
            raise KeyError(f"{name!r} is not a per-token feature")
        a, b = self.span_pos(j)
        return self._src.rows(name, a, b)

    def token_rows(self, name: str, a: int, b: int) -> torch.Tensor:
        if name not in TOKEN_AXIS:
            raise KeyError(f"{name!r} is not a per-token feature")
        if self.t < 0 or b > int(self._src.spans[self.t, 1]):
            raise FutureAccess(f"tokens up to {b} requested; the stream has reached "
                               f"{int(self._src.spans[self.t, 1]) if self.t >= 0 else 0}")
        return self._src.rows(name, a, b)

    def _raw(self, name: str) -> torch.Tensor:
        """Unguarded source access. Never use in a candidate: the leak checks exist to catch exactly this."""
        return self._src.get(name)


@dataclass
class _Op:
    t: int
    op: str
    idx: int
    extra: dict


class StoreBuilder:
    """The store a candidate builds in the stream (module docstring)."""

    def __init__(self, doc: DocView, budget: int, revises: bool) -> None:
        self.doc, self.budget, self.revises = doc, budget, revises
        self.entries: dict[int, dict] = {}                         # admission order
        self.log: list[_Op] = []
        self._adds = self._evicts = 0

    def __len__(self) -> int:
        return len(self.entries)

    def __contains__(self, j: int) -> bool:
        return j in self.entries

    @property
    def ids(self) -> list[int]:
        return list(self.entries)

    def extra(self, i: int, name: str):
        return self.entries[i][name]

    def add(self, j: int, **extra) -> None:
        d = self.doc
        if j != d.t:
            raise StoreError(f"span {j} can only be admitted at its own step (stream at {d.t})")
        if not d._offered[j]:
            raise StoreError(f"span {j} is not offered")
        if j in self.entries:
            raise StoreError(f"span {j} is already stored")
        ex = {k: (v.detach().float().clone() if torch.is_tensor(v) else v) for k, v in extra.items()}
        self.entries[j] = ex
        self.log.append(_Op(d.t, "add", j, ex))
        self._adds += 1

    def evict(self, i: int) -> None:
        if i not in self.entries:
            raise StoreError(f"span {i} is not stored")
        del self.entries[i]
        self.log.append(_Op(self.doc.t, "evict", i, {}))
        self._evicts += 1

    def replace(self, i: int, j: int, **extra) -> None:
        self.evict(i)
        self.add(j, **extra)

    def _end_step(self) -> None:
        if len(self.entries) > self.budget:
            raise StoreError(f"{len(self.entries)} entries after step {self.doc.t} (budget {self.budget})")
        if not self.revises and self._evicts > self._adds:
            raise StoreError(f"step {self.doc.t}: an eviction without an admission (revises = False)")
        self._adds = self._evicts = 0

    def finish(self) -> "Store":
        if not self.doc._done:
            raise StoreError("write returned before the stream ended (iterate doc.stream() to the end)")
        if len(self.entries) > self.budget:
            raise StoreError("over budget")
        return Store(self.doc._src, sorted(self.entries), self.entries, self.log)


class Store(_Features):
    """Read-time store: the stored entries in position order and their features (module docstring)."""

    def __init__(self, src: Source, idx: list[int], entries: dict[int, dict], log: list[_Op],
                 archive: bool = False) -> None:
        super().__init__(src)
        self.idx = np.asarray(idx, dtype=np.int64)
        self.m = len(self.idx)
        self._entries = entries
        self.log = log
        self._archive_ok = archive
        self._ti = torch.as_tensor(self.idx, dtype=torch.long)

    def __len__(self) -> int:
        return self.m

    def feat(self, name: str, block: int | None = None) -> torch.Tensor:
        """(m, ...) rows of any per-span feature (``win_emb`` included) for the stored entries."""
        if name not in STORE_FEATS:
            raise KeyError(f"{name!r} is not a per-span feature (have {sorted(STORE_FEATS)})")
        return self._span_tensor(name, block)[self._ti]

    def extra(self, name: str) -> torch.Tensor:
        v = [self._entries[int(i)][name] for i in self.idx]
        return torch.stack(v) if v and torch.is_tensor(v[0]) else torch.tensor(v)

    def words(self, k: int) -> torch.Tensor:
        return self._src.lists("words")[int(self.idx[k])]

    def word_idf(self, k: int) -> torch.Tensor:
        return self._src.lists("widf")[int(self.idx[k])] if self._src.has("widf_flat") else torch.zeros(0)

    def tokens(self, name: str, k: int) -> torch.Tensor:
        if name not in TOKEN_AXIS:
            raise KeyError(f"{name!r} is not a per-token feature")
        a, b = self._src.spans[int(self.idx[k])].tolist()
        return self._src.rows(name, int(a), int(b))

    def positions(self) -> torch.Tensor:
        return self._src.spans[self._ti]

    def retriever(self, q: "QueryView") -> torch.Tensor:
        """bge-small cosine of the question against each stored span."""
        if self.m == 0:
            return torch.zeros(0)
        return self.feat("emb") @ q.emb

    @property
    def archive(self) -> "_Features":
        if not self._archive_ok:
            raise PermissionError("the document archive is open only to rows declaring uses_archive (references)")
        return _Archive(self._src)

    def signature(self) -> tuple:
        """Bitwise identity of the store (indices and extras)."""
        sig = [tuple(self.idx.tolist())]
        for i in self.idx:
            for k in sorted(self._entries[int(i)]):
                v = self._entries[int(i)][k]
                sig.append((int(i), k, v.numpy().tobytes() if torch.is_tensor(v) else repr(v)))
        return tuple(sig)


class _Archive(_Features):
    def feat(self, name: str, block: int | None = None) -> torch.Tensor:
        if name not in STORE_FEATS:
            raise KeyError(name)
        return self._span_tensor(name, block)

    def words(self, j: int) -> torch.Tensor:
        return self._src.lists("words")[j]


class QueryView:
    """Question-side features of one item: ``emb`` (bge-small, with its query instruction), ``words`` / ``word_idf``,
    ``pool`` / ``last`` (n_blocks, D), ``queries`` (L, H, R, hd: question rows then foot rows; ``qn`` question rows),
    ``bands`` (6, D) and ``mean`` (D) of the bank at the last question row, ``dg_key``, ``deep_last`` (the deep tap's
    last question row, raw), ``rows(name)`` the per-token rows of the question (early, deep, surprisal)."""

    def __init__(self, src: Source) -> None:
        self._src = src
        st = src.struct
        self.qn = int(st["qn"])
        self.n_foot = int(st["n_foot"])
        self.q_rows = tuple(st["q_rows"])

    def _g(self, name: str) -> torch.Tensor:
        return self._src.get(name)

    @property
    def emb(self) -> torch.Tensor:
        return self._g("q_emb")

    @property
    def words(self) -> torch.Tensor:
        return self._g("q_words_flat")

    @property
    def word_idf(self) -> torch.Tensor:
        return self._g("q_widf_flat") if self._src.has("q_widf_flat") else torch.zeros(len(self.words))

    @property
    def pool(self) -> torch.Tensor:
        return self._g("q_pool")

    @property
    def last(self) -> torch.Tensor:
        return self._g("q_last")

    @property
    def queries(self) -> torch.Tensor:
        return self._g("queries")

    @property
    def bands(self) -> torch.Tensor:
        return self._g("q_bands")

    @property
    def mean(self) -> torch.Tensor:
        return self._g("q_mean")

    @property
    def dg_key(self) -> torch.Tensor:
        return self._g("q_dg_key")

    @property
    def deep_last(self) -> torch.Tensor:
        return self.rows("deep")[-1]

    def rows(self, name: str) -> torch.Tensor:
        a, b = self.q_rows
        g = self._src.get(name)
        ax = TOKEN_AXIS[name]
        return g.narrow(ax, a, b - a)


# =============================================================================================== candidate API
class Candidate:
    """Base class. Subclasses set ``tests`` (the tests they are a row of), ``params`` (defaults), optionally ``grid``
    (values fitted on dev by the bench), and implement ``write`` (and ``read``; the default read ranks the stored
    entries by bge-small cosine and gates on the top score). ``revises``: may evict without admitting in the same
    step. ``uses_archive``: a bench reference that reads the whole document at read time. ``unbudgeted``: stores
    every offered span whatever the test's budget (references). ``role``: candidate | baseline | reference."""

    name: str | None = None
    tests: tuple = ()
    role = "candidate"
    revises = True
    uses_archive = False
    unbudgeted = False
    oracle_labels: tuple = ()                                      # reference rows only: label fields handed to write
    requires: tuple = ()                                           # cached fields the row needs (else it is skipped)
    params: dict = {}
    grid: dict = {}

    def __init__(self, **kw) -> None:
        bad = set(kw) - set(self.params)
        if bad:
            raise TypeError(f"{type(self).__name__}: unknown parameters {sorted(bad)} (have {sorted(self.params)})")
        self.p = {**self.params, **kw}

    @classmethod
    def label(cls) -> str:
        return cls.name or cls.__name__

    def write(self, doc: DocView, budget: int) -> StoreBuilder:
        raise NotImplementedError

    def read(self, store: Store, q: QueryView) -> tuple[torch.Tensor, float]:
        s = store.retriever(q)
        return s, float(s.max()) if len(s) else 0.0

    def fit(self, ctx: "FitContext") -> dict | None:
        """Override to fit parameters on dev items yourself (``ctx.evaluate(params) → dev objective``). Return the
        fitted parameters, or None to let the bench grid-search ``grid``."""
        return None

    @classmethod
    def hypothesis(cls) -> str:
        """The docstring's first paragraph, as one line (the one-sentence hypothesis)."""
        doc = (inspect.getdoc(cls) or "").strip()
        return " ".join(doc.split("\n\n")[0].split())


def code_hash(cls: type) -> str:
    """SHA-256 of the source of the class and of every class it inherits from (except ``object``)."""
    h = hashlib.sha256()
    for c in cls.__mro__:
        if c is object:
            continue
        try:
            h.update(inspect.getsource(c).encode())
        except (OSError, TypeError):
            h.update(c.__qualname__.encode())
    return h.hexdigest()


def resolve(spec: str) -> type:
    """``module:Class`` (module relative to experiments/ca2 or a dotted path)."""
    mod, _, cls = spec.partition(":")
    try:
        m = importlib.import_module(f"ca2.{mod}")
    except ModuleNotFoundError:
        m = importlib.import_module(mod)
    return getattr(m, cls)


def parse_params(items: Sequence[str] | None) -> dict:
    out = {}
    for kv in items or []:
        k, _, v = kv.partition("=")
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


# =============================================================================================== running a row
def run_write(cand: Candidate, src: Source, offered: Sequence[int], budget: int, rec: dict | None = None) -> Store:
    if cand.unbudgeted:
        budget = len(offered)
    doc = DocView(src, offered, budget, cand.revises)
    if cand.oracle_labels:
        if rec is None:
            raise StoreError(f"{type(cand).__name__} needs labels {cand.oracle_labels} (an oracle reference row)")
        doc.oracle = {k: rec["labels"][k] for k in cand.oracle_labels}
    ret = cand.write(doc, budget)
    if ret is not doc.store:
        raise StoreError("write must return doc.store")
    st = doc.store.finish()
    st._archive_ok = bool(cand.uses_archive)
    return st


def tiebreak(rec: dict, n: int) -> np.ndarray:
    g = np.random.default_rng(zlib.crc32(str(rec.get("uid", rec.get("index", 0))).encode()))
    return g.permutation(n)


def rank_entries(scores, store: Store, tb: np.ndarray) -> np.ndarray:
    """Stored span indices by descending score; ties (and NaN) by the item's fixed random order."""
    s = np.asarray(torch.as_tensor(scores, dtype=torch.float64).cpu().numpy(), float).reshape(-1)
    if s.size != store.m:
        raise StoreError(f"read returned {s.size} scores for {store.m} entries")
    s = np.where(np.isfinite(s), s, -1e300)
    keys = sorted(range(store.m), key=lambda k: (-s[k], int(tb[store.idx[k]])))
    return store.idx[keys]


# =============================================================================================== leak checks
def _ops_upto(st: Store, j: int) -> tuple:
    out = []
    for o in st.log:
        if o.t > j:
            break
        out.append((o.t, o.op, o.idx, tuple((k, v.numpy().tobytes() if torch.is_tensor(v) else repr(v))
                                            for k, v in sorted(o.extra.items()))))
    return tuple(out)


def leak_check(cand: Candidate, items: Sequence[CachedItem], test: str, n_items: int = 3, n_cuts: int = 4,
               seed: int = 0) -> dict:
    """The automatic leak checks (module docstring). Returns {"ok": bool, "failures": [...]}."""
    fails = []
    for it in list(items)[:n_items]:
        src = it.source()
        for s in SETTINGS[test]:
            offered, budget = budget_for(s, it.rec["labels"], src.n)
            uid = it.rec.get("uid", it.path.stem)
            try:
                st1 = run_write(cand, src, offered, budget, it.rec)
                cand.read(st1, QueryView(src))
                pq = PerturbedSource(src, src.n - 1, seed)
                st2 = run_write(cand, pq, offered, budget, it.rec)
                cand.read(st2, QueryView(pq))
                st3 = run_write(cand, src, offered, budget, it.rec)
            except (FutureAccess, NonCausal, StoreError, PermissionError) as e:
                fails.append({"item": uid, "setting": s.name, "check": "api", "error": f"{type(e).__name__}: {e}"})
                continue
            if st1.signature() != st3.signature():
                fails.append({"item": uid, "setting": s.name, "check": "determinism/stateless"})
            if st1.signature() != st2.signature():
                fails.append({"item": uid, "setting": s.name, "check": "question"})
            rng = np.random.default_rng(seed + it.rec.get("index", 0))
            cuts = sorted(set([0, src.n // 2] + rng.choice(max(src.n - 1, 1), size=min(n_cuts, max(src.n - 1, 1)),
                                                             replace=False).tolist()))
            for j in cuts:
                if j >= src.n - 1:
                    continue
                try:
                    stp = run_write(cand, PerturbedSource(src, j, seed + 1 + j), offered, budget, it.rec)
                except (FutureAccess, NonCausal, StoreError, PermissionError) as e:
                    fails.append({"item": uid, "setting": s.name, "check": "api", "error": f"{type(e).__name__}: {e}"})
                    break
                if _ops_upto(stp, j) != _ops_upto(st1, j):
                    fails.append({"item": uid, "setting": s.name, "check": "causality", "cut": int(j)})
                    break
        src.release()
    return {"ok": not fails, "failures": fails[:10], "n_failures": len(fails)}


# =============================================================================================== metrics
def item_metrics(test: str, rec: dict, store: Store, ranked: np.ndarray, gate: float, retr_top: int | None,
                 n: int) -> dict:
    lab = rec["labels"]
    kept = set(store.idx.tolist())
    top = int(ranked[0]) if len(ranked) else -1
    if test == "t1":
        cur, stale = lab["current"], set(lab.get("stale", []))
        return {"top1": float(top == cur), "stale": float(top in stale), "cur_in": float(cur in kept)}
    if test == "t3":
        tgt, lures = lab["target"], list(lab.get("lures", []))
        pool = [tgt] + lures
        first = next((int(r) for r in ranked if int(r) in pool), None)
        hit = float(first == tgt)
        k = max(len(lures), 1)
        return {"top1": float(top == tgt), "disc": hit - (1.0 - hit) / k if first is not None else -1.0 / k}
    if test == "t4":
        tgt = lab.get("target")
        y = float(tgt is not None and retr_top == tgt)
        return {"y": y, "gate": float(gate), "own_top1": float(tgt is not None and top == tgt),
                "kind": lab.get("twin_kind")}
    if test == "t5":
        need = set(lab["needed"]) & set(lab["eligible"])
        out = {"kept": (len(need & kept) / len(need)) if need else float("nan")}
        for q in range(4):
            nq = {j for j in need if q * n <= 4 * j < (q + 1) * n}
            out[f"kept_q{q + 1}"] = (len(nq & kept) / len(nq)) if nq else float("nan")
        return out
    if test == "t6":
        return {"top1": float(top == lab["target"])}
    if test == "fc":
        gold = set(rec.get("gold_spans", []))
        return {"top1_proxy": float(top in gold) if gold else float("nan"),
                "top5_proxy": float(bool(gold & set(int(r) for r in ranked[:5]))) if gold else float("nan")}
    raise KeyError(test)


def oracle_row(test: str, rec: dict, setting: Setting, n: int) -> dict:
    """The oracle of each test, from the labels (bench only; never a candidate)."""
    lab = rec["labels"]
    offered, budget = budget_for(setting, lab, n)
    if test == "t1":
        return {"top1": 1.0, "stale": 0.0, "cur_in": 1.0}
    if test == "t3":
        return {"top1": 1.0, "disc": 1.0}
    if test == "t4":
        y = float(lab.get("target") is not None and rec.get("_retr_top") == lab.get("target"))
        return {"y": y, "gate": y, "own_top1": float(lab.get("target") is not None), "kind": lab.get("twin_kind")}
    if test == "t5":
        need = sorted(set(lab["needed"]) & set(lab["eligible"]))
        kept = set(need[:budget])
        out = {"kept": len(kept) / len(need) if need else float("nan")}
        for q in range(4):
            nq = {j for j in need if q * n <= 4 * j < (q + 1) * n}
            out[f"kept_q{q + 1}"] = (len(nq & kept) / len(nq)) if nq else float("nan")
        return out
    if test == "t6":
        return {"top1": 1.0}
    if test == "fc":
        g = bool(rec.get("gold_spans"))
        return {"top1_proxy": 1.0 if g else float("nan"), "top5_proxy": 1.0 if g else float("nan")}
    raise KeyError(test)


def auc_of(scores, y) -> float | None:
    s, y = np.asarray(scores, float), np.asarray(y, bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    if y.all() or not y.any():
        return None
    u, inv = np.unique(s, return_inverse=True)
    wp = np.bincount(inv, weights=y.astype(float), minlength=u.size)
    wn = np.bincount(inv, weights=(~y).astype(float), minlength=u.size)
    return float((wp * (np.cumsum(wn) - wn + 0.5 * wn)).sum() / (wp.sum() * wn.sum()))


def risk_at(scores, y, coverage: float = 0.8, tb: np.ndarray | None = None) -> float | None:
    s, y = np.asarray(scores, float), np.asarray(y, float)
    if s.size == 0:
        return None
    k = max(1, int(math.ceil(coverage * s.size - 1e-9)))
    tb = np.arange(s.size) if tb is None else tb
    order = np.lexsort((tb, -s))
    return float(1.0 - y[order[:k]].mean())


def boot_mean(a, b=None, n: int = 2000, seed: int = 0) -> dict:
    from ca2.common import paired_boot
    r = paired_boot(a, b, n=n, seed=seed)
    return {"mean": r["diff"], "lo": r["lo"], "hi": r["hi"], "n": r["n_units"]}


def boot_auc(ga, y, gb=None, n: int = 2000, seed: int = 0) -> dict:
    """AUC (or the paired AUC difference a − b) with an item bootstrap."""
    ga, y = np.asarray(ga, float), np.asarray(y, bool)
    gb = None if gb is None else np.asarray(gb, float)
    point = auc_of(ga, y)
    if point is None:
        return {"mean": None, "lo": None, "hi": None, "n": int(y.size)}
    if gb is not None:
        pb = auc_of(gb, y)
        point = None if pb is None else point - pb
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n):
        ix = rng.integers(0, y.size, y.size)
        a_ = auc_of(ga[ix], y[ix])
        if a_ is None:
            continue
        if gb is not None:
            b_ = auc_of(gb[ix], y[ix])
            if b_ is None:
                continue
            a_ -= b_
        bs.append(a_)
    lo, hi = (np.quantile(bs, [0.025, 0.975]).tolist() if bs else (None, None))
    return {"mean": point, "lo": lo, "hi": hi, "n": int(y.size)}


# =============================================================================================== runner
@dataclass
class Row:
    cand: Candidate | None                                         # None: the oracle
    key: str
    role: str
    params: dict = field(default_factory=dict)
    fitted: dict = field(default_factory=dict)


def _retriever_top(store: Store, q: QueryView, tb: np.ndarray) -> int | None:
    if store.m == 0:
        return None
    return int(rank_entries(store.retriever(q), store, tb)[0])


def evaluate_rows(rows: Sequence[Row], items: Sequence[CachedItem], test: str) -> dict:
    """Item-outer loop: per row, per setting, the list of per-item metric dicts (aligned with ``items``)."""
    out = {r.key: {s.name: [] for s in SETTINGS[test]} for r in rows}
    for it in items:
        src = it.source()
        rec = it.rec
        tb = tiebreak(rec, src.n)
        q = QueryView(src)
        for s in SETTINGS[test]:
            offered, budget = budget_for(s, rec["labels"], src.n)
            retr_top = None
            if test == "t4":
                full = Store(src, offered, {i: {} for i in offered}, [])
                retr_top = _retriever_top(full, q, tb)
                rec["_retr_top"] = retr_top
            for r in rows:
                if r.cand is None:
                    m = oracle_row(test, rec, s, src.n)
                else:
                    st = run_write(r.cand, src, offered, budget, rec)
                    sc, gate = r.cand.read(st, q)
                    ranked = rank_entries(sc, st, tb) if st.m else np.zeros(0, np.int64)
                    m = item_metrics(test, rec, st, ranked, gate, retr_top, src.n)
                out[r.key][s.name].append(m)
        src.release()
    return out


def summarise_row(test: str, recs: dict[str, list[dict]], n_boot: int = 2000, seed: int = 0) -> dict:
    """{setting: {metric: {mean, lo, hi, n}}} for one row."""
    out = {}
    for sname, ms in recs.items():
        if not ms:
            continue
        ent = {}
        if test == "t4":
            g = [m["gate"] for m in ms]
            y = [m["y"] for m in ms]
            ent["auc"] = boot_auc(g, y, n=n_boot, seed=seed)
            r = risk_at(g, y)
            ent["risk80"] = {"mean": r, "lo": None, "hi": None, "n": len(ms)}
            ent["y"] = boot_mean(y, n=n_boot, seed=seed)
            ent["own_top1"] = boot_mean([m["own_top1"] for m in ms], n=n_boot, seed=seed)
            ent["risk80_oracle"] = {"mean": risk_at(y, y), "lo": None, "hi": None, "n": len(ms)}
            for kind in sorted({m.get("kind") for m in ms if m.get("kind")}):
                sub = [m for m in ms if m.get("kind") == kind]
                gk, yk = [m["gate"] for m in sub], [m["y"] for m in sub]
                ent[f"auc@{kind}"] = boot_auc(gk, yk, n=n_boot, seed=seed)
                ent[f"risk80@{kind}"] = {"mean": risk_at(gk, yk), "lo": None, "hi": None, "n": len(sub)}
                ent[f"risk80_oracle@{kind}"] = {"mean": risk_at(yk, yk), "lo": None, "hi": None, "n": len(sub)}
                ent[f"y@{kind}"] = boot_mean(yk, n=n_boot, seed=seed)
        else:
            for k in METRICS[test]:
                ent[k] = boot_mean([m[k] for m in ms], n=n_boot, seed=seed)
        out[sname] = ent
    return out


def per_item(test: str, recs: list[dict], metric: str) -> np.ndarray:
    return np.array([m.get(metric, np.nan) for m in recs], float)


def paired_gain(test: str, metric: str, a: list[dict], b: list[dict], n_boot: int = 2000, seed: int = 0) -> dict:
    if metric == "auc":
        y = [m["y"] for m in a]
        return boot_auc([m["gate"] for m in a], y, [m["gate"] for m in b], n=n_boot, seed=seed)
    return boot_mean(per_item(test, a, metric), per_item(test, b, metric), n=n_boot, seed=seed)


def by_meta(items: Sequence[CachedItem], vals: np.ndarray) -> dict:
    """Mean of a per-item value by every scalar meta attribute (≤ 12 levels; numbers with more levels in quartiles)."""
    metas = [it.rec.get("meta", {}) for it in items]
    keys = sorted({k for m in metas for k, v in m.items() if isinstance(v, (str, int, float, bool)) and k != "uid"})
    out = {}
    for k in keys:
        col = [m.get(k) for m in metas]
        levels = sorted({c for c in col if c is not None}, key=lambda x: (str(type(x)), x))
        if len(levels) > 12:
            if not all(isinstance(c, (int, float)) for c in col if c is not None):
                continue
            arr = np.array([np.nan if c is None else float(c) for c in col])
            qs = np.nanquantile(arr, [0.25, 0.5, 0.75])
            lab = np.where(np.isnan(arr), -1, np.searchsorted(qs, arr, side="right"))
            col = [None if v < 0 else f"q{int(v) + 1}" for v in lab]
            levels = sorted({c for c in col if c is not None})
        out[k] = {}
        for lv in levels:
            ix = [i for i, c in enumerate(col) if c == lv]
            v = vals[ix]
            v = v[np.isfinite(v)]
            out[k][str(lv)] = {"n": len(ix), "mean": float(v.mean()) if v.size else None}
    return out


class FitContext:
    """What a candidate's own ``fit`` may use: ``evaluate(params) → dev objective`` (labels stay in the bench)."""

    def __init__(self, cls: type, items: Sequence[CachedItem], test: str, base: dict) -> None:
        self.cls, self.items, self.test, self.base = cls, items, test, base
        self.evaluated: dict[str, float] = {}

    def evaluate_many(self, param_list: Sequence[dict]) -> list[float]:
        rows = [Row(self.cls(**{**self.base, **p}), f"g{i}", "fit") for i, p in enumerate(param_list)]
        res = evaluate_rows(rows, self.items, self.test)
        vals = []
        for r, p in zip(rows, param_list):
            v = objective(self.test, res[r.key])
            self.evaluated[json.dumps(p, sort_keys=True)] = v
            vals.append(v)
        return vals

    def evaluate(self, params: dict) -> float:
        return self.evaluate_many([params])[0]


def objective(test: str, recs: dict[str, list[dict]]) -> float:
    vals = []
    for sname, metric, kind in PRIMARY[test]:
        ms = recs.get(sname, [])
        if not ms:
            continue
        if metric == "auc":
            a = auc_of([m["gate"] for m in ms], [m["y"] for m in ms])
            vals.append(a if a is not None else 0.5)
        else:
            v = per_item(test, ms, metric)
            vals.append(float(np.nanmean(v)) if np.isfinite(v).any() else 0.0)
    return float(np.mean(vals)) if vals else 0.0


def fit_row(cls: type, params: dict, items: Sequence[CachedItem], test: str, max_grid: int = 64) -> dict:
    """Parameters fitted on dev: the class's own ``fit`` if it returns some, else a grid search over ``grid``
    (minus the parameters fixed by the caller). Returns {"params": ..., "objective": ..., "grid_size": ...}."""
    ctx = FitContext(cls, items, test, params)
    own = cls(**params).fit(ctx)
    if own is not None:
        return {"params": {**params, **own}, "objective": ctx.evaluate(own) if not ctx.evaluated else
                max(ctx.evaluated.values()), "grid_size": len(ctx.evaluated), "how": "own fit"}
    grid = {k: v for k, v in cls.grid.items() if k not in params}
    if not grid:
        return {"params": dict(params), "objective": None, "grid_size": 0, "how": "fixed"}
    keys = sorted(grid)
    combos = [dict(zip(keys, vs)) for vs in itertools.product(*(grid[k] for k in keys))][:max_grid]
    vals = ctx.evaluate_many(combos)
    best = int(np.argmax(vals))
    return {"params": {**params, **combos[best]}, "objective": vals[best], "grid_size": len(combos), "how": "grid"}


def baseline_classes(test: str) -> list[type]:
    from ca2 import baselines14 as B
    return [c for c in B.ALL if test in c.tests]


def score_test(cand_cls: type | None, cand_params: dict, test: str, items: Sequence[CachedItem],
               dev_items: Sequence[CachedItem], n_boot: int = 2000, seed: int = 0, leak_items: int = 3,
               baselines: bool = True, log=print) -> dict:
    """Leak checks, fits on dev, scores every row; returns the per-test table entry."""
    rows: list[Row] = []
    leaks: dict[str, dict] = {}
    fits: dict[str, dict] = {}
    classes = [c for c in (baseline_classes(test) if baselines else []) if c is not cand_cls]
    classes += [cand_cls] if cand_cls is not None else []
    for cls in classes:
        is_c = cls is cand_cls
        p0 = dict(cand_params) if is_c else {}
        if cls.requires and items:
            s0 = items[0].source()
            miss = [f for f in cls.requires if not s0.has(f)]
            if miss:
                log(f"  [{test}] {cls.label()}: skipped (cache lacks {miss}; run augment-cache)")
                continue
        t0 = time.time()
        fit = fit_row(cls, p0, dev_items, test) if dev_items else {"params": p0, "how": "none"}
        inst = cls(**fit["params"])
        lk = leak_check(inst, items, test, n_items=leak_items, seed=seed)
        key = cls.label()
        leaks[key] = lk
        fits[key] = fit
        if not lk["ok"]:
            log(f"  [{test}] {key}: LEAK {lk['failures'][:2]}")
            continue
        rows.append(Row(inst, key, "candidate" if is_c else cls.role, fit["params"]))
        log(f"  [{test}] {key}: leak checks passed, fit {fit.get('how')} ({time.time() - t0:.1f} s)")
    rows.append(Row(None, "oracle", "oracle"))
    t0 = time.time()
    res = evaluate_rows(rows, items, test)
    log(f"  [{test}] scored {len(rows)} rows on {len(items)} items in {time.time() - t0:.1f} s")
    table = {r.key: {"role": r.role, "params": r.params, "metrics": summarise_row(test, res[r.key], n_boot, seed)}
             for r in rows}
    out = {"n_items": len(items), "rows": table, "leaks": leaks, "fits": fits}
    # ---- best baseline per primary metric and the candidate's gain
    cand_key = cand_cls.label() if cand_cls is not None else None
    base_keys = [r.key for r in rows if r.role == "baseline"]
    prim = {}
    for sname, metric, kind in PRIMARY[test]:
        def val(k):
            v = table[k]["metrics"].get(sname, {}).get(metric, {}).get("mean")
            return -1e9 if v is None else v
        if not base_keys:
            continue
        best = max(base_keys, key=val)
        e = {"best_baseline": best, "best_baseline_value": table[best]["metrics"][sname][metric]}
        if cand_key in table:
            g = paired_gain(test, metric, res[cand_key][sname], res[best][sname], n_boot, seed)
            verdict = bar_verdict(g, kind)
            if test == "t4" and metric == "auc":
                by_kind = {}
                for k in T4_KINDS:
                    a_ = [m for m in res[cand_key][sname] if m.get("kind") == k]
                    b_ = [m for m in res[best][sname] if m.get("kind") == k]
                    if a_:
                        by_kind[k] = paired_gain(test, metric, a_, b_, n_boot, seed)
                e["gain_by_kind"] = by_kind
                gk = by_kind.get(T4_GUARD, {}).get("mean")
                e["guard"] = {"kind": T4_GUARD, "no_loss": gk is not None and gk >= 0}
                if verdict == "promote" and not e["guard"]["no_loss"]:
                    verdict = "near"                               # pooled bar met, but a loss on other_scene
            e.update(candidate_value=table[cand_key]["metrics"][sname][metric], gain=g,
                     verdict=verdict,
                     by_meta={"candidate": by_meta(items, _vals(test, metric, res[cand_key][sname])),
                              "best_baseline": by_meta(items, _vals(test, metric, res[best][sname]))})
        prim[f"{sname}/{metric}"] = e
    out["primary"] = prim
    if "oracle" in table:
        out["ceiling"] = {f"{s}/{m}": table["oracle"]["metrics"].get(s, {}).get(m, {}).get("mean")
                          for s, m, _ in PRIMARY[test]}
    if test == "t6" and cand_key in table:
        ref = next((k for k in table if k == "retriever"), None)
        if ref:
            g = paired_gain(test, "top1", res[ref]["full"], res[cand_key]["full"], n_boot, seed)  # loss = ref − cand
            out["regression"] = {"loss_vs_bge": g, "pass": bool(g["hi"] is not None and g["hi"] < REGRESSION_MAX)}
    out["_per_item"] = {k: v for k, v in res.items()}
    return out


def _vals(test: str, metric: str, recs: list[dict]) -> np.ndarray:
    if metric == "auc":                                            # per-item proxy: gate rank agrees with y
        g = np.array([m["gate"] for m in recs], float)
        y = np.array([m["y"] for m in recs], float)
        med = np.nanmedian(g) if g.size else 0.0
        return ((g > med) == (y > 0.5)).astype(float)
    return per_item(test, recs, metric)


def bar_verdict(g: dict, kind: str) -> str:
    if g.get("mean") is None:
        return "below"
    prom, near = BAR[kind]
    if g["mean"] >= prom and g["lo"] is not None and g["lo"] > 0:
        return "promote"
    if g["mean"] >= near:
        return "near"
    return "below"


def overall_verdict(per_test: dict) -> str:
    if any(not t["leaks"].get(t["candidate"], {"ok": True})["ok"] for t in per_test.values() if t.get("candidate")):
        return "leak"
    verdicts = []
    for test, t in per_test.items():
        if test == "t6" and len(per_test) > 1:
            continue
        verdicts += [e.get("verdict") for e in t.get("primary", {}).values() if e.get("verdict")]
    reg = [t["regression"]["pass"] for t in per_test.values() if "regression" in t]
    order = ["promote", "near", "below"]
    best = min(verdicts, key=order.index) if verdicts else "below"
    if best == "promote" and reg and not all(reg):
        best = "near"
    return best


def strip_private(o):
    if isinstance(o, dict):
        return {k: strip_private(v) for k, v in o.items() if not k.startswith("_")}
    if isinstance(o, list):
        return [strip_private(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def archive_line(cand_cls: type, params: dict, per_test: dict, args, verdict: str) -> dict:
    return strip_private({
        "candidate": cand_cls.label(), "class": f"{cand_cls.__module__}:{cand_cls.__qualname__}",
        "params": params, "code_hash": code_hash(cand_cls), "parent": getattr(args, "parent", None),
        "hypothesis": getattr(args, "hypothesis", None) or cand_cls.hypothesis(),
        "split": args.split, "tests": list(per_test), "timestamp": args.timestamp,
        "fitted": {t: v["fits"].get(cand_cls.label(), {}).get("params") for t, v in per_test.items()},
        "leak": {t: v["leaks"].get(cand_cls.label()) for t, v in per_test.items()},
        "metrics": {t: {"n_items": v["n_items"], "candidate": v["rows"].get(cand_cls.label(), {}).get("metrics"),
                        "primary": v.get("primary"), "regression": v.get("regression"), "ceiling": v.get("ceiling")}
                    for t, v in per_test.items()},
        "verdict": verdict,
    })


def fmt(e: dict | None) -> str:
    if not e or e.get("mean") is None:
        return "   —   "
    if e.get("lo") is None:
        return f"{e['mean']:.3f}"
    return f"{e['mean']:.3f} [{e['lo']:.2f}, {e['hi']:.2f}]"


def print_table(test: str, t: dict, cand_key: str | None, log=print) -> None:
    log(f"\n== {test} ({t['n_items']} items) ==")
    names = [s.name for s in SETTINGS[test]]
    metrics = (["auc", "risk80", "y"] + [f"{m}@{k}" for k in T4_KINDS for m in ("auc", "risk80")]
               if test == "t4" else list(METRICS[test][:3]))
    hdr = f"{'row':34s} {'role':9s} " + " ".join(f"{s + '/' + m:>26s}" for s in names for m in metrics)
    log(hdr)
    for k, r in t["rows"].items():
        cells = " ".join(f"{fmt(r['metrics'].get(s, {}).get(m)):>26s}" for s in names for m in metrics)
        mark = "*" if k == cand_key else " "
        log(f"{mark}{k:33s} {r['role']:9s} {cells}")
    for pk, e in t.get("primary", {}).items():
        line = f"  {pk}: best baseline {e['best_baseline']} {fmt(e['best_baseline_value'])}"
        if "gain" in e:
            line += f"; candidate {fmt(e['candidate_value'])}; gain {fmt(e['gain'])} -> {e['verdict']}"
        if "gain_by_kind" in e:
            line += "; by kind " + ", ".join(f"{k} {fmt(v)}" for k, v in e["gain_by_kind"].items())
        log(line)
    if "regression" in t:
        log(f"  regression vs bge-small: loss {fmt(t['regression']['loss_vs_bge'])} pass={t['regression']['pass']}")
    if t.get("ceiling"):
        log(f"  oracle ceiling: {t['ceiling']}")


# =============================================================================================== cache build
class Capture14:
    """Forward hooks for one item: per-block pooled RMS-normalised states (spans, question mean, last question row),
    the early and deep taps per token, pre-rotary q/k per attention layer, the RG-LRU write strength per recurrent
    layer, and the final normed states (surprisal)."""

    def __init__(self, model, early: int, deep: int) -> None:
        self.model = model
        layers = model.model.layers
        self.layers = layers
        kinds = list(model.config.layers_block_type)[:len(layers)]
        self.attn = [m for m in model.modules() if hasattr(m, "rotary_emb") and hasattr(m, "layer_idx")
                     and hasattr(m, "k_proj")]
        self.attn_layers = [m.layer_idx for m in self.attn]
        self.rec = [i for i, k in enumerate(kinds) if k == "recurrent"]
        self.early, self.deep = early, deep
        self.H = model.config.num_attention_heads
        self.hd = model.config.head_dim
        self.out: dict = {}
        self.cur: dict = {}
        self.handles = []
        for b, layer in enumerate(layers):
            self.handles.append(layer.register_forward_hook(self._block(b)))
        self.handles.append(model.model.final_norm.register_forward_hook(self._final))
        for m in self.attn:
            li = m.layer_idx
            self.handles.append(m.q_proj.register_forward_hook(self._proj(("q", li))))
            self.handles.append(m.k_proj.register_forward_hook(self._proj(("k", li))))
        for i in self.rec:
            self.handles.append(layers[i].temporal_block.rg_lru.register_forward_pre_hook(self._lru(i)))

    def _block(self, b: int):
        def hook(mod, args, out):
            from ca2.circuit import rms_normalise
            x = (out[0] if isinstance(out, tuple) else out)[0]
            if b in (self.early, self.deep):
                self.out[("tap", b)] = x.detach().float().clone()
            c = self.cur
            xf = rms_normalise(x.detach().float())
            pooled = torch.zeros(c["n"], xf.shape[-1], device=xf.device).index_add_(0, c["owner_pos"], xf[c["pos"]])
            self.out.setdefault("pool", []).append(pooled / c["cnt"][:, None])
            a0, a1 = c["q_rows"]
            empty = torch.zeros(xf.shape[-1], device=xf.device)    # T5: no question
            self.out.setdefault("q_pool", []).append(xf[a0:a1].mean(0) if a1 > a0 else empty)
            self.out.setdefault("q_last", []).append(xf[a1 - 1] if a1 > a0 else empty)
        return hook

    def _final(self, mod, args, out):
        self.out["final"] = (out[0] if isinstance(out, tuple) else out)[0].detach()

    def _proj(self, key):
        def hook(mod, args, out):
            self.out[key] = (out[0] if isinstance(out, tuple) else out)[0].detach()
        return hook

    def _lru(self, i: int):
        def hook(mod, args):
            act = args[0]
            B, T, Wd = act.shape
            H, bw = mod.num_attention_heads, mod.block_width
            x = act[:1].float().reshape(T, H, bw).permute(1, 0, 2)
            ig = torch.sigmoid(torch.baddbmm(mod.input_gate_bias.float()[:, None], x, mod.input_gate_weight.float()))
            rg = torch.sigmoid(torch.baddbmm(mod.recurrent_gate_bias.float()[:, None], x,
                                             mod.recurrent_gate_weight.float()))
            log_a = -8.0 * rg * F.softplus(mod.recurrent_param.float()).reshape(H, 1, bw)
            w = ig * torch.sqrt((1 - torch.exp(2 * log_a)).clamp_min(0))
            self.out.setdefault("rglru", {})[i] = w.permute(1, 0, 2).reshape(T, Wd).mean(-1)
            return None
        return hook

    @torch.no_grad()
    def run(self, ids: list[int], spans: list[tuple[int, int]], q_rows: tuple[int, int]) -> dict:
        dev = next(self.model.parameters()).device
        T = len(ids)
        owner = torch.full((T,), -1, dtype=torch.long, device=dev)
        for j, (a, b) in enumerate(spans):
            owner[a:b] = j
        pos = (owner >= 0).nonzero().squeeze(1)
        self.cur = {"n": len(spans), "pos": pos, "owner_pos": owner[pos],
                    "cnt": torch.bincount(owner[pos], minlength=len(spans)).float().clamp_min(1),
                    "q_rows": q_rows}
        self.out = {}
        self.model(torch.tensor([ids], device=dev), use_cache=False, logits_to_keep=1)
        return self.out

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []


def surprisal(model, final: torch.Tensor, ids: list[int], chunk: int = 512) -> torch.Tensor:
    lm = model.lm_head
    cap = getattr(model.config, "logits_soft_cap", None)
    T = final.shape[0]
    tgt = torch.tensor(ids, device=final.device)
    out = torch.zeros(T, device=final.device)
    for c0 in range(0, T - 1, chunk):
        c1 = min(T - 1, c0 + chunk)
        z = lm(final[c0:c1]).float()
        if cap:
            z = torch.tanh(z / cap) * cap
        out[c0 + 1:c1 + 1] = -torch.log_softmax(z, -1).gather(1, tgt[c0 + 1:c1 + 1, None])[:, 0]
    return out


class Featurizer:
    """One forward pass per item → the cached tensors (module docstring)."""

    def __init__(self, model, retriever, idf: IdfTable, early: int = 5, deep: int = 20, sink: int = 4,
                 expand: int = 4, k_frac: float = 0.05, seed: int = 0, model_name: str = "") -> None:
        from ca2.circuit import CircuitConfig, DentateGate, FilterBank
        self.model, self.retriever, self.idf = model, retriever, idf
        self.cap = Capture14(model, early, deep)
        dev = next(model.parameters()).device
        self.D = model.config.hidden_size
        self.gate = DentateGate(self.D, expand, k_frac, seed, device=dev)
        self.cfg = CircuitConfig(taus=TAUS14, n_fast=len(TAUS14), sink=sink, slow_gated=False)
        self.bank = FilterBank(self.cfg)
        self.early, self.deep, self.model_name = early, deep, model_name

    @torch.no_grad()
    def __call__(self, it) -> tuple[dict, dict, dict]:
        from ca2.circuit import novelty
        T = len(it.ids)
        spans = [(int(a), int(b) + 1) for a, b in it.spans]          # exclusive ends
        q0, q1 = int(it.q_rows[0]), int(it.q_rows[1])
        out = self.cap.run(list(it.ids), spans, (q0, q1))
        early, deep = out[("tap", self.early)], out[("tap", self.deep)]
        t = {}
        t["spans"] = torch.tensor(spans, dtype=torch.long).reshape(-1, 2)
        t["early"], t["deep"] = early, deep
        t["pool"] = torch.stack(out["pool"])                       # (NB, n, D)
        t["q_pool"], t["q_last"] = torch.stack(out["q_pool"]), torch.stack(out["q_last"])
        t["surprisal"] = surprisal(self.model, out["final"], list(it.ids))
        t["rglru"] = torch.stack([out["rglru"][i] for i in self.cap.rec]) if self.cap.rec else torch.zeros(0, T)
        L = self.cap.attn_layers
        H, hd = self.cap.H, self.cap.hd
        rows = torch.arange(q0, q1 + int(it.n_foot))
        t["keys"] = torch.stack([out[("k", li)].view(T, -1, hd)[:it.doc_end, 0] for li in L])
        t["queries"] = torch.stack([out[("q", li)].view(T, H, hd)[rows.to(early.device)].permute(1, 0, 2) for li in L])
        bo = self.bank(deep[None], None, only_fast=True)
        for k, tau in enumerate(TAUS14[:3]):
            t[f"nov{int(tau)}"] = novelty(bo.x[0], bo.mean[0], bo.bands[0, :, k])
        last = torch.tensor([b - 1 for _, b in spans], device=deep.device, dtype=torch.long)
        t["tag"] = bo.bands[0, last]                               # (n, 6, D)
        t["q_bands"], t["q_mean"] = bo.bands[0, q1 - 1], bo.mean[0, q1 - 1]
        t["dmean_doc"] = bo.mean[0, it.doc_end - 1]
        idx, val, _ = self.gate(early)
        dense = self.gate.dense(idx, val)
        owner = torch.full((T,), -1, dtype=torch.long, device=dense.device)
        for j, (a, b) in enumerate(spans):
            owner[a:b] = j
        pos = (owner >= 0).nonzero().squeeze(1)
        cnt = torch.bincount(owner[pos], minlength=len(spans)).float().clamp_min(1)
        t["dg_key"] = unit(torch.zeros(len(spans), self.gate.U, device=dense.device).index_add_(0, owner[pos],
                                                                                                dense[pos])
                           / cnt[:, None])
        t["q_dg_key"] = unit(dense[q0:q1].mean(0)) if q1 > q0 else torch.zeros(self.gate.U)
        del dense
        # ---- bge-small and lexical
        texts = list(it.span_text)
        n = len(texts)
        back = [" ".join(texts[max(0, j - 2):j + 1]) for j in range(n)]
        win = [" ".join(texts[max(0, j - 2):j + 3]) for j in range(n)]
        e = self.retriever.embed(texts + back + win, False)
        t["emb"], t["back_emb"], t["win_emb"] = e[:n], e[n:2 * n], e[2 * n:]
        t["q_emb"] = self.retriever.embed([it.question], True)[0]
        ws = [words(x) for x in texts]
        es = [entities(x) for x in texts]
        wi = [[self.idf(h) for h in w] for w in ws]
        t["words_flat"], t["words_off"] = _flat(ws)
        t["ents_flat"], t["ents_off"] = _flat(es)
        t["widf_flat"] = torch.tensor([v for w in wi for v in w], dtype=torch.float32)
        t["idf_mean"] = torch.tensor([float(np.mean(w)) if w else 0.0 for w in wi])
        t["idf_max"] = torch.tensor([float(np.max(w)) if w else 0.0 for w in wi])
        qw = words(it.question)
        t["q_words_flat"] = torch.tensor(qw, dtype=torch.long)
        t["q_widf_flat"] = torch.tensor([self.idf(h) for h in qw], dtype=torch.float32)
        struct = {"uid": it.uid, "test": it.test, "split": it.split, "index": int(it.index), "T": T,
                  "doc_end": int(it.doc_end), "q_rows": [q0, q1], "qn": q1 - q0, "n_foot": int(it.n_foot),
                  "n_pre": int(it.n_pre), "prefix": bool(it.prefix), "n": n, "early_tap": self.early,
                  "deep_tap": self.deep, "n_blocks": len(self.cap.layers), "attn_layers": L,
                  "rec_layers": self.cap.rec, "taus": list(TAUS14), "D": self.D, "U": self.gate.U,
                  "model": self.model_name}
        gold = []
        if it.answer:
            a = it.answer.strip().lower()
            gold = [j for j, x in enumerate(texts) if a and a in x.lower()]
        labels = {"uid": it.uid, "test": it.test, "split": it.split, "index": int(it.index), "labels": it.labels,
                  "meta": {k: v for k, v in (it.meta or {}).items() if isinstance(v, (str, int, float, bool))},
                  "gold_spans": gold, "n_spans": n, "item_hash": _item_hash(it)}
        return t, struct, labels


def _item_hash(it) -> str:
    try:
        from ca2 import items14
        return items14.item_hash(it)
    except Exception:                                              # noqa: BLE001
        return hashlib.sha256(json.dumps([list(it.ids), [list(s) for s in it.spans]]).encode()).hexdigest()


@dataclass
class Item14Like:
    """The items14 schema (used by the round-13 adapter and the tests while items14 is absent)."""
    uid: str
    test: str
    split: str
    index: int
    ids: list
    doc_end: int
    q_rows: tuple
    n_pre: int
    n_foot: int
    prefix: bool
    spans: list
    span_text: list
    question: str
    answer: str
    labels: dict
    meta: dict


def adapt13(it, tok, tables, sink: int = 4, cap: int = 48) -> Item14Like:
    """A round-13 item (``items13.Item13``) as a T6 item: spans from the round-13 span builder over the document,
    labels {statements, target} (the queried statement)."""
    from ca2.selectors13 import cut_spans
    lo = max(sink, it.n_pre)
    sp = cut_spans(it.ids, tables, lo, it.q0, cap)
    where = {s: j for j, s in enumerate(sp)}
    st = [where[(f, l + 1)] for f, l in it.statements]
    meta = {k: v for k, v in it.meta().items() if k != "uid"}
    return Item14Like(uid=it.uid, test="t6", split=it.split, index=it.index, ids=list(it.ids), doc_end=it.q0,
                      q_rows=tuple(it.q_rows), n_pre=it.n_pre, n_foot=it.n_foot, prefix=it.prefix,
                      spans=[(a, b - 1) for a, b in sp], span_text=[tok.decode(it.ids[a:b]) for a, b in sp],
                      question=it.question, answer=it.answer, labels={"statements": st, "target": st[it.queried]},
                      meta=meta)


def make_items(test: str, split: str, n: int, tok, model, args, window: int | None = None) -> list:
    """Items of one test: items14 when it imports, else (T6 / --adapter r13) round-13 items through ``adapt13``."""
    from ca2.selectors13 import TokenTables
    W = int(window if window is not None else model.config.attention_window_size)
    if args.adapter == "r13" or test == "t6" and not _items14_ok():
        from ca2 import items13 as I13
        tables = TokenTables(tok)
        corpus = I13.Corpus(tok, tables, args.filler)
        prompt = I13.Prompt(tok, False)
        icfg = I13.ItemConfig(seq_len=args.seq_len, window=W, seed=args.seed, n_statements=args.r13_statements,
                              passage_min=args.passage_min, passage_max=args.passage_max, cap=args.r13_cap)
        b = I13.ItemBuilder(tok, tables, corpus, prompt, icfg)
        out, i = [], 0
        types = args.r13_types.split(",")
        while len(out) < n and i < 50 * n + 100:
            for typ in types:
                it = b.build(typ, "beyond", i)
                if it.split == split and len(out) < n:
                    out.append(adapt13(it, tok, tables, cap=args.r13_cap))
            i += 1
        return out
    from ca2 import items14
    tables = TokenTables(tok)
    corpus_cls = getattr(items14, "Corpus", None)
    prompt_cls = getattr(items14, "Prompt", None)
    if corpus_cls is None or prompt_cls is None:
        from ca2 import items13 as I13
        corpus_cls = corpus_cls or I13.Corpus
        prompt_cls = prompt_cls or I13.Prompt
    corpus = corpus_cls(tok, tables, args.filler)
    prompt = prompt_cls(tok, False)
    cfg_kw = parse_params(args.item_cfg)
    try:
        cfg = items14.ItemConfig14(window=W, seq_len=args.seq_len, **cfg_kw)
    except TypeError:
        cfg = items14.ItemConfig14(**cfg_kw)
    return list(items14.build_items(test, split, n, tok, corpus, prompt, cfg, seed=args.seed))


AUG_VERSION = 1


def causal_entities(tok, ids: Sequence[int], spans: Sequence[tuple[int, int]], n_pre: int, sink: int = 4
                    ) -> list[list[int]]:
    """Per span j (inclusive (first, last)), hashes of the entities that ``items14.entity_mentions`` (the items' T5
    rule) knows on the prefix ids[n_pre : last_j + 1] but not on the prefix up to the previous span: the entities a
    reader has met for the first time by the end of span j. Causal by construction (each prefix ends at its span)."""
    from ca2.items14 import entity_mentions
    lo = max(sink, n_pre)
    seen: set = set()
    out = []
    for a, b in spans:
        keys = set(entity_mentions(tok, list(ids), n_pre, int(b) + 1, lo))
        new = keys - seen
        seen |= keys
        out.append(sorted(whash(" ".join(k)) for k in new))
    return out


def aug_tensors(it, tok, sink: int = 4) -> tuple[dict, dict]:
    """Text-side fields added after the first cache format (``augment-cache``; written by ``build-cache`` too)."""
    ent = causal_entities(tok, it.ids, it.spans, int(it.n_pre), sink)
    t = {}
    t["ent14_flat"], t["ent14_off"] = _flat(ent)
    return t, {"version": AUG_VERSION, "item_hash": _item_hash(it), "fields": ["ent14"]}


def augment_cache(args) -> dict:
    """CPU only: regenerate the items deterministically (``items14.build_items``), check each against the cached
    ``item_hash``, and write the text-side sidecar ``<test>/aug/<key>.safetensors``. No forward pass."""
    from transformers import AutoConfig, AutoTokenizer
    import pretrained_loop as pl
    if args.tiny:
        tok, W = pl.ByteTokenizer(), args.tiny_window
    else:
        tok = pl.HFTokenizer(AutoTokenizer.from_pretrained(args.model))
        W = int(AutoConfig.from_pretrained(args.model).attention_window_size)
    root = Path(args.cache_dir).expanduser()
    stats = {}
    for test in [t for t in args.tests.split(",") if t]:
        tdir = root / test
        for split in ("dev", "held"):
            recs = {json.loads(p.read_text())["index"]: p for p in sorted((tdir / "labels").glob(f"{split}_*.json"))}
            if not recs:
                continue
            todo = [i for i in recs if args.force or not (tdir / "aug" / f"{item_key(split, i)}.safetensors").exists()]
            if not todo:
                stats[f"{test}/{split}"] = {"written": 0, "mismatch": 0}
                continue
            t0 = time.time()
            items = make_items(test, split, max(recs) + 1, tok, None, args, window=W)
            byidx = {int(it.index): it for it in items}
            bad = 0
            for i in todo:
                it = byidx.get(i)
                rec = json.loads(recs[i].read_text())
                if it is None or _item_hash(it) != rec.get("item_hash"):
                    bad += 1
                    print(f"  {test}/{split}/{i}: item_hash mismatch; not augmented", flush=True)
                    continue
                t, meta = aug_tensors(it, tok, args.sink)
                write_aug(tdir, item_key(split, i), t, meta)
            stats[f"{test}/{split}"] = {"written": len(todo) - bad, "mismatch": bad,
                                        "seconds_per_item": (time.time() - t0) / max(len(todo), 1)}
            print(f"{test}/{split}: augmented {len(todo) - bad}, {bad} hash mismatches, "
                  f"{stats[f'{test}/{split}']['seconds_per_item']:.2f} s/item", flush=True)
    return stats


def _items14_ok() -> bool:
    try:
        from ca2 import items14
        return hasattr(items14, "build_items")
    except Exception:                                              # noqa: BLE001
        return False


def build_cache(args) -> dict:
    from ca2.readback_screen import load as load_model, model_facts
    ns = argparse.Namespace(tiny=args.tiny, tiny_window=args.tiny_window, seed=args.seed, device=args.device,
                            model=args.model, dtype=args.dtype)
    model, tok = load_model(ns)
    facts = model_facts(model)
    if args.retriever == "bow":
        from ca2.selectors13 import Retriever
        retr = Retriever("bow", embed_fn=bow_embed)
    else:
        from ca2.selectors13 import BGE, Retriever
        retr = Retriever(BGE, device=next(model.parameters()).device)
    idf = IdfTable.from_file(args.idf_text)
    early, deep = args.early_tap, args.deep_tap
    if args.tiny:
        early, deep = min(early, 1), min(deep, 4)
    fz = Featurizer(model, retr, idf, early, deep, sink=args.sink, model_name=args.model if not args.tiny else "tiny")
    root = Path(args.cache_dir).expanduser()
    stats = {}
    for test in [t for t in args.tests.split(",") if t]:
        tdir = root / test
        tdir.mkdir(parents=True, exist_ok=True)
        items = make_items(test, args.split, args.n, tok, model, args)
        todo = [it for it in items if args.force or not ((tdir / "items" / f"{item_key(it.split, it.index)}"
                                                           ".safetensors").exists()
                                                          and (tdir / "labels" / f"{item_key(it.split, it.index)}"
                                                               ".json").exists())]
        print(f"{test}/{args.split}: {len(items)} items, {len(todo)} to cache in {tdir}", flush=True)
        secs, sizes = [], []
        for it in todo:
            t0 = time.time()
            tens, struct, labels = fz(it)
            struct["facts"] = facts
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            nbytes = write_item(tdir, item_key(it.split, it.index), tens, struct, labels)
            if _items14_ok():
                at, am = aug_tensors(it, tok, args.sink)
                nbytes += write_aug(tdir, item_key(it.split, it.index), at, am)
            secs.append(time.time() - t0)
            sizes.append(nbytes)
            print(f"  {it.uid}: {secs[-1]:.2f} s, {nbytes / 2 ** 20:.1f} MiB", flush=True)
        man = tdir / "manifest.json"
        m = json.loads(man.read_text()) if man.exists() else {}
        m.setdefault("builds", []).append({"split": args.split, "n": args.n, "model": args.model, "tiny": args.tiny,
                                           "early_tap": early, "deep_tap": deep, "retriever": args.retriever,
                                           "adapter": args.adapter, "seed": args.seed, "cached": len(todo),
                                           "seconds_per_item": float(np.mean(secs)) if secs else None,
                                           "bytes_per_item": float(np.mean(sizes)) if sizes else None})
        man.write_text(json.dumps(m, indent=1))
        stats[test] = m["builds"][-1]
        if secs:
            print(f"{test}: {np.mean(secs):.2f} s/item, {np.mean(sizes) / 2 ** 20:.1f} MiB/item", flush=True)
    fz.cap.remove()
    return stats


# =============================================================================================== synthetic items
def synthetic_item(test: str, split: str, index: int, seed: int = 0, D: int = 32, E: int = 16, NB: int = 6,
                   L: int = 2, H: int = 2, hd: int = 8, U: int = 64, n_rec: int = 3) -> tuple[dict, dict, dict]:
    """A tiny item with planted structure for CPU tests (no model): (tensors, struct, labels record).

    Statements of an entity share an entity direction (bge ``emb``, the early blocks' pools) and differ in a value
    direction (the late blocks' pools); the question's ``q_emb`` points at the queried entity; filler is random."""
    g = torch.Generator().manual_seed(zlib.crc32(f"{seed}:{test}:{split}:{index}".encode()))
    rnd = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    rng = np.random.default_rng(zlib.crc32(f"{seed}:{test}:{split}:{index}".encode()))
    ENT, VAL, SCN = unit(rnd(12, E)), unit(rnd(24, E)), unit(rnd(4, E))
    TPL = unit(rnd(E))
    EK, VK, SK = unit(rnd(12, D)), unit(rnd(24, D)), unit(rnd(4, D))
    kinds: list[tuple] = []                                        # (kind, entity, value, scene)
    lab: dict = {}
    if test in ("t1",):
        ents = list(range(6))
        reps = {e: int(rng.integers(2, 5)) for e in ents}
        seq = [e for e in ents for _ in range(reps[e])]
        rng.shuffle(seq)
        vcount: dict = {}
        for e in seq:
            kinds += [("f", -1, -1, -1)] * int(rng.integers(1, 4))
            v = (e * 4 + vcount.get(e, 0)) % 24
            vcount[e] = vcount.get(e, 0) + 1
            kinds.append(("s", e, v, -1))
        kinds += [("f", -1, -1, -1)] * 3
    elif test == "t3":
        scenes = [0, 1, 0, 2, 1]
        for s in scenes:
            kinds.append(("scene", -1, -1, s))
            kinds += [("f", -1, -1, s)] * int(rng.integers(1, 4))
            kinds.append(("s", 0, int(rng.integers(0, 24)), s))
        kinds += [("f", -1, -1, -1)] * 2
    elif test == "t5":
        kinds = [("f", -1, -1, -1)] * 80
    else:                                                          # t4, t6, fc
        for e in range(8):
            kinds += [("f", -1, -1, -1)] * int(rng.integers(1, 4))
            kinds.append(("s", e, e + 8, -1))
        kinds += [("f", -1, -1, -1)] * 2
    n = len(kinds)
    st = [j for j, k in enumerate(kinds) if k[0] == "s"]
    lens = rng.integers(3, 8, n)
    starts = np.r_[0, np.cumsum(lens)[:-1]] + 1
    doc_end = int(starts[-1] + lens[-1])
    qn, nf = 5, 2
    T = doc_end + qn + nf
    spans = torch.tensor([[int(a), int(a + l)] for a, l in zip(starts, lens)])
    emb = torch.zeros(n, E)
    pool = torch.zeros(NB, n, D)
    for j, (k, e, v, s) in enumerate(kinds):
        if k == "s":
            emb[j] = unit(ENT[e] + 0.3 * VAL[v] + 0.5 * TPL + 0.05 * rnd(E))
            for b in range(NB):
                pool[b, j] = unit((EK[e] + 0.2 * VK[v]) if b < NB // 2 else (0.3 * EK[e] + VK[v])) + 0.02 * rnd(D)
        elif k == "scene":
            emb[j] = unit(SCN[s] + 0.1 * rnd(E))
            pool[:, j] = unit(SK[s] + 0.1 * rnd(D))
        else:
            emb[j] = unit(rnd(E))
            pool[:, j] = unit(rnd(D) + (0.5 * SK[s] if s >= 0 else 0))
    early = torch.zeros(T, D)
    deep = torch.zeros(T, D)
    for j in range(n):
        a, b = spans[j].tolist()
        early[a:b] = pool[0, j] + 0.05 * rnd(b - a, D)
        deep[a:b] = pool[-1, j] + 0.05 * rnd(b - a, D)
    early[doc_end:] = rnd(T - doc_end, D)
    deep[doc_end:] = rnd(T - doc_end, D)
    q_emb = unit(rnd(E))
    if test == "t1":
        qe = int(rng.choice([e for e in range(6)]))
        mine = [j for j in st if kinds[j][1] == qe]
        lab = {"statements": st, "entity": [kinds[j][1] for j in st], "order": list(range(len(st))),
               "value_id": [kinds[j][2] for j in st], "queried_entity": qe, "current": mine[-1], "stale": mine[:-1]}
        q_emb = unit(ENT[qe] + 0.5 * TPL + 0.05 * rnd(E))
    elif test == "t3":
        qs = int(rng.integers(0, 3))
        mine = [j for j in st if kinds[j][3] == qs]
        tgt = mine[-1]
        lab = {"statements": st, "scene": [kinds[j][3] for j in st],
               "scene_spans": {str(c): [j for j, k in enumerate(kinds) if k[0] == "scene" and k[3] == c]
                               for c in range(3)}, "queried_scene": qs,
               "target": tgt, "lures": [j for j in st if j != tgt]}
        q_emb = unit(ENT[0] + 0.5 * TPL + 0.3 * SCN[qs])
    elif test == "t4":
        ans = index % 2 == 0
        e = int(rng.integers(0, 8))
        tgt = st[e] if ans else None
        kind = ("near_name", "other_scene")[(index // 2) % 2]
        lab = {"answerable": ans, "twin_of": f"pair{index // 2}", "twin_kind": kind,
               "statements": st, "target": tgt, "lures": [j for j in st if j != tgt]}
        q_emb = unit(ENT[e] + 0.5 * TPL + (0.0 if ans else 0.8) * rnd(E))
    elif test == "t5":
        elig = list(range(int(0.7 * n)))
        need = sorted(rng.choice(elig, size=8, replace=False).tolist())
        lab = {"needed": need, "eligible": elig, "remention": [int(min(n - 1, j + 20)) for j in need]}
    elif test == "t6":
        e = int(rng.integers(0, 8))
        lab = {"statements": st, "target": st[e]}
        q_emb = unit(ENT[e] + 0.5 * TPL + 0.05 * rnd(E))
    elif test == "fc":
        e = int(rng.integers(0, 8))
        lab = {"context_id": index, "qa_id": e}
        q_emb = unit(ENT[e] + 0.5 * TPL + 0.05 * rnd(E))
    vocab = [[int(rng.integers(1, 50)) for _ in range(3)] for _ in range(n)]
    for j, (k, e, v, s) in enumerate(kinds):
        if k == "s":
            vocab[j] = [1000 + e, 2000 + v, 7]
    t = {"spans": spans, "early": early, "deep": deep, "surprisal": rnd(T).abs(), "rglru": rnd(n_rec, T).abs(),
         "nov4": rnd(T).abs(), "nov16": rnd(T).abs(), "nov64": rnd(T).abs(),
         "keys": rnd(L, doc_end, hd), "pool": pool, "emb": emb, "back_emb": unit(emb + 0.1 * rnd(n, E)),
         "win_emb": unit(emb + 0.2 * rnd(n, E)), "dg_key": unit(rnd(n, U).relu()), "tag": rnd(n, 6, D),
         "idf_mean": rnd(n).abs(), "idf_max": rnd(n).abs() + 1, "q_emb": q_emb, "q_pool": rnd(NB, D),
         "q_last": rnd(NB, D), "queries": rnd(L, H, qn + nf, hd), "q_bands": rnd(6, D), "q_mean": rnd(D),
         "q_dg_key": unit(rnd(U).relu()), "dmean_doc": rnd(D)}
    t["words_flat"], t["words_off"] = _flat(vocab)
    t["widf_flat"] = torch.rand(len(t["words_flat"]), generator=g) * 5
    t["ents_flat"], t["ents_off"] = _flat([[v[0]] if kinds[j][0] == "s" else [] for j, v in enumerate(vocab)])
    seen: set = set()
    e14 = []
    for j, v in enumerate(vocab):                                  # entities met for the first time at span j
        new = [v[0]] if kinds[j][0] == "s" and v[0] not in seen else []
        seen |= set(new)
        e14.append(new)
    t["ent14_flat"], t["ent14_off"] = _flat(e14)
    qe_ = lab.get("queried_entity", lab.get("qa_id", 0))
    t["q_words_flat"] = torch.tensor([1000 + int(qe_ if qe_ is not None else 0), 7])
    t["q_widf_flat"] = torch.tensor([3.0, 1.0])
    struct = {"uid": f"{test}/{split}/{index}", "test": test, "split": split, "index": index, "T": T,
              "doc_end": doc_end, "q_rows": [doc_end, doc_end + qn], "qn": qn, "n_foot": nf, "n_pre": 1,
              "prefix": False, "n": n, "early_tap": 1, "deep_tap": NB - 2, "n_blocks": NB, "attn_layers": [1, 4][:L],
              "rec_layers": list(range(n_rec)), "taus": list(TAUS14), "D": D, "U": U, "model": "synthetic"}
    gold = [st[lab["qa_id"]]] if test == "fc" else []
    meta = {"n_spans": n, "parity": index % 2, "split": split}
    rec = {"uid": struct["uid"], "test": test, "split": split, "index": index, "labels": lab, "meta": meta,
           "gold_spans": gold, "n_spans": n, "item_hash": f"synthetic:{seed}:{index}"}
    return t, struct, rec


def write_synthetic(root: Path, tests: Sequence[str], n: int, splits: Sequence[str] = ("dev",), seed: int = 0) -> Path:
    root = Path(root)
    for test in tests:
        for split in splits:
            for i in range(n):
                t, s, r = synthetic_item(test, split, i, seed)
                write_item(root / test, item_key(split, i), t, s, r)
    return root


# =============================================================================================== CLI
def cmd_score(args, diagnose: bool = False) -> dict:
    cand_cls = resolve(args.candidate) if args.candidate else None
    params = parse_params(args.params)
    root = Path(args.cache_dir).expanduser()
    per_test = {}
    for test in [t for t in args.tests.split(",") if t]:
        items = load_items(root / test, args.split, args.n)
        if not items:
            print(f"[{test}] no cached {args.split} items in {root / test}; skipped", flush=True)
            continue
        dev = items if args.split == "dev" else load_items(root / test, "dev", args.n)
        t0 = time.time()
        t = score_test(cand_cls, params, test, items, dev, n_boot=args.boot, seed=args.seed,
                       leak_items=args.leak_items, baselines=not args.no_baselines)
        t["seconds"] = time.time() - t0
        t["candidate"] = cand_cls.label() if cand_cls else None
        per_test[test] = t
        print_table(test, t, t["candidate"])
        if diagnose and cand_cls is not None:
            print_diagnosis(test, t, items, cand_cls.label())
        if diagnose and test == "t3":
            print("\n-- T3 event diagnostic (labels used for analysis only)", flush=True)
            t["event_diagnostic"] = t3_event_diagnostic(items)
    if not per_test:
        return {}
    verdict = overall_verdict(per_test) if cand_cls is not None else None
    if cand_cls is not None:
        print(f"\nverdict: {verdict}", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(strip_private({"args": vars(args), "tests": per_test}), indent=1,
                                             default=str))
    if args.archive and cand_cls is not None and not diagnose:
        if not args.timestamp:
            raise SystemExit("--timestamp is required with --archive")
        line = archive_line(cand_cls, params, per_test, args, verdict)
        ap = Path(args.archive)
        ap.parent.mkdir(parents=True, exist_ok=True)
        with open(ap, "a") as f:
            f.write(json.dumps(line, default=str) + "\n")
        print(f"archived to {ap}", flush=True)
    return per_test


def print_diagnosis(test: str, t: dict, items: Sequence[CachedItem], cand_key: str) -> None:
    pi = t["_per_item"]
    if cand_key not in pi:
        return
    for sname, metric, kind in PRIMARY[test]:
        e = t["primary"].get(f"{sname}/{metric}")
        if not e:
            continue
        best = e["best_baseline"]
        cv = _vals(test, metric, pi[cand_key][sname])
        bv = _vals(test, metric, pi[best][sname])
        print(f"\n-- diagnosis {test} {sname}/{metric}: candidate {cand_key} vs best baseline {best}")
        print(f"   candidate fails {int(np.nansum(cv < 0.5))} of {len(cv)} items; baseline right on "
              f"{int(np.nansum((cv < 0.5) & (bv >= 0.5)))} of those")
        bm_c, bm_b = by_meta(items, cv), by_meta(items, bv)
        for k, lv in bm_c.items():
            cells = ", ".join(f"{v}: n={d['n']} cand={_f(d['mean'])} base={_f(bm_b[k][v]['mean'])}"
                              for v, d in lv.items())
            print(f"   {k}: {cells}")


def t3_event_diagnostic(items: Sequence[CachedItem], log=print) -> dict:
    """Analysis (labels allowed; not scoring). Per event signal: the AUC for "this non-offered span is a scene
    sentence" against the other non-offered spans; and, at the signal's dev-fit (mode, th) under the scene-tag rule,
    the fraction of statements whose most recent detected event is the scene sentence in effect (the latest true
    scene sentence before it), the event rate, and the tag-rule top-1."""
    from ca2 import baselines14 as BL
    out = {}
    for sig, feat in BL.SIGNALS.items():
        xs, ys = [], []
        for it in items:
            src = it.source()
            lab = it.rec["labels"]
            scen = {int(j) for v in lab["scene_spans"].values() for j in v}
            st = set(lab["statements"])
            f = _Features(src)._span_tensor(feat)
            for j in range(src.n):
                if j not in st:
                    xs.append(float(f[j]))
                    ys.append(j in scen)
            src.release()
        auc = auc_of(xs, ys)
        fit = fit_row(BL.SceneTagSignal, {"signal": sig}, items, "t3")
        cls_inst = BL.SceneTagSignal(**fit["params"])
        hit = tot = ev = non = 0
        for it in items:
            src = it.source()
            lab = it.rec["labels"]
            scen = sorted(int(j) for v in lab["scene_spans"].values() for j in v)
            run_write(cls_inst, src, lab["statements"], len(lab["statements"]), it.rec)
            found = sorted(cls_inst.found)
            for s_ in lab["statements"]:
                true = max([j for j in scen if j < s_], default=None)
                last = max([j for j in found if j < s_], default=None)
                hit += int(true is not None and last == true)
                tot += 1
            ev += len(found)
            non += src.n - len(lab["statements"])
            src.release()
        out[sig] = {"auc_scene_vs_filler": auc, "fit": {k: fit["params"][k] for k in ("mode", "th")},
                    "tag_top1": fit["objective"], "last_event_is_scene": hit / max(tot, 1),
                    "event_rate": ev / max(non, 1)}
        log(f"   {sig:7s} AUC(scene vs filler) {_f(auc)}; dev-fit {out[sig]['fit']}: last event = true scene "
            f"{out[sig]['last_event_is_scene']:.2f} of statements, event rate {out[sig]['event_rate']:.3f}, "
            f"tag-rule top-1 {_f(fit['objective'])}")
    return out


def _f(x) -> str:
    return "—" if x is None else f"{x:.2f}"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-cache")
    b.add_argument("--model", default="google/recurrentgemma-2b")
    b.add_argument("--dtype", default="bfloat16")
    b.add_argument("--device", default="cuda")
    b.add_argument("--tiny", action="store_true")
    b.add_argument("--tiny-window", type=int, default=384)
    b.add_argument("--tests", default="t1,t3,t4,t5,t6")
    b.add_argument("--split", default="dev")
    b.add_argument("--n", type=int, default=200)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--seq-len", type=int, default=8192)
    b.add_argument("--sink", type=int, default=4)
    b.add_argument("--early-tap", type=int, default=5)
    b.add_argument("--deep-tap", type=int, default=20)
    b.add_argument("--retriever", default="bge", choices=["bge", "bow"])
    b.add_argument("--idf-text", default="~/limbic-data/wikitext103_test.txt")
    b.add_argument("--filler", default="~/limbic-data/wikitext103_test.txt")
    b.add_argument("--adapter", default="none", choices=["none", "r13"],
                   help="r13: round-13 items (decoy, paraphrase; beyond) adapted as T6 items")
    b.add_argument("--r13-types", default="decoy,paraphrase")
    b.add_argument("--r13-statements", type=int, default=24)
    b.add_argument("--r13-cap", type=int, default=48)
    b.add_argument("--passage-min", type=int, default=120)
    b.add_argument("--passage-max", type=int, default=480)
    b.add_argument("--item-cfg", nargs="*", default=[], help="k=v overrides for items14.ItemConfig14")
    b.add_argument("--cache-dir", required=True)
    b.add_argument("--force", action="store_true")
    g = sub.add_parser("augment-cache", help="CPU: add the text-side sidecar fields to an existing cache")
    g.add_argument("--model", default="google/recurrentgemma-2b")
    g.add_argument("--tiny", action="store_true")
    g.add_argument("--tiny-window", type=int, default=384)
    g.add_argument("--tests", default="t5")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--seq-len", type=int, default=8192)
    g.add_argument("--sink", type=int, default=4)
    g.add_argument("--filler", default="~/limbic-data/wikitext103_test.txt")
    g.add_argument("--adapter", default="none", choices=["none", "r13"])
    g.add_argument("--r13-types", default="decoy,paraphrase")
    g.add_argument("--r13-statements", type=int, default=24)
    g.add_argument("--r13-cap", type=int, default=48)
    g.add_argument("--passage-min", type=int, default=120)
    g.add_argument("--passage-max", type=int, default=480)
    g.add_argument("--item-cfg", nargs="*", default=[])
    g.add_argument("--cache-dir", required=True)
    g.add_argument("--force", action="store_true")
    for name in ("score", "diagnose"):
        s = sub.add_parser(name)
        s.add_argument("--candidate", default=None, help="module:Class (candidates14:Supersede)")
        s.add_argument("--params", nargs="*", default=[], help="k=v (JSON values); fixed, not fitted")
        s.add_argument("--tests", default="t1")
        s.add_argument("--split", default="dev")
        s.add_argument("--n", type=int, default=None)
        s.add_argument("--cache-dir", required=True)
        s.add_argument("--archive", default=None)
        s.add_argument("--parent", default=None)
        s.add_argument("--hypothesis", default=None)
        s.add_argument("--timestamp", default=None)
        s.add_argument("--out", default=None, help="full table JSON (labels and scores only)")
        s.add_argument("--boot", type=int, default=2000)
        s.add_argument("--seed", type=int, default=0)
        s.add_argument("--leak-items", type=int, default=3)
        s.add_argument("--no-baselines", action="store_true")
    return ap


def main(argv: Sequence[str] | None = None):
    args = build_parser().parse_args(argv)
    if args.cmd == "build-cache":
        return build_cache(args)
    if args.cmd == "augment-cache":
        return augment_cache(args)
    return cmd_score(args, diagnose=args.cmd == "diagnose")


if __name__ == "__main__":
    main()
