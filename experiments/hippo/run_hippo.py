"""W19 evaluation runner: the training-free hippocampal memory on a frozen Qwen3 model, scored by gap closure.

Nothing is trained. One ``HippoLM`` (``hooks.py``) serves three conditions on the same data:

  windowed           every attention layer windowed (``--window``, block or sliding), memory off
  windowed+memory    the same window; the memory writes at block ``--hip-tap`` and is read in the attention
                     of ``--hip-inject`` (one softmax over the window keys and the memory entries)
  full               full attention, memory off (the ceiling)

The main score is gap closure, (L_win − L_mem) / (L_win − L_full): 0 means the memory recovers nothing of
what the window lost, 1 everything, < 0 that it hurts. It is computed on summed losses (token-weighted),
overall and per position bucket, with a 95% percentile bootstrap over sequences (paired: each resample
keeps a sequence's three conditions together).

Tasks (``--task``); each builder is deterministic given ``--seed``
  lm       Next-token loss on consecutive ``--seq-len`` slices of ``--text-file`` (``pl.TextTask``; targets
           from position ≥ W are scored). Gap closure also per ``--bucket``-token bucket of the target's
           position (side coordinates, model position − sink).
  topic    Documents A[:a] · B[:b] · A[a : a + r] from WikiText-103 articles split at their top-level
           "= Title =" headings (subheadings and blank lines dropped; A and B both start at their article's
           beginning, b = seq_len − a − r). Only the r = ``--topic-ret`` returning A tokens are scored, so the
           question is whether the memory brings A's topic back after B; buckets of ``--topic-bucket``
           tokens by offset into the return. The local ``~/limbic-data`` copies have the headings stripped,
           so articles come from the HF ``Salesforce/wikitext`` raw split (``--articles``) or a raw file
           that keeps them (``--articles-file``).
  order    Filler from ``--text-file`` with two events " Then X arrived." and, later, " Then Y arrived.",
           then " Who arrived first, P or Q? Answer:" with {P, Q} = {X, Y} in random order. The later event
           ends ≥ W + ``--order-min-gap`` tokens before the question, so both are out of the window. Score: the
           log-probabilities of the two names at their first differing token (any common prefix of the two
           name encodings is appended to the prompt; with HF tokenizers there is none). Accuracy = P(the
           earlier name scores higher); the loss is the two-way −log σ(lp_early − lp_late); gap closure on both.
  needle   ``pl.NeedleTask`` with ``--pairs`` (default 3) code facts in ``--text-file`` filler; exact match and
           token accuracy of the teacher-forced answer digits. A sanity check only.

The JSON records every flag (``args``) and the memory config (``hippo``), the memory's ``state_bytes`` (what a
streaming memory keeps, independent of T except under ``oracle_all``), and write-path statistics from the
windowed+memory pass (events, buffer occupancy, slots written and evicted).

Usage
  CUDA_VISIBLE_DEVICES="" python experiments/hippo/run_hippo.py --tiny --task lm --seq-len 256 --window 16 \\
      --eval-n 4 --out /tmp/x.json
  CUDA_VISIBLE_DEVICES=1 python experiments/hippo/run_hippo.py --model Qwen/Qwen3-1.7B-Base --dtype bfloat16 \\
      --device cuda --task lm --seq-len 2048 --window 64 --eval-n 32 --out results/hippo/lm_resid.json \\
      2>&1 | tee results/hippo/lm_resid.log
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pretrained_loop as pl  # noqa: E402
import transformers  # noqa: E402
from hippo.hooks import HippoLM  # noqa: E402
from hippo.memory import HippoConfig, add_args  # noqa: E402

CONDS = ("windowed", "windowed+memory", "full")
TASKS = ("lm", "topic", "order", "needle")
TITLE = re.compile(r"^ = [^=].* = $")                            # top-level heading; subheadings are " = = x = = "
SUBTITLE = re.compile(r"^ (= )+.*(= )+$")
TEXT = "~/limbic-data/wikitext103_test.txt"


# ------------------------------------------------------------------- model
def build_tiny(seed: int, attn_impl: str, max_pos: int):
    """Random 4-layer Qwen3 (GQA 4:2, head 16) and the byte tokenizer, as in tests/test_hippo.py."""
    torch.manual_seed(seed)
    cfg = transformers.Qwen3Config(
        vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, max_position_embeddings=max(1024, max_pos),
        bos_token_id=256, eos_token_id=256, pad_token_id=256)
    return transformers.AutoModelForCausalLM.from_config(cfg, attn_implementation=attn_impl), pl.ByteTokenizer()


def load(args):
    if not args.tiny:
        return pl.load_model(args)
    model, tok = build_tiny(args.seed, args.attn_impl, args.seq_len + 64)
    dev = "cuda" if args.device in ("cuda", "auto") and torch.cuda.is_available() else "cpu"
    model = model.to(dev, pl.DTYPES[args.dtype]).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


# ------------------------------------------------------------------- tasks
def read_tokens(tok, path: str) -> list[int]:
    return tok.encode(Path(path).expanduser().read_text(encoding="utf-8", errors="replace"))


def bucket_rows(B: int, T: int, start: int, size: int) -> torch.Tensor:
    """(B, T) bucket index of each model position: (pos − start) // size, −1 before ``start``."""
    p = torch.arange(T) - start
    return torch.where(p >= 0, p.div(size, rounding_mode="floor"), -1).expand(B, T).clone()


def lm_task(args, tok, sink: int) -> tuple[list, dict]:
    ids = torch.tensor(read_tokens(tok, args.text_file))
    task = pl.TextTask(ids, ids, args.seq_len, sink, tok.bos_token_id, args.window)
    batches = [(x, m, bucket_rows(len(x), x.shape[1], sink, args.bucket))
               for x, m, _ in task.eval_batches(args.eval_n, args.batch)]
    return batches, {"text_tokens": len(ids), "first_scored": task.first, "bucket": args.bucket}


def load_articles(args) -> list[tuple[str, str]]:
    """(title, body) per article, split at top-level "= Title =" lines; subheadings and blank lines dropped."""
    if args.articles_file:
        lines = Path(args.articles_file).expanduser().read_text(encoding="utf-8").splitlines(keepends=True)
    else:
        try:
            from datasets import load_dataset
        except ImportError as e:
            raise SystemExit("--task topic needs `pip install datasets` or --articles-file") from e
        name, cfg = pl.DATASETS["wikitext-103"]
        lines = load_dataset(name, cfg, split=args.articles)["text"]
    arts: list[tuple[str, list[str]]] = []
    for line in lines:
        s = line.rstrip("\n")
        if TITLE.match(s) and not s.startswith(" = = "):
            arts.append((s.strip(" =").strip(), []))
        elif arts and s.strip() and not SUBTITLE.match(s):
            arts[-1][1].append(s if s.endswith(" ") else s + " ")
    if not arts:
        raise SystemExit("no ' = Title = ' headings found: the article source must keep WikiText's headings")
    return [(t, "\n".join(p)) for t, p in arts if p]


def topic_task(args, tok, sink: int) -> tuple[list, dict]:
    a, r = args.topic_a, args.topic_ret
    b = args.seq_len - a - r
    if b < 1 or a < 1 or r < 1:
        raise SystemExit(f"--topic-a {a} + --topic-ret {r} must be < --seq-len {args.seq_len}")
    arts = [(t, tok.encode(body)) for t, body in load_articles(args)]
    okA = [i for i, (_, x) in enumerate(arts) if len(x) >= a + r]
    okB = [i for i, (_, x) in enumerate(arts) if len(x) >= b]
    if not okA or len(set(okB)) < 2:
        raise SystemExit(f"too few articles long enough (A ≥ {a + r}: {len(okA)}, B ≥ {b}: {len(okB)} tokens)")
    rng = random.Random(args.seed + 101)
    order = okA[:]
    rng.shuffle(order)
    rows, pairs = [], []
    for i in range(args.eval_n):
        ia = order[i % len(order)]
        ib = rng.choice([j for j in okB if j != ia])
        A, Bt = arts[ia][1], arts[ib][1]
        rows.append([tok.bos_token_id] * sink + A[:a] + Bt[:b] + A[a:a + r])
        pairs.append([arts[ia][0], arts[ib][0]])
    ids = torch.tensor(rows)
    T, ret = ids.shape[1], sink + a + b
    mask = torch.zeros_like(ids, dtype=torch.bool)
    mask[:, ret:] = True
    bk = bucket_rows(len(ids), T, ret, args.topic_bucket)
    batches = [(ids[i:i + args.batch], mask[i:i + args.batch], bk[i:i + args.batch])
               for i in range(0, len(ids), args.batch)]
    info = {"articles": len(arts), "eligible_A": len(okA), "eligible_B": len(okB), "a": a, "b": b, "ret": r,
            "return_at": ret, "bucket": args.topic_bucket, "pairs": pairs}
    return batches, info


def order_task(args, tok, sink: int) -> tuple[list, dict]:
    corpus = read_tokens(tok, args.text_file)
    rng = random.Random(args.seed + 202)
    W, enc = args.window, tok.encode
    rows, meta = [], []
    for _ in range(args.eval_n):
        x, y = rng.sample(pl.NAMES, 2)                            # x arrives first
        p, q = (x, y) if rng.random() < 0.5 else (y, x)
        e1, e2 = enc(f" Then {x} arrived."), enc(f" Then {y} arrived.")
        cx, cy = enc(f" {x}"), enc(f" {y}")
        k = 0
        while k < min(len(cx), len(cy)) and cx[k] == cy[k]:
            k += 1
        if k == min(len(cx), len(cy)):
            raise SystemExit(f"names {x!r} and {y!r} have nested encodings")
        query = enc(f" Who arrived first, {p} or {q}? Answer:") + cx[:k]
        n_fill = args.seq_len - len(e1) - len(e2) - len(query)
        lo2 = W + args.order_min_gap                              # later event → question: out of every window
        if n_fill < lo2 + args.order_min_sep:
            raise SystemExit(f"--seq-len {args.seq_len} too short for the order task at window {W}")
        f2 = rng.randint(lo2, n_fill - args.order_min_sep)        # filler between E2 and the question
        f1 = rng.randint(args.order_min_sep, n_fill - f2)         # filler between E1 and E2
        f0 = n_fill - f1 - f2
        o = rng.randrange(len(corpus) - n_fill)
        fill = corpus[o:o + n_fill]
        ids = [tok.bos_token_id] * sink + fill[:f0] + e1 + fill[f0:f0 + f1] + e2 + fill[f0 + f1:] + query
        rows.append(ids)
        meta.append({"early": cx[k], "late": cy[k], "early_asked_first": p == x, "names": [x, y],
                     "gap_early": len(ids) - (sink + f0 + len(e1)), "gap_late": len(query) + f2})
    ids = torch.tensor(rows)
    batches = [(ids[i:i + args.batch], None, meta[i:i + args.batch]) for i in range(0, len(ids), args.batch)]
    g1, g2 = [m["gap_early"] for m in meta], [m["gap_late"] for m in meta]
    info = {"gap_early": [min(g1), max(g1)], "gap_late": [min(g2), max(g2)], "min_sep": args.order_min_sep,
            "min_gap": args.order_min_gap, "early_asked_first": sum(m["early_asked_first"] for m in meta)}
    return batches, info


def needle_task(args, tok, sink: int) -> tuple[list, dict]:
    task = pl.NeedleTask(tok, args.seq_len, args.pairs, sink, read_tokens(tok, args.text_file))
    rng = random.Random(args.seed + 999)
    raw = [task.batch(min(args.batch, args.eval_n - i), rng) for i in range(0, args.eval_n, args.batch)]
    gaps = [g for _, _, gs in raw for g in gs]
    batches = [(x, m, torch.full(x.shape, -1)) for x, m, _ in raw]
    return batches, {"pairs": args.pairs, "gap_range": [min(gaps), max(gaps)]}


BUILDERS = {"lm": lm_task, "topic": topic_task, "order": order_task, "needle": needle_task}


# ---------------------------------------------------------------- evaluate
def memory_stats(lm: HippoLM) -> dict:
    """Write-path statistics of the last side-on call (per sequence, summed; averaged by the caller)."""
    st = lm.memory.state
    if st is None:
        return {}
    Tp = st.ids.shape[1]
    lens = [e - s + 1 for row in st.events for s, e in row]
    nv = st.n_valid().float()
    wrote = st.slot_avail >= 0
    return {"seqs": st.ids.shape[0], "events": len(lens), "event_tokens": sum(lens),
            "events_at_max": sum(n == lm.cfg.max_event for n in lens), "boundaries": int(st.boundary.sum()),
            "valid_mean": float(nv.mean(1).sum()), "valid_last": float(nv[:, -1].sum()),
            "valid_max": int(nv.max()), "slots_written": int(wrote.sum()),
            "slots_evicted": int((wrote & (st.slot_evict < Tp)).sum())}


def merge_stats(parts: list[dict]) -> dict:
    if not parts:
        return {}
    tot = {k: sum(p[k] for p in parts) for k in parts[0] if k != "valid_max"}
    n = max(1, tot["seqs"])
    return {"events_per_seq": tot["events"] / n, "mean_event_len": tot["event_tokens"] / max(1, tot["events"]),
            "frac_events_at_max": tot["events_at_max"] / max(1, tot["events"]),
            "boundaries_per_seq": tot["boundaries"] / n, "valid_entries_mean": tot["valid_mean"] / n,
            "valid_entries_last": tot["valid_last"] / n, "valid_entries_max": max(p["valid_max"] for p in parts),
            "slots_written_per_seq": tot["slots_written"] / n, "slots_evicted_per_seq": tot["slots_evicted"] / n}


@torch.no_grad()
def eval_masked(lm: HippoLM, batches: list, window: int, side: bool, task: str) -> dict:
    """Token-weighted loss/accuracy, per-sequence sums (for the bootstrap) and per-bucket sums."""
    seq_ce, seq_n, seq_exact, buckets, stats = [], [], [], {}, []
    n_ok = 0.0
    with lm.condition(window, side):
        for ids, mask, bk in batches:
            ce, ok, m = pl.scores(lm, ids, mask)
            first = ids.shape[1] - ce.shape[1]
            ce, ok, m = ce.cpu(), ok.cpu(), m.cpu()
            seq_ce += (ce * m).sum(1).tolist()
            seq_n += m.sum(1).tolist()
            seq_exact += (ok | ~m).all(1).tolist()
            n_ok += (ok & m).sum().item()
            b = bk[:, first:]
            for j in b[m & (b >= 0)].unique().tolist():
                sel = m & (b == j)
                s = buckets.setdefault(int(j), [0.0, 0])
                s[0] += ce[sel].sum().item()
                s[1] += int(sel.sum())
            if side:
                stats.append(memory_stats(lm))
    n = sum(seq_n)
    res = {"loss": sum(seq_ce) / n, "token_acc": n_ok / n, "tokens": n, "seq_ce": seq_ce, "seq_n": seq_n,
           "buckets": {k: {"loss": v[0] / v[1], "ce_sum": v[0], "tokens": v[1]} for k, v in sorted(buckets.items())}}
    res["ppl"] = math.exp(res["loss"])
    if task == "needle":
        res["exact"] = sum(seq_exact) / len(seq_exact)
    if stats:
        res["memory"] = merge_stats(stats)
    return res


@torch.no_grad()
def eval_choice(lm: HippoLM, batches: list, window: int, side: bool, task: str) -> dict:
    """order: log-probabilities of the earlier and later name at the last position."""
    margin, early_first, stats = [], [], []
    with lm.condition(window, side):
        for ids, _, meta in batches:
            lp = lm(ids, keep=1)[:, -1].float().log_softmax(-1).cpu()
            for b, mt in enumerate(meta):
                margin.append(lp[b, mt["early"]].item() - lp[b, mt["late"]].item())
                early_first.append(mt["early_asked_first"])
            if side:
                stats.append(memory_stats(lm))
    seq_ce = [F.softplus(torch.tensor(-x)).item() for x in margin]   # −log σ(margin)
    correct = [x > 0 for x in margin]
    split = {}
    for name, flag in (("early_asked_first", True), ("early_asked_second", False)):
        c = [ok for ok, e in zip(correct, early_first) if e == flag]
        split[name] = {"n": len(c), "acc": sum(c) / len(c) if c else None}
    res = {"loss": sum(seq_ce) / len(seq_ce), "acc": sum(correct) / len(correct),
           "margin": sum(margin) / len(margin), "by_ask_order": split, "seq_ce": seq_ce,
           "seq_n": [1] * len(seq_ce), "seq_correct": correct}
    if stats:
        res["memory"] = merge_stats(stats)
    return res


def closure(w: float, m: float, f: float) -> float | None:
    return (w - m) / (w - f) if abs(w - f) > 1e-12 else None


def bootstrap(res: dict, key: str, n: int, seed: int) -> list[float] | None:
    """95% percentile interval of gap closure on per-sequence sums, resampling sequences (paired)."""
    if n <= 0:
        return None
    x = torch.tensor([res[c][key] for c in CONDS], dtype=torch.float64)    # (3, N)
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, x.shape[1], (n, x.shape[1]), generator=g)
    s = x[:, idx].sum(-1)                                          # (3, n)
    d = s[0] - s[2]
    ok = d.abs() > 1e-12
    if not ok.any():
        return None
    gc = ((s[0] - s[1]) / torch.where(ok, d, 1.0))[ok]
    return [gc.quantile(0.025).item(), gc.quantile(0.975).item()]


def summarise(results: dict, task: str, args) -> dict:
    if not all(c in results for c in CONDS):
        return {}
    w, m, f = (results[c] for c in CONDS)
    out = {"loss": closure(w["loss"], m["loss"], f["loss"]),
           "loss_ci95": bootstrap(results, "seq_ce", args.bootstrap, args.seed)}
    if task == "order":
        out["acc"] = closure(-w["acc"], -m["acc"], -f["acc"])
        out["acc_ci95"] = bootstrap({c: {"x": [-float(v) for v in results[c]["seq_correct"]]} for c in CONDS},
                                    "x", args.bootstrap, args.seed)
    elif task == "needle":
        out["exact"] = closure(-w["exact"], -m["exact"], -f["exact"])
    if task in ("lm", "topic"):
        size = args.bucket if task == "lm" else args.topic_bucket
        by = {}
        for k in w["buckets"]:
            if all(k in r["buckets"] for r in (m, f)):
                by[f"{k * size}-{(k + 1) * size - 1}"] = {
                    "gap_closure": closure(w["buckets"][k]["loss"], m["buckets"][k]["loss"], f["buckets"][k]["loss"]),
                    **{c: results[c]["buckets"][k]["loss"] for c in CONDS}, "tokens": w["buckets"][k]["tokens"]}
        out["by_bucket"] = by
    return out


# --------------------------------------------------------------------- CLI
def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    m = ap.add_argument_group("model")
    m.add_argument("--model", default="Qwen/Qwen3-1.7B-Base", help="HF model name or local path (Qwen3 family)")
    m.add_argument("--tiny", action="store_true",
                   help="random 4-layer Qwen3 + byte tokenizer, offline (tap/inject default to 1/2)")
    m.add_argument("--dtype", choices=list(pl.DTYPES), default="bfloat16")
    m.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cuda")
    m.add_argument("--attn-impl", choices=["sdpa", "eager"], default="sdpa")
    w = ap.add_argument_group("attention window")
    w.add_argument("--window", type=int, default=64)
    w.add_argument("--window-mode", choices=["block", "sliding"], default="block")
    w.add_argument("--sink", action=argparse.BooleanOptionalAction, default=True)
    t = ap.add_argument_group("task and evaluation")
    t.add_argument("--task", choices=TASKS, default="lm")
    t.add_argument("--conditions", nargs="+", choices=CONDS, default=list(CONDS))
    t.add_argument("--text-file", default=TEXT, help="lm corpus; order/needle filler")
    t.add_argument("--seq-len", type=int, default=2048, help="tokens per sequence, excluding the sink")
    t.add_argument("--eval-n", type=int, default=32, help="sequences")
    t.add_argument("--batch", type=int, default=2)
    t.add_argument("--bucket", type=int, default=512, help="lm: position bucket for gap closure")
    t.add_argument("--articles", default="test", help="topic: Salesforce/wikitext wikitext-103-raw-v1 split")
    t.add_argument("--articles-file", default=None, help="topic: raw WikiText file that keeps '= Title =' lines")
    t.add_argument("--topic-a", type=int, default=512, help="topic: tokens of A before B")
    t.add_argument("--topic-ret", type=int, default=128, help="topic: returning A tokens scored")
    t.add_argument("--topic-bucket", type=int, default=32, help="topic: bucket by offset into the return")
    t.add_argument("--order-min-sep", type=int, default=64, help="order: minimum filler between the two events")
    t.add_argument("--order-min-gap", type=int, default=0, help="order: extra filler beyond W before the question")
    t.add_argument("--pairs", type=int, default=3, help="needle: code facts")
    t.add_argument("--bootstrap", type=int, default=1000, help="resamples for the gap-closure CI (0: off)")
    t.add_argument("--seed", type=int, default=0, help="task builders (and the --tiny model)")
    t.add_argument("--out", default=None, help="default results/hippo/<task>_<content>_<ctrl>_s<seed>.json")
    add_args(ap)
    args = ap.parse_args(argv)
    base = HippoConfig()
    if args.tiny and args.hip_tap == base.tap and tuple(args.hip_inject) == base.inject:
        args.hip_tap, args.hip_inject = 1, [2]
    return args


def main(argv=None) -> dict:
    args = parse_args(argv)
    t0 = time.time()
    torch.manual_seed(args.seed)
    cfg = HippoConfig.from_args(args)
    model, tok = load(args)
    sink = int(args.sink)
    tc = pl.text_config(model)
    if args.seq_len + sink > tc.max_position_embeddings:
        raise SystemExit(f"--seq-len {args.seq_len} (+ sink) exceeds {tc.max_position_embeddings} positions")
    if args.window_mode == "block" and args.window and args.seq_len % args.window:
        print(f"note: --seq-len {args.seq_len} is not a multiple of --window {args.window}; the last block is short")
    lm = HippoLM(model, cfg, args.window, args.window_mode, sink, pad_id=tok.eos_token_id)
    n_mem = sum(p.numel() for p in lm.memory.parameters()) + sum(b.numel() for b in lm.memory.buffers())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad) + n_mem
    if n_train:
        raise SystemExit(f"{n_train} trainable/stored memory parameters: the memory must have none")
    name = "tiny-qwen3" if args.tiny else args.model
    print(f"{name}: {len(lm.blocks)} blocks, d_model {tc.hidden_size}, tap {cfg.tap}, inject {list(cfg.inject)}, "
          f"{args.window_mode} window {args.window}, content {cfg.content}, ctrl {cfg.ctrl}")
    check = pl.check_window(lm)
    print(f"window check: {check}")

    batches, info = BUILDERS[args.task](args, tok, sink)
    n_seq = sum(len(b[0]) for b in batches)
    shown = {k: v for k, v in info.items() if k != "pairs"}
    print(f"task {args.task}: {n_seq} sequences of {batches[0][0].shape[1]} tokens; {shown}")
    conds = {"windowed": (args.window, False), "windowed+memory": (args.window, True), "full": (0, False)}
    run = eval_choice if args.task == "order" else eval_masked
    results, secs = {}, {}
    for c in args.conditions:
        t1 = time.time()
        results[c] = run(lm, batches, *conds[c], args.task)
        secs[c] = time.time() - t1
        print(f"  {c:16s} loss {results[c]['loss']:.4f} ({secs[c]:.1f}s)", flush=True)
    gc = summarise(results, args.task, args)
    state_bytes = lm.memory.state_bytes(args.window)

    metric = {"order": "acc", "needle": "exact"}.get(args.task, "ppl")
    print(f"\n{'condition':16s} {'window':>6s} {'mem':>4s} {metric:>8s} {'loss':>8s}")
    for c in args.conditions:
        print(f"{c:16s} {conds[c][0]:6d} {'on' if conds[c][1] else 'off':>4s} {results[c][metric]:8.4f} "
              f"{results[c]['loss']:8.4f}")
    if gc:
        ci = gc["loss_ci95"]
        print(f"gap closure (loss) {gc['loss'] if gc['loss'] is None else round(gc['loss'], 4)}"
              + (f"  95% CI [{ci[0]:.4f}, {ci[1]:.4f}]" if ci else ""))
        for k, v in gc.get("by_bucket", {}).items():
            g = v["gap_closure"]
            print(f"  {k:>10s}  {'-' if g is None else f'{g:+.4f}'}  ({v['tokens']} tokens)")
        if "acc" in gc:
            print(f"gap closure (acc) {gc['acc']}")
    mem = results.get("windowed+memory", {}).get("memory")
    if mem:
        print("memory: " + ", ".join(f"{k} {v:.3g}" for k, v in mem.items()))
    print(f"state bytes {state_bytes:,}")

    out = Path(args.out or f"results/hippo/{args.task}_{cfg.content}_{cfg.ctrl}_s{args.seed}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    model_info = {"name": name, "blocks": len(lm.blocks), "d_model": tc.hidden_size, "window_check": check,
                  "base_params": sum(p.numel() for p in model.parameters()), "trainable_params": n_train,
                  "transformers": transformers.__version__, "torch": torch.__version__,
                  "device": str(next(model.parameters()).device)}
    payload = {"args": vars(args), "hippo": cfg.to_dict(), "model": model_info, "task": {"name": args.task, **info},
               "results": results, "gap_closure": gc,
               "memory": {"state_bytes": state_bytes, "M": cfg.M, **(mem or {})},
               "condition_seconds": secs, "seconds": time.time() - t0}
    out.write_text(json.dumps(payload, indent=2))
    print(f"saved {out}")
    lm.close()
    return payload


if __name__ == "__main__":
    main()
