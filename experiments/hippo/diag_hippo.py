"""W19 Stage 0 diagnostics D1–D5: does each fixed operator of the hippocampal memory measure what it should?

Nothing is trained. Every reading below comes from the frozen model's own computation on WikiText-103 text
(``--text-file``, contiguous ``pl.TextTask`` evaluation sequences of ``--seq-len`` tokens plus the BOS sink),
under the strict ``block`` window of ``--window`` W unless a reading says "full". The write layer is L
(``--layer``), the read layers L' (``--inject``, default L+1, L+2, L+4, L+8 below the model's depth). All
positions are side coordinates (model position − sink); the sink is excluded everywhere.

  D1 relevance   r_c (``hooks.relevance``: the windowed layer-L attention c receives, relative to uniform)
                 against later need: the attention mass the FULL model's layer L' puts on c from queries
                 q with q − c > W (heads averaged, each row renormalised without the sink, summed over q).
                 Per sequence, over the tokens that have such queries (c < T − 1 − W): Spearman ρ with
                 need, and the AUC for the top 10% of need. Baselines: random scores, recency (position c)
                 and token inverse frequency (−log count of the token id over all evaluation sequences).
                 The summed need falls with c because earlier tokens have more far queries, so the same
                 readings are also given for the need rate, need / (T − 1 − W − c), the mean per far query.
  D2 DG code     On the layer-L MLP intermediate a (``down_proj``'s input, windowed pass) and each code z
                 (raw a; ``topk`` k ∈ {32, 64, 256}; ``softmax`` β ∈ {0.5, 1, 2}; ``memory.dg_code``):
                 participation ratio (Σz²)²/Σz⁴ (and /I), the share of Σ|z| in the top 32/64/256 units,
                 decode fidelity cos(down_proj(z), down_proj(a)) and the norm ratio, and code overlap:
                 cos(z_i, z_j) (and support Jaccard for topk) for pairs of positions holding the same token
                 id against pairs holding different ids, with the AUC of same > different.
  D3 skip-ahead  For each L': cosine (per token and KV head, pre-RoPE) of the k and v that block L' derives
                 from the content (``hooks.content_kv``: ``resid`` = h_L, ``mlp`` = down_proj(code) with the
                 ``--hip-code*`` code, ``mlp_dense`` = down_proj(a), the MLP output itself) against L''s
                 native k/v in the windowed pass, and against the full model's. Then gap closure
                 (L_win − L_mem)/(L_win − L_full) of ``oracle_all`` (every earlier token stored: the ceiling
                 with perfect selection) per content mode ``resid``, ``mlp``, ``native``, true time.
  D4 time        ``oracle_all`` + ``native`` at each L' under time ``true``, ``ordinal``, ``none``, and the
                 ``shuffle_time`` control: gap closure each. ``oracle_all`` and ``shuffle_time`` are both
                 ``--hip-ctrl`` values, so the shuffle is applied here on top of the oracle state with
                 ``memory.shuffle_labels`` (the build is wrapped; the core is not edited).
  D5 boundaries  On sequences joined from ``--d5-pieces`` chunks taken from places at least ``--d5-sep``
                 characters apart in the text (WikiText's article headings are stripped from the local
                 files, so far-apart chunks stand in for different articles; each chunk starts at a sentence
                 start): the windowed h_L goes through the memory's own build (``empty`` control), and its
                 boundaries are scored against the joins: precision (detected boundaries with a join within
                 ±``--d5-tol``) and recall (joins with a boundary within the tolerance), with the chance
                 rates of the same number of boundaries placed at random, and the mean event length. The
                 same against paragraph starts (the token after a newline, joins excluded). Variants: the
                 configured detector (κ, min/max event from ``--hip-*``, so forced cuts at max_event
                 included), and mismatch-only detectors (max_event = ∞) for each ``--d5-kappas``; plus the
                 AUC of the raw mismatch m_t (for each τ in ``--hip-taus``) for "within the tolerance of a
                 join".

One JSON per invocation (``--out``) holds the arguments, the model facts and a block per diagnostic run.

    CUDA_VISIBLE_DEVICES=1 python experiments/hippo/diag_hippo.py --layer 7 \\
        --out results/hippo/stage0/diag_L7.json 2>&1 | tee results/hippo/stage0/diag_L7.log
    CUDA_VISIBLE_DEVICES="" python experiments/hippo/diag_hippo.py --tiny --seq-len 256 --window 16 \\
        --eval-n 4 --layer 1 --out /tmp/diag_tiny.json                      # offline smoke test
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pretrained_loop as pl  # noqa: E402
from hippo.hooks import HippoLM, content_kv, iter_attention_probs, project_qkv, relevance  # noqa: E402
from hippo.memory import (HippoConfig, add_args, boundaries, context, dg_code, mismatch,  # noqa: E402
                          shuffle_labels)

DIAGS = ("d1", "d2", "d3", "d4", "d5")
DEFAULT_TEXT = Path.home() / "limbic-data" / "wikitext103_test.txt"
CODE_VARIANTS = (("raw", None, 0, 0.0), ("topk32", "topk", 32, 1.0), ("topk64", "topk", 64, 1.0),
                 ("topk256", "topk", 256, 1.0), ("softmax0.5", "softmax", 0, 0.5), ("softmax1", "softmax", 0, 1.0),
                 ("softmax2", "softmax", 0, 2.0))
TIME_ARMS = (("true", "true", False), ("ordinal", "ordinal", False), ("none", "none", False),
             ("shuffle_time", "true", True))


# -------------------------------------------------------------------- stats
def ranks(x: torch.Tensor) -> torch.Tensor:
    """Average ranks (1-based, ties averaged) of a 1D tensor, float64 on CPU."""
    x = x.detach().double().cpu().flatten()
    order = x.argsort()
    _, inv, cnt = torch.unique_consecutive(x[order], return_inverse=True, return_counts=True)
    ends = cnt.cumsum(0).double()
    r = torch.empty_like(x)
    r[order] = ((ends - cnt + 1 + ends) / 2)[inv]
    return r


def spearman(a: torch.Tensor, b: torch.Tensor) -> float | None:
    ra, rb = ranks(a), ranks(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = (ra.square().sum() * rb.square().sum()).sqrt()
    return (ra @ rb / den).item() if den > 0 else None


def auc(score: torch.Tensor, label: torch.Tensor) -> float | None:
    """P(score_pos > score_neg) + ½ P(=) by ranks; None if a class is empty."""
    label = label.detach().cpu().flatten().bool()
    n1 = int(label.sum())
    n0 = label.numel() - n1
    if not n1 or not n0:
        return None
    r = ranks(score)
    return ((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)).item()


def summary(v: list) -> dict:
    """mean, sd and n of the non-None values."""
    v = [float(x) for x in v if x is not None and math.isfinite(x)]
    if not v:
        return {"mean": None, "sd": None, "n": 0}
    m = sum(v) / len(v)
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0
    return {"mean": m, "sd": sd, "n": len(v)}


def fmt(x, w: int = 7, p: int = 3) -> str:
    if isinstance(x, dict):
        x = x.get("mean")
    return f"{'-':>{w}s}" if x is None else f"{x:{w}.{p}f}"


# ------------------------------------------------------------------- setup
def tiny_qwen3(layers: int, seed: int, attn_impl: str):
    """Random small Qwen3 (GQA 4:2, head 16) for the offline smoke test; byte tokenizer ids < 257."""
    torch.manual_seed(seed)
    cfg = transformers.Qwen3Config(
        vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=layers, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, max_position_embeddings=4096,
        bos_token_id=256, eos_token_id=256, pad_token_id=256)
    return transformers.AutoModelForCausalLM.from_config(cfg, attn_implementation=attn_impl), pl.ByteTokenizer()


def load(args):
    if args.tiny:
        model, tok = tiny_qwen3(args.tiny_layers, args.seed, args.attn_impl)
        model = model.to(args.device, pl.DTYPES[args.dtype])
    else:
        ns = argparse.Namespace(tiny=False, model=args.model, dtype=args.dtype, attn_impl=args.attn_impl,
                                device=args.device, seed=args.seed)
        model, tok = pl.load_model(ns)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


@contextmanager
def hippo(model, cfg: HippoConfig, args, pad_id: int):
    """A ``HippoLM`` on the model for the duration of the block; its hooks are removed on exit (only one
    ``HookedLM`` may hold the model at a time, since every one installs window-mask hooks)."""
    lm = HippoLM(model, cfg, window=args.window, mode=args.window_mode, sink=1, pad_id=pad_id)
    try:
        yield lm
    finally:
        lm.close()


@contextmanager
def grab(module, pre: bool = False):
    """Record a module's input (``pre``) or output during the calls inside the block: box['x']."""
    box: dict = {}
    if pre:
        h = module.register_forward_pre_hook(lambda m, a: box.__setitem__("x", a[0]))
    else:
        h = module.register_forward_hook(lambda m, a, o: box.__setitem__("x", o[0] if isinstance(o, tuple) else o))
    try:
        yield box
    finally:
        h.remove()


@torch.no_grad()
def windowed_pass(lm: HippoLM, ids: torch.Tensor, window: int, layers=()) -> tuple[dict, dict]:
    """One side-off pass; returns ({'h': h_L, 'a': MLP intermediate, 'm': MLP output}, captured attention inputs),
    every tensor with the sink kept."""
    L = lm.cfg.tap
    blk = lm.blocks[L]
    with lm.condition(window, False), lm.capture(layers) as cap, grab(blk) as hb, \
            grab(blk.mlp.down_proj, pre=True) as ab, grab(blk.mlp.down_proj) as mb:
        lm(ids, keep=1)
    return {"h": hb["x"], "a": ab["x"], "m": mb["x"]}, cap


# ---------------------------------------------------------------------- D1
@torch.no_grad()
def later_need(attn, inp, sink: int, W: int, chunk: int) -> torch.Tensor:
    """(B, T') attention mass on each c from queries q with q − c > W: head mean, rows renormalised without
    the sink, summed over q."""
    B, T = inp.x.shape[:2]
    s = sink
    need = torch.zeros(B, T - s, device=inp.x.device)
    col = torch.arange(T, device=inp.x.device)
    for r0, r1, p in iter_attention_probs(attn, inp.x, inp.cos_sin, inp.vis, chunk):
        ps = p[..., :s].sum(-1, keepdim=True)
        pn = (p[..., s:] / (1 - ps).clamp_min(1e-6)).mean(1)       # (B, C, T')
        far = (col[r0:r1, None] - col[None, s:]) > W
        far[: max(0, s - r0)] = False
        need += (pn * far).sum(1)
    return need


def d1(model, args, cfg0, batches, tok, counts: torch.Tensor) -> dict:
    W, s, L = args.window, 1, cfg0.tap
    gen = torch.Generator().manual_seed(args.seed + 1)
    names = ("relevance", "random", "recency", "inv_freq")
    targets = ("need", "need_rate")
    rows = {lp: {tg: {n: {"spearman": [], "auc_top10": []} for n in names} for tg in targets} for lp in cfg0.inject}
    need_mean = {lp: {tg: [] for tg in targets} for lp in cfg0.inject}
    rel_stats = []
    with hippo(model, cfg0, args, tok.eos_token_id) as lm:
        for ids, _, _ in batches:
            ids = ids.to(lm.input_device)
            _, cap = windowed_pass(lm, ids, W, [L])
            a = cap[L]
            r, _ = relevance(lm.attn(L), a.x, a.cos_sin, a.vis, s, cfg0.chunk)
            with lm.condition(0, False), lm.capture(cfg0.inject) as full:
                lm(ids, keep=1)
            needs = {lp: later_need(lm.attn(lp), full[lp], s, W, cfg0.chunk) for lp in cfg0.inject}
            Tp = r.shape[1]
            elig = torch.arange(Tp) < Tp - 1 - W
            n_el = int(elig.sum())
            pos = torch.arange(Tp, dtype=torch.float64)
            n_far = (Tp - 1 - W - pos).clamp_min(1)[elig]
            for b in range(len(ids)):
                tid = ids[b, s:].cpu()
                scores = {"relevance": r[b].cpu(), "random": torch.rand(Tp, generator=gen), "recency": pos,
                          "inv_freq": -counts[tid].double().log()}
                rel_stats.append(r[b].cpu()[elig].mean().item())
                for lp, nd in needs.items():
                    y0 = nd[b].cpu()[elig].double()
                    for tg, y in (("need", y0), ("need_rate", y0 / n_far)):
                        top = torch.zeros(n_el, dtype=torch.bool)
                        top[y.topk(max(1, round(0.1 * n_el))).indices] = True
                        need_mean[lp][tg].append(y.mean().item())
                        for n, sc in scores.items():
                            rows[lp][tg][n]["spearman"].append(spearman(sc[elig], y))
                            rows[lp][tg][n]["auc_top10"].append(auc(sc[elig], top))
    out = {"eligible_tokens_per_seq": n_el, "relevance_mean": summary(rel_stats), "layers": {}}
    for lp in cfg0.inject:
        out["layers"][str(lp)] = {tg: {n: {k: summary(v) for k, v in d.items()} for n, d in rows[lp][tg].items()}
                                  for tg in targets}
        for tg in targets:
            out["layers"][str(lp)][tg]["mean"] = summary(need_mean[lp][tg])
    for tg in targets:
        print(f"\nD1 relevance vs later {tg} (full-model attention from q − c > {W}), mean over sequences")
        print(f"{'L′':>4s} {tg:>9s} " + " ".join(f"{n + ' ρ':>13s} {n + ' AUC':>14s}" for n in names))
        for lp in cfg0.inject:
            blk = out["layers"][str(lp)][tg]
            print(f"{lp:4d} {fmt(blk['mean'], 9, 4)} "
                  + " ".join(f"{fmt(blk[n]['spearman'], 13)} {fmt(blk[n]['auc_top10'], 14)}" for n in names))
    return out


# ---------------------------------------------------------------------- D2
def pair_samples(tid: torch.Tensor, n: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Up to n index pairs holding the same token id (distinct positions) and n holding different ids."""
    N = tid.numel()
    key = tid.double() * 2 + torch.rand(N, generator=gen, dtype=torch.float64)    # random order within an id
    order = key.argsort()
    same = (tid[order[1:]] == tid[order[:-1]]).nonzero().flatten()
    same = same[torch.randperm(len(same), generator=gen)[:n]]
    sp = torch.stack([order[same], order[same + 1]], 1)
    i, j = torch.randint(0, N, (2, 3 * n), generator=gen)
    keep = (tid[i] != tid[j]).nonzero().flatten()[:n]
    return sp, torch.stack([i[keep], j[keep]], 1)


@torch.no_grad()
def d2(model, args, cfg0, batches, tok) -> dict:
    W, s, L = args.window, 1, cfg0.tap
    gen = torch.Generator().manual_seed(args.seed + 2)
    acc = {v[0]: {k: [] for k in ("pr", "top32", "top64", "top256", "dec_cos", "dec_norm", "cos_same", "cos_diff",
                                  "jac_same", "jac_diff")} for v in CODE_VARIANTS}
    I = None
    with hippo(model, cfg0, args, tok.eos_token_id) as lm:
        dp = lm.blocks[L].mlp.down_proj
        for ids, _, _ in batches:
            ids = ids.to(lm.input_device)
            g, _ = windowed_pass(lm, ids, W)
            a = g["a"][:, s:].float().flatten(0, 1)                  # (N, I)
            m = g["m"][:, s:].float().flatten(0, 1)
            I = a.shape[-1]
            tid = ids[:, s:].flatten().cpu()
            sp, dpair = pair_samples(tid, args.d2_pairs, gen)
            sp, dpair = sp.to(a.device), dpair.to(a.device)
            for name, code, k, beta in CODE_VARIANTS:
                z = a if code is None else dg_code(a, code, k, beta)
                z2 = z.square()
                acc[name]["pr"].append((z2.sum(-1).square() / z2.square().sum(-1).clamp_min(1e-30)).mean().item())
                za = z.abs()
                tot = za.sum(-1).clamp_min(1e-30)
                srt = za.sort(-1, descending=True).values
                for kk in (32, 64, 256):
                    acc[name][f"top{kk}"].append((srt[:, :kk].sum(-1) / tot).mean().item())
                dec = dp(z.to(dp.weight.dtype)).float() if code is not None else m
                acc[name]["dec_cos"].append(F.cosine_similarity(dec, m, dim=-1, eps=1e-8).mean().item())
                acc[name]["dec_norm"].append((dec.norm(dim=-1) / m.norm(dim=-1).clamp_min(1e-12)).mean().item())
                for tag, pr in (("same", sp), ("diff", dpair)):
                    if len(pr):
                        c = F.cosine_similarity(z[pr[:, 0]], z[pr[:, 1]], dim=-1, eps=1e-8)
                        acc[name][f"cos_{tag}"].append(c.cpu())
                        if code == "topk":
                            u, v = z[pr[:, 0]] != 0, z[pr[:, 1]] != 0
                            jac = (u & v).sum(-1).float() / (u | v).sum(-1).clamp_min(1).float()
                            acc[name][f"jac_{tag}"].append(jac.cpu())
    out = {"intermediate": I, "variants": {}}
    print(f"\nD2 DG code on the layer-{L} MLP intermediate (I = {I}), windowed pass")
    print(f"{'code':>11s} {'PR':>8s} {'PR/I':>7s} {'top32':>7s} {'top64':>7s} {'top256':>7s} {'decCos':>7s} "
          f"{'decNrm':>7s} {'cosSame':>7s} {'cosDiff':>7s} {'AUCsd':>7s} {'jacSame':>7s} {'jacDiff':>7s}")
    for name, *_ in CODE_VARIANTS:
        d = acc[name]
        blk = {k: summary(d[k]) for k in ("pr", "top32", "top64", "top256", "dec_cos", "dec_norm")}
        blk["pr_over_I"] = blk["pr"]["mean"] / I if blk["pr"]["mean"] is not None else None
        for k in ("cos_same", "cos_diff", "jac_same", "jac_diff"):
            blk[k] = summary(torch.cat(d[k]).tolist()) if d[k] else None
        if d["cos_same"] and d["cos_diff"]:
            cs, cd = torch.cat(d["cos_same"]), torch.cat(d["cos_diff"])
            blk["auc_same_vs_diff"] = auc(torch.cat([cs, cd]), torch.cat([torch.ones(len(cs)), torch.zeros(len(cd))]))
        else:
            blk["auc_same_vs_diff"] = None
        out["variants"][name] = blk
        print(f"{name:>11s} {fmt(blk['pr'], 8, 1)} {fmt(blk['pr_over_I'], 7, 4)} {fmt(blk['top32'])} "
              f"{fmt(blk['top64'])} {fmt(blk['top256'])} {fmt(blk['dec_cos'])} {fmt(blk['dec_norm'])} "
              f"{fmt(blk['cos_same'])} {fmt(blk['cos_diff'])} {fmt(blk['auc_same_vs_diff'])} "
              f"{fmt(blk['jac_same'])} {fmt(blk['jac_diff'])}")
    return out


# ------------------------------------------------------------- D3 / D4 gaps
def baselines(model, args, cfg0, batches, tok) -> dict:
    with hippo(model, cfg0, args, tok.eos_token_id) as lm:
        win = pl.evaluate(lm, batches, args.window, False, "lm")
        full = pl.evaluate(lm, batches, 0, False, "lm")
    return {"windowed": win, "full": full}


def gap_closure(base: dict, loss: float) -> float | None:
    den = base["windowed"]["loss"] - base["full"]["loss"]
    return (base["windowed"]["loss"] - loss) / den if abs(den) > 1e-9 else None


def oracle_eval(model, args, cfg0, batches, tok, base: dict, cache: dict, lp: int, content: str, tm: str,
                shuffle: bool) -> dict:
    """windowed+memory loss of ``oracle_all`` reading at L' alone (cached across D3 and D4)."""
    key = (lp, content, tm, shuffle)
    if key in cache:
        return cache[key]
    cfg = dataclasses.replace(cfg0, inject=(lp,), content=content, time=tm, ctrl="oracle_all")
    t0 = time.time()
    with hippo(model, cfg, args, tok.eos_token_id) as lm:
        if shuffle:                                               # oracle_all and shuffle_time are both ctrls
            build = lm.memory.build

            def shuffled(*a, **kw):
                st = build(*a, **kw)
                return dataclasses.replace(st, pos=shuffle_labels(st.ids, cfg.seed))
            lm.memory.build = shuffled
        r = pl.evaluate(lm, batches, args.window, True, "lm")
    res = {"loss": r["loss"], "token_acc": r["token_acc"], "gap_closure": gap_closure(base, r["loss"]),
           "seconds": round(time.time() - t0, 1)}
    cache[key] = res
    return res


@torch.no_grad()
def d3(model, args, cfg0, batches, tok, base: dict, cache: dict) -> dict:
    W, s, L = args.window, 1, cfg0.tap
    modes = ("resid", "mlp", "mlp_dense")
    cos = {lp: {ref: {md: {"k": [], "v": []} for md in modes} for ref in ("windowed", "full")} for lp in cfg0.inject}
    with hippo(model, cfg0, args, tok.eos_token_id) as lm:
        dp = lm.blocks[L].mlp.down_proj
        for ids, _, _ in batches:
            ids = ids.to(lm.input_device)
            g, cap = windowed_pass(lm, ids, W, cfg0.inject)
            with lm.condition(0, False), lm.capture(cfg0.inject) as full:
                lm(ids, keep=1)
            a = g["a"][:, s:].float()
            contents = {"resid": g["h"][:, s:].float(),
                        "mlp": dp(dg_code(a, cfg0.code, cfg0.code_k, cfg0.code_beta).to(dp.weight.dtype)).float(),
                        "mlp_dense": g["m"][:, s:].float()}
            for lp in cfg0.inject:
                nat = {ref: project_qkv(lm.attn(lp), c[lp].x[:, s:])[1:] for ref, c in (("windowed", cap),
                                                                                        ("full", full))}
                for md, ct in contents.items():
                    k, v = content_kv(lm.blocks[lp], ct)
                    for ref, (nk, nv) in nat.items():
                        cos[lp][ref][md]["k"].append(F.cosine_similarity(k, nk.float(), dim=-1).mean().item())
                        cos[lp][ref][md]["v"].append(F.cosine_similarity(v, nv.float(), dim=-1).mean().item())
    out = {"cosine": {}, "gap": {}}
    print(f"\nD3 skip-ahead: cos(content → block L′ k/v, native k/v), pre-RoPE; L = {L}")
    print(f"{'L′':>4s} {'ref':>8s} " + " ".join(f"{md + ' k':>11s} {md + ' v':>11s}" for md in modes))
    for lp in cfg0.inject:
        out["cosine"][str(lp)] = {ref: {md: {kv: summary(x) for kv, x in d.items()} for md, d in r.items()}
                                  for ref, r in cos[lp].items()}
        for ref in ("windowed", "full"):
            blk = out["cosine"][str(lp)][ref]
            print(f"{lp:4d} {ref:>8s} " + " ".join(f"{fmt(blk[md]['k'], 11)} {fmt(blk[md]['v'], 11)}" for md in modes))
    print(f"\nD3 gap closure, oracle_all, true time (windowed {base['windowed']['loss']:.4f}, "
          f"full {base['full']['loss']:.4f})")
    print(f"{'L′':>4s} " + " ".join(f"{c + ' loss':>12s} {c + ' gap':>11s}" for c in ("resid", "mlp", "native")))
    for lp in cfg0.inject:
        row = {c: oracle_eval(model, args, cfg0, batches, tok, base, cache, lp, c, "true", False)
               for c in ("resid", "mlp", "native")}
        out["gap"][str(lp)] = row
        print(f"{lp:4d} " + " ".join(f"{fmt(row[c]['loss'], 12, 4)} {fmt(row[c]['gap_closure'], 11)}"
                                     for c in ("resid", "mlp", "native")))
    return out


def d4(model, args, cfg0, batches, tok, base: dict, cache: dict) -> dict:
    out = {}
    print(f"\nD4 temporal reference: oracle_all + native, gap closure (windowed {base['windowed']['loss']:.4f}, "
          f"full {base['full']['loss']:.4f})")
    print(f"{'L′':>4s} " + " ".join(f"{n + ' loss':>15s} {n + ' gap':>14s}" for n, *_ in TIME_ARMS))
    for lp in cfg0.inject:
        row = {n: oracle_eval(model, args, cfg0, batches, tok, base, cache, lp, "native", tm, sh)
               for n, tm, sh in TIME_ARMS}
        out[str(lp)] = row
        print(f"{lp:4d} " + " ".join(f"{fmt(row[n]['loss'], 15, 4)} {fmt(row[n]['gap_closure'], 14)}"
                                     for n, *_ in TIME_ARMS))
    return out


# ---------------------------------------------------------------------- D5
def joined_sequences(text: str, tok, args) -> list[tuple[list[int], list[int], list[int]]]:
    """(tokens, joins, paragraph starts) per sequence, side coordinates: ``--d5-pieces`` chunks from places at
    least ``--d5-sep`` characters apart, each starting at a sentence start."""
    rng = random.Random(args.seed + 5)
    P, T = args.d5_pieces, args.seq_len
    lens = [T // P] * (P - 1) + [T - (T // P) * (P - 1)]
    span = max(lens) * 16                                         # characters read per chunk (≥ 1 token/char)
    hi = len(text) - 2 * span
    if hi <= 0 or hi < P * args.d5_sep:
        raise SystemExit(f"text too short for {P} chunks {args.d5_sep} characters apart")
    nl_cache: dict[int, bool] = {}

    def is_nl(i: int) -> bool:
        if i not in nl_cache:
            nl_cache[i] = "\n" in tok.decode([i])
        return nl_cache[i]

    out = []
    for _ in range(args.eval_n):
        for _ in range(1000):
            offs = [rng.randrange(hi) for _ in range(P)]
            if all(abs(x - y) >= args.d5_sep for i, x in enumerate(offs) for y in offs[i + 1:]):
                break
        ids, joins = [], []
        for o, n in zip(offs, lens):
            j = text.find(" . ", o)
            st = j + 3 if 0 <= j < o + span else o
            piece = tok.encode(text[st:st + span])[:n]
            if len(piece) < n:
                raise SystemExit("chunk too short; raise the character span")
            if ids:
                joins.append(len(ids))
            ids += piece
        jset = set(joins)
        paras = [t for t in range(1, T) if is_nl(ids[t - 1]) and t not in jset]
        out.append((ids, joins, paras))
    return out


def score_bounds(bound: torch.Tensor, targets: list[list[int]], tol: int) -> dict:
    """Precision / recall of boundaries (B, T') against target positions within ±tol, with chance rates for
    the same number of boundaries placed uniformly at random over t ≥ 1."""
    B, T = bound.shape
    prec, rec, base_p, base_r, n_det, ev_len = [], [], [], [], [], []
    for b in range(B):
        det = bound[b].nonzero().flatten().tolist()
        tg = targets[b]
        near = torch.zeros(T, dtype=torch.bool)
        for t in tg:
            near[max(1, t - tol):t + tol + 1] = True
        n_det.append(len(det))
        ev_len.append(T / (len(det) + 1))
        if det:
            prec.append(sum(near[t].item() for t in det) / len(det))
        if tg:
            hit = torch.zeros(T, dtype=torch.bool)
            hit[det] = True
            rec.append(sum(bool(hit[max(1, t - tol):t + tol + 1].any()) for t in tg) / len(tg))
            rho = len(det) / (T - 1)
            base_p.append(near[1:].float().mean().item())
            base_r.append(sum(1 - (1 - rho) ** (min(T, t + tol + 1) - max(1, t - tol)) for t in tg) / len(tg))
    return {"precision": summary(prec), "recall": summary(rec), "chance_precision": summary(base_p),
            "chance_recall": summary(base_r), "boundaries_per_seq": summary(n_det), "mean_event_len": summary(ev_len)}


@torch.no_grad()
def d5(model, args, cfg0, tok, text: str) -> dict:
    W, s, L, tol = args.window, 1, cfg0.tap, args.d5_tol
    seqs = joined_sequences(text, tok, args)
    cfg = dataclasses.replace(cfg0, ctrl="empty")
    ms, bounds, joins, paras, hs = [], [], [], [], []
    with hippo(model, cfg, args, tok.eos_token_id) as lm:
        for i in range(0, len(seqs), args.batch):
            chunk = seqs[i:i + args.batch]
            ids = torch.tensor([[tok.bos_token_id] + x[0] for x in chunk], device=lm.input_device)
            g, _ = windowed_pass(lm, ids, W)
            h = g["h"][:, s:].float()
            z = torch.zeros(h.shape[:2], device=h.device)
            st = lm.memory.build(h, z, z.long())                    # the memory's own write path, no slots
            xt, cs = context(h, cfg.taus)
            ms.append(torch.stack([mismatch(xt, cs[:, :, j]) for j in range(len(cfg.taus))], 0).cpu())
            bounds.append(st.boundary.cpu())
            joins += [x[1] for x in chunk]
            paras += [x[2] for x in chunk]
            hs.append(st.mismatch.cpu())
    m_all = torch.cat(ms, 1)                                      # (n_tau, N, T')
    bound = torch.cat(bounds, 0)
    m_cfg = torch.cat(hs, 0)
    N, Tp = bound.shape
    variants = {f"configured k{cfg.kappa:g} ev{cfg.min_event}-{cfg.max_event}": bound}
    for kap in args.d5_kappas:
        variants[f"mismatch_only k{kap:g} min{cfg.min_event}"] = boundaries(m_cfg, kap, cfg.min_event, Tp + 1).cpu()
    out = {"sequences": N, "pieces": args.d5_pieces, "tol": tol, "sep_chars": args.d5_sep, "variants": {},
           "mismatch_auc_join": {}}
    print(f"\nD5 boundaries on {N} sequences of {args.d5_pieces} far-apart chunks (±{tol} tokens), L = {L}")
    print(f"{'variant':>30s} {'target':>6s} {'prec':>7s} {'chance':>7s} {'recall':>7s} {'chance':>7s} "
          f"{'n/seq':>7s} {'evLen':>7s}")
    for name, bd in variants.items():
        blk = {"joins": score_bounds(bd, joins, tol), "paragraphs": score_bounds(bd, paras, tol)}
        out["variants"][name] = blk
        for tg in ("joins", "paragraphs"):
            r = blk[tg]
            print(f"{name:>30s} {tg[:6]:>6s} {fmt(r['precision'])} {fmt(r['chance_precision'])} {fmt(r['recall'])} "
                  f"{fmt(r['chance_recall'])} {fmt(r['boundaries_per_seq'], 7, 1)} {fmt(r['mean_event_len'], 7, 1)}")
    near = torch.zeros(N, Tp, dtype=torch.bool)
    for b, js in enumerate(joins):
        for t in js:
            near[b, max(1, t - tol):t + tol + 1] = True
    print(f"mismatch m_t AUC for 'within ±{tol} of a join' (t ≥ 2): "
          + ", ".join(f"τ={tau}" for tau in cfg.taus))
    for j, tau in enumerate(cfg.taus):
        out["mismatch_auc_join"][str(tau)] = auc(m_all[j][:, 2:].flatten(), near[:, 2:].flatten())
    print("  " + "  ".join(f"τ={tau}: {fmt(out['mismatch_auc_join'][str(tau)])}" for tau in cfg.taus))
    return out


# --------------------------------------------------------------------- main
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--diag", default="d1,d2,d3,d4,d5", help="comma-separated subset of " + ",".join(DIAGS))
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B-Base")
    ap.add_argument("--tiny", action="store_true", help="random small Qwen3 + byte tokenizer (offline smoke test)")
    ap.add_argument("--tiny-layers", type=int, default=10)
    ap.add_argument("--dtype", choices=list(pl.DTYPES), default=None, help="default bfloat16, float32 with --tiny")
    ap.add_argument("--device", default=None, help="default cuda if available, else cpu")
    ap.add_argument("--attn-impl", choices=["sdpa", "eager"], default="sdpa")
    ap.add_argument("--layer", type=int, default=7, help="L: the write (tap) layer; overrides --hip-tap")
    ap.add_argument("--inject", type=int, nargs="+", default=None,
                    help="L' read layers (default L+1, L+2, L+4, L+8 below the depth); overrides --hip-inject")
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--window-mode", choices=["block", "sliding"], default="block")
    ap.add_argument("--seq-len", type=int, default=2048, help="tokens per sequence, excluding the sink")
    ap.add_argument("--eval-n", type=int, default=32, help="sequences (each diagnostic)")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--text-file", default=str(DEFAULT_TEXT))
    ap.add_argument("--max-chars", type=int, default=0, help="> 0: read only this many characters of the text")
    ap.add_argument("--d2-pairs", type=int, default=2048, help="same / different token pairs per batch")
    ap.add_argument("--d5-pieces", type=int, default=4, help="chunks joined per sequence")
    ap.add_argument("--d5-sep", type=int, default=50_000, help="minimum character distance between chunks")
    ap.add_argument("--d5-tol", type=int, default=8, help="± tokens for a boundary to match a join")
    ap.add_argument("--d5-kappas", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="default results/hippo/stage0/diag_L<L>.json")
    add_args(ap)
    args = ap.parse_args(argv)
    args.diag = [d.strip().lower() for d in args.diag.split(",") if d.strip()]
    bad = [d for d in args.diag if d not in DIAGS]
    if bad:
        ap.error(f"unknown --diag {bad}; choose from {DIAGS}")
    args.dtype = args.dtype or ("float32" if args.tiny else "bfloat16")
    args.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.window_mode == "block" and args.seq_len % args.window:
        ap.error("--seq-len must be a multiple of --window for block windows")
    return args


def main(argv=None) -> dict:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    t_start = time.time()
    model, tok = load(args)
    tc = pl.text_config(model)
    n_layers = tc.num_hidden_layers
    L = args.layer
    inject = args.inject or [L + d for d in (1, 2, 4, 8) if L + d < n_layers]
    if not inject or any(not L < i < n_layers for i in inject):
        raise SystemExit(f"need {L} < every inject layer < {n_layers}, got {inject}")
    args.hip_tap, args.hip_inject = L, inject
    cfg0 = HippoConfig.from_args(args)
    text = Path(args.text_file).read_text(encoding="utf-8", errors="replace")
    if args.max_chars:
        text = text[:args.max_chars]
    ids = torch.tensor(tok.encode(text))
    task = pl.TextTask(ids, ids, args.seq_len, 1, tok.bos_token_id, args.window)
    batches = task.eval_batches(args.eval_n, args.batch)
    n_seq = sum(len(b[0]) for b in batches)
    eval_ids = torch.cat([b[0][:, 1:].flatten() for b in batches])
    counts = torch.bincount(eval_ids, minlength=int(ids.max()) + 1).clamp_min(1)
    with hippo(model, cfg0, args, tok.eos_token_id) as lm:
        check = pl.check_window(lm)
    print(f"{'tiny-qwen3' if args.tiny else args.model}: {n_layers} layers, d_model {tc.hidden_size}, "
          f"{args.dtype} on {args.device}; L = {L}, L′ = {inject}; {args.window_mode} window {args.window}, "
          f"seq {args.seq_len}, {n_seq} sequences ({len(ids):,} text tokens); window check: {check}")

    res: dict = {"args": vars(args), "config": cfg0.to_dict(),
                 "model": {"name": "tiny-qwen3" if args.tiny else args.model, "layers": n_layers,
                           "d_model": tc.hidden_size, "window_check": check, "transformers": transformers.__version__,
                           "sequences": n_seq, "text_tokens": len(ids)}}
    base, cache = None, {}
    for dg in args.diag:
        t0 = time.time()
        if dg in ("d3", "d4") and base is None:
            base = baselines(model, args, cfg0, batches, tok)
            res["baselines"] = base
            print(f"\nbaselines: windowed loss {base['windowed']['loss']:.4f}, full {base['full']['loss']:.4f}")
        if dg == "d1":
            res["d1"] = d1(model, args, cfg0, batches, tok, counts)
        elif dg == "d2":
            res["d2"] = d2(model, args, cfg0, batches, tok)
        elif dg == "d3":
            res["d3"] = d3(model, args, cfg0, batches, tok, base, cache)
        elif dg == "d4":
            res["d4"] = d4(model, args, cfg0, batches, tok, base, cache)
        else:
            res["d5"] = d5(model, args, cfg0, tok, text)
        res[dg]["seconds"] = round(time.time() - t0, 1)
    res["seconds"] = round(time.time() - t_start, 1)
    out = Path(args.out or f"results/hippo/stage0/diag_L{L}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=str))
    print(f"\nwrote {out} ({res['seconds']} s)")
    return res


if __name__ == "__main__":
    main()
