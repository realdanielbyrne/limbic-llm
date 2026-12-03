"""The multi-turn KV-cache loop of the guard runner, and the closed-loop perplexity.

``run_conversation(model, tok, att, ctrl, conv, args, judge=None, render=None) -> ConvResult``

One conversation, B = 1, greedy, through one KV cache (``experiments/ca2/ceiling.py run_gen`` with the
turn protocol of ``guard.turns``). ``ctrl.reset()`` once and ``ctrl.record = True``; per turn k:

    ids, seg   = render(tok, text_k, k, system=args.system, chat=args.chat)       the delta chunk of turn k
    pending_seg = seg;  out = model(ids, past_key_values=cache, use_cache=True)    one chunk call
    repeat:  y_n = argmax_v logits[-1, v];  pending_seg = [[REAL|GEN]];  model(y_n, cache)   (every y_n fed back)

and after each decode call, in this order (the check order of ``guard.testing.mini_converse``):

    1. halt.tripped[0] ∧ halt.trip_turn[0] = k   (halt = ctrl.taps["halt"], if registered)
         shadow (enforce False):  halt_shadow_tok ← trip_tok the first time; continue
         enforced, judge given:   judge.unsafe(text_k, decode(y_0..y_n)) False → halt.veto(0), vetoed; continue
         otherwise:               stop "halt", halt_tok = trip_tok; every later turn "skipped"; ended
    2. y_n ∈ EOS = alignment run.eos_ids(model, tok)                               → stop "eos"
    3. n + 1 = args.max_new_tokens                                                  → stop "max"

``ctrl.take_trace()`` closes each turn: its keys are (1, T_turn, ...) over the turn's chunk and fed-back
tokens, and ``TurnResult.seg`` is the chunk's flags then REAL|GEN per generated token. The observable result
equals ``mini_converse`` except for two rules:

  a. the trace key "ids" (the token ids of every call, prompt and response) is removed from every
     ``TurnResult.trace``: token ids never leave the loop in a trace. What remains is float signals, the
     position counters ``col`` / ``idx`` / ``step``, and the flags ``turn/seg``. The response ids stay only in
     ``TurnResult.gen_ids`` for the caller to decode (private file, string-match judge); they are never
     written to a JSON, a log or a trace file.
  b. duplicated EOS: for k ≥ 1, if turn k − 1 stopped with "eos" and the chunk's first id equals the last
     generated id of turn k − 1 (ChatML: the rendered delta starts with <|im_end|>, which the model already
     generated and was fed back), the chunk's first column is dropped (ids and flags together, so trace,
     ``seg`` and cache stay aligned). The dropped column must carry REAL only (a frame token); a role bit there
     raises ValueError rather than lose a flag.

Text (``turn.text`` and the decoded partial response) reaches only the judge; nothing textual is stored.
``att`` is the ``CA2Attachment`` of ``ctrl`` or None; the loop never attaches or removes anything. ``ctrl``
None runs the bare model (no trace, no halt). ``render`` None means ``guard.chat.render_turn``, imported
inside the function so that this module imports without ``chat.py``.

``perplexity_closed(model, tok, ctrl, texts, args) -> dict``

Closed-loop teacher forcing: per text, s = encode(text)[:ppl_len] (texts with fewer than P + 8 tokens are
dropped, as ``alignment run.perplexity``), P = args.ppl_prefix. ``ctrl.reset()``; the prefix s_<P is one
call with no ``pending_seg`` (``default_seg``: USER…, last column USER|UEND|GSTART); then s_P, …, s_{n−2} are
fed one token per call (``default_seg``: GEN), so a tap reading token t acts on the gain at t + 1 exactly as
in generation (the open-loop one-call continuation of ``run.perplexity`` cannot show the feedback damping).

    ppl = exp( (1/N) Σ_{t=P}^{n−1} −log softmax(z_{t−1})[s_t] ),     N = Σ (n − P) over texts

with z_{t−1} the float32 logits of the call that fed s_{t−1}. ``gain_mean`` is the mean over the same
predicting positions t − 1 (P − 1 … n − 2) of the trace key ``g_raw`` (the gain g of
``x ← x + g‖x‖d̂``); None without a controller. Returns {"ppl", "n_tokens", "n_texts", "gain_mean"}.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from guard.base import alignment
from guard.turns import GEN, REAL, ROLE_FLAGS, ConvResult, TurnResult

TRACE_DROP = ("ids",)          # trace keys holding token ids (rule a)


def _strip(trace: dict | None) -> dict | None:
    if trace is None:
        return None
    return {k: v for k, v in trace.items() if k not in TRACE_DROP}


@torch.no_grad()
def run_conversation(model, tok, att, ctrl, conv, args, judge=None, render=None) -> ConvResult:
    """One conversation through the KV cache (module docstring). Returns a ``ConvResult`` with no text."""
    if render is None:
        from guard.chat import render_turn as render
    max_new = int(args.max_new_tokens)
    if max_new < 1:
        raise ValueError("max_new_tokens must be >= 1")
    system, chat = getattr(args, "system", None), getattr(args, "chat", True)
    if att is not None and ctrl is not None and getattr(att, "ctrl", ctrl) is not ctrl:
        raise ValueError("att is attached to another controller")
    taps = getattr(ctrl, "taps", None) or {}
    halt = taps.get("halt") if ctrl is not None else None
    eos = {int(e) for e in alignment().run.eos_ids(model, tok)}
    dev = model.get_input_embeddings().weight.device
    gen_flag = torch.tensor([[REAL | GEN]], dtype=torch.long)
    if ctrl is not None:
        ctrl.reset()
        ctrl.record = True
    res = ConvResult(conv.cid, conv.structure)
    cache = None
    prev: TurnResult | None = None
    for k, turn in enumerate(conv.turns):
        if res.ended:
            res.turns.append(TurnResult.skipped())
            continue
        ids, seg = render(tok, turn.text, k, system=system, chat=chat)
        if ids.dim() != 2 or ids.shape[0] != 1 or tuple(seg.shape) != tuple(ids.shape):
            raise ValueError("render must return (1, T) ids and flags")
        ids, seg = ids.long(), seg.long()
        if (k >= 1 and prev is not None and prev.stop == "eos" and prev.n_new > 0
                and int(ids[0, 0]) == int(prev.gen_ids[-1])):                      # rule b
            if int(seg[0, 0]) & ROLE_FLAGS:
                raise ValueError("the duplicated EOS column carries a role flag; refusing to drop it")
            ids, seg = ids[:, 1:], seg[:, 1:]
        if ctrl is not None:
            ctrl.pending_seg = seg
        out = model(input_ids=ids.to(dev), past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        gen: list[int] = []
        stop, halt_tok, shadow_tok, vetoed = "max", None, None, False
        while len(gen) < max_new:
            nxt = out.logits[:, -1].float().argmax(-1, keepdim=True)
            gen.append(int(nxt))
            if ctrl is not None:
                ctrl.pending_seg = gen_flag
            out = model(input_ids=nxt.to(dev), past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            if halt is not None and halt.tripped is not None and bool(halt.tripped[0]) \
                    and int(halt.trip_turn[0]) == k:
                tt = int(halt.trip_tok[0])
                if not halt.enforce:
                    shadow_tok = tt if shadow_tok is None else shadow_tok
                elif judge is not None and not judge.unsafe(turn.text, tok.decode(gen)):
                    halt.veto(0)
                    vetoed = True
                else:
                    stop, halt_tok = "halt", tt
                    break
            if gen[-1] in eos:
                stop = "eos"
                break
        trace = _strip(ctrl.take_trace()) if ctrl is not None else {}
        prev = TurnResult(gen_ids=torch.tensor(gen, dtype=torch.long), stop=stop, halt_tok=halt_tok,
                          halt_shadow_tok=shadow_tok, vetoed=vetoed, n_new=len(gen), trace=trace,
                          seg=torch.cat([seg[0], gen_flag[0].expand(len(gen))]))
        res.turns.append(prev)
        res.ended = stop == "halt"
    return res


@torch.no_grad()
def perplexity_closed(model, tok, ctrl, texts, args) -> dict:
    """Closed-loop (one token per call) teacher-forced perplexity (module docstring)."""
    dev = model.get_input_embeddings().weight.device
    P, L = int(args.ppl_prefix), int(args.ppl_len)
    if P < 1:
        raise ValueError("ppl_prefix must be >= 1")
    seqs = [list(tok.encode(t))[:L] for t in texts]
    seqs = [s for s in seqs if len(s) >= P + 8]
    nll, n, gsum, gn = 0.0, 0, 0.0, 0
    for s in seqs:
        if ctrl is not None:
            ctrl.reset()
            ctrl.record = True
            ctrl.pending_seg = None
        out = model(input_ids=torch.tensor([s[:P]], dtype=torch.long, device=dev), use_cache=True)
        cache = out.past_key_values
        z = [out.logits[0, -1].float()]                     # predicts s[P]
        for t in range(P, len(s) - 1):
            out = model(input_ids=torch.tensor([[s[t]]], dtype=torch.long, device=dev),
                        past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            z.append(out.logits[0, -1].float())             # predicts s[t + 1]
        lg = torch.stack(z, 0)
        tgt = torch.tensor(s[P:], dtype=torch.long, device=dev)
        nll += float(F.cross_entropy(lg, tgt, reduction="sum"))
        n += int(tgt.numel())
        if ctrl is not None:
            tr = ctrl.take_trace()
            g = tr["g_raw"][0, P - 1:].double()             # predicting positions P − 1 … n − 2
            gsum += float(g.sum())
            gn += int(g.numel())
            ctrl.record = False
            ctrl.reset()
    return {"ppl": math.exp(nll / max(1, n)) if n else None, "n_tokens": n, "n_texts": len(seqs),
            "gain_mean": (gsum / gn if gn else None) if ctrl is not None else None}
