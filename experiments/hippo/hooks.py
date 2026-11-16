"""``HippoLM``: the W19 hippocampal memory on a frozen Qwen3-family model, written at block L, read at L' > L.

``HippoLM`` is a ``pretrained_loop.HookedLM`` whose side is a ``memory.HippoMemory`` at block L = ``cfg.tap``.
It changes nothing in the residual stream. Instead:

  Capture at L   A forward pre-hook on L's attention (after ``_mask_hook``, so it sees the window mask)
                 recomputes the post-RoPE q and k from the module's own q_proj/k_proj, q_norm/k_norm and
                 the ``position_embeddings`` it is given, and turns the masked softmax probabilities, in
                 query-row chunks, into the relevance r and its finalisation time f (``relevance``). A
                 pre-hook on ``mlp.down_proj`` keeps the MLP intermediate (only for ``mlp`` content). The
                 block's output hook (``_tap``) then builds ``memory.state`` from h_L and returns None.
  Read at L'     The ``forward`` of each L' attention instance is replaced. Side off, or no state: the
                 original forward runs, so the windowed control is byte-identical to ``HookedLM``. Side on:
                 ``mem_attention`` computes q, k, v natively, then in float32 one softmax over the window
                 keys (the mask ``_mask_hook`` put in kwargs) and the memory entries together, GQA by head
                 groups, chunked over query rows; the output is cast back to the base dtype and goes
                 through o_proj. Memory keys/values come from the content through block L''s own
                 input_layernorm, k_proj/k_norm and v_proj (``content_kv``), or are L''s own k/v of the
                 stored positions (``native``). Each memory key gets RoPE at a virtual position computed
                 by the model's own rotary embedding: the stored position (``true``), t − W − recency
                 rank (``ordinal``) or t (``none``); the time label is shuffled under ``shuffle_time``.
                 The logit bias is b_mem − ω·age + β_ctx·cos(c_t, tag), and −inf where an entry is empty,
                 or still visible natively to the query (inside its window, read off the actual mask,
                 so block, sliding and the sink are all respected). ``--hip-read-top S`` keeps only the
                 S slots best matched by context cosine, plus ``read_neighbours`` adjacent events.

The loop is open: every L' must be > L (checked). Segment window mode is rejected (it folds the batch).
The model may be bfloat16 on GPU: the memory and the attention arithmetic run in float32, the projections
in the base dtype (as the model runs them).

Public API (for ``run_hippo.py`` and ``diag_hippo.py``)
  HippoLM(model, cfg, window=64, mode="block", sink=1, pad_id=0, window_layers="all")
      lm(ids, keep=None) → logits;  lm.condition(window, side) context manager (side = memory on/off);
      lm.memory: HippoMemory, with lm.memory.state (HippoState, after a side-on call) and
      lm.memory.state_bytes(window); lm.cfg; lm.blocks; lm.attn(i) → attention module of block i;
      lm.capture(layers) context manager → dict {layer: AttnInputs(x, cos_sin, vis)} filled by the next
      calls (inputs to those attention modules, after the window mask); lm.close() removes every hook.
  project_qkv(attn, x) → q (B,T,H,d), k, v (B,T,H_kv,d): pre-RoPE, base dtype, exactly as the module.
  content_kv(block, content) → k, v (B,T,H_kv,d) float32, pre-RoPE: content through the block's
      input_layernorm and its attention's k_proj/k_norm and v_proj.
  visibility(mask, T, device) → (B or 1, T, T) bool: which keys each query sees natively.
  iter_attention_probs(attn, x, cos_sin, vis, chunk) → yields (r0, r1, p) with p (B, H, r1 − r0, T)
      float32, the module's attention probabilities for query rows r0 … r1 − 1.
  relevance(attn, x, cos_sin, vis, sink, chunk) → r (B, T'), f (B, T') in side coordinates.
  mem_attention(attn, q, k, v, cos_sin, vis, pool_k, pool_v, idx, vpos, bias, rotary, chunk, chunk_elems)
      → attention output after o_proj (B, T, D) in the base dtype; idx/vpos/bias (B, T, M) model rows.
  find_rotary(model) → the model's rotary embedding module.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pretrained_loop as pl  # noqa: E402
from hippo.memory import HippoConfig, HippoMemory, HippoState, age_rank  # noqa: E402

NEG_INF = float("-inf")


@dataclass
class AttnInputs:
    x: torch.Tensor                                               # (B, T, D) normed input, base dtype
    cos_sin: tuple[torch.Tensor, torch.Tensor]                    # the module's position_embeddings
    vis: torch.Tensor                                             # (B or 1, T, T) bool


# ------------------------------------------------------------------ helpers
def find_rotary(model: nn.Module) -> nn.Module:
    for name, m in model.named_modules():
        if name.split(".")[-1] == "rotary_emb" and hasattr(m, "inv_freq"):
            return m
    raise ValueError("no rotary_emb module with inv_freq found (Qwen3 family expected)")


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), -1)


def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos + rotate_half(x) * sin


def project_qkv(attn: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, _ = x.shape
    d = attn.head_dim
    q = attn.q_norm(attn.q_proj(x).view(B, T, -1, d))
    k = attn.k_norm(attn.k_proj(x).view(B, T, -1, d))
    v = attn.v_proj(x).view(B, T, -1, d)
    return q, k, v


def content_kv(block: nn.Module, content: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    attn = pl._child(block, pl.ATTN_MIXERS)
    p = next(block.input_layernorm.parameters())
    x = block.input_layernorm(content.to(p.device, p.dtype))
    B, T, _ = x.shape
    d = attn.head_dim
    k = attn.k_norm(attn.k_proj(x).view(B, T, -1, d))
    v = attn.v_proj(x).view(B, T, -1, d)
    return k.float(), v.float()


def visibility(mask: torch.Tensor | None, T: int, device) -> torch.Tensor:
    """Native visibility (B or 1, T, T) from an additive or boolean 4D mask; None means causal."""
    if mask is None:
        return torch.ones(T, T, dtype=torch.bool, device=device).tril()[None]
    m = mask[:, 0, :, -T:] if mask.dim() == 4 else mask
    if m.dtype == torch.bool:
        return m
    return m > torch.finfo(m.dtype).min / 2


def iter_attention_probs(attn: nn.Module, x: torch.Tensor, cos_sin, vis: torch.Tensor, chunk: int = 128):
    """Yield (r0, r1, p (B, H, r1 − r0, T) float32): the module's masked softmax probabilities by row chunk."""
    q, k, _ = project_qkv(attn, x)
    cos, sin = (c.float()[:, None] for c in cos_sin)
    q = rope(q.float().transpose(1, 2), cos, sin)
    k = rope(k.float().transpose(1, 2), cos, sin)
    B, H, T, d = q.shape
    g = H // k.shape[1]
    kt = k[:, :, None].transpose(-1, -2)                          # (B, Hkv, 1, d, T)
    qg = q.view(B, k.shape[1], g, T, d)
    for r0 in range(0, T, chunk):
        r1 = min(T, r0 + chunk)
        s = (qg[:, :, :, r0:r1] @ kt) * attn.scaling
        s = s.masked_fill(~vis[:, None, None, r0:r1], NEG_INF)
        yield r0, r1, torch.softmax(s, -1).view(B, H, r1 - r0, T)


@torch.no_grad()
def relevance(attn: nn.Module, x: torch.Tensor, cos_sin, vis: torch.Tensor, sink: int,
              chunk: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """r_c = mean over queries q > c seeing c of p'(q, c)·n(q) (p' without the sink, head mean), f_c = last q
    seeing c; both (B, T − sink), side coordinates. Rows q > f_c contribute exact zeros to c's sums."""
    B, T = x.shape[:2]
    s = sink
    acc = torch.zeros(B, T - s, device=x.device)
    cnt = torch.zeros(B, T - s, device=x.device)
    col = torch.arange(T, device=x.device)
    for r0, r1, p in iter_attention_probs(attn, x, cos_sin, vis, chunk):
        ps = p[..., :s].sum(-1, keepdim=True)
        pn = (p[..., s:] / (1 - ps).clamp_min(1e-6)).mean(1)       # (B, C, T')
        v = vis[:, r0:r1, s:]
        nv = v.sum(-1, keepdim=True).float()
        ok = v & (col[None, s:] < col[r0:r1, None])[None]          # strictly later queries
        ok[:, : max(0, s - r0)] = False                            # the sink row is not a query
        acc = acc + torch.where(ok, pn * nv, 0.0).sum(1)
        cnt = cnt + ok.float().sum(1)
    r = torch.where(cnt > 0, acc / cnt.clamp_min(1), 0.0)
    vs = vis[:, s:, s:]
    q = torch.arange(T - s, device=x.device)[:, None]
    f = torch.where(vs, q, -1).amax(-2).expand(B, T - s).contiguous()
    return r, f


def mem_attention(attn: nn.Module, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cos_sin, vis: torch.Tensor,
                  pool_k: torch.Tensor, pool_v: torch.Tensor, idx: torch.Tensor, vpos: torch.Tensor,
                  bias: torch.Tensor, rotary: nn.Module, chunk: int = 128, chunk_elems: int = 1 << 26) -> torch.Tensor:
    """One float32 softmax over the window keys and M memory entries per query, then o_proj.

    q (B, T, H, d), k/v (B, T, H_kv, d) pre-RoPE in the base dtype (``project_qkv``); vis (B or 1, T, T);
    pool_k/pool_v (B, P, H_kv, d) pre-RoPE memory candidates; idx (B, T, M) rows into the pool; vpos (B, T, M)
    virtual model positions; bias (B, T, M) float32 logit bias, −inf for entries not read.
    """
    dt = q.dtype
    B, T, H, d = q.shape
    G = k.shape[2]
    g = H // G
    M = idx.shape[-1]
    cos, sin = (c.float()[:, None] for c in cos_sin)
    qf = rope(q.float().transpose(1, 2), cos, sin).view(B, G, g, T, d)
    kt = rope(k.float().transpose(1, 2), cos, sin)[:, :, None].transpose(-1, -2)    # (B, G, 1, d, T)
    vf = v.float().transpose(1, 2)[:, :, None]                    # (B, G, 1, T, d)
    pool_k, pool_v = pool_k.float(), pool_v.float()
    bi = torch.arange(B, device=q.device)[:, None, None]
    C = max(1, min(chunk, chunk_elems // max(1, B * M * G * d)))
    out = []
    for r0 in range(0, T, C):
        r1 = min(T, r0 + C)
        qc = qf[:, :, :, r0:r1]
        sw = (qc @ kt) * attn.scaling
        sw = sw.masked_fill(~vis[:, None, None, r0:r1], NEG_INF)
        ic = idx[:, r0:r1]
        km, vm = pool_k[bi, ic], pool_v[bi, ic]                    # (B, C, M, G, d)
        c_, s_ = rotary(km, vpos[:, r0:r1])                        # (B, C, M, d) float32
        km = rope(km, c_[..., None, :], s_[..., None, :])
        sm = torch.einsum("bgrcd,bcmgd->bgrcm", qc, km) * attn.scaling + bias[:, None, None, r0:r1]
        p = torch.softmax(torch.cat([sw, sm], -1), -1)
        o = p[..., :T] @ vf + torch.einsum("bgrcm,bcmgd->bgrcd", p[..., T:], vm)
        out.append(o)
    o = torch.cat(out, 3).reshape(B, H, T, d).transpose(1, 2).reshape(B, T, H * d)
    return attn.o_proj(o.to(dt))


# ------------------------------------------------------------------- HippoLM
class HippoLM(pl.HookedLM):
    """``HookedLM`` with ``HippoMemory`` written at block ``cfg.tap`` and read in the attention of ``cfg.inject``."""

    def __init__(self, model: nn.Module, cfg: HippoConfig, window: int = 64, mode: str = "block", sink: int = 1,
                 pad_id: int = 0, window_layers: str = "all") -> None:
        if mode == "segment":
            raise ValueError("HippoLM needs the unfolded stream; segment window mode is not supported")
        tc = pl.text_config(model)
        kv = getattr(tc, "num_key_value_heads", tc.num_attention_heads) * getattr(
            tc, "head_dim", tc.hidden_size // tc.num_attention_heads)
        memory = HippoMemory(tc.hidden_size, cfg, kv_width=kv)
        super().__init__(model, memory, cfg.tap, window, mode, window_layers, sink, pad_id, grad_checkpointing=False)
        self.memory, self.cfg = memory, cfg
        n = len(self.blocks)
        if not 0 <= cfg.tap < n or any(not cfg.tap < i < n for i in cfg.inject):
            raise ValueError(f"need 0 ≤ tap {cfg.tap} < every inject layer {cfg.inject} < {n} (open loop)")
        for i in (cfg.tap, *cfg.inject):
            a = self.attn(i)
            if self.kinds[i] != "attention" or a is None or not all(hasattr(a, x) for x in ("q_norm", "k_norm")):
                raise ValueError(f"block {i}: needs a Qwen3-style attention layer (q_norm, k_norm)")
        self.rotary = find_rotary(model)
        self._captures: list[tuple[tuple[int, ...], dict]] = []
        self._orig: dict[int, object] = {}
        a = self.attn(cfg.tap)
        self.handles.append(a.register_forward_pre_hook(self._capture_hook(cfg.tap), with_kwargs=True))
        self.handles.append(a.register_forward_pre_hook(self._relevance_hook, with_kwargs=True))
        self.handles.append(self.blocks[cfg.tap].mlp.down_proj.register_forward_pre_hook(self._inter_hook))
        for i in cfg.inject:
            a = self.attn(i)
            self.handles.append(a.register_forward_pre_hook(self._capture_hook(i), with_kwargs=True))
            self._orig[i] = a.forward
            a.forward = self._make_forward(i, a, a.forward)
        for i in range(n):                                        # inputs of other layers, for diagnostics
            if i not in (cfg.tap, *cfg.inject) and self.kinds[i] == "attention" and self.attn(i) is not None:
                self.handles.append(self.attn(i).register_forward_pre_hook(self._capture_hook(i), with_kwargs=True))

    def attn(self, i: int) -> nn.Module | None:
        return pl._child(self.blocks[i], pl.ATTN_MIXERS)

    def close(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []
        for i, f in self._orig.items():
            self.attn(i).forward = f
        self._orig = {}

    # ---------------------------------------------------------------- hooks
    @staticmethod
    def _inputs(args, kwargs):
        x = args[0] if args else kwargs["hidden_states"]
        pe = args[1] if len(args) > 1 else kwargs["position_embeddings"]
        mask = args[2] if len(args) > 2 else kwargs.get("attention_mask")
        return x, pe, mask

    def _capture_hook(self, i: int):
        def hook(mod, args, kwargs):
            want = [d for layers, d in self._captures if i in layers]
            if want:
                x, pe, mask = self._inputs(args, kwargs)
                rec = AttnInputs(x, pe, visibility(mask, x.shape[1], x.device))
                for d in want:
                    d[i] = rec
            return None
        return hook

    def _relevance_hook(self, mod, args, kwargs):
        if not self.side_on:
            return None
        x, pe, mask = self._inputs(args, kwargs)
        vis = visibility(mask, x.shape[1], x.device)
        r, f = relevance(mod, x, pe, vis, self.sink, self.cfg.chunk)
        self.memory.pending.update(rel=r, final=f)
        return None

    def _inter_hook(self, mod, args):
        if self.side_on and self.cfg.content == "mlp":
            self.memory.pending["inter"] = args[0][:, self.sink:].float()
            dp = mod
            self.memory.pending["decode"] = lambda z: dp(z.to(dp.weight.dtype))
        return None

    def _tap(self, mod, args, out):
        if not self.side_on:
            return None
        h = out[0] if isinstance(out, tuple) else out
        self.side(h[:, self.sink:].float())                       # builds memory.state; h is not changed
        self.memory.pending = {}
        return None

    def _make_forward(self, i: int, attn: nn.Module, orig):
        def forward(*args, **kwargs):
            if not self.side_on or self.memory.state is None or kwargs.get("past_key_values") is not None:
                return orig(*args, **kwargs)
            x, pe, mask = self._inputs(args, kwargs)
            return self.read(i, attn, x, pe, mask), None
        return forward

    # ----------------------------------------------------------------- read
    def read_plan(self, st: HippoState, vis: torch.Tensor, T: int) -> tuple[torch.Tensor, ...]:
        """idx (pool rows), vpos (virtual model positions), bias (−inf: not read), all (B, T, M) in model rows."""
        cfg, s = self.cfg, self.sink
        ids, pos = st.ids, st.pos
        B, Tp, M = ids.shape
        dev = ids.device
        t = torch.arange(Tp, device=dev)[None, :, None]
        idm = ids.clamp_min(0) + s
        vrow = vis[:, s:].expand(B, Tp, vis.shape[-1])
        valid = (ids >= 0) & (ids < t) & ~vrow.gather(-1, idm)
        cue = None
        if cfg.beta_ctx or cfg.read_top:
            c = nn.functional.normalize(st.ctx, dim=-1)
            tags = nn.functional.normalize(st.slot_tag, dim=-1)
            sim = c @ tags.transpose(1, 2)                          # (B, T', S)
            cue = sim.gather(-1, st.slot.clamp_min(0))
            if cfg.read_top:
                S = sim.shape[-1]
                present = torch.zeros(B, Tp, S + 1, dtype=torch.bool, device=dev)
                present.scatter_(-1, torch.where(valid, st.slot, S), True)
                present = present[..., :S]
                top = sim.masked_fill(~present, NEG_INF).topk(min(cfg.read_top, S), -1).indices
                sel = torch.zeros_like(present).scatter_(-1, top, True) & present
                keep = sel.clone()
                for j in range(1, cfg.read_neighbours + 1):
                    keep[..., j:] |= sel[..., :-j]
                    keep[..., :-j] |= sel[..., j:]
                valid = valid & keep.gather(-1, st.slot.clamp_min(0))
        if cfg.time == "true":
            vpos = pos + s
        elif cfg.time == "none":
            vpos = (t + s).expand(B, Tp, M)
        else:
            key = torch.where(valid, pos, -1)
            vpos = t + s - self.window - age_rank(key).clamp_min(0)
        bias = torch.full((B, Tp, M), cfg.b_mem, device=dev)
        if cfg.omega:
            bias = bias - cfg.omega * (t - pos).float()
        if cfg.beta_ctx:
            bias = bias + cfg.beta_ctx * cue
        bias = bias.masked_fill(~valid, NEG_INF)
        idx = ids.clamp_min(0) + (s if cfg.content == "native" else 0)
        pad = lambda x, v: torch.cat([x.new_full((B, s, M), v), x], 1)   # noqa: E731
        return pad(idx, 0), pad(vpos, 0), pad(bias, NEG_INF)

    def read(self, i: int, attn: nn.Module, x: torch.Tensor, pe, mask) -> torch.Tensor:
        st = self.memory.state
        q, k, v = project_qkv(attn, x)
        if self.cfg.content == "native":
            pool_k, pool_v = k, v
        else:
            pool_k, pool_v = content_kv(self.blocks[i], st.content)
        vis = visibility(mask, x.shape[1], x.device)
        idx, vpos, bias = self.read_plan(st, vis, x.shape[1])
        return mem_attention(attn, q, k, v, pe, vis, pool_k, pool_v, idx, vpos, bias, self.rotary,
                             self.cfg.chunk, self.cfg.chunk_elems)

    # -------------------------------------------------------------- forward
    @contextmanager
    def capture(self, layers):
        """Record the inputs of these layers' attention modules during the calls inside the block."""
        d: dict[int, AttnInputs] = {}
        entry = (tuple(int(i) for i in layers), d)
        self._captures.append(entry)
        try:
            yield d
        finally:
            self._captures.remove(entry)

    def __call__(self, ids: torch.Tensor, keep: int | None = None) -> torch.Tensor:
        self.memory.state = None
        try:
            return super().__call__(ids, keep)
        finally:
            self.memory.pending = {}
