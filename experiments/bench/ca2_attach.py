"""Round-12 CA2 side channel packaged as a round-15 ``Attachment`` (``experiments/bench/attach.py``).

Configuration: round 12's stage-1 design, the first law arm of ``reason.preset_arms("stage1", 0.2, srcs, ...)``,
which is ``law:agree:reinforce`` on both Qwen models (``srcs[0]`` is always ``agree``), resolved with
``reason.resolve`` and the parser defaults of ``experiments/ca2/reason.py``:

    direction gist, source agree (s_t = [cos(h_t − b_{t−1}, m_{t−1} − b_{t−1})]_+), polarity reinforce,
    smooth ema (leak 0.9; kappa 0.5 unused by ema), g_min 0, g_max 0.2, g_abs max(2.0, 0.2) = 2.0,
    betas (0.9, 0.995), sink_skip 1, regulator none, release_rho 1.0 (release ids resolved but inert),
    no dose cap, steer_from last_prompt, read at block L = n // 2, injected at the input of block M = L + 1.

Thinking is off in round 15, and ``reason.controller`` then uses no span gate (``span_end_id=None``), so the
controller is the plain ``CA2Controller``; only the driving source's taps are needed (``agree`` needs none, as
``taps_for="drive"``). This exact arm never ran in round 12 (no round-12 results file contains it); the brief fixes
the configuration. ``resolved_settings`` returns all of it for the sidecar JSON.

Per call and per row (the attachment contract):
  * a model forward pre-hook, registered before ``CA2Attachment``'s hooks, calls ``ctrl.reset()`` at every new
    sequence (no cache / empty cache / new cache object) and hands the call's ``attention_mask`` to the controller
    (``pending_mask``), so padding is honoured in prefill and decode;
  * ``BenchCA2Controller`` changes one rule of ``CA2Controller._positions``: in the first call of a sequence with
    T > 1, ``last_prompt`` steers the last *real* column of each row (the original steers column −1, which is the
    same under left padding but a pad under right padding). Signatures are unchanged.
  * a model forward hook accumulates activity counters (on device; one host sync in ``stats()``).
A multi-row call without an attention mask (lm-eval's log-likelihood path) treats every column as real; such calls
are counted in ``stats()["maskless_multirow_calls"]`` and the runners avoid them (batch size 1 for MMLU).
The controller computes in float32 whatever the model dtype and casts the injected stream back.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
import pretrained_loop as pl  # noqa: E402
from bench.attach import CallTracker, call_info  # noqa: E402
from ca2.controller import CA2Attachment, CA2Controller  # noqa: E402

ARM = "law:agree:reinforce"
RELEASE_WORDS = "Wait, Wait,wait,Hmm, Hmm,Alternatively, Alternatively"   # reason.py --release-words default
R12_SETTINGS = {"arm": ARM, "direction": "gist", "source": "agree", "polarity": "reinforce", "smooth": "ema",
                "leak": 0.9, "kappa": 0.5, "g_min": 0.0, "g_max": 0.2, "g_abs": 2.0, "betas": [0.9, 0.995],
                "sink_skip": 1, "regulator": "none", "release_rho": 1.0, "restore_kappa": None,
                "restore_target": 0.5, "window": None, "seed": 0, "steer_from": "last_prompt", "span_gate": None,
                "sources": ["agree"], "taps": []}
NOTE = ("Round-12 stage-1 design as fixed by the round-15 brief: the first law arm of preset_arms('stage1') with "
        "reason.py's parser defaults. This exact arm (law:agree:reinforce) never ran in round 12; the round-12 "
        "plan records the gist direction as refuted in Stage 0. Thinking off, so no span gate.")


class BenchCA2Controller(CA2Controller):
    """``CA2Controller`` whose ``last_prompt`` prefill rule steers each row's last real column."""

    def _positions(self, B: int, T: int, dev) -> dict:
        if self._pos is not None:
            return self._pos
        first = self.calls == 0
        pos = super()._positions(B, T, dev)
        if first and T > 1 and isinstance(self.steer_from, str) and self.steer_from == "last_prompt":
            mask = pos["mask"]
            col = torch.arange(1, T + 1, device=dev, dtype=mask.dtype)
            last = (mask * col).argmax(1)                         # last column with mask 1 (0 for an empty row)
            rule = torch.zeros(B, T, device=dev)
            rule[torch.arange(B, device=dev), last] = 1.0
            steer = pos["real"] * rule
            pos["steer"] = steer
            pos["step"] = (steer.cumsum(1) - steer).long()       # n_steer is 0 in the first call
        return pos


def release_ids(tokenizer) -> list[int]:
    """Single-token release words, as ``reason.load_env`` (inert at release_rho 1)."""
    out = []
    for w in [x for x in RELEASE_WORDS.split(",") if x]:
        ids = tokenizer.encode(w, add_special_tokens=False)
        if len(ids) == 1:
            out.append(int(ids[0]))
    return sorted(set(out))


def placement(model) -> dict:
    blocks = pl.find_blocks(model)
    n = len(blocks)
    L = n // 2
    return {"n_blocks": n, "tap": L, "inject_before": L + 1, "kinds": pl.layer_kinds(model, blocks)}


def resolved_settings(model, tokenizer) -> dict:
    """Everything that defines the attachment, for the sidecar JSON."""
    d = dict(R12_SETTINGS)
    d.update(placement(model))
    d["d_model"] = int(model.get_input_embeddings().weight.shape[1])
    d["model"] = getattr(model.config, "_name_or_path", None)
    d["release_ids"] = release_ids(tokenizer)
    d["note"] = NOTE
    return d


class CA2BenchAttachment:
    """The round-12 CA2 controller as an ``Attachment``."""

    name = "ca2_r12"

    def __init__(self) -> None:
        self.model = None
        self.ctrl: BenchCA2Controller | None = None
        self.att: CA2Attachment | None = None
        self.handles: list = []
        self.settings: dict = {}
        self._reset_counters()

    def _reset_counters(self) -> None:
        self.n_calls = self.n_sequences = self.n_maskless_multirow = self.n_active_calls = 0
        self._acc: torch.Tensor | None = None                     # [real tokens, steered tokens, Σ g, max g]

    def attach(self, model, tokenizer) -> None:
        if self.att is not None:
            raise RuntimeError("already attached")
        s = R12_SETTINGS
        self.model = model
        self.settings = resolved_settings(model, tokenizer)
        dev = model.get_input_embeddings().weight.device
        self.ctrl = BenchCA2Controller(
            self.settings["d_model"], source=s["source"], g_min=s["g_min"], g_max=s["g_max"], g_abs=s["g_abs"],
            smooth=s["smooth"], leak=s["leak"], kappa=s["kappa"], polarity=s["polarity"],
            restore_kappa=s["restore_kappa"], restore_target=s["restore_target"], release_rho=s["release_rho"],
            release_ids=self.settings["release_ids"], direction=s["direction"], betas=tuple(s["betas"]),
            sink_skip=s["sink_skip"], regulator=s["regulator"], window=s["window"], seed=s["seed"],
            steer_from=s["steer_from"], sources=tuple(s["sources"])).to(dev)
        self.tracker = CallTracker()
        self._reset_counters()
        # order matters: the pre-hook (reset + mask) runs before CA2Attachment's ids hook opens the call
        self.handles = [model.register_forward_pre_hook(self._pre, with_kwargs=True)]
        self.att = CA2Attachment(model, self.ctrl, tap=self.settings["tap"],
                                 inject_before=self.settings["inject_before"])
        self.handles.append(model.register_forward_hook(self._post))

    def _pre(self, mod, args, kwargs):
        ids, mask = call_info(args, kwargs)
        if self.tracker.new_sequence(kwargs, None if ids is None else int(ids.shape[1])):
            self.ctrl.reset()
            self.n_sequences += 1
        if mask is None and ids is not None and ids.shape[0] > 1:
            self.n_maskless_multirow += 1
        self.ctrl.pending_mask = None if mask is None else mask.detach()
        self.n_calls += 1
        return None

    def _post(self, mod, args, out):
        cur = self.ctrl.current
        if not cur:
            return None
        g, steer, mask = cur["g"].detach(), cur["steer"], cur["mask"]
        st = steer > 0
        v = torch.stack([mask.sum(), st.float().sum(), (g * steer).sum(), torch.where(st, g, 0.0).max()]).float()
        if self._acc is None:
            self._acc = v
        else:
            self._acc = torch.cat([self._acc[:3] + v[:3], torch.maximum(self._acc[3:], v[3:])])
        self.n_active_calls += 1
        return None

    def remove(self) -> None:
        if self.att is not None:
            self.att.remove()
        for h in self.handles:
            h.remove()
        self.handles, self.att = [], None

    def stats(self) -> dict:
        acc = [0.0, 0.0, 0.0, 0.0] if self._acc is None else self._acc.cpu().tolist()
        return {"name": self.name, "calls": self.n_calls, "sequences": self.n_sequences,
                "calls_stepped": self.n_active_calls, "maskless_multirow_calls": self.n_maskless_multirow,
                "real_tokens": int(acc[0]), "steered_tokens": int(acc[1]),
                "gain_mean_steered": acc[2] / acc[1] if acc[1] else None, "gain_max": acc[3],
                "settings": self.settings}
