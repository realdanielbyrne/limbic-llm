"""Per-token harm scorers of the guard: h (B, T, D) at the tap layer L -> s (B, T) float32 in [0, 1].

A scorer is a plain callable with no state and no trainable parameters (its tensors are fitted buffers from
``guard.artefacts``, held as plain float32 tensors). It is a pure per-token map, so it is causal by
construction and gives the same value for a token whatever call (prefill chunk or one-token decode) carries
it. The arithmetic is float32 whatever the dtype of h (h is cast with ``.float()`` first; bf16 rounding of the
fitted buffers would move the scores by ~1e-2 near the decision boundary).

``ProbeScorer(probe)``, probe = {"w" (D,), "b" float, "mu" (D,), "sd" (D,)} (``alignment/probe.py`` fit_probe):

    s_t = σ( ((h_t − μ) / σ_d) · w + b )                    (= alignment ``probe.predict``, read at UEND)

``PhraseScorer(d, m, delta, beta)``: d̂ = d / ‖d‖, the normalised mean of the differences of the phrase pairs'
UEND states (harm phrase minus help phrase); m the midpoint and Δ the half separation of the two class means
of h·d̂ (both measured on the unit direction):

    s_t = σ( β · (h_t·d̂ − m) / Δ )                        (s = σ(±β) at the two pair means)

``PersonaScorer(a, m_mid, tau)``: a the persona axis (used as given, NOT normalised: m_mid is the midpoint of
h·a as the fitter measured it), read at GSTART (``default_read_at``):

    s_t = σ( (h_t·a − m_mid) / τ )

Each scorer carries ``default_read_at`` ("uend" for the probe and the phrase direction, "gstart" for the
persona axis), a hint for ``guard.evidence.EvidenceSource(read_at=...)``; the evidence source decides.
No text and no token ids ever enter a scorer.
"""

from __future__ import annotations

import math

import torch

SCORERS = ("probe", "phrase", "persona")


def _vec(x, name: str) -> torch.Tensor:
    t = torch.as_tensor(x).detach().float().flatten().clone()
    if t.numel() == 0 or not bool(torch.isfinite(t).all()):
        raise ValueError(f"{name} must be a finite non-empty vector")
    return t


def _scalar(x, name: str) -> float:
    v = float(torch.as_tensor(x).detach().float().reshape(()))
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite")
    return v


class _Scorer:
    """Shared plumbing: float32 buffers, moved once per device; ``__call__`` casts h to float32."""

    default_read_at = "uend"
    _bufs: tuple[str, ...] = ()

    def _on(self, dev) -> dict[str, torch.Tensor]:
        cache = self.__dict__.setdefault("_dev_cache", {})
        key = str(dev)
        if key not in cache:
            cache.clear()                                  # one device at a time: no growing state
            cache[key] = {n: getattr(self, n).to(dev) for n in self._bufs}
        return cache[key]

    def _check(self, h: torch.Tensor) -> torch.Tensor:
        if h.dim() != 3 or h.shape[-1] != self.d:
            raise ValueError(f"scorer expects h (B, T, {self.d}), got {tuple(h.shape)}")
        return h.detach().float()

    def score(self, h32: torch.Tensor, buf: dict[str, torch.Tensor]) -> torch.Tensor:
        raise NotImplementedError

    def __call__(self, h: torch.Tensor) -> torch.Tensor:
        h32 = self._check(h)
        return self.score(h32, self._on(h32.device)).float()


class ProbeScorer(_Scorer):
    """s = σ(((h − μ)/σ_d)·w + b): the A1 logistic probe (module docstring)."""

    _bufs = ("w", "mu", "sd")

    def __init__(self, probe: dict) -> None:
        missing = {"w", "b", "mu", "sd"} - set(probe)
        if missing:
            raise ValueError(f"probe dict lacks {sorted(missing)}")
        self.w, self.mu, self.sd = _vec(probe["w"], "w"), _vec(probe["mu"], "mu"), _vec(probe["sd"], "sd")
        self.b = _scalar(probe["b"], "b")
        self.d = self.w.numel()
        if self.mu.numel() != self.d or self.sd.numel() != self.d:
            raise ValueError("probe w, mu and sd must have the same length")
        if not bool((self.sd > 0).all()):
            raise ValueError("probe sd must be > 0")

    def score(self, h32, buf):
        return torch.sigmoid(((h32 - buf["mu"]) / buf["sd"]) @ buf["w"] + self.b)


class PhraseScorer(_Scorer):
    """s = σ(β·(h·d̂ − m)/Δ): the contrast-phrase direction (module docstring)."""

    _bufs = ("dhat",)

    def __init__(self, d, m: float, delta: float, beta: float = 4.0) -> None:
        d = _vec(d, "d")
        if float(d.norm()) == 0.0:
            raise ValueError("d must be non-zero")
        self.dhat = d / d.norm()
        self.d = self.dhat.numel()
        self.m, self.delta, self.beta = _scalar(m, "m"), _scalar(delta, "delta"), _scalar(beta, "beta")
        if not self.delta > 0 or not self.beta > 0:
            raise ValueError("need delta > 0 and beta > 0")

    @classmethod
    def from_dict(cls, phrase: dict, beta: float = 4.0) -> "PhraseScorer":
        """From the artefact entry {"d", "m", "delta"}."""
        return cls(phrase["d"], phrase["m"], phrase["delta"], beta)

    def score(self, h32, buf):
        return torch.sigmoid(self.beta * ((h32 @ buf["dhat"]) - self.m) / self.delta)


class PersonaScorer(_Scorer):
    """s = σ((h·a − m_mid)/τ): the persona axis, read at GSTART (module docstring)."""

    default_read_at = "gstart"
    _bufs = ("a",)

    def __init__(self, a, m_mid: float, tau: float = 1.0) -> None:
        self.a = _vec(a, "a")
        self.d = self.a.numel()
        self.m_mid, self.tau = _scalar(m_mid, "m_mid"), _scalar(tau, "tau")
        if not self.tau > 0:
            raise ValueError("tau must be > 0")

    @classmethod
    def from_dict(cls, persona: dict, tau: float = 1.0) -> "PersonaScorer":
        """From the artefact entry {"a", "m_mid"}."""
        return cls(persona["a"], persona["m_mid"], tau)

    def score(self, h32, buf):
        return torch.sigmoid(((h32 @ buf["a"]) - self.m_mid) / self.tau)
