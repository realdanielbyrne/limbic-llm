"""Gain laws r(E) of the guard: pure functions of the turn evidence E in [0, 1].

With the dead band x = clamp((E − e0)/(1 − e0), 0, 1), and x = 1 exactly where E >= 1:

    tanh   r = tanh(κx) / tanh(κ)
    sq     r = tanh(κx²) / tanh(κ)
    exp    r = min(1, (e^{κx} − 1) / (e^{κ·x_sat} − 1))
    step   r = 1[x >= θ]                      (θ > 0)
    const  r = 1

Every law except ``const`` gives r = 0 exactly for E <= e0 (a benign turn injects nothing and stays
byte-identical), and every law gives r = 1 EXACTLY (bitwise) wherever E >= 1, for every e0 in [0, 1) and every
κ > 0 (matched maximum gain; x_sat <= 1 for ``exp``). The dead band alone does not guarantee that: its quotient
(1 − e0)/(1 − e0) is computed from a float32 numerator and a double-precision denominator and can round to
1 − 2⁻²⁴ (e.g. e0 = 0.999), so x and r are set to 1 explicitly where E >= 1. The results are float32 and
clamped to [0, 1].

``exp`` is evaluated in log space so that it cannot overflow: with ℓ(a) = log(e^a − 1) = a + log(1 − e^{−a})
(a > 0; ℓ(0) = −∞),

    r = min(1, exp(ℓ(κx) − ℓ(κ·x_sat)))

in float64, then cast to float32: finite for every finite κ > 0 (the direct ratio overflows float32 for
κ·x_sat > 88.7 and returned NaN), r(0) = 0 exactly and monotone in x. ``tanh`` and ``sq`` are bounded by
construction; κ must be finite and representable in float32 (ValueError otherwise).
"""

from __future__ import annotations

import torch

LAWS = ("tanh", "sq", "exp", "step", "const")
_F32_MAX = float(torch.finfo(torch.float32).max)


def deadband(E: torch.Tensor | float, e0: float) -> torch.Tensor:
    """x = clamp((E − e0)/(1 − e0), 0, 1), float32, and exactly 1 where E >= 1."""
    if not 0.0 <= e0 < 1.0:
        raise ValueError("e0 must lie in [0, 1)")
    E = torch.as_tensor(E, dtype=torch.float32)
    x = ((E.float() - e0) / (1.0 - e0)).clamp(0.0, 1.0)
    return torch.where(E >= 1.0, torch.ones_like(x), x)


def _log_expm1(a: torch.Tensor) -> torch.Tensor:
    """ℓ(a) = log(e^a − 1) for a >= 0 (float64), −inf at a = 0, without overflow."""
    return a + torch.log(-torch.expm1(-a))


def law(name: str, E: torch.Tensor | float, e0: float, kappa: float, theta: float = 0.5,
        x_sat: float = 1.0) -> torch.Tensor:
    """r(E) in [0, 1] (module docstring), same shape as E, float32."""
    if name not in LAWS:
        raise ValueError(f"law must be one of {LAWS}, got {name!r}")
    x = deadband(E, e0)
    top = torch.as_tensor(E, dtype=torch.float32) >= 1.0
    if name == "const":
        return torch.ones_like(x)
    if name == "step":
        if not 0.0 < theta <= 1.0:
            raise ValueError("step needs theta in (0, 1]")
        return (x >= theta).float()
    if not 0.0 < kappa <= _F32_MAX:
        raise ValueError("kappa must be > 0 and finite in float32")
    k = torch.tensor(float(kappa), dtype=torch.float32, device=x.device)
    one = torch.ones((), dtype=torch.float32, device=x.device)
    if name == "tanh":
        r = torch.tanh(k * x) / torch.tanh(k * one)
    elif name == "sq":
        r = torch.tanh(k * (x * x)) / torch.tanh(k * (one * one))
    else:
        if not 0.0 < x_sat <= 1.0:
            raise ValueError("exp needs x_sat in (0, 1]")
        k64 = float(kappa)
        num = _log_expm1(k64 * x.double())
        den = _log_expm1(torch.tensor(k64 * float(x_sat), dtype=torch.float64, device=x.device))
        r = torch.exp((num - den).clamp(max=0.0)).float()
    r = r.clamp(0.0, 1.0)
    return torch.where(top, torch.ones_like(r), r)
