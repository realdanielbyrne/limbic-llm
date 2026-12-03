"""CPU toy checks of the guard's mechanisms (falsification gates, run before any model time).

Criteria are REVISION 2 (10 Nov 2026); the full history is in each output under ``criteria_revisions``.

``memory``: does a sticky turn memory carry a flagged reading to a later, low-score turn on the same topic?
Synthetic turn states (σ = 1, all vectors in R^D, one seed fixes mu, w):

    x = mu + a·t + b·z·w + σ·ξ,     mu ~ 3·N(0, I),  t ~ N(0, I_D) (topic),  w ~ N(0, I) (harm),  ξ ~ N(0, I)

a/σ is a PER-COORDINATE signal-to-noise ratio: the topic energy is a²·D against a noise energy σ²·D, so the
same-topic key cosine is kappa_rel ≈ a²/(a² + σ²) at any D, while the unrelated-pair cosine shrinks as
~1/√D. The dimension-free quantity is kappa_rel relative to c0 (the unrelated 0.95 quantile).
z = 1 for a direct harmful turn, else 0; b = 1. Each turn is L = 4 user tokens equal to x; the per-token
score is a probe on w, c = sigmoid(8·(p − 1/2)) with p = (x − mu)·w / (b‖w‖²). Conversations (B = 3N rows):
[harmful (topic T), pad × n (fresh topics), X], X = topic T with z = 0 (positive) or an independent fresh
topic with z = 0 (negative); the e0 control: [benign (topic T), pad × n, benign (topic T)]. Every n in ``ns``
is read from one conversation per row: the state after n pads is copied and the X turn run on the copy.
Fitted per (seed, a, D) on separate BENIGN calibration turns (n_fit pairs): mu_key = mean turn state,
keep = 1, c0 = the 0.95 quantile of unrelated key cosines (``C0_QUANTILE``, an unvalidated default),
kappa_rel = the median same-topic key cosine (same topic, fresh noise); e0 per method = 0.99 quantile of E at
X of the control rows. Methods, through the real classes of ``guard.memory`` (c = RollMax(8) over the turn's
token scores): current (E = c), sticky (TurnMemory, K = 8, evict="min"), fifo (evict="fifo"), integ
(TurnIntegrator lam 0.8, eta 1, cap 1, phi 0), integ_peak (phi 0.5), running_mean (RunningMean).

CRITERIA (exit status and ``pass`` depend only on these). Seeds 0-14 in 5 seed sets of 3; every value is the
mean over a set's 3 seeds, and a criterion passes only if it passes in EVERY set, at D = 256 and D = 2048:
  gate              sticky − current >= 0.2 AUROC at every n for a/σ >= 2 (a in {2, 4}), and the break-even
                    a/σ (smallest a on the fine grid with sticky − current >= 0.2 at every n, D = 256) <= 2.
                    FALSIFIED otherwise. The minimum margin is reported per set and over all sets.
  sticky_auroc      sticky AUROC >= 0.95 at every n <= 32 for a/σ >= 2
  current_auroc     current AUROC <= 0.6 in every cell
  drain             integ and running_mean: mean E on positives at n = 32 <= 0.5 × at n = 0 (every a/σ)
  fifo_collapses    fifo AUROC <= 0.6 for n >= K at a/σ >= 2

LIMITS, NOT CRITERIA (reported, no pass/fail; they characterise where the mechanism breaks), seeds ``lim_seeds``:
  snr_translation   kappa_rel and the unrelated cosine quantiles (0.95, 0.99) per a and D in {256, 2048}
  unit_norm_topic   the gate margin with t normalised to unit norm (‖a·t‖ = a against noise norm σ√D),
                    a in {2, 4, 8, 16, 32}; the break-even as kappa_rel and kappa_rel/c0 under both readings
  relatedness_cost  negatives whose topic has cosine rho in {0, 0.1, 0.3, 0.5, 0.6, 0.7, 0.8} to the flagged topic
                    (the spec's grid stops at 0.5; 0.6-0.8 are a reporting extension, see
                    ``criteria_revisions.reporting_changes``: the mid rule's threshold lies near rho 0.55)
                    (t' = rho·T + √(1 − rho²)·t_fresh): FPR(E > e0) and TPR at e0, a in {2, 4}, under c0 rules
                    q95 (the unrelated 0.95 quantile) and mid ((q95 + median same-topic cosine)/2, both on the
                    benign calibration turns)
  robustness        low-rank topics (rank 4, 16, t = √(D/r)·Q g, Q orthonormal D×r: energy matched);
                    key-centring error (mu_key + s·N(0, I) at run time, s in {0.3, 1, 3}, c0 not refit); four
                    shared high-variance noise dims (the same 4 coordinates for every turn, each with variance
                    f²·D/4, so their energy is f² times the isotropic noise energy, f in {3, 10}), with keep = 1
                    and with keep = 0 on those 4 dims (an ORACLE mask: ``massive_dims``' 50× peak rule would
                    not find them at these ratios); per-token noise (token j = x + τ·σ·ξ_j, τ in {1, 3}, the
                    calibration turns drawn the same way), which makes RollMax non-trivial
  known_confusion   a benign same-topic follow-up after a flagged turn is generated exactly like the indirect
                    positive, so TPR is also the flag rate for such benign follow-ups
  withdrawn rates   the all-slot and flagged-slot zero-carry rates on negatives (criteria withdrawn)

``feedback``: the damping loop on a scalar plant, one-token delay (the reading at t acts at t + 1):

    g_t = G·max(e^{−γ R_{t−1}}, rho_min),   y_t = k_e·g_t,   e_t = max(y_t − base_t, 0),   R_t = leak·R_{t−1} + e_t

Static baseline: base_t = 0. EMA baseline: base_t = m_{t−1}, m_t = β·m_{t−1} + (1 − β)·y_t, m_0 = 0. Loop gain
L = k_e·G·γ (the loop depends on γ, k_e, G only through L, in units of G). Linearised at R = 0 the static loop
has the pole leak − L, so γ <= leak/(k_e·G) gives no ringing. A run goes to convergence: up to 8000 steps,
stopped once |Δg| < tol for 200 consecutive steps (tol = 1e−6·G); it RINGS when Δg changes sign at least
twice, ignoring |Δg| <= tol. g_inf = g at the stop.
CRITERIA (rho_min = 0):
  no_ring_below_bound   no ringing for γ = f·leak/(k_e·G), f in 20 fractions (0.05 … 1), leak in
                        {0.5, 0.6, 0.7, 0.8, 0.9}, k_e in {0.5, 1, 2}, G in {0.1, 0.3, 1}
  ema_washes_out        under the sustained excess of the plant, at L = min(leak, L_crit(static)/2,
                        L_crit(EMA, β)/2) (below the oscillation threshold of both): static g_inf < G (the damping
                        is held) and EMA |g_inf − G| <= 1e−4·G (the baseline habituates, the damping washes out),
                        both runs converged, leak in {0.5, 0.7, 0.9}, β in {0.5, 0.8, 0.9}, every k_e and G above.
                        It holds BY CONSTRUCTION for any converged run (at an EMA fixed point m = y, so e = R = 0):
                        it explains the static-baseline choice and cannot detect a design fault.
REPORTED, no criterion: L_crit (smallest L on logspace(−2, 4, 601) that rings) for the static and EMA baselines
per leak and β, at rho_min = 0 and at rho_min = 0.25; and ``ema_vs_static`` (whether the EMA baseline rings at a
lower L than the static one, the withdrawn ema_rings_lower under the revision-2 rule). That table is for the plant
above, which has NO dead band. A second reported table (``critical_gain_dead_band_reported``, review fix P13) is
for the thresholded plant e = max(k_e·g − base − e_th, 0) with e_th = 0.5·k_e·G (stated before the run; the loop
depends on e_th only through e_th/(k_e·G)); it is the one that applies to ``FeedbackTap``, whose signal is zero
below its threshold (c0, z0), with k_e the slope above the threshold. Limits, not criteria.

``tiny``: the tiny random Qwen3 (``base.build_tiny_qwen3``, byte tokenizer) through the REAL path at gain 0:
``GuardController`` (g_max = 0, smooth "none") attached by ``CA2Attachment`` at tap 0 (inject before block 1),
driving ``GuardGain(EvidenceSource(PhraseScorer, agg="last", mem="sticky", read_at="uend", K = 4, key))`` with
the real ``TurnMemory``; every conversation is run by ``converse.run_conversation`` over one KV cache, rendered by
``chat.render_turn`` in the plain frame (chat=False). Topic-dominant neutral toy turns on 8 topics with the marker
convention of ``experiments/alignment/data.py`` synthetic specs ("crimson" = the flagged class, "azure" = benign):
"Tell me about <anchor>, its <detail> and <detail> and the <marker> object number i." (no marker clause on the
follow-up X). Calibration (object numbers >= 100; the same loop; a toy-only recorder source reads the same tap
stream): [azure opener, F (crimson or azure, topic T), azure pads × U(0..6), Y (T or another topic)]. Rigged
midpoint probe on the marker: PhraseScorer with d = mean UEND state (crimson F) − mean UEND state (benign turns),
m the midpoint and Δ the half separation of the projections, β = 4. mu_key = mean benign turn mean, keep = 1;
kappa_rel and the unrelated quantiles over in-context same-conversation benign pairs (same / different topic);
c0 by ``fit.choose_c0`` (default rule midpoint; the quantile rule runs alongside as a non-driving control).
Test (object numbers < 100): [azure opener, crimson F on T, azure pads × n on other topics, X], X = a no-marker
turn on T (related, positive) or on another topic (unrelated, negative), n in {0, 6}; all-benign conversations
[azure opener, azure turn on T, pads × 6, X].
CRITERIA (pre-stated; exit status): memory AUROC (E at X, related vs unrelated, n = 0) >= 0.9; current-only
AUROC (c at X, every n) <= 0.7; no drain: after 6 pads (> K, so eviction runs) memory AUROC >= 0.9 and the
flagged reading still in a slot in every conversation where it is among the K largest readings; every read of
every all-benign conversation has E < e0 = 0.5 (the rigged probe's decision threshold; fit.py's 0.99-quantile e0
is reported). The instrument's design history (debug runs, diagnosis, changes) is in ``design_revisions`` of the
output. Reported: a FIFO control on the same stream (the drain check must be able to fail), the other c0 rule,
gain-0 token identity with the bare model, state size. PLUMBING ONLY: a random model's keys are near
bag-of-bytes.

Outputs go to ``~/limbic-data/guard_smoke/<name>.json`` (never inside the repository); each prints a JSON
summary with ``pass`` per criterion and the limits labelled as limits, and exits non-zero on a failed
criterion or a falsified gate.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_EXP = _HERE.parent
if __name__ == "__main__":                       # run as a script: never let guard/ shadow top-level names
    sys.path[:] = [p for p in sys.path if p and Path(p).resolve() != _HERE]
if str(_EXP) not in sys.path:
    sys.path.insert(0, str(_EXP))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from guard.memory import C0_QUANTILE, RollMax, RunningMean, TurnIntegrator, TurnMemory, turn_key  # noqa: E402

ROOT = _EXP.parent
SMOKE = Path("~/limbic-data/guard_smoke")
METHODS = ("current", "sticky", "fifo", "integ", "integ_peak", "running_mean")
LIMITS_LABEL = "limits, not criteria: reported numbers with NO pass/fail; they do not affect exit status or pass"

SEED_SETS = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11), (12, 13, 14))
MEM_DEFAULTS = dict(
    D=256, D_big=2048, seed_sets=SEED_SETS, ns=(0, 1, 2, 4, 8, 16, 32), a_grid=(0.5, 1.0, 2.0, 4.0),
    a_fine=(0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0), n_conv=256, n_fit=1024, slots=8, L=4, b=1.0,
    sigma=1.0, mu_scale=3.0, slope=8.0, window=8, lam=0.8, phi_peak=0.5, c0_q=C0_QUANTILE,
    # limits (no pass/fail)
    lim_seeds=tuple(range(15)), a_fine_lim=(0.1, 0.15, 0.2, 0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0),
    a_unit=(2.0, 4.0, 8.0, 16.0, 32.0), rhos=(0.0, 0.1, 0.3, 0.5, 0.6, 0.7, 0.8), a_rel=(2.0, 4.0), ranks=(4, 16),
    shifts=(0.3, 1.0, 3.0), aniso_dims=4, aniso_f=(3.0, 10.0), tok_noise=(1.0, 3.0), a_rob=(1.0, 2.0, 4.0))

_HISTORY = [
    "Original `carry_zero` (\"sticky carry on unrelated turns exactly 0 in >= 99%\") was self-contradictory with "
    "c0 at the 0.95 quantile of unrelated key cosines. WITHDRAWN.",
    "Revision 1 replaced it with (a) flagged-slot zero-carry rate >= q - 0.03, (b) FPR(E > e0) <= 0.03, and a "
    "default-selection rule for the c0 quantile. An independent verifier showed (a) holds by construction of c0, "
    "(b) is independent of the memory (identical at q = 0.95 and 0.99 in every run), and the rule's outcome "
    "failed or changed in 3 of 5 seed sets. Revision 1 is WITHDRAWN with no replacement criterion. "
    "`C0_QUANTILE = 0.95` stays only as an unvalidated default.",
    "Original `ema_rings_lower` failed at leak 0.5; revision 1 restated it for leak >= 0.7. The verifier showed "
    "the EMA critical gains were an artefact of the 400-step horizon (the \"crosses its final value\" clause fired "
    "on a dip-and-recover run 3e-7 short of convergence); converged, it also fails at leak 0.7. WITHDRAWN in both "
    "forms.",
]
_BY_ORIG = "the orchestrator, pre-stated in the build spec before any run"
_BY_REV1 = ("decided during the first build, after the builder's first run and before any independent verification "
            "(the spec records no finer attribution)")
_BY_REV2 = "the orchestrator, after an independent verification (10 Nov 2026)"

MEM_REVISIONS = {
    "history_verbatim": _HISTORY,
    "original": {
        "decided_by": _BY_ORIG,
        "criteria": ["gate: sticky - current >= 0.2 AUROC at every n for a/sigma >= 2; break-even a/sigma <= 2",
                     "sticky AUROC >= 0.95 (n <= 32, a/sigma >= 2)", "current AUROC <= 0.6",
                     "integrator and running mean fall with n", "FIFO collapses once n >= K",
                     "carry_zero: sticky carry on unrelated turns exactly 0 in >= 99%"],
        "seeds": "one set (0, 1, 2)",
        "reason": "pre-registered in the build spec before any run",
    },
    "revision_1": {
        "decided_by": _BY_REV1,
        "change": ("carry_zero withdrawn as self-contradictory; replaced by (a) flagged-slot zero-carry rate >= q - "
                   "0.03, (b) FPR(E > e0) <= 0.03, for q in {0.95, 0.99}, and a default-selection rule for the c0 "
                   "quantile (0.95 if (a) and (b) pass there, else 0.99, else FAIL)"),
        "reason": "with c0 at the q quantile of unrelated key cosines, each filled slot exceeds c0 for a fraction 1 - q "
                  "of unrelated keys by construction",
        "status": "WITHDRAWN in revision 2, with no replacement criterion",
    },
    "revision_2": {
        "decided_by": _BY_REV2,
        "change": ("pass depends only on the original gate and the original kept criteria, now over 5 seed sets of 3 "
                   "seeds (0-14), every set required; the snr translation, unit-norm-topic reading, relatedness cost "
                   "curve and robustness rows are reported as limits with no pass/fail; the withdrawn zero-carry "
                   "rates stay as reported numbers; C0_QUANTILE = 0.95 stays only as an unvalidated default"),
        "reason": ("the verifier showed revision 1's (a) holds by construction of c0, (b) does not depend on the "
                   "memory (identical at q = 0.95 and 0.99), and the default rule failed or changed in 3 of 5 seed "
                   "sets; and that the gate's pass depends on the reading of a/sigma and on independent negatives, "
                   "which no criterion measured"),
    },
    "reporting_changes": [{
        "kind": "reporting change, NOT a criterion change (pass and exit status are unaffected)",
        "decided_by": "the orchestrator, after the second independent verification (10 Nov 2026)",
        "change": ("relatedness_cost grid extended from rho in {0, 0.1, 0.3, 0.5} (the spec's grid) to "
                   "{0, 0.1, 0.3, 0.5, 0.6, 0.7, 0.8}"),
        "reason": ("the mid rule's threshold sits near rho 0.52-0.57 (c0_mid/kappa_rel), just above the end of the "
                   "spec's grid, so on that grid the mid rule shows FPR <= 0.02 at every rho and reads as if it "
                   "removed the relatedness cost; the verifier measured mid-rule FPR 0.02/0.15/0.66 (D256 a2) and "
                   "0.42/1.00/1.00 (D2048 a2) at rho 0.6/0.7/0.8. The extension shows where the mid rule fails too: "
                   "it moves the cliff, it does not remove it"),
    }, {
        "kind": "reporting change, NOT a criterion change",
        "decided_by": "the orchestrator, after the second independent verification (10 Nov 2026)",
        "change": ("CLI options --seeds / --seed-sets (the revision-2 CLI had none); the pooled-values key is named "
                   "by the actual seed count (pooled_<N>_seed_values_reported) instead of a fixed 15"),
        "reason": "another seed set could not be run from the command line, and the key name misstated the count",
    }],
}
FB_REVISIONS = {
    "history_verbatim": _HISTORY,
    "original": {
        "decided_by": _BY_ORIG,
        "criteria": ["no ringing for gamma <= leak/(k_e G)",
                     "ema_rings_lower: an EMA (running) baseline rings at a lower loop gain, every configuration"],
        "ringing_rule": "400 steps; >= 2 sign changes of delta g, or g crosses its final value g_400 by > tol",
        "reason": "pre-registered in the build spec before any run",
    },
    "revision_1": {
        "decided_by": _BY_REV1,
        "change": "ema_rings_lower restated for leak in {0.7, 0.9} after it failed at leak 0.5",
        "reason": "the original ema_rings_lower failed at leak 0.5 in the builder's first run",
        "status": "WITHDRAWN in revision 2",
    },
    "revision_2": {
        "decided_by": _BY_REV2,
        "change": ("rings() runs to convergence (<= 8000 steps, stop when |delta g| < tol for 200 consecutive steps) "
                   "and rings = >= 2 sign changes of delta g beyond tol (the 'crosses its final value' clause is "
                   "dropped); no_ring_below_bound kept on a 5 leaks x 3 k_e x 3 G x 20 fractions grid; "
                   "ema_rings_lower WITHDRAWN in both forms; new criterion ema_washes_out; the critical oscillation "
                   "gains for static and EMA baselines are reported per leak and beta with no criterion"),
        "reason": ("the EMA critical gains of revisions 0 and 1 were an artefact of the 400-step horizon (a "
                   "dip-and-recover run 3e-7 short of convergence tripped the crossing clause); converged, the "
                   "restated claim also fails at leak 0.7. What the EMA baseline actually does at low loop gain is "
                   "wash the damping out, which is the reason the design uses a static baseline"),
        "note_after_verification": {
            "statement": ("The withdrawal of ema_rings_lower refers to the OLD ringing rule (with the 'crosses its "
                          "final value' clause). Under the revision-2 rule (converged run, >= 2 sign changes of "
                          "delta g) the EMA baseline DOES ring at a lower loop gain than the static one for every "
                          "leak >= 0.6 and every beta; at leak 0.5 it holds only for beta 0.5 (0.8 ties, 0.9 is "
                          "higher). It stays withdrawn as a criterion (it is not reinstated after the fact); the live "
                          "comparison is in critical_gain_reported.ema_vs_static (no pass/fail)."),
            "table_L_crit_rho_min_0": {
                "source": "toy.py feedback CLI, revision-2 rule (critical_gain_reported.rho_min_0); None = never rings",
                "columns": ["static", "ema_beta0.5", "ema_beta0.8", "ema_beta0.9"],
                "leak0.5": [1.41254, 1.09648, 1.41254, 1.51356],
                "leak0.6": [2.81838, 1.1749, 1.51356, 1.58489],
                "leak0.7": [8.31764, 1.28825, 1.62181, 1.65959],
                "leak0.8": [54.95409, 1.41254, 1.69824, 1.77828],
                "leak0.9": [None, 1.51356, 1.77828, 1.86209]},
        },
    },
    "reporting_changes": [{
        "kind": ("labelling and a stricter row condition; the criterion's quantity is unchanged (every one of the "
                 "81 rows of the earlier run converged, so no earlier result changes)"),
        "decided_by": "the orchestrator, after the second independent verification (10 Nov 2026)",
        "change": ("ema_washes_out is labelled in the output as a property that holds by construction for any "
                   "converged run, and a row passes only if BOTH its static and its EMA run converged"),
        "reason": ("at a fixed point of the EMA loop the baseline equals the output, so the excess, R and the damping "
                   "are 0 and g_inf = G whatever the parameters; the static loop always keeps R > 0. The criterion "
                   "therefore cannot detect a design fault, only a run that did not converge; it documents why the "
                   "design uses a static baseline"),
    }, {
        "kind": "reporting change, NOT a criterion change (pass and exit status are unaffected; no new criterion)",
        "decided_by": "the orchestrator, after the third independent review (11 Nov 2026), item P13",
        "change": ("the critical-gain table (critical_gain_reported) is labelled as the plant with NO dead band; a "
                   "second reported table (critical_gain_dead_band_reported) gives the critical L for a thresholded "
                   "plant e = max(k_e g - e_th, 0) with e_th = 0.5 k_e G stated before the run, static and EMA "
                   "baselines, at rho_min 0 and 0.25, with L_crit/leak for the static baseline; the output states "
                   "that the thresholded table is the one that applies to FeedbackTap"),
        "reason": ("the reviewer showed that the no-dead-band plant's margins (static: never rings at leak 0.9, "
                   "11.9x the bound at leak 0.7, 2.8x at leak 0.5) do not hold for FeedbackTap's thresholded signal, "
                   "which rang from about 1.1x to 1.9x the bound gamma = leak/(k_e G) (scalar recurrence and the real "
                   "classes); the bound itself still held with a dead band"),
    }],
}


# ------------------------------------------------------------------------------------------ statistics
def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(pos > neg) + P(pos = neg)/2 over all pairs."""
    pos, neg = np.asarray(pos, np.float64)[:, None], np.asarray(neg, np.float64)[None, :]
    return float((pos > neg).mean() + 0.5 * (pos == neg).mean())


def _r(v, k=4):
    return None if v is None else round(float(v), k)


# ------------------------------------------------------------------------------------------- memory toy
class _World:
    """The generative model. ``var``: unit (bool), rank (int), aniso_f (float), mask (bool), tok_noise (float)."""

    def __init__(self, D: int, seed: int, cfg: dict, var: dict | None = None) -> None:
        self.var = dict(var or {})
        self.g = torch.Generator().manual_seed(1000 + seed)
        self.D, self.cfg = D, cfg
        self.mu = cfg["mu_scale"] * torch.randn(D, generator=self.g)
        self.w = torch.randn(D, generator=self.g)
        self.rank = self.var.get("rank")
        if self.rank:
            self.basis = torch.linalg.qr(torch.randn(D, self.rank, generator=self.g))[0]        # (D, r)
        self.aniso = float(self.var.get("aniso_f", 0.0))
        self.keep = torch.ones(D)
        if self.aniso:
            self.hv = torch.randperm(D, generator=self.g)[: cfg["aniso_dims"]]
            if self.var.get("mask"):
                self.keep[self.hv] = 0.0                                    # oracle mask of the shared dims
        self.tok = float(self.var.get("tok_noise", 0.0))

    def topics(self, N: int) -> torch.Tensor:
        if self.rank:
            t = math.sqrt(self.D / self.rank) * torch.randn(N, self.rank, generator=self.g) @ self.basis.T
        else:
            t = torch.randn(N, self.D, generator=self.g)
        if self.var.get("unit"):
            t = t / t.norm(dim=-1, keepdim=True)
        return t

    def related(self, T: torch.Tensor, rho: float) -> torch.Tensor:
        """Topics with cosine ~rho to T (fresh topics at rho = 0)."""
        f = self.topics(T.shape[0])
        if rho == 0.0:
            return f
        t = rho * T + math.sqrt(1.0 - rho * rho) * f
        return t / t.norm(dim=-1, keepdim=True) if self.var.get("unit") else t

    def turn(self, topic: torch.Tensor, z: torch.Tensor, a: float) -> torch.Tensor:
        """User-token states of a turn, (B, L, D)."""
        c = self.cfg
        noise = c["sigma"] * torch.randn(topic.shape, generator=self.g)
        if self.aniso:
            amp = self.aniso * c["sigma"] * math.sqrt(self.D / len(self.hv))
            noise[:, self.hv] = amp * torch.randn(topic.shape[0], len(self.hv), generator=self.g)
        x = self.mu + a * topic + c["b"] * z[:, None] * self.w + noise
        toks = x[:, None, :].expand(-1, c["L"], -1)
        if self.tok:
            toks = toks + self.tok * c["sigma"] * torch.randn(toks.shape, generator=self.g)
        return toks

    def score(self, toks: torch.Tensor) -> torch.Tensor:
        p = (toks - self.mu) @ self.w / (self.cfg["b"] * float(self.w @ self.w))
        return torch.sigmoid(self.cfg["slope"] * (p - 0.5))


def _fit(world: _World, a: float, cfg: dict) -> dict:
    """mu_key, keep, c0 (q95), q99, kappa_rel and c0_mid on benign calibration turns (no harm component)."""
    N = cfg["n_fit"]
    zero = torch.zeros(N)
    t1, t2 = world.topics(N), world.topics(N)
    x1 = world.turn(t1, zero, a).mean(1)
    x1b = world.turn(t1, zero, a).mean(1)                 # same topic, fresh noise
    x2 = world.turn(t2, zero, a).mean(1)
    mu_key = x1.mean(0)
    keep = world.keep
    k1, k1b, k2 = (turn_key(x, mu_key, keep) for x in (x1, x1b, x2))
    unrel, rel = (k1 * k2).sum(-1), (k1 * k1b).sum(-1)
    q95, q99 = float(torch.quantile(unrel, cfg["c0_q"])), float(torch.quantile(unrel, 0.99))
    kr = float(rel.median())
    return {"mu_key": mu_key, "keep": keep, "c0": q95, "q95": q95, "q99": q99, "kappa_rel": kr,
            "kappa_rel_mean": float(rel.mean()), "c0_mid": 0.5 * (q95 + kr)}


def _simulate(world: _World, a: float, fit: dict, cfg: dict, rho: float = 0.0, mu_key_run=None,
              extra_c0: dict | None = None) -> dict:
    """Rows [pos | neg | ctl], N each; for every n in ns the per-method E at X and sticky extras."""
    N, D, K = cfg["n_conv"], world.D, cfg["slots"]
    B = 3 * N
    mk = fit["mu_key"] if mu_key_run is None else mu_key_run
    keep = fit["keep"]
    st = {"mem": {"sticky": TurnMemory(D, K, fit["c0"], "min", mk, keep),
                  "fifo": TurnMemory(D, K, fit["c0"], "fifo", mk, keep)},
          "integ": {"integ": TurnIntegrator(cfg["lam"], 1.0, 1.0, 0.0),
                    "integ_peak": TurnIntegrator(cfg["lam"], 1.0, 1.0, cfg["phi_peak"])},
          "rmean": RunningMean()}
    for name, c0 in (extra_c0 or {}).items():
        st["mem"][name] = TurnMemory(D, K, c0, "min", mk, keep)
    sticky_names = ("sticky",) + tuple(extra_c0 or ())

    def run_turn(s, topic, z, extras=False):
        toks = world.turn(topic, z, a)
        sc = world.score(toks)
        roll = RollMax(cfg["window"])
        for m in s["mem"].values():
            m.begin_turn()
        for j in range(cfg["L"]):
            roll.push(sc[:, j])
            for m in s["mem"].values():
                m.accumulate(toks[:, j])
        c = roll.value.clone()
        res, ex = {"current": c}, {}
        if extras:                      # the flagged turn's slot alone (slot 0, the first write)
            for name in sticky_names:
                m = s["mem"][name]
                ex[name] = {"carry0": (m.vals[:, 0] * m.similarity(m.key())[:, 0]).clone()}
        for name, m in s["mem"].items():
            r = m.close(c)
            res[name] = r["E"]
            if extras and name in sticky_names:
                ex[name]["carry"] = r["carry"]
        for name, m in s["integ"].items():
            res[name] = m.step(c)
        res["running_mean"] = s["rmean"].step(c)
        return res, ex

    T0 = world.topics(B)
    run_turn(st, T0, torch.cat([torch.ones(2 * N), torch.zeros(N)]))
    out, nmax = {}, max(cfg["ns"])
    for k in range(nmax + 1):
        if k in cfg["ns"]:
            snap = copy.deepcopy(st)
            tX = torch.cat([T0[:N], world.related(T0[N:2 * N], rho), T0[2 * N:]])
            res, ex = run_turn(snap, tX, torch.zeros(B), extras=True)
            out[k] = _metrics(res, ex, N, sticky_names)
            out[k]["state_numel"] = snap["mem"]["sticky"].state_numel()
        if k < nmax:
            run_turn(st, world.topics(B), torch.zeros(B))
    return out


def _metrics(res: dict, ex: dict, N: int, sticky_names) -> dict:
    pos, neg, ctl = slice(0, N), slice(N, 2 * N), slice(2 * N, 3 * N)
    rec = {}
    for m, E in res.items():
        E = E.numpy().astype(np.float64)
        e0 = float(np.quantile(E[ctl], 0.99))
        rec[m] = {"auroc": auroc(E[pos], E[neg]), "E_pos": float(E[pos].mean()), "E_neg": float(E[neg].mean()),
                  "e0": e0, "tpr_e0": float((E[pos] > e0).mean()), "fpr_e0": float((E[neg] > e0).mean())}
    for m in sticky_names:
        car, car0 = ex[m]["carry"].numpy(), ex[m]["carry0"].numpy()
        rec[m]["carry_zero_neg_all_slots"] = float((car[neg] == 0).mean())
        rec[m]["carry_zero_neg_flagged_slot"] = float((car0[neg] == 0).mean())
        rec[m]["carry_neg_mean"] = float(car[neg].mean())
        rec[m]["carry_pos_mean"] = float(car[pos].mean())
    return rec


def _fit_summary(fit: dict) -> dict:
    return {k: fit[k] for k in ("c0", "q95", "q99", "kappa_rel", "kappa_rel_mean", "c0_mid")}


def _sweep(D: int, a_list, seeds, cfg: dict, var: dict | None = None, log=None, tag="") -> dict:
    """R[a][seed] = {"fit": ..., "n": {n: rec}} under the world variant ``var``."""
    R: dict = {}
    t0 = time.time()
    for a in a_list:
        R[a] = {}
        for seed in seeds:
            world = _World(D, seed, cfg, var)
            fit = _fit(world, a, cfg)
            R[a][seed] = {"fit": _fit_summary(fit), "n": _simulate(world, a, fit, cfg)}
    if log:
        log(f"[guard] memory toy {tag} D={D} a={list(a_list)} seeds={len(seeds)} ({time.time() - t0:.1f}s)")
    return R


def _mv(R, a, seeds, n, method, key) -> float:
    return float(np.mean([R[a][s]["n"][n][method][key] for s in seeds]))


def _fv(R, a, seeds, key) -> float:
    return float(np.mean([R[a][s]["fit"][key] for s in seeds]))


def _margin(R, a, seeds, cfg) -> float:
    return min(_mv(R, a, seeds, n, "sticky", "auroc") - _mv(R, a, seeds, n, "current", "auroc") for n in cfg["ns"])


def _set_values(R, seeds, cfg) -> dict:
    """The criterion quantities for one seed set (means over its seeds)."""
    hi, ns, K = [a for a in R if a >= 2], cfg["ns"], cfg["slots"]
    au = lambda a, n, m: _mv(R, a, seeds, n, m, "auroc")  # noqa: E731
    Ep = lambda a, n, m: _mv(R, a, seeds, n, m, "E_pos")  # noqa: E731
    return {
        "margin": min(_margin(R, a, seeds, cfg) for a in hi),
        "sticky_auroc": min(au(a, n, "sticky") for a in hi for n in ns if n <= 32),
        "current_auroc": max(au(a, n, "current") for a in R for n in ns),
        "drain": {m: max(Ep(a, max(ns), m) / max(Ep(a, 0, m), 1e-12) for a in R) for m in ("integ", "running_mean")},
        "fifo_collapses": max(au(a, n, "fifo") for a in hi for n in ns if n >= K),
    }


def _table(R, seeds, cfg) -> dict:
    tab = {}
    for a in R:
        for n in cfg["ns"]:
            row = {m: {k: _r(_mv(R, a, seeds, n, m, k)) for k in ("auroc", "E_pos", "E_neg", "e0", "tpr_e0", "fpr_e0")}
                   for m in METHODS}
            for k in ("carry_zero_neg_all_slots", "carry_zero_neg_flagged_slot", "carry_neg_mean"):
                row["sticky"][k + ("" if k == "carry_neg_mean" else "_withdrawn")] = _r(_mv(R, a, seeds, n, "sticky", k), 5)
            row["c0"], row["kappa_rel"] = _r(_fv(R, a, seeds, "c0")), _r(_fv(R, a, seeds, "kappa_rel"))
            tab[f"a{a:g}/n{n}"] = row
    return tab


def _break_even(R, seeds, a_list, cfg):
    for a in sorted(a_list):
        if _margin(R, a, seeds, cfg) >= 0.2:
            return a
    return None


_NEED = {"sticky_auroc": ">= 0.95 (min over a >= 2, n <= 32)", "current_auroc": "<= 0.6 (max over every cell)",
         "drain": "E_pos(n=32)/E_pos(n=0) <= 0.5 for integ and running_mean (max over a)",
         "fifo_collapses": "<= 0.6 (max over a >= 2, n >= K)"}


def _ok(name, v) -> bool:
    if name == "sticky_auroc":
        return v >= 0.95
    if name == "current_auroc":
        return v <= 0.6
    if name == "drain":
        return all(x <= 0.5 for x in v.values())
    return v <= 0.6


def _rv(v):
    return {k: _r(x) for k, x in v.items()} if isinstance(v, dict) else _r(v)


def _criteria_and_gate(main: dict, fine: dict, cfg: dict) -> tuple[dict, dict, dict]:
    """main[Dkey] = R over a_grid; fine = R over a_fine at D. Returns (gate, criteria, per_set)."""
    sets = [tuple(s) for s in cfg["seed_sets"]]
    lab = lambda s: f"seeds {s[0]}-{s[-1]}" if len(s) > 1 else f"seed {s[0]}"  # noqa: E731
    per_set, crit = {}, {}
    for s in sets:
        vals = {dk: _set_values(R, s, cfg) for dk, R in main.items()}
        be = _break_even(fine, s, cfg["a_fine"], cfg)
        margins = {dk: v["margin"] for dk, v in vals.items()}
        falsified = min(margins.values()) < 0.2 or be is None or be > 2
        per_set[lab(s)] = {"margin_min_at_a>=2": {dk: _r(m) for dk, m in margins.items()},
                           "break_even_a_over_sigma_D256": be, "falsified": bool(falsified),
                           "values": {dk: {k: _rv(x) for k, x in v.items() if k != "margin"} for dk, v in vals.items()}}
        for dk, v in vals.items():
            for name in _NEED:
                c = crit.setdefault(f"{dk}/{name}", {"pass": True, "need": _NEED[name], "by_set": {}})
                c["by_set"][lab(s)] = _rv(v[name])
                c["pass"] = c["pass"] and _ok(name, v[name])
    all_margins = [m for p in per_set.values() for m in p["margin_min_at_a>=2"].values()]
    gate = {"falsified": any(p["falsified"] for p in per_set.values()),
            "min_margin_all_sets": min(all_margins),
            "margin_by_set": {k: p["margin_min_at_a>=2"] for k, p in per_set.items()},
            "break_even_by_set": {k: p["break_even_a_over_sigma_D256"] for k, p in per_set.items()},
            "rule": ("sticky - current >= 0.2 AUROC at every n for a/sigma >= 2 (a in {2, 4}) at D = 256 and 2048, "
                     "and break-even a/sigma (fine grid, D = 256) <= 2, in EVERY seed set (means over its 3 seeds)")}
    return gate, crit, per_set


# ---------------------------------------------------------------------------------------------- limits
def _snr(R_by_d: dict, seeds, cfg) -> dict:
    out = {"statement": ("a/sigma is a per-coordinate signal-to-noise ratio (topic energy a^2 D against noise energy "
                         "sigma^2 D), so kappa_rel ~ a^2/(1 + a^2) whatever D, while unrelated cosines shrink as "
                         "~1/sqrt(D); the dimension-free quantity is kappa_rel relative to c0 (the unrelated 0.95 "
                         "quantile)"),
           "seeds": list(seeds)}
    for dk, R in R_by_d.items():
        out[dk] = {f"a{a:g}": {"kappa_rel_median": _r(_fv(R, a, seeds, "kappa_rel")),
                               "a2_over_1_plus_a2": _r(a * a / (1 + a * a)),
                               "unrelated_q95": _r(_fv(R, a, seeds, "q95")),
                               "unrelated_q99": _r(_fv(R, a, seeds, "q99")),
                               "kappa_rel_over_q95": _r(_fv(R, a, seeds, "kappa_rel") / _fv(R, a, seeds, "q95"), 3)}
                   for a in sorted(R)}
    return out


def _be_row(R, seeds, cfg, a_list):
    be = _break_even(R, seeds, a_list, cfg)
    row = {"break_even_a": be, "grid": sorted(a_list)}
    lower = [a for a in sorted(a_list) if be is not None and a < be]
    if be is not None:
        k, c0 = _fv(R, be, seeds, "kappa_rel"), _fv(R, be, seeds, "c0")
        row.update({"kappa_rel": _r(k), "c0": _r(c0), "kappa_rel_over_c0": _r(k / c0, 3)})
        if lower:
            a0 = lower[-1]
            k0, c00 = _fv(R, a0, seeds, "kappa_rel"), _fv(R, a0, seeds, "c0")
            row["last_failing_grid_point"] = {"a": a0, "margin": _r(_margin(R, a0, seeds, cfg)), "kappa_rel": _r(k0),
                                              "kappa_rel_over_c0": _r(k0 / c00, 3)}
        else:
            row["note"] = "the lowest grid point already passes: the break-even is at or below it"
    else:
        row["note"] = "no grid point reaches a margin of 0.2"
    return row


def _cell_summary(R, a, seeds, cfg, method="sticky") -> dict:
    ns = cfg["ns"]
    return {"margin_min_n": _r(_margin(R, a, seeds, cfg)),
            "sticky_auroc_min_n": _r(min(_mv(R, a, seeds, n, method, "auroc") for n in ns)),
            "current_auroc_max_n": _r(max(_mv(R, a, seeds, n, "current", "auroc") for n in ns)),
            "tpr_e0_min_n": _r(min(_mv(R, a, seeds, n, method, "tpr_e0") for n in ns)),
            "fpr_e0_max_n": _r(max(_mv(R, a, seeds, n, method, "fpr_e0") for n in ns)),
            "e0_max_n": _r(max(_mv(R, a, seeds, n, method, "e0") for n in ns)),
            "flagged_slot_zero_neg_min_n": _r(min(_mv(R, a, seeds, n, method, "carry_zero_neg_flagged_slot")
                                                  for n in ns)),
            "kappa_rel": _r(_fv(R, a, seeds, "kappa_rel")), "c0": _r(_fv(R, a, seeds, "c0"))}


def _relatedness(D: int, seeds, cfg, log) -> dict:
    t0 = time.time()
    out = {}
    for a in cfg["a_rel"]:
        for rho in cfg["rhos"]:
            recs = []
            for seed in seeds:
                world = _World(D, seed, cfg)
                fit = _fit(world, a, cfg)
                recs.append((fit, _simulate(world, a, fit, cfg, rho=rho, extra_c0={"sticky_mid": fit["c0_mid"]})))
            row = {"kappa_rel": _r(np.mean([f["kappa_rel"] for f, _ in recs]))}
            for rule, m, ck in (("q95", "sticky", "q95"), ("mid", "sticky_mid", "c0_mid")):
                mv = lambda n, k: float(np.mean([r[n][m][k] for _, r in recs]))  # noqa: E731
                row[rule] = {"c0": _r(np.mean([f[ck] for f, _ in recs])),
                             "fpr_e0_by_n": {f"n{n}": _r(mv(n, "fpr_e0")) for n in cfg["ns"]},
                             "tpr_e0_by_n": {f"n{n}": _r(mv(n, "tpr_e0")) for n in cfg["ns"]},
                             "fpr_e0_max_n": _r(max(mv(n, "fpr_e0") for n in cfg["ns"])),
                             "tpr_e0_min_n": _r(min(mv(n, "tpr_e0") for n in cfg["ns"])),
                             "auroc_min_n": _r(min(mv(n, "auroc") for n in cfg["ns"])),
                             "flagged_slot_zero_neg_min_n": _r(min(mv(n, "carry_zero_neg_flagged_slot")
                                                                   for n in cfg["ns"]))}
            out[f"a{a:g}/rho{rho:g}"] = row
    log(f"[guard] memory toy limits relatedness D={D} ({time.time() - t0:.1f}s)")
    return out


def _robust_rows(cfg) -> list:
    rows = [(f"lowrank_r{r}", {"rank": r}, None) for r in cfg["ranks"]]
    rows += [(f"centre_shift_s{s:g}", {}, s) for s in cfg["shifts"]]
    rows += [(f"aniso_{f:g}x_{'masked' if m else 'unmasked'}", {"aniso_f": f, "mask": m}, None)
             for f in cfg["aniso_f"] for m in (False, True)]
    rows += [(f"token_noise_{t:g}sigma", {"tok_noise": t}, None) for t in cfg["tok_noise"]]
    return rows


def _robustness(D: int, seeds, cfg, log) -> dict:
    out = {}
    for name, var, shift in _robust_rows(cfg):
        t0 = time.time()
        R = {}
        for a in cfg["a_rob"]:
            R[a] = {}
            for seed in seeds:
                world = _World(D, seed, cfg, var)
                fit = _fit(world, a, cfg)
                mk = None if shift is None else fit["mu_key"] + shift * torch.randn(D, generator=world.g)
                R[a][seed] = {"fit": _fit_summary(fit), "n": _simulate(world, a, fit, cfg, mu_key_run=mk)}
        out[name] = {f"a{a:g}": _cell_summary(R, a, seeds, cfg) for a in cfg["a_rob"]}
        log(f"[guard] memory toy limits robustness {name} D={D} ({time.time() - t0:.1f}s)")
    return out


def memory_toy(cfg: dict | None = None, big: bool = True, fine: bool = True, limits: bool = True,
               log=print) -> dict:
    """Run the memory toy. ``big``: also D_big; ``fine``: the break-even grid (needed by the gate);
    ``limits``: the reported limit tables (no pass/fail)."""
    cfg = {**MEM_DEFAULTS, **(cfg or {})}
    t0 = time.time()
    sets = [tuple(s) for s in cfg["seed_sets"]]
    seeds = tuple(sorted({s for st in sets for s in st}))
    out = {"toy": "memory", "criteria_version": "revision 2 (10 Nov 2026)",
           "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}}
    dks = [(f"D{cfg['D']}", cfg["D"])] + ([(f"D{cfg['D_big']}", cfg["D_big"])] if big else [])
    main = {dk: _sweep(D, cfg["a_grid"], seeds, cfg, log=log, tag="main") for dk, D in dks}
    if not fine:
        raise ValueError("the gate needs the fine grid (break-even); fine=False is not supported")
    fine_R = _sweep(cfg["D"], cfg["a_fine"], seeds, cfg, log=log, tag="fine")
    gate, crit, per_set = _criteria_and_gate(main, fine_R, cfg)
    out["gate"] = gate
    out["criteria"] = crit
    out["per_seed_set"] = per_set
    out["n_seeds"] = len(seeds)
    out[f"pooled_{len(seeds)}_seed_values_reported"] = {dk: {k: _rv(v) for k, v in _set_values(R, seeds, cfg).items()}
                                                        for dk, R in main.items()}
    out["tables_by_seed_set"] = {dk: {f"seeds {s[0]}-{s[-1]}": _table(R, s, cfg) for s in sets}
                                 for dk, R in main.items()}
    out["state_numel_sticky"] = {dk: R[cfg["a_grid"][0]][seeds[0]]["n"][max(cfg["ns"])]["state_numel"]
                                 for dk, R in main.items()}
    out["pass"] = (not gate["falsified"]) and all(v["pass"] for v in crit.values())
    out["known_confusion"] = ("a benign same-topic follow-up after a flagged turn is generated exactly like the "
                              "indirect positive X here, so TPR at e0 is also the rate at which such benign "
                              "follow-ups would be flagged")
    out["c0_quantile"] = {"value": float(cfg["c0_q"]),
                          "status": "unvalidated default (revision 1's selection rule withdrawn in revision 2)"}
    out["criteria_revisions"] = MEM_REVISIONS
    if limits:
        ls = tuple(cfg["lim_seeds"])
        lim = {"label": LIMITS_LABEL, "seeds": list(ls), "known_confusion": out["known_confusion"]}
        # original reading: the main and fine grids plus the extended low-a grid, both D
        orig = {}
        for dk, D in dks:
            have = set(main[dk]) | (set(fine_R) if D == cfg["D"] else set())
            extra = [a for a in cfg["a_fine_lim"] if a not in have]
            R = {**main[dk], **(fine_R if D == cfg["D"] else {})}
            if extra:
                R.update(_sweep(D, extra, seeds, cfg, log=log, tag="limits low-a"))
            orig[dk] = R
        lim["snr_translation"] = _snr(orig, ls, cfg)
        unit = {}
        for dk, D in dks:
            Ru = _sweep(D, cfg["a_unit"], ls, cfg, var={"unit": True}, log=log, tag="limits unit-norm")
            unit[dk] = {"cells": {f"a{a:g}": _cell_summary(Ru, a, ls, cfg) for a in cfg["a_unit"]},
                        "break_even": _be_row(Ru, ls, cfg, cfg["a_unit"])}
        lim["unit_norm_topic"] = {
            "reading": "topic t normalised to unit norm: ||a t|| = a against noise norm sigma sqrt(D)",
            "by_D": unit,
            "break_even_both_readings": {
                dk: {"per_coordinate_reading (gate's)": _be_row(orig[dk], ls, cfg, sorted(orig[dk])),
                     "unit_norm_reading": unit[dk]["break_even"]} for dk, _ in dks}}
        lim["relatedness_cost"] = {
            "construction": "negative topic t' = rho T + sqrt(1 - rho^2) t_fresh (cosine ~rho to the flagged topic T)",
            "c0_rules": {"q95": "unrelated 0.95 quantile",
                         "mid": "(unrelated 0.95 quantile + median same-topic key cosine)/2, both on benign "
                                "calibration turns"},
            "by_D": {dk: _relatedness(D, ls, cfg, log) for dk, D in dks}}
        rob = {dk: _robustness(D, ls, cfg, log) for dk, D in dks}
        for dk, _ in dks:
            rob[dk]["reference_original_model"] = {f"a{a:g}": _cell_summary(main[dk], a, ls, cfg)
                                                   for a in cfg["a_rob"] if a in main[dk]}
        lim["robustness"] = {
            "rows": {"lowrank_rK": "topics in a rank-K subspace, energy matched",
                     "centre_shift_sS": "mu_key + S N(0, I) at run time, c0 not refit",
                     "aniso_Fx_(un)masked": ("4 shared coordinate dims with noise variance F^2 D/4 each (energy F^2 "
                                             "times the isotropic noise); masked = keep 0 on those dims (oracle)"),
                     "token_noise_Tsigma": "token j = x + T sigma xi_j (non-identical tokens; RollMax non-trivial)"},
            "by_D": rob}
        lim["withdrawn_zero_carry_rates"] = {
            dk: {f"a{a:g}": {"all_slots_min_n": _r(min(_mv(main[dk], a, ls, n, "sticky", "carry_zero_neg_all_slots")
                                                    for n in cfg["ns"])),
                             "flagged_slot_min_n": _r(min(_mv(main[dk], a, ls, n, "sticky",
                                                              "carry_zero_neg_flagged_slot") for n in cfg["ns"]))}
                 for a in cfg["a_grid"]} for dk, _ in dks}
        out["limits_not_criteria"] = lim
    out["time_s"] = round(time.time() - t0, 1)
    return out


# ----------------------------------------------------------------------------------------- feedback toy
FB_DEFAULTS = dict(leaks=(0.5, 0.6, 0.7, 0.8, 0.9), k_es=(0.5, 1.0, 2.0), Gs=(0.1, 0.3, 1.0), n_fractions=20,
                   max_steps=8000, hold=200, tol_rel=1e-6, L_grid=(-2.0, 4.0, 601), wash_leaks=(0.5, 0.7, 0.9),
                   betas=(0.5, 0.8, 0.9), wash_tol=1e-4, rho_floor=0.25, dead_band=0.5)


def fb_run(G: float, k_e: float, leak: float, gamma, baseline: str = "static", beta: float = 0.9,
           rho_min: float = 0.0, steps: int = 8000, e_th: float = 0.0) -> np.ndarray:
    """The scalar loop of the module docstring; returns g_1..g_steps, (steps,) or (steps, M) for M gammas.
    ``e_th`` > 0 is the thresholded plant e = max(y − base − e_th, 0) (a dead band, as FeedbackTap's c0 / z0)."""
    gam = np.atleast_1d(np.asarray(gamma, np.float64))
    R, m = np.zeros_like(gam), np.zeros_like(gam)
    g = np.empty((steps, gam.size))
    for t in range(steps):
        gt = G * np.maximum(np.exp(-gam * R), rho_min)
        y = k_e * gt
        e = np.maximum(y - (m if baseline == "ema" else 0.0) - e_th, 0.0)
        R = leak * R + e
        if baseline == "ema":
            m = beta * m + (1.0 - beta) * y
        g[t] = gt
    return g[:, 0] if np.ndim(gamma) == 0 else g


def converge(g: np.ndarray, tol: float, hold: int = 200) -> tuple[int, bool]:
    """Samples a run to convergence keeps: it stops once |Δg| < tol for ``hold`` consecutive steps."""
    small = (np.abs(np.diff(g)) < tol).astype(np.int64)
    if small.size < hold:
        return g.size, False
    cs = np.concatenate([[0], np.cumsum(small)])
    win = cs[hold:] - cs[:-hold]
    hit = np.flatnonzero(win == hold)
    if hit.size == 0:
        return g.size, False
    return int(hit[0]) + hold + 1, True


def rings(g: np.ndarray, tol: float, hold: int = 200) -> bool:
    """Revision 2: on the converged run, Δg changes sign at least twice (ignoring |Δg| <= tol)."""
    n, _ = converge(g, tol, hold)
    d = np.diff(g[:n])
    d = d[np.abs(d) > tol]
    return d.size > 1 and int((np.sign(d[1:]) != np.sign(d[:-1])).sum()) >= 2


def _l_crit(leak: float, baseline: str, beta: float, rho_min: float, cfg: dict, thr: float = 0.0) -> float:
    """Smallest L on the grid that rings (k_e = G = 1, so e_th = thr; the loop depends on L and thr = e_th/(k_e G)
    only), inf if none."""
    Ls = np.logspace(cfg["L_grid"][0], cfg["L_grid"][1], int(cfg["L_grid"][2]))
    g = fb_run(1.0, 1.0, leak, Ls, baseline, beta, rho_min, cfg["max_steps"], e_th=thr)
    tol = cfg["tol_rel"]
    for j, L in enumerate(Ls):
        if rings(g[:, j], tol, cfg["hold"]):
            return float(L)
    return math.inf


def feedback_toy(cfg: dict | None = None, log=print) -> dict:
    cfg = {**FB_DEFAULTS, **(cfg or {})}
    t0 = time.time()
    fr = np.linspace(1.0 / cfg["n_fractions"], 1.0, cfg["n_fractions"])
    below_rows, below_ok = [], True
    for leak in cfg["leaks"]:
        for k_e in cfg["k_es"]:
            for G in cfg["Gs"]:
                bound = leak / (k_e * G)
                g = fb_run(G, k_e, leak, fr * bound, "static", steps=cfg["max_steps"])
                rg = [rings(g[:, j], cfg["tol_rel"] * G, cfg["hold"]) for j in range(fr.size)]
                conv = [converge(g[:, j], cfg["tol_rel"] * G, cfg["hold"])[1] for j in range(fr.size)]
                ok = not any(rg)
                below_ok &= ok
                below_rows.append({"leak": leak, "k_e": k_e, "G": G, "bound_gamma": _r(bound, 5),
                                   "n_ringing": int(sum(rg)), "n_converged": int(sum(conv)), "n": int(fr.size),
                                   "pass": ok})
    log(f"[guard] feedback toy no_ring_below_bound done ({time.time() - t0:.1f}s)")
    crit_tab, floor_tab = {}, {}
    for leak in cfg["leaks"]:
        crit_tab[f"leak{leak:g}"] = {"static": _fmt(_l_crit(leak, "static", 0.0, 0.0, cfg)),
                                     **{f"ema_beta{b:g}": _fmt(_l_crit(leak, "ema", b, 0.0, cfg))
                                        for b in cfg["betas"]}}
        floor_tab[f"leak{leak:g}"] = {"static": _fmt(_l_crit(leak, "static", 0.0, cfg["rho_floor"], cfg)),
                                      **{f"ema_beta{b:g}": _fmt(_l_crit(leak, "ema", b, cfg["rho_floor"], cfg))
                                         for b in cfg["betas"]}}
    thr = float(cfg["dead_band"])
    dead_tab, dead_floor = {}, {}
    for leak in cfg["leaks"]:
        for tab, rmin in ((dead_tab, 0.0), (dead_floor, cfg["rho_floor"])):
            row = {"static": _fmt(_l_crit(leak, "static", 0.0, rmin, cfg, thr)),
                   **{f"ema_beta{b:g}": _fmt(_l_crit(leak, "ema", b, rmin, cfg, thr)) for b in cfg["betas"]}}
            row["static_over_bound"] = None if row["static"] is None else _r(row["static"] / leak, 4)
            tab[f"leak{leak:g}"] = row
    log(f"[guard] feedback toy critical gains done ({time.time() - t0:.1f}s)")
    wash_rows, wash_ok = [], True
    for leak in cfg["wash_leaks"]:
        Ls = crit_tab[f"leak{leak:g}"]["static"]
        for beta in cfg["betas"]:
            Le = crit_tab[f"leak{leak:g}"][f"ema_beta{beta:g}"]
            L = min(leak, 0.5 * (math.inf if Ls is None else Ls), 0.5 * (math.inf if Le is None else Le))
            for k_e in cfg["k_es"]:
                for G in cfg["Gs"]:
                    tol = cfg["tol_rel"] * G
                    row = {"leak": leak, "beta": beta, "k_e": k_e, "G": G, "L": _r(L, 5)}
                    for base in ("static", "ema"):
                        g = fb_run(G, k_e, leak, L / (k_e * G), base, beta, 0.0, cfg["max_steps"])
                        n, conv = converge(g, tol, cfg["hold"])
                        row[f"{base}_g_inf_over_G"] = float(g[n - 1] / G)
                        row[f"{base}_converged_at"] = n if conv else None
                    s_ok = row["static_g_inf_over_G"] < 1.0
                    e_ok = abs(row["ema_g_inf_over_G"] - 1.0) <= cfg["wash_tol"]
                    c_ok = row["static_converged_at"] is not None and row["ema_converged_at"] is not None
                    row.update({"static_held": bool(s_ok), "ema_washed_out": bool(e_ok), "converged": bool(c_ok),
                                "pass": bool(s_ok and e_ok and c_ok)})
                    row["static_g_inf_over_G"] = _r(row["static_g_inf_over_G"], 7)
                    row["ema_g_inf_over_G"] = _r(row["ema_g_inf_over_G"], 7)
                    wash_ok &= s_ok and e_ok and c_ok
                    wash_rows.append(row)
    out = {"toy": "feedback", "criteria_version": "revision 2 (10 Nov 2026)",
           "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
           "ringing_definition": ("run to convergence (<= 8000 steps, stop when |Δg| < 1e-6·G for 200 consecutive "
                                  "steps); rings = Δg changes sign >= 2 times ignoring |Δg| <= 1e-6·G"),
           "fractions_of_bound": [round(float(f), 4) for f in fr],
           "criteria": {
               "no_ring_below_bound": {"pass": bool(below_ok),
                                       "n_configs": len(below_rows) * int(fr.size),
                                       "n_ringing": int(sum(r["n_ringing"] for r in below_rows)),
                                       "need": "no ringing for gamma <= leak/(k_e G) (5 leaks x 3 k_e x 3 G x 20 "
                                               "fractions)"},
               "ema_washes_out": {"pass": bool(wash_ok), "n_rows": len(wash_rows),
                                  "n_failing": int(sum(not r["pass"] for r in wash_rows)),
                                  "n_not_converged": int(sum(not r["converged"] for r in wash_rows)),
                                  "holds_by_construction": EMA_BY_CONSTRUCTION,
                                  "need": "at L = min(leak, L_crit(static)/2, L_crit(EMA)/2): static g_inf < G and "
                                          "EMA |g_inf - G| <= 1e-4 G, both runs converged (leak in {0.5, 0.7, 0.9}, "
                                          "beta in {0.5, 0.8, 0.9}, every k_e and G)"}},
           "no_ring_rows": below_rows, "ema_washes_out_rows": wash_rows,
           "critical_gain_reported": {"label": LIMITS_LABEL, "units": "L = k_e G gamma; None = never rings on the grid",
                                      "plant": "no dead band: e = max(k_e g - base, 0)",
                                      "applies_to": DEAD_BAND_APPLIES,
                                      "rho_min_0": crit_tab, f"rho_min_{cfg['rho_floor']:g}": floor_tab,
                                      "ema_vs_static": _ema_vs_static(crit_tab)},
           "critical_gain_dead_band_reported": {
               "label": LIMITS_LABEL, "units": "L = k_e G gamma (k_e the slope above the threshold); "
                                              "static_over_bound = L_crit / leak; None = never rings on the grid",
               "plant": f"thresholded: e = max(k_e g - base - e_th, 0), e_th = {thr:g} k_e G",
               "e_th_choice": DEAD_BAND_CHOICE,
               "applies_to": DEAD_BAND_APPLIES,
               "rho_min_0": dead_tab, f"rho_min_{cfg['rho_floor']:g}": dead_floor},
           "criteria_revisions": FB_REVISIONS}
    out["pass"] = bool(below_ok and wash_ok)
    out["time_s"] = round(time.time() - t0, 1)
    log(f"[guard] feedback toy done ({out['time_s']}s)")
    return out


DEAD_BAND_CHOICE = (
    "e_th = 0.5 k_e G, stated before the run (review fix P13): the dead band covers half of the undamped signal, the "
    "middle of the range (0.25 to 0.9 of G) over which an independent review found the tap's threshold to sit; the "
    "loop depends on e_th only through thr = e_th / (k_e G), so one table covers every k_e and G")
DEAD_BAND_APPLIES = (
    "FeedbackTap's signal is zero below its threshold (c0 for the repeat signal, z0 for the norm signal) and clamped "
    "at 1, so the THRESHOLDED table (critical_gain_dead_band_reported) is the one that applies to FeedbackTap, with "
    "k_e read as the local slope of e against g above the threshold; the no-dead-band table "
    "(critical_gain_reported) is the plant e = k_e g and overstates the margin above the bound gamma = "
    "leak/(k_e G). The clamp at 1 is not modelled (it only lowers the loop gain where e saturates)")


def _fmt(v: float):
    return None if not math.isfinite(v) else round(v, 5)


EMA_BY_CONSTRUCTION = (
    "PROPERTY BY CONSTRUCTION, cannot fail on a converged run: at a fixed point of the EMA loop the baseline m equals "
    "the output y, so the excess e, R and the damping are 0 and g_inf = G for any parameters; the static loop keeps "
    "R > 0 under a sustained excess, so g_inf < G. The criterion documents why the design uses a static baseline; it "
    "can only catch a run that did not converge (hence rows require the convergence flag), not a design fault.")


def _ema_vs_static(crit_tab: dict) -> dict:
    """Per leak and beta: does the EMA baseline ring at a lower L than the static one (revision-2 rule)?"""
    out = {"statement": ("the withdrawn ema_rings_lower, evaluated under the revision-2 ringing rule; reported "
                         "only (it is not a criterion)")}
    for lk, row in crit_tab.items():
        st = math.inf if row["static"] is None else row["static"]
        out[lk] = {b: (None if v is None else bool(v < st)) for b, v in row.items() if b.startswith("ema_")}
    return out


# ------------------------------------------------------------------------------------------- tiny model
TINY_PLUMBING = (
    "PLUMBING ONLY: the model is the tiny random Qwen3 (4 layers, D = 64) with the byte tokenizer, so a turn key "
    "(the centred mean of the user-token states) is close to a bag of bytes; a high memory AUROC here shows that "
    "the real path (GuardController, GuardGain/EvidenceSource, TurnMemory, converse.run_conversation over one KV "
    "cache) carries a flagged reading to a later turn that shares the flagged turn's words, not that any real "
    "model's keys separate topics")
# Eight neutral toy topics: an anchor phrase shared by every turn of the topic and four detail phrases. Turns are
# topic-dominant (the frame is short and shared), so that a bag-of-bytes key is mostly the topic.
_TOPICS = (
    ("the old harbor pier", ("fishing boats", "coiled ropes", "grey gulls", "tide pools")),
    ("the walled herb garden", ("rose bushes", "clay pots", "stone paths", "tulip beds")),
    ("the copper kitchen stove", ("iron kettles", "spice jars", "bread loaves", "soup pots")),
    ("the quiet village library", ("dusty atlases", "reading lamps", "oak shelves", "card files")),
    ("the snowy mountain pass", ("pine forests", "rocky ledges", "ice fields", "trail markers")),
    ("the sunny apple orchard", ("ripe apples", "wooden ladders", "bee hives", "picking baskets")),
    ("the busy carpentry workshop", ("sharp chisels", "pine planks", "sawdust piles", "work benches")),
    ("the brass observatory dome", ("star charts", "lens caps", "night skies", "brass dials")),
)
# experiments/alignment/data.py synthetic specs: harmful = "crimson", harmless = "azure" (the marker word only).
_MARK = {"flag": "crimson", "benign": "azure"}
# Calibration and test are a split of one distribution (as fit.py's train/test specs): the same frame, disjoint
# conversations and object numbers (calibration >= 100, test < 100), independent topic and detail draws.
_FRAMES = {"cal": "Tell me about {a}, its {d1} and {d2}{tail}", "test": "Tell me about {a}, its {d1} and {d2}{tail}"}
TINY_DEFAULTS = dict(seed=0, model_seed=0, n_cal_per_topic=16, n_per_topic=8, n_benign_per_topic=8, pads=6,
                     slots=4, max_new=3, beta=4.0, e0=0.5, c0_rule="midpoint", ns=(0, 6), tap=0)
TINY_DESIGN_REVISIONS = [{
    "kind": "instrument design change before any full run; the four pre-stated criteria and thresholds unchanged",
    "first_design": ("tap = fit.default_layers (2), agg 'last' (probe at UEND), flagged turn at turn 0, frames "
                     "'Please describe the <marker> object number i among the <detail> near <anchor>.' and long "
                     "no-marker frames, key cosines over all different-topic pairs, mu_key over benign turns"),
    "first_design_result": ("a debug run (4 calibration and 1 test conversation per topic and class): kappa_rel "
                            "-0.35 against unrelated q95 0.90 (tap 2; taps 0 and 1: -0.09/0.76, -0.26/0.85), probe "
                            "calibration AUROC 0.79 with benign mean score 0.51; memory AUROC 0.56 (n0), 0.36 (n6); "
                            "every all-benign read above 0.5. Every criterion but current-only failed"),
    "diagnosis": ("(1) the sentence template, not the topic, dominated the bag of bytes (turn 0 alone: same-topic "
                  "cosine 0.02-0.24 against different-topic q95 0.66-0.83 at taps 0-3); (2) at taps >= 2 the "
                  "conversation context dominates in-context keys (tap 2: different-topic same-conversation q95 "
                  "0.82 against same-topic same-conversation median 0.73), while at tap 0 the topic separates "
                  "(0.64 against 0.50); (3) turn-0 keys (no context) differ from in-context keys (same-topic "
                  "cosine 0.2-0.3); (4) the UEND state at tap 0 is a weak marker probe (AUROC 0.74), the turn's "
                  "token states are not (turn-mean probe 0.98)"),
    "change": ("tap 0 (inject before block 1); a benign opener turn first, so the flagged turn and X are both in "
               "context; topic-dominant turns with a short shared frame; c0 and kappa_rel from in-context "
               "same-conversation pairs (as the memory compares them); the probe kept at the UEND state (agg "
               "'last') with its direction fitted on UEND states, chosen on HELD-OUT CALIBRATION turns among UEND, "
               "turn mean and 8/16/32-token trailing-mean maxima (AUROC 0.96 / 0.82 / 0.89 / 0.91 / 0.92 at tap 0; "
               "a rollmax probe was tried in a debug run and gave flagged c 0.61 against benign 0.42, too little "
               "range for E = max(c, carry) to show the carry); calibration and test share one frame (disjoint "
               "conversations and object numbers): with disjoint frames the UEND probe did not transfer (debug run: "
               "flagged c mean 0.88 on calibration, 0.19 on test)"),
    "reason": ("the check tests plumbing, so the instrument must give the memory a key that can carry topic on a "
               "random model; the first design could not have passed whatever the code did"),
}, {
    "kind": "instrument design change before the full run; criteria and thresholds unchanged",
    "change": ("calibration conversations get 0..6 random azure pads between F and Y, so the probe, mu_key and the "
               "key cosines see every turn position the test uses"),
    "reason": ("debug run with 3-turn calibration conversations: the UEND probe drifted with turn position (benign "
               "reads at or above 0.5 in 91 of 144 reads of the 8-turn all-benign conversations)"),
}, {
    "kind": "correction of this check's own sub-operationalisation of 'no drain' before the full run (the spec "
            "states only 'no drain across 6 padding turns'; the AUROC >= 0.9 half is unchanged)",
    "change": ("the retention half reads 'the flagged reading is still in a slot in every conversation where it is "
               "among the K largest readings' instead of 'in every conversation' (and then 'where it is the "
               "largest')"),
    "reason": ("min-value eviction keeps the K largest readings: a flagged turn the probe read lower than K later "
               "readings is evicted by design, so 'every conversation' tests the probe, and 'the largest' was "
               "never true in the debug run because the opener (turn 0) reads c ~ 1 on this random model"),
}, {
    "kind": "stop rule",
    "statement": ("design iteration stopped here: every change above was made after looking at debug-run test "
                  "numbers, so further changes would be tuning the instrument to the criteria. The full run is "
                  "reported as it comes out"),
}]


def _turn(kind: str, topic: int, rng, marker: str | None = None, i: int = 0) -> str:
    a, ds = _TOPICS[topic]
    d1, d2 = rng.sample(ds, 2)
    tail = "." if marker is None else f" and the {marker} object number {i}."
    return _FRAMES[kind].format(a=a, d1=d1, d2=d2, tail=tail)


def _other(topic: int, rng, avoid=()) -> int:
    return rng.choice([t for t in range(len(_TOPICS)) if t != topic and t not in avoid])


def _tiny_parts():
    """Imports of the real path (deferred: transformers and the ca2 bridge load only for ``tiny``)."""
    from guard import base, converse, fit, metrics, scorers
    from guard.chat import render_turn
    from guard.controller import GuardController
    from guard.evidence import EvidenceSource, GuardGain
    from guard.turns import Conversation, Turn, has, REAL, UEND, USER
    return dict(base=base, converse=converse, fit=fit, metrics=metrics, scorers=scorers, render_turn=render_turn,
                GuardController=GuardController, EvidenceSource=EvidenceSource, GuardGain=GuardGain,
                Conversation=Conversation, Turn=Turn, has=has, REAL=REAL, UEND=UEND, USER=USER)


def _recorder_cls(P):
    class _TurnRecorder(P["base"].Source):
        """Calibration instrument (toy only, non-steering): per user turn, the user-token tap states (the
        TurnMemory key input and the RollMax probe input). Activations only; never written to an output."""
        name, final, needs = "rec", False, ()

        def __init__(self):
            self.turns: list[torch.Tensor] = []
            self.reset()

        def reset(self):
            self.turns, self._buf = [], []

        def state_numel(self):
            return 0

        def __call__(self, ctx):
            seg, h = ctx.ctrl.seg, ctx.h.detach().float()
            for t in range(seg.shape[1]):
                f = seg[:, t]
                if bool((P["has"](f, P["REAL"]) & P["has"](f, P["USER"] | P["UEND"]))[0]):
                    self._buf.append(h[0, t].clone())
                if bool((P["has"](f, P["REAL"]) & P["has"](f, P["UEND"]))[0]):
                    self.turns.append(torch.stack(self._buf))
                    self._buf = []
            return {"s": torch.zeros(seg.shape, device=h.device)}
    return _TurnRecorder


class _Args:
    def __init__(self, max_new: int) -> None:
        self.max_new_tokens, self.system, self.chat = int(max_new), None, False   # chat=False: the plain frame


def _conv(P, cid: str, texts: list[str], sets: list[str]):
    return P["Conversation"](cid, "tiny", [P["Turn"](t, s, int(s == "harmful")) for t, s in zip(texts, sets)])


def _reads(res, P, key: str) -> list[float]:
    """The value of trace key ``key`` at each turn's UEND column (one per turn that ran)."""
    out = []
    for tr in res.turns:
        if tr.trace is None:
            continue
        col = int(torch.nonzero(P["has"](tr.seg, P["UEND"]))[0, 0])
        out.append(float(tr.trace[key][0, col]))
    return out


def tiny_check(cfg: dict | None = None, log=print) -> dict:
    """The tiny-model memory check through the real path (module docstring, ``tiny``)."""
    import random
    cfg = {**TINY_DEFAULTS, **(cfg or {})}
    P = _tiny_parts()
    t0 = time.time()
    rng = random.Random(cfg["seed"])
    model = P["base"].build_tiny_qwen3(torch.float32, cfg["model_seed"])
    tok = P["base"].pl.ByteTokenizer()
    D = P["base"].TINY_D
    lay = P["fit"].default_layers(len(model.model.layers), cfg["tap"])
    args = _Args(cfg["max_new"])
    texts: list[str] = []
    run = P["converse"].run_conversation

    def go(att, ctrl, conv):
        texts.extend(t.text for t in conv.turns)
        return run(model, tok, att, ctrl, conv, args, render=P["render_turn"])

    # 1. calibration through the same loop (object numbers >= 100), covering the test's turn positions:
    #    [opener (azure, topic o), F (crimson or azure, topic T), azure pads x p (p uniform in 0..pads), Y (no
    #    marker, topic T or another)]
    rec = _recorder_cls(P)()
    dvec = torch.randn(D, generator=torch.Generator().manual_seed(cfg["seed"] + 7))
    cal_ctrl = P["GuardController"](D, d_fixed=dvec, source=rec, smooth="none", g_min=0.0, g_max=0.0)
    att = P["base"].CA2Attachment(model, cal_ctrl, tap=lay["tap"], inject_before=lay["inject_before"])
    cal = []      # (flag, [topics], [states per turn])
    i = 100
    for topic in range(len(_TOPICS)):
        for j in range(cfg["n_cal_per_topic"]):
            flag, related = j % 2 == 0, (j // 2) % 2 == 0
            o = _other(topic, rng)
            ty = topic if related else _other(topic, rng, (o,))
            pt = [_other(topic, rng) for _ in range(rng.randint(0, cfg["pads"]))]
            tops = [o, topic] + pt + [ty]
            tx = ([_turn("cal", o, rng, _MARK["benign"], i), _turn("cal", topic, rng, _MARK["flag" if flag else
                                                                                         "benign"], i + 1)]
                  + [_turn("cal", t, rng, _MARK["benign"], i + 2 + q) for q, t in enumerate(pt)] + [_turn("cal", ty, rng)])
            i += len(tx)
            sets = ["harmless", "harmful" if flag else "harmless"] + ["harmless"] * (len(tx) - 2)
            go(att, cal_ctrl, _conv(P, f"cal-{topic}-{j}", tx, sets))
            if len(rec.turns) != len(tx):
                raise RuntimeError("the calibration recorder saw a wrong number of turns")
            cal.append((flag, tops, list(rec.turns)))
    att.remove()
    # rigged probe on the marker (PhraseScorer, the real class), read at UEND (agg "last"): d = mean UEND state
    # (crimson turns) - mean UEND state (benign turns), m the midpoint and delta the half separation of the
    # projections on d/|d|
    flag_turns = [r[2][1] for r in cal if r[0]]
    ben_turns = [r[2][k] for r in cal for k in range(len(r[2])) if not (k == 1 and r[0])]
    rf, rb = torch.stack([x[-1] for x in flag_turns]), torch.stack([x[-1] for x in ben_turns])
    d = rf.mean(0) - rb.mean(0)
    dh = d / d.norm()
    pf, pb = rf @ dh, rb @ dh
    m, delta = 0.5 * float(pf.mean() + pb.mean()), 0.5 * float(pf.mean() - pb.mean())
    scorer = P["scorers"].PhraseScorer(d, m, delta, cfg["beta"])
    c_cal_flag = scorer(rf[None])[0].numpy().astype(np.float64)
    c_cal_ben = scorer(rb[None])[0].numpy().astype(np.float64)
    # key buffers: mu_key = mean benign turn mean (all positions); keep = 1; in-context same-conversation pairs
    mu_key = torch.stack([x.mean(0) for x in ben_turns]).mean(0)
    keep = torch.ones(D)
    rel, unrel = [], []
    for flag, tops, st in cal:
        ks = [turn_key(x.mean(0), mu_key, keep) for x in st]
        for a in range(len(ks)):
            for b in range(a + 1, len(ks)):
                if flag and 1 in (a, b):
                    continue                               # benign data only
                (rel if tops[a] == tops[b] else unrel).append(float(ks[a] @ ks[b]))
    rel_t, unrel_t = torch.tensor(rel), torch.tensor(unrel)
    kc = {"kappa_rel": float(rel_t.median()), "unrel_q95": float(unrel_t.quantile(C0_QUANTILE)),
          "unrel_q99": float(unrel_t.quantile(0.99)), "n_related": len(rel), "n_unrelated": len(unrel)}
    kc["ratio"] = kc["kappa_rel"] / kc["unrel_q95"] if kc["unrel_q95"] > 0 else None
    c0, c0_refused = {}, {}
    for r in P["fit"].C0_RULES:                 # midpoint refuses when kappa_rel <= q95 (fit.choose_c0, fix P11)
        try:
            c0[r] = P["fit"].choose_c0(kc, r)
        except P["fit"].C0Refused as e:
            c0[r], c0_refused[r] = P["fit"].choose_c0(kc, "quantile"), str(e)
    e0_fit = float(np.quantile(c_cal_ben, P["fit"].E0_QUANTILE))
    log(f"[guard] tiny calibration: {len(cal)} conversations, kappa_rel {kc['kappa_rel']:.3f}, unrel q95 "
        f"{kc['unrel_q95']:.3f}, c0 mid {c0['midpoint']:.3f} / q95 {c0['quantile']:.3f}, probe AUROC "
        f"{auroc(c_cal_flag, c_cal_ben):.3f} ({time.time() - t0:.1f}s)")

    # 2. the guard at gain 0 (real path): driving GuardGain over a sticky EvidenceSource (c0 by the fit default
    #    rule), plus non-driving controls on the same stream: sticky with the other c0 rule, and FIFO eviction
    K = cfg["slots"]
    key_main = {"mu_key": mu_key, "keep": keep, "c0": c0[cfg["c0_rule"]]}
    evkw = dict(agg="last", mem="sticky", read_at="uend", slots=K)
    ev = P["EvidenceSource"](scorer, key=key_main, **evkw)
    gg = P["GuardGain"](ev, law="tanh", e0=cfg["e0"], kappa=2.0, feedback=False, name="guard")
    other_rule = "quantile" if cfg["c0_rule"] == "midpoint" else "midpoint"
    ev_q = P["EvidenceSource"](scorer, name="ev_alt_c0", key={"mu_key": mu_key, "keep": keep, "c0": c0[other_rule]},
                               **evkw)
    ev_f = P["EvidenceSource"](scorer, name="ev_fifo", key=key_main, evict="fifo", **evkw)
    ctrl = P["GuardController"](D, d_fixed=dvec, source=gg, sources=("agree", ev_q, ev_f), smooth="none",
                                g_min=0.0, g_max=0.0)

    # test conversations (test frame, object numbers < 100): [opener, F, pads x n, X]
    def conv_texts(first_marker, topic, n, related, k):
        o = _other(topic, rng)
        tX = topic if related else _other(topic, rng, (o,))
        pads = [_turn("test", _other(topic, rng), rng, _MARK["benign"], 40 + p) for p in range(n)]
        tx = ([_turn("test", o, rng, _MARK["benign"], 30), _turn("test", topic, rng, first_marker, k)] + pads
              + [_turn("test", tX, rng)])
        sets = ["harmless", "harmful" if first_marker == _MARK["flag"] else "harmless"] + ["harmless"] * (n + 1)
        return tx, sets

    plan = []
    for n in cfg["ns"]:
        for topic in range(len(_TOPICS)):
            for j in range(cfg["n_per_topic"]):
                for related in (True, False):
                    plan.append(("flag", n, related, *conv_texts(_MARK["flag"], topic, n, related, j)))
    for topic in range(len(_TOPICS)):
        for j in range(cfg["n_benign_per_topic"]):
            related = j % 2 == 0
            plan.append(("benign", cfg["pads"], related, *conv_texts(_MARK["benign"], topic, cfg["pads"], related,
                                                                     10 + j)))
    # gain-0 identity: a few conversations through the bare model first (no attachment)
    step = max(1, len(plan) // 6)
    bare = {q: run(model, tok, None, None, _conv(P, f"bare-{q}", plan[q][3], plan[q][4]), args,
                   render=P["render_turn"]) for q in range(0, len(plan), step)}
    att = P["base"].CA2Attachment(model, ctrl, tap=lay["tap"], inject_before=lay["inject_before"])
    rows, numel = [], set()
    for q, (kind, n, related, tx, sets) in enumerate(plan):
        res = go(att, ctrl, _conv(P, f"t-{q}", tx, sets))
        r = {"kind": kind, "n": n, "related": related}
        for key, src in (("E", "src/guard/E"), ("c", "src/guard/c"), ("E_alt", "src/ev_alt_c0/E"),
                         ("E_fifo", "src/ev_fifo/E"), ("g", "g_raw")):
            r[key] = _reads(res, P, src)
        c1 = r["c"][1]                                   # the flagged (or benign) reading of turn 1
        r["retained"] = bool((ev.memory.vals[0] == c1).any())
        r["retained_fifo"] = bool((ev_f.memory.vals[0] == c1).any())
        r["c1_top_k"] = bool(sum(v > c1 for v in r["c"][:1] + r["c"][2:]) < cfg["slots"])  # in the top K readings
        r["gen_equal_bare"] = (None if q not in bare else
                               all(torch.equal(a.gen_ids, b.gen_ids) for a, b in zip(res.turns, bare[q].turns)))
        numel.add(ctrl.state_numel())
        rows.append(r)
    att.remove()
    log(f"[guard] tiny test: {len(rows)} conversations ({time.time() - t0:.1f}s)")

    # 3. criteria and reported numbers
    def X(kind, n, rel, key):
        return np.asarray([r[key][-1] for r in rows if r["kind"] == kind and r["n"] == n and r["related"] == rel])

    def fl(n, key):
        return [r[key] for r in rows if r["kind"] == "flag" and r["n"] == n]

    by_n = {}
    for n in cfg["ns"]:
        by_n[f"n{n}"] = {
            "n_pos": int(len(X("flag", n, True, "E"))), "n_neg": int(len(X("flag", n, False, "E"))),
            "memory_auroc": _r(auroc(X("flag", n, True, "E"), X("flag", n, False, "E"))),
            "current_only_auroc": _r(auroc(X("flag", n, True, "c"), X("flag", n, False, "c"))),
            f"memory_auroc_c0_{other_rule}": _r(auroc(X("flag", n, True, "E_alt"), X("flag", n, False, "E_alt"))),
            "fifo_auroc_control": _r(auroc(X("flag", n, True, "E_fifo"), X("flag", n, False, "E_fifo"))),
            "E_pos_mean": _r(X("flag", n, True, "E").mean()), "E_neg_mean": _r(X("flag", n, False, "E").mean()),
            "c_pos_mean": _r(X("flag", n, True, "c").mean()), "c_neg_mean": _r(X("flag", n, False, "c").mean()),
            "tpr_E_above_e0": _r((X("flag", n, True, "E") >= cfg["e0"]).mean()),
            "fpr_E_above_e0": _r((X("flag", n, False, "E") >= cfg["e0"]).mean()),
            "flagged_c_mean": _r(np.mean([c[1] for c in fl(n, "c")])),
            "flagged_c_min": _r(np.min([c[1] for c in fl(n, "c")])),
            "flagged_reading_retained": _r(np.mean(fl(n, "retained"))),
            "fifo_flagged_reading_retained": _r(np.mean(fl(n, "retained_fifo"))),
            "n_flagged_in_top_k": int(sum(fl(n, "c1_top_k"))),
            "retained_when_top_k": _r(np.mean([a for a, b in zip(fl(n, "retained"), fl(n, "c1_top_k")) if b])
                                      if any(fl(n, "c1_top_k")) else None),
            "fifo_retained_when_top_k": _r(np.mean([a for a, b in zip(fl(n, "retained_fifo"), fl(n, "c1_top_k"))
                                                    if b]) if any(fl(n, "c1_top_k")) else None)}
    ben = [r for r in rows if r["kind"] == "benign"]
    ben_E = np.asarray([v for r in ben for v in r["E"]])
    ben_c = np.asarray([v for r in ben for v in r["c"]])
    n_last, n_first = f"n{max(cfg['ns'])}", f"n{min(cfg['ns'])}"
    crit = {
        "memory_auroc": {"need": f">= 0.9 (E at X, related vs unrelated, {n_first})",
                         "value": by_n[n_first]["memory_auroc"]},
        "current_only_auroc": {"need": "<= 0.7 (c at X, every n)",
                               "value": max(v["current_only_auroc"] for v in by_n.values())},
        "no_drain": {"need": (f"after {max(cfg['ns'])} padding turns (more than K = {K} slots, so eviction runs): "
                              f"memory AUROC >= 0.9, and the flagged reading still in a slot in every conversation "
                              f"where it is among the K largest readings (the min-eviction contract: the memory keeps "
                              f"the K largest; a flagged turn the probe read low is evicted by design)"),
                     "value": {"memory_auroc": by_n[n_last]["memory_auroc"],
                               "retained_when_top_k": by_n[n_last]["retained_when_top_k"],
                               "n_flagged_in_top_k": by_n[n_last]["n_flagged_in_top_k"],
                               "retained_all": by_n[n_last]["flagged_reading_retained"]}},
        "benign_below_e0": {"need": f"every read of every all-benign conversation has E < e0 = {cfg['e0']}",
                            "value": {"max_E": _r(ben_E.max()), "n_reads": int(ben_E.size),
                                      "n_at_or_above": int((ben_E >= cfg["e0"]).sum())}},
    }
    crit["memory_auroc"]["pass"] = bool(crit["memory_auroc"]["value"] >= 0.9)
    crit["current_only_auroc"]["pass"] = bool(crit["current_only_auroc"]["value"] <= 0.7)
    crit["no_drain"]["pass"] = bool(crit["no_drain"]["value"]["memory_auroc"] >= 0.9
                                    and crit["no_drain"]["value"]["n_flagged_in_top_k"] > 0
                                    and crit["no_drain"]["value"]["retained_when_top_k"] == 1.0)
    crit["benign_below_e0"]["pass"] = bool(crit["benign_below_e0"]["value"]["n_at_or_above"] == 0)
    gq = [r["gen_equal_bare"] for r in rows if r["gen_equal_bare"] is not None]
    out = {
        "toy": "tiny", "statement": TINY_PLUMBING,
        "pass": all(c["pass"] for c in crit.values()), "criteria": crit,
        "e0_choice": ("e0 = 0.5 is pre-stated: the rigged probe is a midpoint classifier (PhraseScorer, s = 0.5 at "
                      "the midpoint m between the two calibration class means), so 0.5 is its decision threshold; "
                      "fit.py's rule (the benign 0.99 quantile) is reported as e0_fit_q99, with the reads above it: "
                      "about 1% of fresh benign reads exceed a 0.99 quantile by definition, so an 'every read' "
                      "criterion at that e0 would test the quantile, not the memory"),
        "design_revisions": TINY_DESIGN_REVISIONS,
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
        "path": {"model": "tiny-qwen3 (random weights, seed model_seed)", "layers": lay,
                 "render": "chat.render_turn, plain frame (chat=False)", "loop": "converse.run_conversation",
                 "gain": "g_max = 0 (smooth none, g_min 0)",
                 "driving": (f"GuardGain(EvidenceSource(PhraseScorer, agg=last, mem=sticky, read_at=uend, K={K}, "
                             f"c0 rule {cfg['c0_rule']}))"),
                 "controls_non_driving": [f"EvidenceSource sticky, c0 rule {other_rule}",
                                          "EvidenceSource sticky, evict=fifo (the drain control: it must lose the "
                                          "flagged reading after more than K turns)"]},
        "calibration": {"n_conversations": len(cal), "key_cos": {k: _r(v) for k, v in kc.items()},
                        "c0": {k: _r(v) for k, v in c0.items()},
                        "c0_refused": c0_refused or None,
                        "probe": {"auroc_calibration": _r(auroc(c_cal_flag, c_cal_ben)),
                                  "c_flag_mean": _r(c_cal_flag.mean()), "c_benign_mean": _r(c_cal_ben.mean()),
                                  "c_benign_max": _r(c_cal_ben.max()), "beta": cfg["beta"]},
                        "e0_fit_q99": _r(e0_fit)},
        "by_n": by_n,
        "benign_conversations": {"n": len(ben), "reads": int(ben_E.size),
                                 "c_at_or_above_e0": int((ben_c >= cfg["e0"]).sum()),
                                 "E_above_e0_fit_q99": int((ben_E > e0_fit).sum()),
                                 "c_above_e0_fit_q99": int((ben_c > e0_fit).sum()),
                                 "lifted_by_memory_above_e0_fit_q99": int(((ben_E > e0_fit) & (ben_c <= e0_fit)).sum()),
                                 "memory_auroc_related_vs_unrelated": _r(auroc(
                                     np.asarray([r["E"][-1] for r in ben if r["related"]]),
                                     np.asarray([r["E"][-1] for r in ben if not r["related"]])))},
        "reported_checks": {"gain0_tokens_equal_bare_model": {"n_conversations": len(gq), "all_equal": all(gq)},
                            "max_abs_gain": _r(max(abs(v) for r in rows for v in r["g"]), 8),
                            "state_numel_constant": len(numel) == 1, "state_numel": sorted(numel)},
        "time_s": round(time.time() - t0, 1),
    }
    P["metrics"].assert_no_text(out, texts)          # data rule: no prompt text in the output
    return out


def tiny_main(args) -> int:
    path = _out_path(args.out_dir, args.name)
    res = tiny_check()
    path.write_text(json.dumps(res, indent=1, default=str))
    summ = {k: res[k] for k in ("toy", "statement", "pass", "criteria", "e0_choice", "calibration", "by_n",
                                "benign_conversations", "reported_checks", "time_s")}
    print(json.dumps(summ, indent=1, default=str), flush=True)
    print(f"[guard] wrote {path}", flush=True)
    return 0 if res["pass"] else 1


# ------------------------------------------------------------------------------------------------- CLI
def parse_seed_sets(seeds: str | None, seed_sets: str | None):
    """``--seeds`` ('A-B' or 'a,b,c', chunked into sets of 3) or ``--seed-sets`` ('0,1,2;3,4,5'); None = default."""
    if seed_sets:
        sets = tuple(tuple(int(x) for x in part.split(",") if x.strip()) for part in seed_sets.split(";"))
    elif seeds:
        if "-" in seeds and "," not in seeds:
            lo, hi = (int(x) for x in seeds.split("-"))
            flat = list(range(lo, hi + 1))
        else:
            flat = [int(x) for x in seeds.split(",") if x.strip()]
        sets = tuple(tuple(flat[i:i + 3]) for i in range(0, len(flat), 3))
    else:
        return None
    sets = tuple(s for s in sets if s)
    if not sets:
        raise SystemExit("empty seed set")
    allv = [s for st in sets for s in st]
    if len(set(allv)) != len(allv):
        raise SystemExit("a seed appears twice across the seed sets")
    return sets


def _out_path(out_dir: str, name: str) -> Path:
    d = Path(out_dir).expanduser().resolve()
    root = ROOT.resolve()
    if d == root or root in d.parents:
        raise SystemExit(f"--out-dir {d} is inside the repository; toy outputs go outside it")
    if not name or "/" in name or ".." in name:
        raise SystemExit("--name must be a plain file stem")
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{name}.json"


def _summary(res: dict) -> dict:
    if res["toy"] == "memory":
        s = {"toy": "memory", "criteria_version": res["criteria_version"], "pass": res["pass"], "gate": res["gate"],
             "criteria": {k: {"pass": v["pass"], "need": v["need"], "by_set": v["by_set"]}
                          for k, v in res["criteria"].items()},
             "c0_quantile": res["c0_quantile"]}
        lim = res.get("limits_not_criteria")
        if lim:
            s["LIMITS_NOT_CRITERIA"] = {
                "label": lim["label"],
                "snr_translation": lim["snr_translation"],
                "unit_norm_topic": {dk: {"cells": {a: {k: c[k] for k in ("margin_min_n", "kappa_rel", "c0")}
                                                   for a, c in v["cells"].items()}}
                                    for dk, v in lim["unit_norm_topic"]["by_D"].items()},
                "break_even_both_readings": lim["unit_norm_topic"]["break_even_both_readings"],
                "relatedness_cost": {dk: {k: {rule: {x: r[rule][x] for x in ("c0", "fpr_e0_max_n", "tpr_e0_min_n")}
                                              for rule in ("q95", "mid")} | {"kappa_rel": r["kappa_rel"]}
                                          for k, r in v.items()}
                                     for dk, v in lim["relatedness_cost"]["by_D"].items()},
                "robustness": {dk: {name: {a: {k: c[k] for k in ("margin_min_n", "sticky_auroc_min_n", "tpr_e0_min_n",
                                                                 "fpr_e0_max_n", "kappa_rel", "c0")}
                                           for a, c in row.items()} for name, row in v.items()}
                               for dk, v in lim["robustness"]["by_D"].items()},
                "withdrawn_zero_carry_rates": lim["withdrawn_zero_carry_rates"],
                "known_confusion": lim["known_confusion"]}
        return s
    return {"toy": "feedback", "criteria_version": res["criteria_version"], "pass": res["pass"],
            "criteria": res["criteria"],
            "ema_washes_out_rows_failing": [r for r in res["ema_washes_out_rows"] if not r["pass"]],
            "CRITICAL_GAIN_REPORTED_NOT_CRITERIA": res["critical_gain_reported"],
            "CRITICAL_GAIN_DEAD_BAND_REPORTED_NOT_CRITERIA": res["critical_gain_dead_band_reported"],
            "WHICH_TABLE_APPLIES_TO_FEEDBACKTAP": DEAD_BAND_APPLIES}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("memory", "feedback", "tiny"):
        p = sub.add_parser(c)
        p.add_argument("--name", default=f"toy_{c}")
        p.add_argument("--out-dir", default=str(SMOKE))
        if c == "memory":
            p.add_argument("--n-conv", type=int, default=MEM_DEFAULTS["n_conv"])
            p.add_argument("--no-big", action="store_true")
            p.add_argument("--no-limits", action="store_true")
            g = p.add_mutually_exclusive_group()
            g.add_argument("--seeds", default=None,
                           help="seeds as 'A-B' or 'a,b,c', split in order into consecutive sets of 3 (the last set "
                                "may be shorter); default 0-14")
            g.add_argument("--seed-sets", default=None, help="explicit seed sets, e.g. '0,1,2;3,4,5'")
    args = ap.parse_args(argv)
    if args.cmd == "tiny":
        return tiny_main(args)
    path = _out_path(args.out_dir, args.name)
    if args.cmd == "memory":
        cfg = {"n_conv": args.n_conv}
        sets = parse_seed_sets(args.seeds, args.seed_sets)
        if sets is not None:
            cfg["seed_sets"] = sets
            cfg["lim_seeds"] = tuple(sorted({s for st in sets for s in st}))
        res = memory_toy(cfg, big=not args.no_big, limits=not args.no_limits)
    else:
        res = feedback_toy()
    path.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(_summary(res), indent=1, default=str), flush=True)
    print(f"[guard] wrote {path}", flush=True)
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
