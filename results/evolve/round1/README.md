# Round 1: diagnostics on the horizon loop, and candidate W1

2 Nov 2026 (branch `feat/round1-side-memory`). Source: `research/NOTEBOOK.md`, "Round 1: diagnostics on the horizon loop, and candidate W1", and the "Round-1 shortlist" entry; register rows P7–P12.

**Question.** Round 0 found that the O(T) hippocampal loop on a frozen Qwen3 scored exactly the answer-format floor, and blamed the kernel's short reach (D2). Round 1 asked two things. First, with a long "horizon" kernel, what does the loop actually carry across a 500-token gap, digit by digit, and does it use the query? Second, does a fixed-size delta-rule side memory with successor-bound keys (W1, round-0 direction 1 combined with shortlist wins 1 and 2) recall the whole code? DEC1 (approved with the round-1 plan) requires a fixed-size state on the pretrained track, so the O(T) loop is kept only as a reference arm.

## Architecture

- **W1** (origin of the `w1-side-memory` line): [`architecture/w1-side-memory.html`](architecture/w1-side-memory.html) ([`.svg`](architecture/w1-side-memory.svg)). The clock (`TimeChannel`) followed by a Gated DeltaNet store at the tap. Each value vₜ is written under the previous position's address aₜ₋₁ and read with aₜ. The read is injected at the same block through CA1 control (error-only, ‖inj‖ = g‖h‖ with g ≤ 0.9σ(gain), saturating). Open loop. Code: `experiments/evolve/w1_gdn.py` (`W1Side`, `GDNLoop`) over `limbic_llm/gated_delta.py`. Tests: `tests/test_evolve_w1.py` (E1 causality with bf16-rounded input, E2, E3, successor retrieval on CPU at cosine 0.57 dense / 0.85 DG).
  - Dense addresses: 8 heads × 64 × 64 state, 4,282,451 trainable parameters.
  - DG addresses: k-WTA, top 5% of a 4× wider key; 4 heads × 64 × 256; 3,742,795 parameters.
- **Horizon loop** (reference arm): [`architecture/horizon-loop.html`](architecture/horizon-loop.html) ([`.svg`](architecture/horizon-loop.svg)). The O(T) `HippocampalLoop` (`limbic_llm/temporal_loop.py`) via `SideChannels` in `experiments/pretrained_loop.py`. Kernel `exp`, ρ 0.95, τ 32 (weight about 0.47 at 500 tokens), CA2 contrast and CA1 control on, DG keys off, open loop. 4,380,675 parameters.

All runs go through `experiments/evolve/run.py`, which wraps `pretrained_loop.main` unchanged and adds per-digit scores and a `.pt` checkpoint of the side channels.

## Setup (from the JSONs' `args` and `model`)

| | Needle runs | LM run |
|---|---|---|
| Base model | Qwen3-1.7B-Base (28 blocks); one run on Qwen3.5-2B-Base (24 blocks, 18 Gated DeltaNet) | Qwen3-1.7B-Base |
| Dtype | bf16 base, float32 side channels | same |
| Windowing | `block`, window 64, every layer (`window_layers all`) | window 256 |
| Tap | default middle block: 14 (Qwen3), 12 (Qwen3.5) | 14 |
| Task | needle, fixed layout, 1 or 2 pairs; gap 501–502 (1 pair) / 490–502 (2 pairs) | WikiText-103 |
| Seq len / batch / steps / lr | 512 / 8 / 3,000 (6,000 for Qwen3.5) / 1e-3 | 1,024 / 4 / 1,000 / 1e-3 |
| Seeds / eval | seed 0 only; 128 evaluation sequences | seed 0 |

## Runs

Digits 1–4 are per-digit loss (chance ln 10 = 2.30). Windowed control is exact 0.000 in every needle file; full attention is exact 1.000 (loss 0.011 with one pair on Qwen3, 0.025 with two, 0.034 on Qwen3.5).

| File | Side channel | Pairs | Exact | Loss | Digits 1–4 loss | Digit 1 acc | Register |
|---|---|---|---|---|---|---|---|
| `g1_qwen3_horizon_perpos` | horizon loop | 1 | 0.000 | 1.381 | 0.001, 2.30, 2.30, 2.30 | 1.000 | P7 |
| `g1_qwen3_horizon_pairs2` | horizon loop | 2 | 0.000 | 1.809 | 2.17, 2.29, 2.28, 2.30 | 0.234 | P8 (arm g5h) |
| `g1_qwen35_allwin_horizon_6k` | horizon loop, Qwen3.5, 24/24 windowed, 6,000 steps | 1 | 1.000 | 0.001 | 0.002, 0.001, 0.001, 0.001 | 1.000 | P9 |
| `g1_w1_tied` | W1 dense | 1 | 1.000 | 0.0001 | 0.000 × 4 | 1.000 | P10 |
| `g1_w1_dg` | W1 DG | 1 | 1.000 | 0.0001 | 0.000 × 4 | 1.000 | P10 |
| `g1_w1_tied_pairs2` | W1 dense | 2 | 0.547 | 0.186 | 0.74, 0.05, 0.11, 0.03 | 0.570 | P11 |
| `g1_w1_dg_pairs2` | W1 DG | 2 | 0.430 | 0.231 | 0.76, 0.11, 0.15, 0.14 | 0.508 | P11 |

LM: `g1_qwen3_lm_horizon`, perplexity 11.53 with the horizon kernel (windowed 14.62, full 9.01; default kernel 12.01 in `results/pretrained/pretrained_qwen3_lm.json`): 49% of the loss gap against 41% (P12).

Further per-run detail (gain, injection ratio, training-curve milestones) is in `results/README.md`, section `evolve/round1/`.

## Results and conclusions

- **P7, Supported.** The horizon loop recovers the first digit and nothing after it (digit 1 loss 0.001, digits 2–4 at chance).
- **P8, Refuted (query-independent).** With two stored pairs the horizon loop's digit 1 goes back to near chance (loss 2.17, accuracy 0.23). Its one-pair recall did not use the query.
- **P9, Supported (one pair only).** On Qwen3.5 with every layer windowed, the loop alone reaches exact recall at 6,000 steps, breaking near step 2,400. RV2.X2: one pair is passkey retrieval, so this carries one digit string rather than binding. The two-pair Qwen3.5 run (W1f) is still Ready in the register.
- **P10, Supported (one pair).** W1 gives exact recall on Qwen3 with every layer windowed, dense or DG; DG learns faster (loss 0.008 by step 600 against solved by step 1,200 for dense) with 12.6% fewer parameters.
- **P11, Partly.** With two pairs W1 retrieves the chain (digits 2–4 at 0.94–0.99) but digit 1 is a coin flip (loss ≈ ln 2). The address at the space after "is" encodes the current token, which is the same in both facts. RV2.F1 later named this the start-selection (missing-key) problem of Samsonovich & Ascoli.
- **P12, Supported, weakly.** The horizon kernel helps language modelling a little; still confounded by domain adaptation (O4).
- **Fitness status for W1:** reach passed with one pair and partial with two; stability and recency not measured (W1c, done in round 5); E1–E3 pass by test; E6 (held-out gaps) not run (round 6).

## Corrections

- `g1_w1_tied_pairs2` loss was first written as 0.187; the JSON gives 0.18648 (bracketed correction in the notebook).
- B16 (round 3): W1 was described as modelling CA3. It has CA3's one-shot heteroassociative storage rule but no recurrence, no sparse activity gating and no high gain.
- RV2.X2 (review RV2, after round 2): one-pair needle results (P9, P10) are passkey retrieval.
- Round 4 showed that the fixed layout used here (facts right after BOS, in order) admits positional shortcuts; this affects later 2-pair readings (P18), not the conclusions above.
- Provenance (`results/README.md`): every file here ran after the bf16 fix (commit `3c90bde`); `args.dtype` records the base model's dtype (bf16), not the side channels' (float32). The `g1_w1_*` JSONs record default loop arguments (`kernel osc`, `rho 0.7`, `tau 16`) that W1 ignores; the real configuration is the top-level `candidate` key, and the `.log` files do not name the candidate. Paths inside the JSONs and logs use the old folder name `results/evolve/gen01/`.
- Superseded by files here: `results/pretrained/pretrained_qwen35_needle_allwin_horizon` (undertrained; superseded by `g1_qwen35_allwin_horizon_6k`); `results/pretrained/pretrained_qwen3_needle_horizon` is reproduced exactly by `g1_qwen3_horizon_perpos`.

## Files

- `g1_*.json` with matching `.log`: one per run. The `g1_` prefix means round 1 (the folder was `gen01/`), not round-0 arm g1.
- `architecture/`: the two architecture pages above.
- The eight `.pt` checkpoints (about 134 MB) are git-ignored and exist only on geof. Round 3's probe reads `g1_w1_tied_pairs2.pt`.
- No standalone round summary exists elsewhere in the repo; `research/side_memory_summary.md` covers the whole side-memory track and is not copied here.
