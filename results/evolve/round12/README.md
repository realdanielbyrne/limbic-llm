# Round 12: a training-free CA2 side channel, thinking control, and read-back on a windowed model

9–11 Nov 2026, GPU session on geof, branch `feat/round12-ca2-gdn`. Register P90–P101, DEC15, DEC16; NOTEBOOK "Round 12" (with a correction dated 11 Nov). Plan: `research/plans/round12_plan.md` (the re-plan of 10 Nov; the Stage-0 plan approved under DEC15 is not in the repo as a separate file).

**Question.** Can a side channel with nothing trained, one that adds the stream's own "gist" (a fast running average minus a slow one) back into the residual stream at one block, help a frozen model? The round focused on the Gated DeltaNet hybrid Qwen3.5-2B, with Qwen3-1.7B as the full-attention comparator (DEC15). After Stage 0 showed no benefit under full attention, Daniel re-planned (DEC16): cancel what cannot show a benefit, use windows only where they are native or cast correctly, allow training if reportable, measure task outcomes. Stage 1 then ran thinking baselines and stop rules on GSM8K, a "finish thinking" injection, an adjudication of the P5 loop, and attention read-back on RecurrentGemma, a model trained with a 2,048-token window.

## Architecture

Two mechanisms were tested, each with its own page (both are origin pages: this round introduced them).

- **CA2 side channel** (`architecture/ca2-side-channel.html`, `.svg`). At block L's output, h_t ← h_t + g_t‖h_t‖d̂_t, with d̂ the gist from a bank of two bias-corrected running averages (β 0.9 and 0.995). Arms: other directions (anti-gist, slow mean, self, random, foreign, window-gist; "think" and "conclude" directions from reasoning traces in Stage 1), fixed gain sweeps, an elapsed-token gain law (P101), static branch gains on the hybrid (P94), lagged cross-layer injection (P95) and multi-site dosing (P96). Zero parameters; float32 side computations. Code: `experiments/ca2/controller.py`, `bank.py`, `sources.py`, `regulators.py`, `ceiling.py`, `text.py`, `laggrid.py`, `multisite.py`, `gdn.py`, `hybrid_diag.py`, `finish.py`, `reason.py`, `think.py`, `stoprules.py`, `decode.py`.
- **Attention read-back** (`architecture/read-back.html`, `.svg`). An archive keeps the keys and values RecurrentGemma's local-attention layers evict; a selector (oracle, InfLLM-style, random, foreign) puts up to 512 of them back into every attention layer's 2,048 columns, under a time code (ordinal, true, none). Code: `experiments/ca2/readback.py`, `readback_screen.py`.

The P5 replica (P99) used the round-0 `HippocampalLoop` side channel through `experiments/pretrained_loop.py` with a parameter-matched memory-free adapter (`experiments/ca2/adapters.py`); it is a control on an earlier architecture, not drawn here.

Round 13's gated memory circuit (`../round13/architecture/gated-memory-circuit.html`) is a new architecture. It took over the read-back result as its read path, not the residual injection.

Stage 3 of this round (the alignment channel) was built separately in `experiments/guard/` by another session (DEC15). It is recorded as alignment round 2 (`results/alignment/round2/`); its job list, once at `round12/guard/jobs_guard.txt`, now lives at `results/alignment/round2/jobs_guard.txt`.

## Setup (from the JSONs' `args`)

| Experiment | Model(s) | Data | Main settings |
|---|---|---|---|
| Stage 0a, GDN diagnostics | Qwen3.5-2B-Base (24 blocks, attention at 3, 7, 11, 15, 19, 23), Qwen3-1.7B-Base | WikiText-103 test | 16–64 sequences per diagnostic, census 2,048 tokens |
| Stage 0b, gain ceiling | both Base models | WikiText-103 test, 64 × 1,024 tokens; generation 64 prompts × 512 new tokens, T 0.7 | sites 7/14/21 (Qwen3), 7/11/12/14/19 (hybrid); gains 0–2; steer from token 32; β 0.9 / 0.995 |
| Branch gains | Qwen3.5-2B-Base | 64 × 1,024 tokens | branch factors (1 + g), g ∈ {−1, −0.5, −0.25, 0.25, 0.5, 1, 2}; window 256 (block mode); conditions full / attention windowed / all windowed |
| Stage 0c, text check | both Base models | 256 × 1,024 tokens | site 14 (Qwen3), 12 (hybrid); window 64; gains 0.075 / 0.15 / 0.3 |
| Lag grid | Qwen3.5-2B-Base | 64 × 1,024 tokens | window 64; gain 0.05; sources lag 1/8/64, ema 16/256, slow-fast, beyond-window mean |
| Multi-site | both Base models | 64 × 1,024 tokens; 96 prompts × 3 seeds for generation | doses G/K and G/√K; gains 0.1–0.75 |
| Reasoning baselines, C1, C3 | Qwen3.5-2B, Qwen3-1.7B (chat) | GSM8K train, 400 problems (200 for C1/C3) | cap 4,096; T 0.6, top-p 0.95, top-k 20; probes every 128 tokens |
| C2 / C3-inject | Qwen3.5-2B (block 15, conclude), Qwen3-1.7B (block 17, think) | GSM8K | gains 0.05–0.3 (screen); g_max 0.3 / 0.2, elapsed-256 law |
| M1a (P5 replica) | Qwen3-1.7B-Base, Qwen3.5-2B-Base | WikiText-103 | window 256 block mode; 1,000 steps; 2 seeds per cell |
| M2 + M3a read-back | RecurrentGemma-2b, -2b-it | 8,192-token prompts, 4 statements, WikiText filler | sink 4, budget 512, block 128, 50 items beyond and 20 inside per task |

Every experiment is one run unless stated. Base dtype bfloat16; side computations float32.

## Runs

| File(s) | What | Key result | Register |
|---|---|---|---|
| `stage0/hybrid_diag.json` (+ `hybrid_diag_main.log`, `hybrid_diag_impulse.log`) | GDN census, attenuation, recurrent-only, state swap, signals, gate shift, impulse | zeroing the GDN state under a 64-token window: +0.32 nats [0.29, 0.36]; recurrent-only digit accuracy 0.09 (chance 0.10) | P90 |
| `stage0/ceiling_q3b.json`, `ceiling_q35b_s7_11_12.json`, `ceiling_q35b_s14_19.json` | gist gain sweep per site, teacher-forced and free generation | gist at gain 0.3: +0.047 / +0.076 / +0.107 (Qwen3, blocks 7/14/21), equal to random; collapse 0.05 / 0.30 / 0.70 at gains 0.3 / 0.5 / 0.75 (Qwen3 block 14) | P91 |
| `stage0/s0c_text_q3b.json`, `s0c_text_q35b.json` | gist against matched controls, three conditions | hybrid full +0.006 / +0.020 / +0.069; attention windowed +0.030 / +0.074 / +0.198; no arm improves loss under full attention | P92 |
| same files | anti-gist and slow mean | everything windowed, hybrid: slow mean −0.023 / −0.030, anti-gist −0.021 / −0.030 | P93 |
| `stage0/ceiling_q35b_branch.json` | branch-gain sweep | attention × 0.75: −0.260 [−0.279, −0.241] (48% of the gap), top-1 +3.6 points | P94 |
| `stage0/laggrid_screen_q35b.json` | lagged cross-layer injection screen | windowed, block 19 → 3: −0.038 [−0.042, −0.034]; full attention: 149 / 168 arms worse than none | P95 |
| `stage0/multisite_q3b.json`, `multisite_q35b.json` | split dose over sites | no repetition reduction at matched effect; 0 of 82 text arms lower loss; **hybrid file incomplete** (160 of 209 runs) | P96 |
| `stage0/reason_base_q3.json`, `reason_base_q35.json`; `stage1/c1_q3.json`, `c1_q35.json` | unsteered GSM8K; decoding grid | hybrid thinking 0.18 at 3,613 tokens, off 0.78; Qwen3 thinking 0.88, off 0.86; hybrid T 1.0 + presence penalty 1.5: 0.31 against 0.21 | P97 |
| `stage1/c0_q3.json`, `c0_q35.json`, `c3dev_q3.json`, `c3dev_q35.json` | offline stop rules; live stop controllers against the truncation frontier | best held-out rule −0.003 [−0.032, +0.023] (hybrid); oracle +0.234; cut at 256 tokens 0.835 at 883 tokens (hybrid) | P98 |
| `stage1/m1a_q3.json`, `m1a_q35.json` | P5 loop against a matched memory-free adapter | loop − adapter −1.9 [−3.1, −0.8] (Qwen3), −7.3 [−8.2, −6.5] (hybrid) closure points | P99 |
| `stage1/m2_readback_rg2b.json`, `m2_readback_rg2b_it.json` | attention read-back, 9 arms | pooled beyond the window, native → oracle-ordinal: 0.10 → 0.70 (base), 0.14 → 0.72 (-it); needle 0.08 → 0.94 / 0.10 → 0.80; true positions 0.26 / 0.36 | P100 |
| `stage1/c2dirs_*.json`, `c2screen_*.json`, `c3inj_*.json` | "finish thinking" directions, teacher-forced screen, generation | screen raises log p(end of thinking) by 2.0 / 3.4 nats at gains 0.2 / 0.3, selectivity about 1 (gate failed); hybrid dynamic 0.61, fixed at matched mean 0.645, random 0.205, negated 0.00, against the 256-token cut 0.835 | P101 |

The read-back page has the full arm table (both models, needle, update, stale rate, inside-window cells).

## Results and conclusions

- **Under full attention nothing helps**, on any tracked metric, across about 700 arms (P91 Supported, P92 Refuted for the gist, P95, P96 Refuted).
- **The gist hurts everywhere** and drives repetition; its negation and the slow mean help slightly only with everything windowed (P93, Supported for anti-gist, small).
- **The hybrid's GDN state carries context, not items** (P90, Supported, one run).
- **Rebalancing branches repairs the windowed hybrid**, the largest effect of the round, but it repairs a condition we imposed (P94, Supported).
- **The hybrid's thinking rarely ends**, and no training-free stop rule beats a fixed thinking budget (P97, P98, Supported). A "finish thinking" injection is a real lever but loses to the fixed cut (P101: Supported as a lever, refuted as a benefit).
- **The P5 loop's gain was adaptation, not memory** (P99, Supported, 2 seeds per cell). From here, trained side modules need a parameter-matched memory-free adapter and another document's memory as controls (DEC16).
- **Read-back through attention works with no training when an oracle selects**, and ordinal positions work where true rotary distance does not (P100, Supported for the read path; narrowed by RV5).

The notebook's reading: re-adding a model's own state gives it no new information; content needs a reader (attention read-back delivers it, residual addition does not); running averages and the GDN state carry context, only stored entries carried items.

## Corrections

- **RV5 (11 Nov 2026), notebook correction of the same date:** P100's oracle reads back every statement and never uses the question, so the result does not show that selection is hard (RV5.1); the InfLLM-style arm is at chance through faults in our implementation (RV5.2); the answer prefix makes the items close to a copy task (RV5.3). The 0.08 → 0.94 figure is the needle cell on the base model; pooled it is 0.10 → 0.70 (base) and 0.14 → 0.72 (-it). The update cell on the base model (0.46) missed its 0.5 gate, and the inside-window check failed (native 0.95 needle, 0.65 update, against 0.9; read-back cost 10 points on inside-window needle items on the base model). The notebook's point 5, "selection is the open problem", is not established.
- **`reason.py` bug:** the `trunc@B` arms were rejected by `resolve()`, so `reason_base_*.json` hold only the `none` and `nothink` arms; `think.py` supersedes them (P97).
- **Slimmed files (12 Nov 2026):** `stage0/ceiling_*.json`, `laggrid_screen_q35b.json`, `multisite_*.json`, `s0c_text_*.json` and `stage1/c2screen_*.json` are slimmed copies; their `_archive` key gives the full file's path and hash on geof (`results/README.md`).
- **DEC21 (15 Nov 2026):** retrieval of an inserted fact is no longer a test of the architecture, which bears on how P100 can be read.
- None of the round's runs predate the bf16 fix; no B-row names a round-12 file.

## Files

- `stage0/`: Stage-0 JSONs and logs (P90–P97).
- `stage1/`: Stage-1 JSONs and logs (P97–P101). `c2dirs_*.json` record the directions' statistics; the direction tensors themselves are under `~/limbic-data/ca2_dirs/` on geof.
- `queue_gpu0/`, `queue_gpu0b/`, `queue_gpu1/` (Stage 0) and `queue_s1*_gpu*/` (Stage 1): the queue state files and the logs as written by the queue, including runs that failed on GPU memory (`*_oom*.log`) and were rerun at smaller batches.
- `cancelled/`: the queue entries dropped at the re-plan (DEC16): the gist reasoning check on both models, the Qwen3 lag-grid screen and the hybrid lag-grid confirmation.
- `architecture/`: `ca2-side-channel.html` / `.svg` and `read-back.html` / `.svg`.
- Raw per-token traces, generated text and direction files are outside the repo under `~/limbic-data/` (`ca2_traces/`, `ca2_dirs/`, `m1a/`). No `.pt` file is committed.

Not determined from the records: the original Stage-0 plan approved under DEC15. The code cites its design notes (`design_protocol.md`, `gdn_design.md`), but neither is in the repo; only the re-plan of 10 Nov is. The `queue_gpu0*/s0c_reason_q3*.log` files show the gist reasoning check started before it was cancelled; no result file exists for it.
