# Winning patterns in rounds 1–14, and the comparisons still missing

*Review, 17 Nov 2026. Read-only: no runs, no code changes. Sources: `RESULTS.md` §1–4.9, `research/REGISTER.md` (IDs cited throughout), `research/NOTEBOOK.md` (rounds 12–14), `results/README.md`, the reviews RV2, RV4–RV7 and `reviews/2026-11-12_hippocampus_models/`, and the result files in `results/synthetic/`. Round 15 (W22) had only smoke files when this was written, so no round-15 score is used.*

## Summary

1. **Three mechanisms have held up across several rounds:** successor binding (file a value under the previous token's address), discrete stored entries instead of running averages, and delivery of content through a reader (an aligned replay, or the model's own attention).
2. **None of them has been shown to beat a simple alternative on a task Daniel now accepts.** Every positive result is on retrieval of an inserted fact, or on a 0.1M-parameter toy with one stored event, where any exact store wins.
3. **Two headline wins were later explained away:** the loop's language-modelling gain was adaptation (P99), and the §1 "all models reach 0.49" plateau was an elimination trick (RV2.X1).
4. **Two of Daniel's three examples are weaker than `RESULTS.md` says.** The result files show the loop alone answers "when" (0.85–0.99 without the clock), and "GDN beats Titans" is confounded with successor binding (RV2.X4).
5. **The tests that matter most are controls, not new mechanisms:** a parameter-matched module with no memory, another document's memory, LoRA at equal parameters, and more than one seed, scored on language-modelling loss on natural text and on the round-15 benchmarks.

Terms used below. *Windowed*: the frozen model's attention is cut to a short window, so the side memory is the only long-range path. *Memory-free adapter*: a trained module of the same size at the same place that sees only the current token. *Foreign store*: the memory built from a different document. *Elimination heuristic*: in the §1 task, remembering the set of studied values and striking each one as it is revealed scores 0.476 with no key→value binding.

## Part 1. Candidate wins

### 1.1 Daniel's three examples

**A. Subtractive inverted-copy feedback (§4.3; T6, T7, T9, T10, T15, T21).**
- *Claim.* Without the clamp, it is the only feedback form whose loop learned content: "what" 0.990 and 0.998 on two seeds, against 0.133 (no feedback) and 0.152 (divisive) (T9). On persistent echo it follows the op-amp law 1/(1+K) to three decimals (T6).
- *Strength.* Two seeds, 0.11M-parameter model, one task with one stored event. T6 and T7 are analytic properties of a linear delayed loop; the three "seeds" there are untrained and add no evidence (RV2 note on T6).
- *Compared against.* No feedback, divisive feedback, and the full design (clamp + divisive + projection + saturation), which scores 1.000 with echo 0.35.
- *What it did not do.* It does not bound the echo: 1.7–2.6× the input (T10, **Refuted**). It did not break primacy: older event named 0.54 and 0.38 on the two seeds (T15, **Mixed**). By Bode's integral it amplifies content near a 46-token period about 2.5× at K = 1 (RV2.K3). It is stable only below K = 1.68 (T7), and the trained gains were 0.31–0.33, where it removes about a quarter of sustained echo (T21).
- *Open confounds.* Why it makes the unclamped loop trainable is not known; it may be an optimisation effect, not a memory effect. It was the slowest design to learn (crosses 0.5 at step 2,000 and 1,000; T2). It was never compared with the clamp alone, never run on a frozen LLM, and never run on a task with more than one event.
- *Verdict.* **Promising as a training aid, untested against the right baseline; refuted as a stabiliser.** The full design already gets 1.000 with a bounded echo, so the feedback has to earn its place by doing something the clamp cannot.

**B. Memory loop + time channel (§4.1; T1, T18).**
- *Claim.* The loop carries content and the clock carries elapsed time: "what" 1.000, "when" 0.922 at 3,000 steps (T1).
- *Strength.* One seed per configuration, 0.11M parameters. The 1,500-step run of the combined model failed "what" (0.102) and passed only with a longer schedule (T18).
- *What the files show.* `results/synthetic/temporal_loop_all.json`: the loop **without** the clock scores "when" 0.852 (open), and the closed loops without the clock score 0.963–0.990 (`config.time: false`). The clock alone scores 0.883 and loop + clock 0.885–0.922. The prior is 0.333. So the loop answers "when" as well as or better than the clock, probably because the kernel's decay encodes elapsed time. `RESULTS.md` §4.1 ("each alone leaves the other answer at baseline") is true only in one direction.
- *Later evidence on the clock.* On the CPU suite W1i did not learn "what" without the clock (0.15, P28), so it may help optimisation. On Qwen3, removing the TimeChannel from the slot memory was a tie on one seed and −0.22 on the other (P73). With an empty store the clock still perturbs the hidden state (P89).
- *Open confounds.* The toy model has no position embedding at all, and the clock was never compared with one. One event per sequence: any store that keeps one item wins "what".
- *Verdict.* **Content: robust on the toy, but a task any store wins. Clock: explained away as the carrier of "when" on this task; untested against a position embedding.**

**C. `titans_gdn` and `titans_gdn_dg` against plain Titans (§3; M5, M6, M7).**
- *Claim.* Recall 1.000 (`titans_gdn`) and 0.989 (`titans_gdn_dg`) against 0.483 (`titans_mac`); DG keys are faster early (0.905 against 0.680 at step 500).
- *Strength.* One seed. Parameter count does not explain it: 198k (`titans_gdn`), 257k (`_dg`), 238k (`titans_mac`).
- *Corrections since.* The 0.483 is the elimination heuristic (0.476), so plain Titans never bound at all (RV2.X1; M1 **Open**). `titans_gdn` hard-wires a previous-token address by tying the query and key projections, while the Titans module keeps them separate and is a chunk-level variant, so the comparison mixes two changes (RV2.X4; M6 **Open**). Standard GDN was handicapped by short convolutions that start as the identity (B12, still open), so "GDN runs out of capacity" is **Refuted** (M4). Recall of 1.00 below a load of d_k is the expected linear-memory result (M5 note).
- *DG keys.* The speed advantage is one seed and one checkpoint. Later: twice as fast on Qwen3, one seed (P10); DG chain keys did not learn selection (P27); the sparse dentate key is not a usable address on an exact store, top-1 0.07–0.09 (P102). The literature review assigns the dentate code to writing into a superposed store, not to cue matching.
- *Verdict.* **The real finding is successor binding, not GDN over Titans.** "Delta rule beats deep memory" and "DG beats dense" are both untested against the right baseline (L1, Planned).

### 1.2 Other candidate wins

| # | Claim (IDs) | Evidence strength | Compared against | Open confounds | Verdict |
|---|---|---|---|---|---|
| 4 | **Successor binding on a frozen LLM.** W1 recalls all four digits where the loop recalls one: exact 1.00 against 0.00 (P10, P7). With 2 pairs it carries digits 2–4 at 0.94–0.99 (P11) | One seed each; Qwen3-1.7B, every layer windowed, so an adapter cannot explain it. Reconfirmed in rounds 2–3 (P14: what matters is the one-token shift) and inside the slot memory's offset read (P69: no alignment −0.82) | Same-position loop; gdn mode with identity or random start (chance) | One pair is passkey retrieval (RV2.X2, P8); it does not select among facts (P11, P13). Inserted-fact task only | **Robust as a mechanism**; value outside retrieval untested |
| 5 | **Episodic slots with an offset-aligned read (W1s arm I1).** Mean exact 0.93–0.96 over an 18-cell grid (512–2,048 tokens, 1–5 codes, natural and random filler) on learned seeds (P51, P54) | 5 seeds in round 10, 5 more runs in round 11 (P81). Controls clean: windowed 0.00, empty and shuffled stores. Superposed store −0.53, no alignment −0.82 (P69). Paraphrased queries 0.80–0.86 (P76) | Superposed delta-rule stores (rounds 1–9: 1–3 of 5 seeds), full attention, windowed | About 1 run in 5 fails, and which is luck (P81). Held-out names 0.58–0.74: the key is a 20-way classifier (P55, RV4.E2). The state equals about 31 tokens of KV cache, and no equal-byte baseline was run (RV4.E5, W16 Planned). 13-bit values (RV4.E11). Its perplexity gain (11.5 at tap 7, P88) has no memory-free control. The task is now ruled out as a test (DEC21) | **Strongest synthetic result; promising but untested against the right baseline** |
| 6 | **Event-gated goal field (W1i).** Selects the queried code by content: digit 1 0.99 / 0.99 / 1.00 by rank (P21); holds to 4× length and 1–5 codes (P30, P31) | Up to 5 seeds per recipe | W1, W1g (a positional shortcut, P18) | Learns on 1 of 5 seeds (P36), 3 of 5 with a curriculum (P40); fails on natural filler unless trained on it (P32, P33) | **Capable, not reliably learnable; superseded by I1** |
| 7 | **Fitted 64-d alignment code (C5r).** 19× less state at no loss; updates +0.085 (P86) | 3 seeds against current-code I1 | I1 at 2,048-d; the same code learned from scratch (fails, P74) | 13-bit values (RV4.E11); retrieval task only | **Robust within the task** |
| 8 | **Point write gate.** Beats hysteresis and Schmitt gates by 0.25–0.85 on the grid (P84) | 3 seeds, two calibrations | Latch gates | Retrieval task only | **Robust within the task** |
| 9 | **Teacher target for the gate (A15).** Better or tied on every group on two seeds (P70) | 2 seeds, against round-10 references | I1, one code version older | Against I1 retrained under the same code it is a tie (P85) | **Explained away** (code effect and run-to-run noise, P81) |
| 10 | **Pair curriculum.** 3 of 5 seeds against 1 of 5 (P40 against P36) | 5 seeds | Same recipe without it | 3/5 has a 95% interval of 0.15–0.95 (RV4.E4); three other schedules changed which seeds learned, not how many (P46–P48) | **Not established** |
| 11 | **Tap at block 7.** Recall 0.92 / 0.96 and the best perplexity (P87, P88) | 2 seeds; recall is bimodal over depth | Taps 1–27; the O(T) loop at the same tap | The perplexity gain is unbaselined (see 12) | **Promising** (placement only) |
| 12 | **Loop improves windowed perplexity.** 14.6 → 12.0 on Qwen3, 16.3 → 11.2 on the hybrid (P5, P12) | 1 seed, then 2 seeds in P99 | Windowed and full attention only | A matched memory-free adapter closes more of the gap: −1.9 and −7.3 points for the loop (P99) | **Explained away: adaptation, not memory** |
| 13 | **Side channels restore recall on the hybrid at tap 12** (P2) | 1 seed | Tap 22; windowed | Windowed baseline is below the format floor; the kernel is zero at the gap (RV2.X3). One pair. P94 shows the windowed hybrid is in a broken state that small changes repair | **Unresolved; probably repair** (L2, L4, C4 Planned) |
| 14 | **Branch rebalancing on the windowed hybrid.** Attention × 0.75: −0.26 nats, 48% of the gap (P94) | 1 run, 64 sequences, window 256 | Unmodified windowed hybrid | Hurts under full attention and with the GDN state reset; repairs a condition we imposed | **Real, but a repair, not a memory result** |
| 15 | **Read-back through attention with ordinal positions.** Beyond the window 0.08 → 0.94 with an oracle selector; true positions 0.26; foreign entries 0.00 (P100) | 1 run, 50 items per cell, RecurrentGemma | Native model, foreign store, true and no positions | The oracle reads every statement and ignores the question (RV5.1). Pooled with updates the gain is 0.10 → 0.70. Read-back costs 10 points inside the window. On updates, ordinal gives the stale value 36% of the time against 6% for true positions | **Read path promising; nothing shown about selection** |
| 16 | **Ordinal time code.** Generalises over length in a toy: 0.99 at 4× against 0.42 for rotary (P66, 10 seeds); see also 15 | 10 toy seeds; 1 read-back run | Rotary, concatenated, linear penalty | On Qwen3 the ordinal rank adds nothing beyond "no age penalty" and costs updates −0.24 (P73, P82) | **Mixed** |
| 17 | **CA1 comparator as a "this recall is right" signal.** AUC 0.84 / 0.74 (P102) | 1 run, 200 held-out items | — | Under a fixed selector the retriever's own score margin does better: 0.84 against 0.60 (P103) | **Explained away by a one-line stand-in** |
| 18 | **The model's own recurrent gate as an event detector.** RG-LRU gate AUC 0.97 against novelty 0.86–0.92; latest event correct 0.47 against 0.13–0.21 (P103) | 1 run, 50 dev items, thresholds fitted on the same items | Our novelty, surprisal and rarity signals | No task gain: context binding 0.62 against 0.64 and 0.58 for stand-ins. Scene sentences are inserted text (insertion confound, P102) | **Promising signal, no outcome yet** |
| 19 | **Replay with sleep removes forgetting.** Backward transfer −0.73 → 0.00 (M3) | 1 seed | Naive sequential training | The buffer holds nearly every prior fact; no uniform-replay or sleep-only arm (RV2.X5) | **Promising but untested against the right baseline** (O1 Planned) |
| 20 | **Contrast against the prior, and DG write keys, favour the newer event.** Older named 0.63 → 0.18; newer 0.68 (T12, T13) | 1 seed per arm, zero-shot probe | Full design without each | Treated as Open until replicated (RV2; O2 Ready) | **Unreplicated** |
| 21 | **Clamp + CA1 control bounds the echo.** 0.29–0.35× the input, peak ≤ 0.53 (T3) | 2 seeds; reproduced for W1i and I1 on the CPU suite (P28, P69) | Undamped, damped, uncontrolled loops | The bound holds by construction | **Robust, by construction** |

**Not a win of the architecture, but relevant to round 15:** cutting the hybrid's thinking at 256 tokens takes GSM8K from 0.18 to 0.835 (P97, P98). No training-free controller beat that fixed cut (P98, P101).

## Part 2. Patterns across rounds

### Confirmed (held in more than one round or setting)

| Pattern | Evidence | Limit |
|---|---|---|
| **Successor binding carries sequences.** A value filed under the previous position's address | Toy: 1.00 to 32 pairs (M5). Qwen3: one digit → four (P7, P10). Any start that includes the one-token shift works (P14). The slot memory's offset read is the same idea (P69) | It retrieves the chain, not the start: choosing among facts needs a separate key (P11, P13, RV2.F1) |
| **Discrete entries carry items; running averages carry context.** | Superposed stores learn selection on 1–3 of 5 seeds, slots on 3–4 of 5 (P36–P48 against P54, P81). I1 with a superposed store −0.53 (P69). The hybrid's GDN state costs 0.32 nats when zeroed but holds no retrievable digits (P90). Slow averages only hedge (P93) | All on inserted facts |
| **Content needs a reader.** | Residual addition of the model's own state helps nothing under full attention, about 700 arms (P91, P92, P95, P96). Aligned replay and attention read-back deliver content (P51, P100) | Reinstatement into attention failed with a learned gate (P53, P57) |
| **Controls decide the reading.** | The loop's perplexity gain vanished against a memory-free adapter (P99). The §1 plateau was elimination (RV2.X1). The 2-pair "win" of W1g was a positional shortcut (P18). The first update result was an item artefact (RV6.3) | — |
| **Training reliability is a property of the recipe, not the seed.** | Selection arrives in a sudden late drop (T2, P25). About 1 run in 5 of I1 fails, and a different seed fails after a code change (P81). Stage-A "gains" were rescues of a failed reference (P68, P85) | Means over 2 seeds are not evidence; a 3-of-5 count cannot separate recipes (RV4.E4) |
| **Text rules beat hidden-state parts on text-defined tasks.** | Round 13: `bge-small` 0.89 against the circuit's 0.32–0.47 (P102). Round 14: wording rule 0.90 against supersede-at-write 0.58; capitalised-name rule 0.62 against novelty gate 0.24; retriever margin 0.84 against comparator 0.60 (P103) | Dev-fit, n = 50, one model. The literature expects this for single-fact cued recall |
| **Clamp-based stability.** | Echo bounded in every candidate that injects through the CA1 clamp (T3, P28, P69) | By construction; it says nothing about usefulness |
| **Compression works by rule or from a fitted start, not learned from scratch.** | Fitted 64-d code ties (P86); 12-token windows near neutral (P74); learned code and learned keep-scorer fail (P74) | 13-bit values |

### Partly confirmed

- **Event-gated writes.** Necessary for the superposed goal field (P21; dense writes overwrite it, P20, P32). But the learned detector is tied to its training filler (P32), a write budget collapses it (P35), and prediction-error novelty is the wrong trigger for templated facts (P39, P42, P43). The simplest point gate won (P84).
- **Ordinal against rotary time.** Ordinal wins on length in the toy and in oracle read-back (P66, P100). On Qwen3 it adds nothing beyond removing the age penalty (P82). Every recency form trades length against updates (P60, P73).
- **The model's own recurrent gate as an event detector.** Better AUC than our signals (P103), and the hybrid's write gate tracks surprisal (r 0.2–0.35, P90). No task gain yet.
- **Loop and clock do separate jobs.** One-sided on the toy (Part 1, B); seed-dependent on Qwen3 (P73).

### Anti-patterns (failed every time)

1. **Re-injecting the model's own state as a residual** (gist, slow average, lagged, multi-site): no gain under full attention; drives repetition (P91–P96).
2. **Prediction-error novelty as the write trigger** for stated facts: anti-selective at initialisation and cannot bootstrap (P39, P41–P43); loses to a capital-letter rule on natural text (P103).
3. **Sparse dentate codes as a retrieval address:** P27, P102, P103 (separation code 0.20). Their one early advantage is learning speed at one seed (M7, P10).
4. **Stacking mechanisms.** `titans_hippo` 0.17 (M2); combination C 0 of 2 seeds (P50); A8 −0.08 to −0.18 (P74); novelty + curriculum worse than curriculum (P41).
5. **Gates that normalise to their input** (causal centring, hysteresis, Schmitt): adapt to the filler and drop facts (P50, P84).
6. **Learned parts started from zero or from scratch:** sparse-start detector (P38), learned compression (P74), 2,000-name pool (P75).
7. **Settling or recurrence over an ungated store** (P20), and **more context in the write address** (P13, P16).
8. **Reading a win from one pair, one seed or a fixed layout** (P8, P18, P25, P68).
9. **Full attention as the ceiling for updates:** the base model itself prefers the old value (P56, P61).

## Part 3. Tests not run that should be

Ordered by how much each would change a verdict above. "LM loss" means next-token loss on held-out natural text (WikiText-103 or longer documents), reported as the share of the windowed-to-full gap closed, with intervals, as in P99.

| # | Change under test | Comparator it never faced | Task and measure | Backlog row, status |
|---|---|---|---|---|
| 1 | Slot memory I1 (and its tap-7 placement) | Parameter-matched memory-free adapter; LoRA at equal parameters; foreign and zeroed store; ≥ 3 seeds | LM loss, windowed Qwen3, taps 7 and 21. P88 gave only I1 against the loop, and the loop's gain was adaptation (P99) | O4 (memory-ablated arm Planned); rule set by DEC16; L2 (Planned) |
| 2 | Slot memory I1 | Equal-byte baselines: a ~31-token learned-admission KV cache, retrieval as text, KV retrieval, a longer window | LM loss on long documents first; RULER multi-key and PI-LLM streams only as secondary | W16 (Planned); RV4.E5, RV4.R8 |
| 3 | Round 12–14 packaged models | Their unmodified bases (in round 15) **plus** a foreign-store or random-direction arm, run outside round 15 | MMLU, GSM8K, MATH-500, IFEval, HumanEval+, MBPP+, BFCL. Without the control arm a small gain cannot be told from a perturbation, and round 15 excludes controls by design (DEC21) | W22 (Running) covers the base comparison only; the control arm has no row |
| 4 | The same seven benchmarks | Run-to-run spread: 2–3 sampling seeds per generative benchmark, base and modified | As 3. The harness standard error covers items, not decoding or attachment noise | No row |
| 5 | Successor-tied GDN memory against Titans | The 2 × 2 factorial: tied or untied query–key × per-token or chunk update; random or shift start for the short convolutions (B12); ≥ 5 seeds; the binding-free ceiling and first-query accuracy reported | MQAR (the standard associative-recall benchmark) | L1 (Planned, High); RV2.X1, RV2.X4 |
| 6 | DG sparse keys against dense keys | Loads above d_k with overlapping keys; ≥ 5 seeds; steps-to-threshold as the measure, since speed is the only advantage seen | MQAR with similar keys | O9 (Planned; L3 folded in) |
| 7 | Time channel | A learned or sinusoidal position embedding at equal parameters; the loop alone; ≥ 3 seeds | What-when toy with the "when" bins held out by length; then elapsed-time questions in long documents | No row for the position baseline; W2 (waits) for the LLM version |
| 8 | Subtractive feedback | Clamp alone, each regulator alone and combined, ≥ 3 seeds; then two or more events per sequence | CPU stability suite: "what", echo, older/newer named | S3 (Ready), O2 (Ready) |
| 9 | Subtractive feedback as a filter | Predicted \|S(ω)\| of the delayed loop; a lead–lag compensated version | Echo and recall by event spacing | L7, S4 (Planned) |
| 10 | Hybrid tap-12 result (P2) and branch rebalancing (P94) | Memory-free adapter, LoRA and state-offset arms on the windowed hybrid; a window the model was built for; ≥ 2 seeds | LM loss with attention windowed and GDN intact; probes of the GDN state | L2, L4, C4 (Planned) |
| 11 | Attention read-back with ordinal positions | A selector that uses the question (`bge-small`, the model's best head) feeding the same read path; retrieval-as-text at the same token budget; the cost inside the window | Natural re-mentions in long documents (LM loss at the re-mention), then generation on FactConsolidation and BABILong qa2/qa3 | W20 steps 1–3 (on hold); RV5.1–RV5.4 (Open) |
| 12 | RG-LRU gate as the event signal for the context tag | The same gate on held-out items at n = 200, on both RecurrentGemma models; events drawn from the source text, not inserted | SORT (sequence order) and context binding on natural text | W21 stages B–C (not run) |
| 13 | Update handling (age penalty, supersede rules) | A "latest mention" rule and a content-only selector fixed at 50% by counterbalanced items; scoring against ground truth, not against full attention | PI-LLM design, FactConsolidation 6K, LongMemEval update turns | RV4.E7 (Open); DEC11 item 4; W21 T1 screen only (P103) |
| 14 | Replay with sleep | Uniform replay; sleep only; awake replay only; a buffer much smaller than the fact set; ≥ 3 seeds | Continual key→value tasks, then LoRA consolidation on a frozen model | O1, W3 (Planned) |
| 15 | Any surviving side module | A larger base model and production-size windows (1,024–4,096), all layers and partial | LM loss and the round-15 benchmarks | W15, W18 (Planned) |

**Order of work.** Tests 1, 3 and 4 use models and code that already exist and decide whether there is any effect outside retrieval. Tests 5–9 are CPU-only and settle Daniel's three examples. The rest wait on those.

**Record corrections these findings imply** (for the session that owns each file; nothing was edited here):
- `RESULTS.md` §4.1 and T1: the loop alone scores "when" 0.85–0.99 without the clock.
- `RESULTS.md` §3 still presents the GDN capacity limit and "delta rule beats deep memory" as findings; the register marks them Refuted (M4) and Open (M6).
