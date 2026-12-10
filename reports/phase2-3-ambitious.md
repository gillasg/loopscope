# LoopScope Phases 2–3 — differential neurons, causal steering, self-healing, halting, and the Loop-3 collapse

**Date:** 2026-12-10 · **Model:** `Nanbeige/Nanbeige4.3-3B` (22 physical layers × 2 loops = 44 visits, BF16, frozen)
**GPU:** Colab `mac_pro` L4 only via MacBook (`loopscope-p23`); **CU:** 386.50 → 385.21 (**Δ 1.29 CU**); teardown Active assignments **0 verified twice, no sessions left**
**Artifacts:** `reports/phase23-metrics.json` (full numbers incl. follow-ups), `reports/loopscope-frames-p23.json` (24 prompts × 44 visits top-5 + top-12 differential-neuron activations, 0.64 MB)
**Runner:** `scripts/run_phase23_colab.py` (stages: introspect/capture/neuron stats/regen/steering/healing/loop3 cures + followup{,2,3}); assembler `scripts/assemble_phase23.py`. Raw JSONs in `reports/_raw_p23/` (gitignored). Synthetic tests 10/10 locally and in-VM.

## TL;DR

- **No single (or simultaneous top-8) differential MLP neuron is causally load-bearing.** Loop-differential statistics are strong on paper (paired Cohen dz up to 15.6; flip-subgroup z up to 4.0 over 236,544 neurons), yet suppressing/amplifying the top-12 candidates in Loop 2 or Loop 1 flips the first-token answer on 0–3 of 100 prompts, never flips an answer back to the Loop-1 boundary answer (0.000 for every condition), and leaves generation contains unchanged (0.673 on the 52-prompt flip+stable-wrong subset for all 8 generation conditions). Random same-layer controls behave the same (mean changed-rate 0.7%). Steering hooks verified active: mean |Δcorrect-prob| ≈ 0.005, max 0.06 — the null is an effect-size null, not a wiring failure.
- **One causal Loop-1 steering win, in a narrow window:** adding β·(mean Loop2−Loop1 delta) at **layer 19 only during Loop 1**, β = 0.35–0.50, improves generation on hard arithmetic/logic prompts from **0.00 → 0.45 contains (9/20)** and on all arithmetic/logic from **0.70 → 0.79 (53/67)**. The same steering at all layers destroys generation even at β = 0.1 (100% of generations change to gibberish), and β ≥ 0.75 at layer 19 destroys it too. β was selected on the same prompt set (first-token), so this is an exploratory, in-sample-selected effect awaiting a held-out prompt set.
- **Confidence halting after Loop 1 has no free lunch.** Halting the 25% most confident prompts (native boundary confidence) keeps first-token accuracy ≈ stock (0.77) but drops generation contains 0.78 → 0.65 for a 12.7% wall saving; halting 50% costs 0.78 → 0.52. Reproduced Phase 1 timing: fixed Loop-1 generation saves **16.9%** wall (not 50%); a single forward is 40.4 ms (1 loop) vs 75.1 ms (2 loops), a 46% compute saving that generation overheads mostly eat.
- **Loop 2 heals incoherent Loop-1 perturbations but amplifies coherent ones.** A random-direction perturbation at layer 19 with norm = 1.0× the mean residual norm is healed to the correct first token on 72% of flip prompts (97% at 0.5×); the structured mean-delta direction at the same norm heals 0% (86% at 0.25×, collapsing between 0.25× and 0.5×). Suppressing any of 12 candidate Loop-2 neurons (or 4 random controls) on top of the random perturbation changes the healed rate by exactly 0.0 — no single healing-blocker neuron.
- **Loop-3 collapse is a direction/distribution failure, not a scale failure.** Entering Loop 3, residual norms explode (layer-0 output norm 214 vs 29 in Loop 2), same-layer Loop3 states sit at cosine 0.16 to their Loop-2 counterparts, and lens readability decays monotonically (visit 45 correct-prob 0.19 → visit 66: 0.003). Entry rescaling (0.1×–1.5×), per-layer RMS rescaling to Loop-2 RMS, and residual damping α ≥ 0.25 all fail (0% top-1). The calibration-selected "learned scalar gate" picks damping α = 0 — i.e. *don't run Loop 3's layers at all* (a no-op, with a double-norm side effect). The one non-trivial partial cure is **DiscoLoop from the Loop-2 exit**: adding the lm_head-projection of the Loop-2-exit distribution back into the Loop-3 entry at relative norm 1.0–1.5 rescues Loop-3 generation on the hard-24 to **0.42–0.46 contains vs 0.29 stock Loop-2 and 0.00 stock Loop-3**; Loop 4 is not rescued by anything.

## 1. Setup and methods

Same 100-prompt set, few-shot prefix, greedy manual re-forward decode, and scoring as Phase 1 (`prompts/prompts.json`). Model structure verified in-VM: `mlp.down_proj` is Linear(10752→3072) in every layer; neuron activations are its inputs (SiLU(gate)·up), captured last-position for all 44 visits (100×44×10752, VM only). Transformers pinned to 4.51.1 in the VM (Phase-1 finding: 5.24 produces NaNs).

**Subgroups** (first-token lens, recomputed identically to Phase 1): flip-to-correct (Loop-1 boundary wrong, final correct) **29**, stable-correct **48**, stable-wrong **23**, degrade **0**. Hard set (Phase-1 definition: visit-44 correct-prob < 0.5 or top-1 ≠ correct): **24** prompts (15 logic, 9 factual, 0 arithmetic). Hard math/logic for steering: arithmetic/logic prompts whose stock generation is wrong or whose final top-1 is wrong: **20** prompts.

**Neuron differential statistics** (per physical layer × neuron, paired per prompt): mean Loop2−Loop1 activation difference, Cohen dz; flip effect = mean diff on flip prompts − mean diff on stable-correct prompts, pooled-SD standardized (flip_z); Loop-2 correctness association (corr_z). Candidates = top-8 flip_z + top global-dz fill to 12.

**Steering.** Neuron steering scales one down_proj input column at **all positions** in the targeted visit only (suppress = ×0; amplify = ×2; sign-aware anti/pro mapping from the neuron's mean-diff sign). Controls: 2 random same-layer neurons per top-6 candidate (anti-Loop2), plus a simultaneous top-8 multi-neuron condition with matched-layer random control. Residual steering adds β·mean-delta (calibration-60 Loop2−Loop1 per-layer mean) during Loop 1 only. Healing (§5) perturbs layer 19 in Loop 1 only. DiscoLoop (§6) edits the norm output entering Loop 3.

**Splits.** Tuned-lens confidence: ridge fit on calibration 60 (first 20/category), halting curve evaluated on held-out 40. Loop-3 gate/DiscoLoop α selection: interleaved calibration half of the hard-24 (12 prompts, mean first-token correct-prob), generation eval on the held-out 12 (plus full-hard-24 generation for the final DiscoLoop check). Residual-steering deltas and healing norms: calibration 60.

## 2. Loop-differential neuron discovery — and a causal null

Top flip_z neurons (flip effect = extra Loop2−Loop1 rise on flip vs stable-correct prompts):

| Layer | Neuron | flip_z | Flip effect | Mean diff (L2−L1) | Mean act L1→L2 |
|---|---|---|---|---|---|
| 21 | 10517 | −4.02 | −14.11 | +6.83 | −2.23 → +4.60 |
| 0 | 5603 | −3.96 | −0.29 | +0.16 | −0.01 → +0.14 |
| 4 | 9662 | −3.96 | −0.08 | −0.01 | +0.03 → +0.02 |
| 10 | 3830 | −3.94 | −0.35 | +0.15 | +0.01 → +0.17 |
| 2 | 9501 | −3.92 | −0.15 | +0.10 | −0.01 → +0.10 |
| 0 | 1415 | +3.84 | +0.13 | −0.12 | +0.06 → −0.06 |
| 2 | 8542 | +3.83 | +0.23 | −0.18 | +0.09 → −0.09 |
| 1 | 1560 | −3.79 | −0.12 | +0.06 | +0.02 → +0.08 |

Top global paired-dz neurons are mostly "switch-off in Loop 2" units (Loop-2 mean ≈ 0): L1 n4804 dz=+15.6 (−0.77→+0.02), L2 n2171 dz=−14.1 (+0.98→−0.05), L0 n5777 dz=+13.3 (−1.00→+0.03), L1 n2858 dz=+13.0, L0 n288 dz=+11.6 (−1.77→+0.12). Top Loop-2 correctness-association neurons reach only corr_z ≈ 2.4 (L16 n5563, L15 n8638, L10 n6750).

**Multiple-comparison honesty:** with 236,544 neurons, a max |z| ≈ 4.0 is within chance expectation; only L21 n10517 combines a large z with a large absolute effect (−14.1 activation units of flip effect). These rankings are discovery statistics, not confirmed circuits.

**Causal tests (first-token, all 100 prompts; stock final-correct 0.77, boundary-correct 0.48):**

| Condition | Final-correct range (24 conds) | Flips to Loop-1 boundary answer | Changed-from-stock rate |
|---|---|---|---|
| Top-12 candidates, anti-Loop2 (suppress/exaggerate against differential) | 0.77–0.79 | 0.000 (all) | 0.00–0.02 |
| Top-12 candidates, pro-Loop1 (exaggerate Loop-2 pattern in Loop 1) | 0.77–0.79 | 0.000 (all) | 0.00–0.03 |
| Random same-layer controls (12, anti-Loop2) | 0.77–0.78 (mean 0.777) | 0.000 | mean 0.007 |
| Simultaneous top-8 anti-Loop2 | 0.77 (changed 0.00) | — | 0.00 |
| Simultaneous top-8 pro-Loop1 | 0.77 (changed 0.00) | — | 0.00 |
| Simultaneous matched-layer random anti-Loop2 | 0.78 (changed 0.01) | — | 0.01 |

Generation contains on flip+stable-wrong (n=52; stock 0.673): all 8 top-4-candidate conditions = **0.673**, changed-text rate 0–3.8%. Probability-level effects are nonzero (mean |Δcorrect-prob| ≈ 0.005 for candidates vs ≈ 0.001–0.004 random; max 0.065) but never cross the argmax. **Verdict: whatever Loop 2's re-thinking/verification work is, it is not carried by any individual differential MLP neuron, nor by the top-8 set jointly, at ×0/×2 strength.** Distributed or attention-mediated mechanisms remain open.

## 3. Causal Loop-1 steering (residual directions)

Steering vector per layer = mean over calibration-60 of (Loop-2 visit output − Loop-1 visit output). At layer 19 its norm is 51% of the mean residual norm there, so β = 0.35 adds an ~18%-of-residual-norm vector.

| Condition (Loop-1 only) | Hard math/logic gen contains (n=20) | All math/logic gen contains (n=67) | First-token math/logic |
|---|---|---|---|
| Stock | 0.00 | 0.70 | 0.78 |
| All-layers β=0.5 / 1.0 / 2.0 | 0.00 (100% gibberish) | — | — |
| All-layers β=0.1 / 0.25 (first-token) | 0.00 top-1 | — | 0.00 |
| Late layers 17–21 β=1.0 | 0.00 (gibberish) | — | — |
| Layer 0 β=1.0 | 0.00 (gibberish) | — | — |
| **Layer 19 β=0.35** | **0.45** | **0.79** | 0.88 |
| **Layer 19 β=0.5** | **0.40** | **0.76** | 0.82 |
| Layer 19 β=0.75 | — | — | 0.34 |
| Layer 19 β=1.0 | 0.00 | — | 0.00 |

Caveats: (1) the hard-math/logic subset is selected for stock *generation* failure, so its stock contains is 0 by construction — gains are measurable, losses are floored; the all-math/logic numbers (0.70 → 0.79) are the two-sided comparison. (2) β was chosen by first-token accuracy on the same 67 prompts later used for generation — in-sample selection; the effect needs a fresh prompt set to confirm. (3) The window is narrow and the failure mode on both sides is total degeneration, so this is a fragile probe, not a serving recipe. Mechanistically, it is consistent with Phase 1: layer 19 sits in the late-Loop-1 readable band (visits 19–21), and nudging that single visit toward its Loop-2 counterpart helps Loop 2 land.

## 4. Early-exit halting: accuracy vs latency, honestly

Policy: after Loop 1, halt iff confidence ≥ τ; halted prompts are generated Loop-1-only, others full 2-loop. Expected time uses per-prompt measured generation seconds.

| Confidence | Halt frac | Policy contains | Policy first-token | Wall saving vs full |
|---|---|---|---|---|
| Native boundary top-1 prob (all 100) | 0 | 0.78 | 0.77 | 0 |
| | 0.25 | 0.65 | 0.77 | 12.7% |
| | 0.50 | 0.52 | 0.75 | 20.9% |
| | 1.00 (fixed Loop-1) | 0.22 | 0.48 | 16.9% |
| Tuned-lens visit-22 top-1 prob (test 40) | 0 | 0.80 | — | 0 |
| | 0.25 | 0.65 | — | 8.6% |
| | 0.50 | 0.48 | — | 11.8% |
| | 1.00 | 0.15 | 0.58 | 13.8% |

Boundary top-1 probabilities are tiny (median 0.0014, 90th pct 0.0074) — the native distribution is near-flat — yet as a *ranking* it separates arithmetic (boundary argmax 100% correct in Phase 1) from the rest. The first-token curve looks deceptively good (halt-25% ≈ lossless) because the boundary argmax is the halted answer; the generation curve is the honest one: multi-token answers do not survive Loop-1-only decoding, and no threshold recovers that. Timing decomposition: single forward 40.4 ms (1 loop) vs 75.1 ms (2 loops) = 46% pure-compute saving; generation wall saving is 16.9% overall, and per category: arithmetic 0.346→0.212 s (−39%), logic 0.194→0.208 s (**slower**, more decode steps), factual 0.193→0.191 s (−1%). Phase 1's "16% wall saving" reproduces (16.9% here); halting policies save strictly less than the fixed-Loop-1 number per halted prompt unless the halted subset is arithmetic-heavy.

## 5. Self-healing: Loop-1 perturbation, Loop-2 recovery, ablation scan

Perturbation at layer 19, Loop 1 only, all positions; norm = γ × mean calibration residual norm at layer 19. Structured direction = mean Loop2−Loop1 delta unit vector; random control = fixed Gaussian unit vector, same norm. Healing measured on the 29 flip prompts (clean boundary wrong, clean final correct): healed = perturbed final top-1 correct.

| Perturbation | Healed (flip, n=29) | Boundary-correct after pert | Stable-wrong final-correct (n=23) | Gen contains (flip) |
|---|---|---|---|---|
| Structured γ=0.25 | 0.86 | 0.21 | 0.30 | — |
| Structured γ=0.5 | 0.00 | 0.21 | 0.00 | — |
| Structured γ=1.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| Random γ=0.25 | 0.97 | 0.00 | 0.48 | — |
| Random γ=0.5 | 0.97 | 0.03 | 0.70 | — |
| Random γ=1.0 | 0.72 | 0.00 | 0.35 | 0.72 |

Trajectory distance to the clean 44-visit trajectory (γ=1.0): random perturbation mean relative distance 0.11 (Loop 1) → 0.71 (Loop 2), last-visit 0.54, mean Loop-2 cosine 0.79 — Loop 2 pulls the state back toward the clean trajectory. Structured perturbation: 0.16 → 3.07, last-visit 1.37, Loop-2 cosine 0.07 — Loop 2 *amplifies* the coherent perturbation off-trajectory. (Interestingly, structured γ=0.5 already makes the Loop-1 *boundary* correct on 21% of flip prompts, yet the final answer is correct on 0% — Loop 2 actively undoes it.)

**Ablation scan.** Suppressing each of 12 candidate neurons (top flip/corr sets) in Loop 2 on top of the random γ=1.0 perturbation: healed rate stays 21/29 = 0.724 for **every** candidate and every random control (drop = 0.000). An earlier scan on the structured γ=1.0 baseline sat on a 0% floor and was uninformative; it is reported in `healing.json` for transparency and superseded by this rerun. **Verdict: healing of incoherent perturbations is real and collective; no single candidate neuron blocks it.**

## 6. Loop-3 collapse: diagnosis and cures

**Diagnosis (hard-24, num_loops=3, 66 visits).** Mean last-position residual norm by loop: Loop1 272, Loop2 165, Loop3 347 — but the entry is the story: after layer 0, Loop-3 output norm is 214 vs 29 for the same layer in Loop 2. Norm-output (loop-entry) norms: entering Loop 2 = 29, entering Loop 3 = 208→155 (the Loop-2-exit norm output entering Loop 3 has norm ≈208 on average vs ≈29 entering Loop 2). Same-layer cosine Loop3 vs Loop2: mean 0.163 (per-layer 0.07–0.46, late layers most similar). Entry-state cosines: Loop3-entry vs Loop2-entry 0.52, vs Loop1-entry 0.14. Logit lens in Loop 3 decays from visit 45 (correct-prob 0.19, top-1 33%) to visit 66 (0.003, entropy 5.43 nats). Attention entropy in Loop 3 (only the final loop's attentions are exposed; 12 hard prompts, head-averaged, last query position): mean 3.97 nats/layer, range 3.30–4.15 — broadly uniform, **no attention-collapse signature** (no comparison loop is available from the public API, so this is a within-Loop-3 statement only).

**Cures (first-token correct-prob; cal = calibration 12, held = held-out 12 of hard-24):**

| Intervention (Loop 3 unless noted) | Cal cp | Held cp | Held top-1 |
|---|---|---|---|
| Stock Loop 3 | 0.004 | 0.001 | 0.00 |
| Entry scale 0.5 / 0.75 / 1.25 / 1.5 | ≤0.012 | ≤0.017 | 0.00 |
| Entry scale 0.1 / 0.14 / 0.2 / 0.35 (norm-matching range) | ~0.0001 | ~0.0001 | 0.00 |
| Entry blend a=0.25 to Loop-1 entry | 0.029 | 0.029 | 0.08 |
| Entry blend a=0 (pure repeat of Loop 2) | 0.147 | 0.184 | 0.08 |
| Residual damp α=0.25 / 0.5 / 0.75 | ≤0.021 | ≤0.0003 | 0.00 |
| Residual damp α=0 (identity Loop 3) | 0.107 | 0.210 | 0.25 |
| Per-layer RMS rescale to Loop-2 RMS | 0.000 | 0.0001 | 0.00 |
| DiscoLoop raw α≤1 (Loop2 src) | ≤0.005 | ≤0.001 | 0.00 |
| **DiscoLoop relative α=1.0 (Loop2 src)** | **0.373** | **0.257** | **0.25** |
| DiscoLoop relative α=1.5 (Loop2 src) | 0.419 | 0.260 | 0.25 |
| DiscoLoop relative α=1.0 (Loop1 src) | ~0 | ~0 | 0.00 |

**Learned scalar gate (calibration-12 selection):** best damping α = **0.0**; best entry scale = 1.25 (held generation still 0.00). Both "winning" scalar interventions are degenerate endpoints: α=0 makes Loop 3's layers identity maps (and a=0 blend makes Loop 3 literally re-run Loop 2). Their held generation numbers (damp-0 Loop3 contains 0.42 on held-12 vs stock Loop-2 0.33; damp-0 Loop4 0.08) come with an extra final-norm application and 1-prompt-level differences — reported as no-op controls, not cures.

**DiscoLoop.** Raw projection norm is only **0.39%** of the entry-state norm (measured on calibration prompts), which is why raw α ∈ [0.1, 1] does nothing. At norm-relative α (added vector norm = rel × entry norm), Loop-2-sourced projection rescues first-token probability by ~250× on held-out prompts. Generation on the full hard-24: **rel 1.0 → 0.42 contains (10/24), rel 1.5 → 0.46 (11/24), vs stock Loop-2 0.29 (7/24) and stock Loop-3 0.00**. Loop-1-sourced projection fails completely (its distribution is the flat Phase-1 boundary). Loop 4 + best DiscoLoop = 0.00. Honest mechanism note: this works by re-injecting an equal-norm expected-token vector derived from the Loop-2 exit — plausibly it anchors Loop 3 to the Loop-2 answer rather than giving Loop 3 new computation; whether that counts as "curing Loop 3" or "smuggling Loop 2's answer through" is a framing question the numbers alone don't settle. n=24, so +3–4 prompts is suggestive, not significant.

**Loop-3/4 generation summary (held-12 unless noted):** stock Loop2 0.33 · stock Loop3 0.00 · stock Loop4 0.00 · damp0 Loop3 0.42 · damp0 Loop4 0.08 · entry-scale-best Loop3/4 0.00 · RMS-rescale Loop3 0.00 · DiscoLoop rel1.5 Loop3 0.42 (hard-24: 0.46) · DiscoLoop Loop4 0.00.

## 7. Limitations

- Single model, single 100-prompt set, greedy only; subsets are small (hard-24, flip-29, hard-math/logic-20) — several headline differences are 1–4 prompts. No significance claims are made.
- Neuron rankings involve 236,544 comparisons; top flip_z ≈ 4.0 is chance-consistent. Steering tests ×0/×2 at all positions in one visit; finer dose-response or position-restricted steering could differ.
- The layer-19 steering gain is selected and evaluated on the same prompts (β sweep), and its hard-subset baseline is floored at 0 by construction. Treat as a hypothesis for a held-out prompt set.
- Healing uses one layer (19), one random direction, and last-position trajectory distances; the structured-direction collapse between γ=0.25 and 0.5 is a threshold observation, not a mapped phase boundary.
- Attention entropy is available only for the final loop (public API), head-averaged at the last query position, under the manual-attention fallback; no Loop-1/2 entropy comparison was possible.
- DiscoLoop's relative-α scaling equalizes added-vector norm to the entry norm by construction; the "rescue" may be answer re-injection (see §6). Loop 4 remains uncured by every intervention tested.
- Timing is batch-1 manual re-forward decode on an L4; not a serving benchmark.

## 8. GPU accounting and reproducibility

- Account `mac_pro` only. Idle check before launch: Active assignments 0, no sessions, balance **386.50 CU** (one launch attempt hit a backend 503 and one cycle showed a transient other-project session on the account; creation succeeded on a later idle check — `gillsdelhi` was checked at start and never used by this run). Fresh session `loopscope-p23` (L4), transformers pinned to 4.51.1 in-VM; weights lived only in the VM.
- Spend: **386.50 → 385.21 CU (Δ 1.29 CU** at 2.73 CU/hr, ≈28 min of metered GPU time including model download). Teardown: session stopped, **Active assignments 0 verified twice, no sessions left**.
- Reproduce: tar repo sources → Colab L4 (`mac_pro`, idle-only) → pin `transformers==4.51.1` → run `scripts/run_phase23_colab.py --stage all` (followup stages: `--stage followup|followup2|followup3`) → download `*_p23.json`/`followup*.json`/`healing.json`/`loop3_*.json` → `python3 scripts/assemble_phase23.py reports/_raw_p23 reports 386.50 385.21`. Synthetic tests: 10/10 pass locally and in-VM.

*End of Phases 2–3. No Phase-4 work was started.*
