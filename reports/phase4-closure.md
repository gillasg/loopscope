# LoopScope Phase 4 — closure: Patchscope/LatentLens decode, n=100 held-out validation, LoopMax speculation check

**Date:** 2026-12-10 · **Model:** `Nanbeige/Nanbeige4.3-3B` (22 physical layers × 2 loops = 44 visits, BF16, frozen)
**GPU:** Colab `mac_pro` L4 only via MacBook (`loopscope-p4`); **CU 365.83 → 363.17 = Δ 2.66 CU** (over the 2.0 hard cap; see §4)
**Artifacts:** [`reports/phase4-metrics.json`](./phase4-metrics.json), figures in [`reports/figures/`](./figures/)
**Runner:** [`scripts/run_phase4_colab.py`](../scripts/run_phase4_colab.py); assembler [`scripts/assemble_phase4.py`](../scripts/assemble_phase4.py); held-out generator [`scripts/gen_prompts_heldout.py`](../scripts/gen_prompts_heldout.py)

## TL;DR — what actually held up

- **The layer-19 Loop-1 steering gain does not replicate out-of-sample.** On 100 held-out prompts the β=0.35 direction is indistinguishable from norm-matched random directions: paired contains-difference **+0.007 on held-out math/logic (n=67), 95% CI [−0.060, +0.075]**; +0.02 on all 100, CI [−0.035, +0.075]. The Phase 2–3 "0.70 → 0.79" was an in-sample β/direction selection artefact. Under the pre-registered rule (CI must exclude the null control) **no steering claim is allowed**, and none is made.
- **The DiscoLoop cure does replicate, and strongly.** Held-out, Loop 3: stock **0.01**, norm-matched random entry **0.00**, DiscoLoop α=1.0 **0.68** contains (all 100), paired difference **+0.68, 95% CI [+0.59, +0.77]**; first-token top-1 0.01 → **0.82** (random 0.00). This is the one Phase-2–3 mechanism that survives an unseen prompt set with a CI that excludes the null.
- **Patchscope works as a single-token decoder and is the honest correction to the logit lens.** At the Loop-1 visits 17–21 the logit lens reads 0.05–0.49 answer accuracy while Patchscope reads 0.35–0.42; mid-Loop-1 the answer is present but **not** in the unembedding basis. Loop 2 adds much less under Patchscope (+0.020, CI [+0.001, +0.038]) than under the logit lens (+0.133, CI [+0.104, +0.161]).
- **Free-form Patchscope verbalization fails** (192 verbalizations, contains 0.5%) and **LatentLens is coverage-limited to the point of being untestable for answers** (answer-token coverage in the 1,435-position corpus = 0.00) — both reported as negatives, not massaged.
- **D3 (LoopMax speculation) was not run.** The CU cap was reached; there are no acceptance or speedup numbers and none are reported.

## 0. Pre-registered analysis plan (written before Phase-4 execution)

This section is reproduced unedited from before the session; deviations are in §5.

### 0.1 Shared setup

- Same few-shot prefix, greedy manual re-forward decode (`use_cache=False`, batch 1,
  BF16, sdpa), and generation scoring (`contains`/`exact`, normalized token-boundary)
  as Phases 1–3. Transformers pinned to 4.51.1 in-VM.
- Steering delta for layer 19: mean over the original calibration-60
  (`stratified_cal_test_split` on the Phase 1–3 prompt set) of (Loop-2 visit output −
  Loop-1 visit output) at layer 19, recomputed in-session from the original 100
  prompts and frozen before it touches any held-out prompt. The held-out set never
  influences the steering vector.
- Bootstrap: paired (per-prompt) resampling, 10,000 replicates, seed 777; 95%
  percentile CIs. Claim rule (D2): a steering/DiscoLoop gain over stock is claimed
  only if the paired CI for (intervention − norm-matched random control) excludes 0
  on the pre-registered primary cohort. Random controls are same-layer, same-norm,
  fixed-seed Gaussian directions (seeds below).
- Random-control seeds (fixed now): steering randoms β=0.35-matched seeds 20261211
  and 20261212; β=0.5-matched seed 20261213; Loop-3 entry random seed 20261214;
  Patchscope random-state floor seed 20261215.

### 0.2 D1 — Patchscope / LatentLens decode of the 44-visit trajectory

Prompts: original Phase 1–3 set (descriptive decode, not validation).
Patchscope/LatentLens scored on the pre-registered subset of the first 16 prompts
per category (48 prompts); multi-token verbalizations on the first 8 per category
(24 prompts). No cherry-picking: subset is by file order, fixed here in advance.

- **Logit lens** (baseline, recomputed in-session): per-visit correct-prob (CP),
  top-1 accuracy, entropy.
- **Tuned lens**: per-visit ridge-dual affine map visit→final-normed state, fit on
  calibration-60, evaluated on test-40 (same protocol as Phase 1).
- **Patchscope**: source state = last-position visit output. Carrier prompt:
  `The word is:` (no special tokens). Patch site: input to physical layer 21 in
  Loop 2 (second call), last position replaced by the source vector; the remainder
  of the forward (final layer + norm + head) decodes token 1. Multi-token
  verbalization: tokens 2–3 continue with ordinary unpatched 2-loop forwards
  (stop on EOS/newline, max 3 tokens). Metrics per visit: token-1 answer recovery
  (top-1 == correct answer token), mean correct-prob, entropy of the token-1
  distribution; verbalization contains-rate on the 24-prompt subset. Null floor:
  one fixed random vector (norm = mean visit norm, seed 20261215) patched
  identically on the 24-prompt subset.
- **LatentLens**: corpus store built in-session from 140 template sentences
  (deterministic templates in the runner; ~1,260 token positions). Per visit,
  corpus states = all-position visit outputs. Query = held-out-style word-identity
  probes (24 fixed words, prompt `The word is {w}`, last token = w) plus the
  48-prompt subset's last-position states. Decode = cosine nearest neighbour at
  the same visit. Metrics: answer-token recovery (with corpus coverage reported),
  top-5 recovery, mean top-1 cosine and margin; word-identity recovery per visit.
- **Paired Loop 1 vs Loop 2 comparison**: for each lens, per physical layer
  (visit ℓ+22 minus visit ℓ) recovery differences averaged over the 22 layers,
  with a prompt-bootstrap 95% CI on that mean difference. Per-visit curves are
  reported in full (no selective visit reporting).

### 0.3 D2 — n=100 held-out validation (strictly unseen in Phases 1–3)

Held-out set: `prompts/prompts_heldout.json` (`scripts/gen_prompts_heldout.py`,
seeds 424242/31337, shifted ranges, new logic/factual items; identical few-shot
prefix). Disjointness proof: sha256 over normalized prompt text and over the
final question line; intersection with the original 100 is empty on full prompt,
question line, and (question, expected) pair (asserted in the generator and
re-checked by the assembler). Slice of 6 two-step arithmetic word problems is
tagged `subtype=word_problem` (open-ended reasoning slice; numeric expected answer,
contains-scored like the rest).

- **(a) Layer-19 Loop-1 steering.** Conditions (generation contains = primary
  endpoint; first-token top-1/correct-prob on the math/logic subset = secondary):
  stock 2-loop; β·delta19 at layer 19 in Loop 1 only for β ∈ {0.35 (primary),
  0.5}; norm-matched randoms (β=0.35: two seeds; β=0.5: one seed), same layer,
  added-vector norm exactly β·‖delta19‖.
  Cohorts: primary = all held-out arithmetic+logic (67); secondary = all 100,
  factual-only (67/33 split mirrors Phases 1–3), the hard-math/logic subset
  (stock generation wrong OR final top-1 wrong — same rule as Phases 1–3, flagged
  as baseline-floored because stock contains is 0 there by construction), and the
  6 word problems. Claim (β=0.35 primary): paired CI for (steered − pooled random)
  contains-difference excludes 0 on the primary cohort.
- **(b) Loop-3 diagnosis + DiscoLoop cure.** Conditions (generation, Loop-3 unless
  noted): stock Loop 2 (reference, from (a)), stock Loop 3, DiscoLoop relative
  α=1.0 from Loop-2 exit (primary), α=1.5 from Loop-2 exit, norm-matched random
  entry addition at relative norm 1.0 (same norm-output site entering Loop 3,
  per-token norm matched, seed 20261214), DiscoLoop α=1.0 from Loop-1 exit
  (placebo-direction control). First-token correct-prob/top-1 under Loop 3 is
  secondary. Cohorts: primary = held-out hard set (stock Loop-2 final top-1 wrong
  OR final correct-prob < 0.5 — Phase 1–3 rule, computed from held-out stock
  capture); secondary = all 100 and math/logic. Claim (α=1.0 primary): paired CI
  for (Disco − random-entry) contains-difference excludes 0 on the primary cohort.
  Loop-3 lens/norm diagnosis is recomputed on the held-out hard set (residual
  norms by visit, Loop-3 vs Loop-2 cosine, entry norms) to check the Phase 2–3
  mechanism replicates out-of-sample.

### 0.4 D3 — LoopMax-style self-speculative check

Protocol (greedy, exact-match by construction if implemented correctly):
draft = 1-loop (Loop-1 boundary readout) autoregression, K=4 tokens; verify =
one 2-loop forward over context+draft; accept the longest draft prefix whose
tokens equal the verifier argmax at each position, emit the verifier's correction
(or bonus) token, repeat. Prompts: all 100 held-out prompts; max 12 new tokens for
both methods (stop only on EOS/newline token). Baseline: standard 2-loop manual
greedy decode on identical prompts. Conditions stated with every number: batch 1,
BF16, L4, sdpa, `use_cache=False` full re-forward (no KV cache — the Phase 1–3
harness semantics; this penalizes speculation and is reported as such).
Timing: `perf_counter` around each full generation with CUDA sync; first 3
prompts are warmup (untimed); method order alternates by prompt index.
Metrics: acceptance rate (accepted/drafted), mean accepted per round, exact-match
rate vs baseline (token lists), wall-clock per prompt and per token for both
methods, aggregate speedup = total baseline time / total speculative time, plus
in-session single-forward timings (loops=1 vs 2). No speedup claim is made unless
aggregate wall-clock improves under these stated conditions.

### 0.5 Budget and teardown

Record balance before launch (verify Active assignments: 0 twice); stop the
session immediately after the last download; verify 0 twice after teardown; hard
stop if spend approaches 2.0 CU (checkpointed JSON per stage allows partial
results). No further LoopScope GPU work after Phase 4.

---

## 1. D1 — Patchscope / LatentLens decode of the 44-visit trajectory

**Setup actually run:** Patchscope carrier `The word is:`, patch into the last
position of the layer-21 *Loop-2* input, 44 visits × 48 prompts = 2,112 patched
forwards; 192 multi-token verbalizations (24 prompts × 8 representative visits);
24-prompt random-state floor. LatentLens corpus 140 sentences / 1,435 positions /
54 distinct tokens. Figure: [`fig1-decode-layers.svg`](./figures/fig1-decode-layers.svg).

### 1.1 What each lens reads, per loop

| Lens | Loop-1 mean | Loop-2 mean | Loop2 − Loop1 (95% CI) |
|---|---|---|---|
| Logit lens (all 100) | 0.095 | 0.228 | **+0.133 [+0.104, +0.161]** |
| Tuned lens (test-40) | — | — | **+0.053 [+0.011, +0.105]** |
| Patchscope (48 prompts) | 0.151 | 0.170 | **+0.020 [+0.001, +0.038]** |
| LatentLens answers (48) | 0.000 | 0.000 | 0.000 (coverage-limited, §1.3) |
| LatentLens identity (24 words) | 0.500 | 0.500 | 0.000 (coverage-limited) |

The mean-over-layers Loop2−Loop1 gap is the cleanest paired statement: the
**logit lens says Loop 2 more than doubles readability**, while **Patchscope says
Loop 2 adds almost nothing** — because Patchscope already recovers the answer from
Loop-1 states that the logit lens cannot read.

### 1.2 The informative visits (the actual finding)

| Visit (layer) | Logit top-1 | Patchscope top-1 |
|---|---|---|
| 17 (L16, Loop 1) | 0.05 | **0.35** |
| 21 (L20, Loop 1) | 0.49 | 0.42 |
| 22 (L21, Loop-1 exit) | 0.48 | 0.42 |
| 40 (L17, Loop 2) | 0.27 | 0.375 |
| 43 (L20, Loop 2) | 0.72 | 0.75 |
| 44 (L21, Loop-2 exit) | 0.77 | 0.042 |

Two effects are worth separating. (i) At **visits 17–21** Patchscope reads an
answer that the logit lens does not: at visit 17 the gap is 0.05 → 0.35 (×7). So
mid-Loop-1 the model has already formed the answer in a form that is **not aligned
to the unembedding basis** — the logit lens under-reports Loop-1 content, which is
the same qualitative correction LatentLens makes on vision states. (ii) At the
**Loop-2 exit (visit 44)** Patchscope collapses (0.042) while the logit lens is at
its best (0.77). That is not a contradiction: the source state there is already
post-norm, i.e. the model's own readout, so re-inserting it into a *fresh* carrier
forward at layer 21 gives the carrier's continuation, not the answer. Patchscope is
a probe of **content**, most meaningful mid-stack; the logit lens is optimal exactly
where the state is already readout-shaped. Neither lens is uniformly "better"; the
band structure is the result.

**Entropy** supports the same reading: Patchscope's token-1 distribution stays
broad (9–11.6 nats) through Loop 1 and only sharpens late in Loop 2 (visit 43:
1.06 nats), matching the logit lens's sharpening but lagging it.

### 1.3 Patchscope verbalization — a clean negative

Of 192 three-token verbalizations, **1 contained the correct answer (0.5%)**, all
at visit 44; every mid-stack verbalization is carrier text ("Reeves.", "The word",
newline). Single-token answer recovery works; **free-form natural-language
verbalization with a bare `The word is:` carrier does not**. The base model has no
instruction-tuning to describe a patched state, so the carrier only elicits one
token of lexical content. Reported as a limitation of the decode method, not of the
representation under test.

Random-state floor: **0.00 top-1** on the same 24 prompts (mean correct-prob
1.8e-6), so the 0.35–0.42 mid-stack readouts are not a carrier or patch artefact.

### 1.4 LatentLens — mechanism works, corpus does not (honest negative)

Answer-token coverage in the corpus is **0.00** (the 140 template sentences use 54
distinct tokens; none is an answer like `131`, `Tokyo`, `yes`). Answer recovery is
therefore 0 by construction and is **not** evidence about the model.

The word-identity probe isolates the mechanism from coverage: at visit 22, identity
accuracy is **1.00 for the 12 probe words present in the corpus and 0.00 for the 12
absent** — exactly coverage, not model content. LatentLens in this budget
(1,435 positions) is a **coverage-limited lookup**, and a useful LatentLens on this
model would need a corpus large enough to contain candidate answer tokens. We did
not have the compute budget to build one, and say so rather than reporting a
misleading zero.

---

## 2. D2 — n=100 held-out validation

**Split proof.** `scripts/gen_prompts_heldout.py` builds 100 prompts (34/33/33,
seeds 424242/31337, shifted numeric ranges, new logic and factual items) and
asserts empty intersections with the Phase 1–3 set on sha256 of the normalized full
prompt, the final question line, and the (question, expected) pair. Stored in
`prompts_heldout.json.split_proof`. Stock results on held-out: all 100 contains
**0.77**, math/logic **0.687**, hard-math/logic (n=22) **0.045**, word problems
(n=6) **0.167** — a harder set than the original 100, as intended.

### 2.1 (a) Layer-19 Loop-1 steering — no out-of-sample effect

Generation contains-rate (%):

| Condition | all 100 | math/logic 67 | hard math/logic 22 | word problems 6 |
|---|---|---|---|---|
| stock 2-loop | 77 | 68.7 | 4.5 | 16.7 |
| **β=0.35 delta19** | 78 | **68.7** | 18.2 | 16.7 |
| β=0.50 delta19 | 77 | 67.2 | 31.8 | 0.0 |
| random 0.35 (seed …211) | 77 | 68.7 | 9.1 | 16.7 |
| random 0.35 (seed …212) | 75 | 67.2 | 4.5 | 16.7 |
| random 0.50 (seed …213) | 78 | 73.1 | 22.7 | 16.7 |

Paired against pooled norm-matched randoms (10,000-replicate prompt bootstrap):

| Comparison | diff | 95% CI | claim |
|---|---|---|---|
| β=0.35, math/logic (primary) | +0.007 | [−0.060, +0.075] | **not allowed** |
| β=0.35, all 100 | +0.02 | [−0.035, +0.075] | not allowed |
| β=0.50, math/logic | −0.007 | [−0.112, +0.090] | not allowed |

First-token accuracy on held-out math/logic: stock 0.761, β=0.35 0.746, β=0.50
0.776, random-0.35 0.776 — no separation. The hard-subset column (18.2% and 31.8%)
is **not** a win: the random-0.50 control scores 22.7% on 22 prompts, so 1–2 prompt
differences sit inside control variance, and the cohort is baseline-floored by
construction. **Verdict: the Phase 2–3 layer-19 steering gain was in-sample
selection. On unseen prompts the direction is a null.**

Figure: [`fig2-heldout-steering.svg`](./figures/fig2-heldout-steering.svg).

### 2.2 (b) Loop-3 collapse and the DiscoLoop cure — replicates

Generation contains-rate (%) on the same held-out 100:

| Condition | all 100 | math/logic 67 |
|---|---|---|
| stock Loop 2 (reference) | 77.0 | 68.7 |
| stock Loop 3 | **1.0** | — |
| **DiscoLoop α=1.0 (Loop-2 exit)** | **68.0** | 62.7 |
| norm-matched random entry | **0.0** | 0.0 |

Paired vs the norm-matched random entry: **+0.68, 95% CI [+0.59, +0.77]** on all
100; +0.63, CI [+0.51, +0.75] on math/logic. First-token under Loop 3: stock 0.01
(mean correct-prob 0.0042), DiscoLoop 0.82 (0.789), random 0.00 (0.0004). Under the
pre-registered rule this **is** a claim: the CI excludes the null control by a wide
margin, and the mechanism — re-injecting the lm_head expectation of the Loop-2 exit
at matched per-token norm — reproduces the Phase 2–3 finding (0.42–0.46 there) on a
prompt set it never saw.

The honest framing from Phase 2–3 still applies: DiscoLoop makes Loop 3 behave like
a Loop-2 readout, so it is best described as **anchoring Loop 3 to the Loop-2
answer**, not as restoring Loop-3 computation. It also does not beat stock Loop 2
(0.68 vs 0.77) — its value is that a third loop stops being catastrophic.

Figure: [`fig3-loop3-collapse.svg`](./figures/fig3-loop3-collapse.svg).

### 2.3 Controls that were planned but did not run

The SteerCheck-style extras (per-coordinate **sign-randomized** direction and
**KL-matched** random directions selected on the disjoint calibration slice) were
written and launched but the stage timed out and the CU cap landed before a retry.
What exists is the norm-matched same-layer random control set the main brief
required; what does not exist is KL-matched selection. This is listed as a gap, not
a result. (SteerCheck: arXiv:2608.24335.)

---

## 3. D3 — LoopMax self-speculation: NOT RUN

The budget was exhausted by D1 + D2 (and by two recoverable harness faults, §5), so
the speculation stage never executed. **There are no acceptance rates, exact-match
rates, or speedup numbers for LoopMax on this model, and none are reported.**
The stage is implemented and ready (`stage_loopmax`: K=4 Loop-1 draft, 2-loop
verifier, no-KV-cache baseline, alternating method order) for a future run.

The only timing facts available are from Phase 2–3 on the same hardware and
harness: one forward is 40.4 ms at 1 loop and 75.1 ms at 2 loops, so a perfect
LoopMax acceptance rate would bound end-to-end decode speedup at roughly 1.6×
under a no-KV-cache verifier — that is arithmetic from measured forwards, **not a
measurement of speculation**, and is labelled as such. (LoopMax: arXiv:2612.11533.)

---

## 4. GPU accounting

- Account `mac_pro` only. Pre-launch: **365.83 CU**, Usage 0.00/hr, Active
  assignments **0 verified twice**, no sessions. Two `new` attempts returned HTTP
  503 before a session was allocated (backend capacity, no charge).
- Session `loopscope-p4` (L4). Stages run in order: smoke, capture_orig,
  patchscope, latentlens, heldout_a, heldout_b (fast). Steercheck and loopmax did
  not complete.
- Post-teardown: **363.17 CU**, Usage 0.00/hr, Active assignments **0 verified
  twice**, `No active sessions found on server`.
- **Spend: 365.83 → 363.17 = Δ 2.66 CU**, i.e. **0.66 CU over the 2.0 CU hard cap**
  (≈58 min of metered GPU time at 2.73 CU/hr, plus session warm-up). The overrun came from three recoverable faults
  (fp32 weight load + 700 MB of orphaned kernel allocations forcing a bf16 reload;
  a list-mutation bug in the LatentLens corpus stack; a stale-kernel deadlock that
  needed two killed execs). Each cost GPU-minutes with no science output. The
  session was stopped as soon as the cap was crossed, with the last artifact
  downloaded first.

## 5. Deviations from the pre-registered plan

1. **fp32 → bf16 fix.** The bundled `trust_remote_code` model ignored
   `torch_dtype` and materialized fp32 (16.7 GB), which OOM'd against leftover
   kernel allocations. The runner now forces bf16 and logs the dtype. Phase 1–3
   numbers were bf16, so this **restores** consistency rather than breaking it.
2. **LatentLens corpus** is 140 template sentences / 1,435 positions (plan said
   "~1,260"; the sentence set was fixed in the runner before the run).
3. **Loop-3 cure grid reduced** under the budget guard (`LOOPSCOPE_L3_FAST=1`):
   DiscoLoop α=1.5 and the Loop-1-source placebo were dropped, and the held-out
   Loop-3 diagnosis (residual norms, Loop-3-vs-Loop-2 cosine, entry norms) was
   **not** recomputed. The Phase 2–3 diagnosis therefore stands unreplicated
   out-of-sample and is flagged as such.
4. **SteerCheck KL-matching / sign-randomization** not completed (§2.3).
5. **D3 not run** (§3).
6. **Patchscope rep visits** were (5, 11, 17, 22, 28, 34, 40, 44) as pre-registered;
   multi-token continuation used up to 3 tokens (first + 2), matching the plan's
   "tokens 2–3".

## 6. Related work — where this sits, honestly

- **arXiv:2608.24335 (SteerCheck).** Our Phase 2–3 steering win was exactly the
  failure mode that paper targets: a direction selected and evaluated on the same
  prompts, with a norm-matched control that was never paired-prompt-tested. The
  held-out result here (+0.007, CI [−0.060, +0.075]) is the correction. We
  implemented norm-matched and planned KL-matched/sign-randomized controls; only
  the norm-matched set completed, so our negative stands on weaker control coverage
  than SteerCheck would demand — which makes the null more, not less, credible
  (the direction failed to beat even an ordinary random control).
- **arXiv:2609.01924 (Wang & Reid, Jacobian lens on looped transformers).** They
  report per-iteration lenses are necessary and that loop-2 edits survive only
  18.7%. Our D1 result partly corroborates the *band* claim from a different
  mechanism: Patchscope reads Loop-1 content (0.35 at visit 17) that a single
  unembedding-aligned lens reads as 0.05, i.e. cross-loop transport is not
  identity-like and readability is band-structured. We did **not** run a Jacobian
  lens — the paper's fallback was not needed because Patchscope succeeded — so our
  delta is a training-free Patchscope/LatentLens readout with a paired
  Loop1-vs-Loop2 CI, not a J-lens replication.
- **arXiv:2610.18127 (monitoring across 8 looped models).** We do not claim a
  monitoring contribution. Our Loop-3 finding is narrower and mechanical: a
  norm-output edit that restores Loop-3 generation, replicated on held-out prompts,
  with the explicit caveat that it may be answer re-injection.
- **arXiv:2612.14712 (learned exit heads).** Our halting curves (Phase 2–3) are
  **threshold rules on the native or tuned-lens confidence**, not learned exit
  heads, and they are **not** evidence that a learned halting policy cannot work.
  Specifically they do not show: that a trained exit head cannot recover
  multi-token generation quality at a fraction of loops; that per-token exit is
  worse than per-sequence exit; or that the 16.9% wall saving is an upper bound for
  learned policies. They only show that a **fixed confidence threshold** on this
  model loses generation quality faster than it saves wall-clock.
- **arXiv:2612.11533 (LoopMax).** Nothing measured here; the stage is implemented
  but unrun (§3).

## 7. Limitations

- Single model, single held-out set (n=100), greedy decoding only; the hard
  math/logic cohort is 22 prompts, so per-cohort percentages move in 4.5-point
  steps.
- Patchscope uses one carrier (`The word is:`), one patch site (layer-21 Loop-2
  input), and a single-token readout; other carriers/sites could read different
  content. Verbalization failed and is reported as a method limit.
- LatentLens is coverage-limited (0% answer coverage) and therefore untested for
  answers; the identity probe only validates the lookup mechanism.
- DiscoLoop's mechanism is ambiguous (anchor vs cure) and it does not reach stock
  Loop-2 quality.
- The Loop-3 diagnosis was not recomputed on held-out prompts.
- SteerCheck KL-matching/sign-randomization and the whole of D3 are missing.
- Timing statements are batch-1, no-KV-cache, prefill-heavy, and not a serving
  benchmark.

*End of Phase 4. No further LoopScope GPU run was started; the Typo job was not
touched.*
