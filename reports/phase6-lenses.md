# LoopScope Phase 6 — 3-lens monitorability head-to-head: Jacobian vs Patchscope vs Logit lens

**Date:** 2026-12-11 · **Model:** `Nanbeige/Nanbeige4.3-3B` (22 physical layers × 2 loops = 44 visits, BF16, frozen)
**GPU:** Colab `mac_pro` L4 via MacBook (`loopscope-p6c`), session torn down and verified twice (see §6)
**Artifacts:** [`phase6-metrics.json`](./phase6-metrics.json), raw stage JSONs in [`phase6-raw/`](./phase6-raw/),
figures [`fig6-lens-curves.svg`](./figures/fig6-lens-curves.svg) and
[`fig6-paired-deltas.svg`](./figures/fig6-paired-deltas.svg)
**Runners:** [`scripts/run_phase6_colab.py`](../scripts/run_phase6_colab.py),
assembler [`scripts/assemble_phase6.py`](../scripts/assemble_phase6.py)

## TL;DR — the honest result

- **Model run: Nanbeige4.3-3B, not Ouro-1.4B-Thinking.** Ouro is not loadable under the mandated
  `transformers==4.51.1` pin: its `modeling_ouro.py` imports `transformers.masking_utils`,
  `transformers.modeling_layers` and `check_model_inputs`, none of which exist in the 4.51.1 wheel
  (verified directly against the wheel). Per the brief's fallback rule, Nanbeige ran instead.
- **The logit lens replicates Phase 4.** Held-out loop-mean top-1 recovery: Loop 1 **0.100**
  (95% CI [0.083, 0.118]), Loop 2 **0.266** [0.227, 0.306]; Loop2−Loop1 **+0.166** [+0.132, +0.199].
- **Patchscope replicates the Phase-4 band structure** on a stratified held-out 60: Loop 1 **0.148**
  [0.102, 0.195], Loop 2 **0.166** [0.126, 0.207]. It reads mid-Loop-1 states the logit lens cannot
  (visit 17: Patchscope 0.35 vs logit 0.04), and collapses at the Loop-2 exit (visit 44: 0.03 vs
  logit 0.81), exactly as in Phase 4.
- **The per-iteration Jacobian lens failed at this probe budget — and the failure is diagnosable,
  not a win.** Its nominal loop means (0.445 / 0.443) sit on a constant argmax: at visit 1 the
  transported reading predicts the same token for 100/100 prompts, a token that is the shared first
  token of all 45 numeric held-out answers, with mean correct-probability 0.0007 and entropy
  11.7 nats. The flat ≈0.45 curve is the majority-token base rate, not transported content.
  §3 gives the full evidence; no Jacobian-superiority claim is made anywhere in this report.
- **Halting benchmark skipped entirely** (per brief). The layer-19 steering claim withdrawn in
  Phase 4 and the Phase-5 bit-exact re-injection finding are not revisited; this run measures
  monitorability only.

## 1. Setup

- **Prompts:** held-out set `prompts_heldout.json` (n=100, hash-disjoint from Phases 1–3) for the
  logit and Jacobian lenses; a stratified subset of 60 (first 20 per category) for Patchscope.
  Calibration for the Jacobian sketch and state means: the original Phase 1–3 set's calibration-60
  (`stratified_cal_test_split`), disjoint from the held-out set.
- **Metric (all lenses):** first-token answer recovery — lens top-1 token equals the correct
  answer's first token (`" " + expected`, Phase 1–5 rule), per visit, per prompt.
- **Logit lens:** `softmax(head(norm(h_v)))` at every visit.
- **Jacobian lens (per-iteration, arXiv:2609.01924):** one mean Jacobian per source visit to its
  *own loop's end* normed state, `J_v→t = E[∂h_t/∂h_v]`, estimated by a Gaussian-probe VJP sketch
  on calibration prompts: for probes `u ~ N(0, I)`, `E[outer(Jᵀu, u)] = Jᵀ`. Budget actually run:
  **960 probes** (60 calibration prompts × K=16; one forward + two backwards per probe, both
  loop-end targets). Reading: `softmax(head(y_mean_t + J_v→t (h_v − x_mean_v)))` with calibration
  means. Frobenius norms: Loop-1 targets 19.5, Loop-2 targets 62.2 (mean over visits).
- **Patchscope:** Phase-4 protocol unchanged — source state patched into carrier `The word is:` at
  the input of physical layer 21 on its Loop-2 call, single-token readout.
- **Random-state floors** (fixed seed 20261215, norm-matched to mean visit norm 217.5):
  logit **0.000** (mean correct-prob 5.8e-7), Patchscope **0.000** (n=60),
  Jacobian Loop-1 mean 0.061 / Loop-2 mean 0.000 per visit (but 0.45 at visits 17, 18, 22 — see §3).
- **Statistics:** paired per-prompt bootstrap, 10,000 replicates, seed 777, 95% percentile CIs.
  Per-loop scores average the 22 visits within each prompt first. Full per-visit CIs are in
  [`phase6-metrics.json`](./phase6-metrics.json).

## 2. Results — where the answer lives, per lens

### 2.1 Loop means (top-1 recovery, 95% CI)

| Lens | Loop 1 | Loop 2 | Loop2 − Loop1 |
|---|---|---|---|
| Logit (n=100) | 0.100 [0.083, 0.118] | 0.266 [0.227, 0.306] | **+0.166 [+0.132, +0.199]** |
| Jacobian, per-iteration (n=100) | 0.445 [0.350, 0.540] | 0.443 [0.355, 0.531] | −0.002 [−0.021, +0.017] |
| Patchscope (n=60) | 0.148 [0.102, 0.195] | 0.166 [0.126, 0.207] | +0.018 [+0.001, +0.036] |

The Jacobian row is reported for completeness and diagnosed as degenerate in §3; treat it as
**not a measurement of transported content** at any visit except possibly the last.

### 2.2 Paired deltas (per prompt, 95% CI)

| Comparison | Loop 1 | Loop 2 | All visits |
|---|---|---|---|
| Jacobian − Logit (n=100) | +0.345 [+0.256, +0.433] | +0.177 [+0.123, +0.233] | +0.261 [+0.191, +0.330] |
| Patchscope − Logit (n=60) | +0.036 [−0.004, +0.075] | **−0.086 [−0.108, −0.064]** | −0.025 [−0.047, −0.002] |
| Jacobian − Patchscope (n=60) | +0.206 [+0.134, +0.280] | +0.195 [+0.124, +0.270] | +0.201 [+0.128, +0.273] |

Only the Patchscope−Logit row is interpretable as a lens comparison, and it says the two lenses
agree on Loop 1 on average (CI includes 0) while Patchscope is worse on Loop 2 — driven by its
early-Loop-2 zeros and the visit-44 collapse, not by the mid-stack band where it wins (§2.3).
The Jacobian rows' CIs exclude 0 because a constant majority-token prediction beats the logit
lens's early-visit near-zero recovery on the 45 numeric prompts; that is an artefact (§3), and
the bootstrap cannot see it because the artefact is constant across prompts.

### 2.3 Informative visits (top-1 recovery)

| Visit | Logit | Jacobian¹ | Patchscope |
|---|---|---|---|
| 1 (L0, Loop 1) | 0.00 | 0.45¹ | 0.00 |
| 11 (L10, Loop 1) | 0.05 | 0.43¹ | 0.00 |
| 17 (L16, Loop 1) | 0.04 | 0.44¹ | **0.35** |
| 21 (L20, Loop 1) | 0.52 | 0.47¹ | 0.38 |
| 22 (L21, Loop-1 exit) | 0.50 | 0.47 | 0.38 |
| 36 (L13, Loop 2) | 0.07 | 0.43¹ | **0.37** |
| 43 (L20, Loop 2) | 0.65 | 0.50 | **0.73** |
| 44 (L21, Loop-2 exit) | **0.81** | 0.56 | 0.03 |

¹ Degenerate constant-token argmax (§3); values ≈ the 0.45 numeric-answer base rate, not recovery.

The full 44-visit curves with Wilson-style bootstrap bands are in
[`fig6-lens-curves.svg`](./figures/fig6-lens-curves.svg); the forest plot is
[`fig6-paired-deltas.svg`](./figures/fig6-paired-deltas.svg).

## 3. Why the Jacobian numbers must not be read as recovery

Four independent diagnostics, all in [`phase6-metrics.json`](./phase6-metrics.json)
(`jacobian_diagnostics`, `majority_token_baseline`):

1. **Constant argmax.** At visit 1 the Jacobian lens predicts one identical token (id 152343) for
   100/100 prompts; at visit 11 for 95/100. That token is the shared first token of every numeric
   held-out answer (45/100 prompts: expected values 347, 240, 415, … all map to it under the
   first-token rule). A lens that outputs the same token regardless of prompt cannot be reading
   prompt content.
2. **Vanishing correct-probability.** Mean correct-probability under the Jacobian reading is
   0.0007 at visits 1 and 11, 0.0016 at visit 22 — the distribution is near-uniform
   (entropy 11.3–11.7 nats) and the "correct" token wins the argmax by default, not by mass.
   (For scale, the logit lens at visit 44 assigns mean correct-probability 0.75.)
3. **The floor exposes it.** Transporting the *random* floor vector through the same Jacobians
   scores 0.45 at visits 17, 18 and 22 — identical to the real readings there — because the
   transported bias dominates and the argmax rarely moves.
4. **Estimator arithmetic.** 960 probes for a 3072×3072 map per visit: sketch noise per entry
   does not average down enough at this budget (relative error scales like √(3072/960) ≈ 1.8×),
   so `J_est (h_v − x_mean)` is noise-dominated except very near the target (visit 44, where the
   reading partially works: 37 distinct top-1 tokens, entropy 1.0, mean correct-prob 0.50).

The correct summary is therefore: **at 960 sketch probes, the per-iteration mean-Jacobian lens
does not transport readable content in this model; its nominal accuracy is a majority-token
artefact.** This mirrors arXiv:2609.01924's own boundary result from the other side — their mean
Jacobian carries a concept across a loop boundary on only 19% of items while a nonlinear fitted
map carries it on 86%; lens quality, not state content, is the bottleneck. We did not run their
nonlinear-map variant or a higher-probe sketch, and say so rather than upgrading the claim.

## 4. One honest sentence per lens

- **Logit lens:** it can see the answer only once the state is already shaped for the unembedding
  (Loop-2 exit 0.81, mid-Loop-1 ≈0.04), so it systematically under-reports early-loop content —
  but what it reads, it reads honestly, with a 0.000 random floor.
- **Patchscope:** it can see answer content mid-stack in both loops that no linear readout reaches
  (0.35–0.42 at visits 17–21 and 36–43), but it cannot see anything at the loop exits — where the
  state is already readout-shaped, re-inserting it into a fresh carrier forward destroys the
  signal (visit 44: 0.03) — and a single carrier/site/token-1 readout is all it licenses.
- **Jacobian lens (per-iteration, sketch-estimated):** in principle it should see content the
  logit lens misses by transporting states to their own loop end, but at any probe budget we could
  afford (960 probes, 3072-dim maps) it sees nothing — its output collapses to a constant token —
  so this run licenses no statement about what a properly estimated Jacobian would show.

## 5. Positioning against the cited literature

- **arXiv:2609.01924 (per-iteration Jacobian lenses, Ouro/Huginn).** Their prescription — one lens
  per iteration, target at that iteration's end — is what we implemented. Their headline failure
  (single/final-target mean Jacobian loses concepts inside loops; 90% → 19% across a boundary) and
  their rescue (per-iteration lenses; nonlinear maps where mean Jacobians fail) frame our negative:
  even the per-iteration *mean* Jacobian, sketch-estimated at feasible budget, does not transport
  on Nanbeige. We do not replicate their Ouro readout (different model; Ouro not loadable under the
  pin, §TL;DR) and we do not test edit survival (18.7%) — that claim remains theirs, untested here.
- **arXiv:2610.18127 (monitoring across 8 looped models).** Their "token mostly decided in
  iterations 1–2" is consistent with our logit-lens Loop2−Loop1 gap (+0.166, CI excludes 0) and
  with Patchscope's small loop gap (+0.018): by the second loop the answer is already present in a
  form Patchscope can read mid-stack. Our contribution is narrower — a single-model, three-lens
  monitorability comparison with paired CIs and floors — and does not bear on their multi-model
  monitoring protocol.
- **arXiv:2612.14712 (learned exit heads / DMO).** Nothing here tests halting: the halting
  benchmark was skipped per brief, and no lens threshold in this report is evidence for or against
  learned exit policies. Where-the-answer-lives curves are inputs to such policies, not substitutes.
- **Phase 4/5 context carried forward, not relitigated:** the layer-19 steering gain remains
  withdrawn (held-out null, Phase 4 §2.1); DiscoLoop remains best described as bit-exact answer
  re-injection (Phase 5 §3), not a cure. Patchscope's Phase-4 band finding replicates (§2.3).

## 6. GPU accounting and teardown

Account `mac_pro` only. Before any launch this session, an orphaned session from the previous
Phase-6 attempt (`loopscope-p6b`, still burning) was found at Active assignments: 1 and stopped;
balance then read **337.80 CU**, Active assignments: 0 verified twice, no sessions. That 337.80 is
the pre-launch baseline for this run.

The successful run's wrapper enforced a hard 35-minute wall clock and teardown in a `finally`
block (plus SIGINT/SIGTERM handlers); the VM runner printed a heartbeat every 15 s. Three aborted
attempts preceded it (two backend HTTP 503s at session creation — no charge; one exec-env wiring
bug; one poll-timeout abort; one sketch shape bug caught by the in-VM smoke on the next attempt),
totalling ≈0.30 CU of the delta below. Successful-run wall time: 1300 s including downloads.

Post-teardown, verbatim (both readings):

```
Current balance: 337.06 compute units
Usage rate: 0.00/hr
Active assignments: 0
```
```
Current balance: 337.06 compute units
Usage rate: 0.00/hr
Active assignments: 0
```

with `[colab] No active sessions found on server.` between them. **Spend: 337.80 → 337.06 =
Δ 0.74 CU** against the 4.0 CU hard cap — most of it the aborted attempts above, not science
compute (~14 min of metered L4 for the successful session ≈ 0.64 CU at 2.73 CU/hr, consistent
within metering granularity). No session remains active.

## 7. Limitations

- Single model (Nanbeige4.3-3B, 2 loops); Ouro — the model arXiv:2609.01924 actually studies —
  could not be run under the mandated transformers pin.
- First-token recovery only. The shared numeric first token (45/100 prompts) inflates every
  lens's ceiling on numeric prompts and is exactly what the degenerate Jacobian argmax exploits;
  full-answer recovery would separate lenses differently.
- Jacobian sketch budget (960 probes) is far below what a 3072×3072 mean Jacobian needs; the
  negative result is about the estimator at feasible budget, not about Jacobian lenses in
  principle. A least-squares/nonlinear transport map (the variant that works in 2609.01924) was
  not run.
- Patchscope: one carrier, one patch site, single-token readout (Phase-4 limits stand).
  Patchscope subset is n=60 stratified; logit/Jacobian use n=100.
- Greedy, batch-1, BF16, `use_cache=False` throughout, as in Phases 1–5.

*End of Phase 6. No further LoopScope GPU work was started.*
