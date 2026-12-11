# LoopScope Phase 5 — the loop-count wall, and what the anchoring family can and cannot do

**Date:** 2026-12-11 · **Model:** `Nanbeige/Nanbeige4.3-3B` (22 physical layers,
BF16, frozen) · **GPU:** Colab `mac_pro` L4 via MacBook
**Protocol:** [`phase5-preregistration.json`](./phase5-preregistration.json)
(frozen before the run)
**Artifacts:** [`phase5-metrics.json`](./phase5-metrics.json),
[`phase5-frontier-frames.json`](./phase5-frontier-frames.json),
[`phase5-recovered-raw.json`](./phase5-recovered-raw.json) (rebuilt from the
stage logs), [`figures/fig5-loop-count-wall.svg`](./figures/fig5-loop-count-wall.svg)
**Runners:** [`scripts/run_phase5_colab.py`](../scripts/run_phase5_colab.py),
assembler [`scripts/assemble_phase5.py`](../scripts/assemble_phase5.py),
CPU hook harness [`scripts/dev_check_phase5.py`](../scripts/dev_check_phase5.py)

## TL;DR — the honest result

- **The loop-count wall was not broken.** On the pre-registered selection set
  (Phase 1–3 prompts, n=100), every layer-wise anchoring setting that avoids
  the Loop-3 collapse — β ∈ {0, 0.25, 0.5, 0.75} — reproduces the stock
  Loop-2 answer **exactly**: contains 0.78, the same 3.27 decoding steps per
  prompt, the same greedy tokens. β = 1.0 is stock Loop 3: **0.00** contains
  and 10 decode steps on every prompt. In other words the anchoring does not
  make Loop 3 *compute* better; it makes Loop 3 **re-emit Loop 2**.
- **Damped recurrence is strictly worse.** Blending the Loop-3 entry toward
  the Loop-2 entry gives 0.05 / 0.01 / 0.08 (γ = 0.25 / 0.5 / 0.75). At Loop 4
  it is better but still below Loop 2 (0.56 at γ=0.5, 0.75 at γ=0.75).
- **Per-loop blending (readout mix) saturates at the same wall.** ρ ≥ 0.75
  reproduces the Loop-2 answer family (0.77–0.78); smaller mixes degrade.
- **Held-out evaluation and the halting benchmark did not run.** Held-out
  baselines were measured (stock Loop 1 **0.20**, stock Loop 2 **0.77**) and
  are reported; **no variant, null or halting number exists on the held-out
  set**, and no claim is made for any of them.
- **Compute: 354.15 → 345.90 = 8.25 CU against a hard cap of 8.0** (0.25 CU
  over). Most of it went to four harness faults, not to science (see §5).

## 1. Pre-registered protocol (what was supposed to happen)

Written before the run and unchanged:

- **Selection** on `prompts/prompts.json` (n=100, Phase 1–3 set); **evaluation**
  once on `prompts/prompts_heldout.json` (n=100, the Phase-4 hash-disjoint set).
- **Three generalisations of DiscoLoop**, each targeting loops 3 and 4 from the
  Loop-2 reference: layer-wise residual anchoring (LRA, `out ← anchor + β(out −
  anchor)` per physical layer), damped recurrence (DR, entry-side blend), and
  per-loop blend (PLB, `p ← (1−ρ)p_target + ρp_source` at the readout).
- Claim rule: paired per-prompt bootstrap CI (10,000 reps, seed 777) of the
  contains difference vs stock Loop 2 must exclude 0; a variant is
  "content-bearing" only if it also beats the norm-matched random-direction and
  randomised-anchor nulls.
- Task B: per-decode-step cascade — run Loop 1, halt on an entropy threshold,
  otherwise re-run the prefix at Loop 2 (H2) or Loop 3 with the Task-A winner
  (H3) — with measured wall clock, not FLOPs.

## 2. What actually ran

| Block | Status | Numbers |
|---|---|---|
| Smoke (call structure, hook sanity, forward timing) | complete | 1/2/3/4-loop forward 39.6 / 73.2 / 106.3 / 139.6 ms; `norm` called once per loop, `lm_head` **once per forward** |
| LRA loop 3 grid (β 0…1) | complete | 0.78 / 0.78 / 0.78 / 0.78 / 0.00 |
| LRA loop 4 grid (β 0…1) | **not run** | — |
| DR loop 3 grid (γ 0.25/0.5/0.75) | complete | 0.05 / 0.01 / 0.08 |
| DR loop 4 grid (γ 0.5/0.75) | complete | 0.56 / 0.75 |
| PLB loop 3 (ρ 0.5/0.75/0.9/1.0) | complete | 0.77 / 0.78 / 0.78 / 0.78 |
| PLB loop 4 (ρ 0.5/0.75/1.0) | complete | 0.77 / 0.78 / 0.78 |
| Held-out variant + null eval | **not run** | — |
| Task B halting sweep and timing | **not run** | — |

Selection-set references in the same session: stock Loop 1 **0.22**, stock
Loop 2 **0.78**. Held-out references measured before the VM was reclaimed:
stock Loop 1 **0.20**, stock Loop 2 **0.77**.

The per-prompt records behind the selection table were lost when the VM was
reclaimed, so the numbers above come from the runner's own stage log and are
reproduced verbatim in
[`phase5-recovered-raw.json`](./phase5-recovered-raw.json). No confidence
interval is drawn for them: a CI needs the per-prompt pairs, and those are
gone. The held-out baselines are n=100 point estimates.

## 3. Task A — why the wall does not move

The three families answer the question differently, and the answers agree:

1. **Output-side anchoring (LRA) is a no-op detector.** With β < 1 every
   physical layer's Loop-3 output is pulled to its Loop-2 counterpart. The
   induction is exact: layer 0's output equals Loop 2's, so layer 1's input is
   unchanged, so its output can be matched too, and so on — the final state
   equals Loop 2's final state bit-for-bit, and the logits reproduce it
   (smoke check: max |Δlogit| = 0.0 at β=0). Loop 3 therefore contributes
   exactly zero new information in this regime, which is precisely what
   0.78-and-same-token-counts means.
2. **Entry-side damping (DR) is not a cure.** Blending only the Loop-3 entry
   leaves the 22 layers free to diverge from that entry, and they do: 0.01–0.08.
   This replicates the Phase 2–3 finding that the Loop-3 failure is a
   direction/distribution failure, not a scale or entry problem.
3. **Readout mixing (PLB) is a weighted average of a good and a bad answer.**
   At ρ ≥ 0.75 the mix is dominated by the Loop-2 distribution and reproduces
   its greedy path; below that the Loop-3 distribution drags it off the answer.

So the honest reading of Phase 4's DiscoLoop result stands and sharpens: the
"cure" is **anchoring Loop 3 to the Loop-2 answer**, and every generalisation
that removes the catastrophe does so by making Loop 3 stop contributing. The
wall at 0.78 on the selection set (0.77 held-out) is not a tuning problem that
a better β/γ/ρ fixes; on this checkpoint the extra loops carry no usable
computation for these prompts.

Practical consequence for the frontier ambition: beating stock Loop 2 with
extra loops on this model needs a change to *what* the extra loop computes
(training, or a different edit family than norm-matched re-injection), not a
better schedule on the same re-injection.

## 4. Task B — implemented, unit-checked, not measured

There are **no accuracy, speed or exit-rate numbers** for adaptive per-token
halting, because the held-out decode runs that produce them were cut by the
cap. What exists:

- `greedy_adaptive()` in the runner: per decode step run Loop 1; if the
  next-token entropy is below τ emit its argmax, otherwise re-run the prefix at
  Loop 2 (H2) or Loop 3 with the Task-A anchoring (H3), timing the whole decode
  with CUDA synchronisation.
- `stage_halt_direct()`: the measurement stage for fixed absolute τ values
  (descriptive sweep; no threshold fitted on the held-out set).
- `scripts/dev_check_phase5.py`: a CPU fake-model harness with 20 checks,
  including the two endpoints that matter — τ = +∞ reproduces stock Loop-1
  tokens and τ = −∞ reproduces stock Loop-2 tokens exactly, and the hard path
  with β = 0 reproduces the Loop-2 decode token-for-token.

The cost model is unchanged by the failed run: a cascade pays 1 forward for an
easy token and 1 + D for a hard one, so H2 beats Loop 2 in wall clock only when
fewer than half of the emitted tokens are "hard", and H3 only under a third.
That arithmetic is stated as arithmetic, not as a measurement.

## 5. GPU accounting and teardown

Pre-launch: **354.15 CU**, Usage 0.00/hr, Active assignments **0 verified
twice**, no sessions. Post-teardown: **345.90 CU**, Usage 0.00/hr, Active
assignments **0 verified twice**, `No active sessions found on server`.

**Spend: 354.15 → 345.90 = Δ 8.25 CU** against a hard cap of 8.0 — **0.25 CU
over**, ≈ 3.0 h of metered L4 time for ~40 min of intended compute.

| Session | Outcome | CU |
|---|---|---|
| `loopscope-p5` | `argparse` rejected the kernel argv (`-f kernel.json`); the cell never printed and the CLI never returned | 2.73 |
| `loopscope-p5b` | smoke + LRA-3 grid; the CLI connection was lost mid-chunk | 1.60 |
| `loopscope-p5c` | sentencepiece/protobuf ABI fault, then a wedged kernel | 0.70 |
| `loopscope-p5d` | DR/PLB grids + held-out stock baselines; **VM reclaimed mid-eval** | 1.30 |
| `loopscope-p5e` | child ran transformers 5.24.1 (the Phase-1 NaN version) so the eval produced zeros; stopped at the cap | 1.92 |

The overrun is the direct cost of those five restarts. The teardown itself was
clean and verified twice.

## 6. Deviations from the pre-registration

1. **LRA loop-4 grid not run** (cap). The loop-4 pick is β = 0.0, chosen
   *a priori* as the one setting with a defined semantics (exact replica), not
   selected on performance.
2. **Held-out variant evaluation and both null families not run** (cap).
3. **Task B not run** (cap); the protocol and code exist, and the CPU harness
   verifies the endpoints.
4. **Halting thresholds** were re-specified to fixed absolute nats (`stage_
   halt_direct`) because the selection-set stock-1 records were lost with the
   VM; that stage also never ran, so the change is moot.
5. **Selection table recovered from logs** rather than from the checkpoint
   JSONs; per-prompt records and therefore CIs are unavailable for it.
6. **Tie-breaking** inside a family (all β ≤ 0.75 tie at 0.78) follows the
   pre-registered rule: the setting closest to the stock end (least invasive).

## 7. Limitations

- Single model, single selection set; no held-out test of any Phase-5 variant.
- The selection table is n=100 point estimates without CIs (records lost).
- LRA loop 4 unmeasured; DR loop 4 measured only at two γ values.
- No statement is possible about whether a *trained* recurrence, a different
  anchoring basis, or a learned exit head would break the wall. Nothing here
  is evidence against those; it is evidence against post-hoc re-injection
  schedules on this frozen checkpoint.
- Timing statements are batch-1, `use_cache=False`, prefill-heavy.

## 8. Related work — where this sits

- **arXiv:2609.01924 (per-iteration Jacobian lens).** Their result that Loop-2
  edits survive to the output only 18.7% of the time predicts exactly what we
  measure from the other side: an edit that *forces* Loop 3 to equal Loop 2
  leaves nothing for Loop 3 to contribute. Our β sweep is a clean causal
  version of their "later loops rebuild/cancel state".
- **arXiv:2610.18127 (monitoring across 8 looped models).** The "token mostly
  decided in iterations 1–2" finding matches the 0.78-and-identical-tokens
  behaviour we see; our contribution is narrower (a norm-matched re-injection
  schedule) and does not bear on their monitoring protocol.
- **arXiv:2612.14712 (learned exit heads).** Nothing in this report tests a
  learned exit head. Our halting block did not run, so we add no evidence for
  or against DMO-style halting.
- **arXiv:2608.24335 (SteerCheck).** The null controls we pre-registered for
  the Phase-5 variants are the same discipline Phase 4 applied to the layer-19
  direction; they were not executed here, which weakens this phase, and the
  report says so rather than borrowing Phase 4's controls.

## 9. Viewer

A fifth scene, **LoopScope P5 (Frontier)**, was added to the shared zero-build
viewer (`flybrain/web/`): the loop-count wall as a bar chart with the stock
Loop-2 reference line, a halting panel that states plainly that the sweep was
not run, an accuracy-vs-wall-clock panel showing only the measured held-out
baselines, and a caveat HUD that carries the honest negatives and the
pre-registration note. The right-hand table lists every condition with its
selection-set value and paired difference vs stock Loop 2. The four existing
scenes are untouched and still switch; QA (`reports/viewer-qa/qa-phase5.py`)
passes with **zero console errors, zero page errors and zero failed requests**
and screenshots all five scenes.

*End of Phase 5. No further LoopScope GPU work was started; the Continuous-SLM
demo was not touched.*
