# LoopScope Phase 1 — PAUSED-CLEANLY (overnight, 2026-12-10)

> **Superseded 2026-12-10:** Phase 1 resumed and completed on `mac_pro`
> (`loopscope-p1r`, Δ1.87 CU, teardown verified 0×2). See
> `reports/phase1-nanbeige.md` + `reports/metrics.json`.

Status: **paused cleanly — no Colab attempts tonight after this stub.**
Orchestrator instruction: MacBook shut down overnight; do not retry the
MacBook. `mac_pro` credentials are **not present on the Oracle host**
(light check of `/home/dev/secure/colab-accounts/`: only
`gillsdelhi.json` there), so `loopscope-p1` could not be terminated from
here tonight. No other Colab account was touched.

## What is done

- Private repo `gillasg/loopscope` scaffolded at `/home/dev/code/loopscope`
  (`AGENTS.md` + `CLAUDE.md` symlink, `pyproject.toml`, `src/loopscope/`,
  `scripts/`, `tests/`, `prompts/prompts.json`, `.gitignore` — no weights).
- Deterministic 100 prompts: 34 arithmetic / 33 logic / 33 factual
  (`scripts/gen_prompts.py`, answers computed programmatically).
- Synthetic unit tests (prompts/scoring, lens math, fake-module hooks):
  11/11 pass locally and inside the Colab VM.
- Staged runner `scripts/run_phase1_colab.py`
  (capture / gen_full / gen_loop1 / gen_loop3 / donor / zero / tuned /
  smoke; stage selected via `LOOPSCOPE_STAGE` env because `colab exec`
  has no argv passing).

## GPU state at pause (unverified tonight — re-check first on resume)

- Account `mac_pro`, session `loopscope-p1` (L4), launched after verifying
  Active assignments: 0. Balance baseline at launch: **394.97 CU**.
- Active assignments after launch: 1 (this session).
- Smoke exec was interrupted by the MacBook shutdown
  (`RuntimeError: Connection was lost`) before any output; the local SSH
  client was then terminated. **No experiment results exist yet** — the
  smoke/capture outputs, if any were written, are only inside that VM.
- Risk: if the session is still alive it may idle-consume compute units
  at 2.73/hr until stopped/reused. First resume action must resolve it.

## Resume steps (in order)

1. Via the MacBook: `colab-acct mac_pro usage` and
   `colab-acct mac_pro sessions`. Record the CU balance (fresh baseline).
   - If `loopscope-p1` is alive: either reuse it (check
     `/content/loopscope_out/` for partial smoke artifacts; partial
     capture files are not usable as final results — re-run stages) or
     stop it (`colab-acct mac_pro stop -s loopscope-p1`) and verify
     Active assignments: 0 **twice**.
   - If it is gone: create a fresh one:
     `colab-acct mac_pro new -s loopscope-p1 --gpu L4`.
   - Idle-only rule still applies: if both accounts are busy, wait/prep.
2. Rebuild + upload sources:
   `tar czf loopscope_src.tar.gz --exclude=.git --exclude=__pycache__ src scripts prompts tests pyproject.toml AGENTS.md README.md`,
   `scp` to the MacBook, then
   `colab-acct mac_pro upload … /content/loopscope_src.tar.gz -s loopscope-p1`,
   untar into `/content/loopscope`, re-run the synthetic tests in-VM.
3. Smoke (downloads BF16 weights into the VM only):
   `scp scripts/run_phase1_colab.py` to MacBook `/tmp/ls_runner.py`, then
   `colab-acct mac_pro exec -s loopscope-p1 --timeout 0 --env LOOPSCOPE_STAGE=smoke -f /tmp/ls_runner.py`.
   Confirm the 3 printed generations look like plain answers. If the
   modeling code fails on the VM's transformers version, pin
   `transformers==4.51.1` in the VM and retry smoke.
4. Run stages in foreground chunks, downloading each output
   (`colab-acct mac_pro download /content/loopscope_out/<file> …`):
   `capture` → `gen_full` → `gen_loop1` → `gen_loop3` (reads
   `capture_lens.json` for the hard subset) → `donor` → `zero` → `tuned`.
5. Locally: `python3 scripts/assemble_report.py reports/_raw reports`
   → `reports/metrics.json` + `reports/loopscope-frames.json`; write
   `reports/phase1-nanbeige.md`.
6. Teardown: stop the session, verify Active assignments: 0 twice,
   record CU delta vs the step-1 baseline. Commit + push repo files only.
7. STOP after Phase 1 (no Phase 2). Final handback: GPU account, CU
   delta, 0x2 proofs, headline emergence/intervention numbers, commit SHA.
