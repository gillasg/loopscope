# LoopScope Stage 0 — "The Faithful Loop" setup note (Inkling 2 Mini / TML-d24-varloop-research)

**Date:** 2026-12-11 · **Scope:** setup only — no benchmark, no sweeps. Stops at the gate.
**Prior state carried in:** Phase 6 (`phase6-lenses.md`) closed the 3-lens head-to-head on
Nanbeige4.3-3B under the load-bearing `transformers==4.51.1` pin (Jacobian sketch degenerate,
Patchscope band replicates). Nothing in Phases 1–6 is rerun or modified by this stage.

## 1. Environment isolation (transformers ≥ 5.24, separate venv)

Verified recipe, executed for real in a disposable Colab L4 VM (system interpreter untouched —
version string re-checked after venv creation, see below):

```bash
# Colab fresh-VM system: python 3.13.18, torch 2.14.1+cu130, transformers 5.24.1 (shipped)
# Phase 5/6 sessions pin the SYSTEM env to transformers==4.51.1 in-VM; that pin is
# load-bearing for Nanbeige reproduction and must never be upgraded in place.
python3 -m venv --without-pip --system-site-packages /content/venv-stage0-t524
curl -sS https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
/content/venv-stage0-t524/bin/python /tmp/get-pip.py --quiet
/content/venv-stage0-t524/bin/pip install transformers==5.24.0
/content/venv-stage0-t524/bin/python -c "import transformers; print(transformers.__version__)"
# -> 5.24.0
```

- **Exact venv path (in-VM):** `/content/venv-stage0-t524` (created per session; the VM is
  disposable, so Stage 1 recreates it identically).
- **Why `--without-pip` + get-pip bootstrap:** Colab's `python3 -m venv` fails its ensurepip
  step on this image (`returned non-zero exit status 1`, attempt 2 below). The
  `--without-pip` + `bootstrap.pypa.io/get-pip.py` route works and was the path actually run.
- **Why `--system-site-packages`:** inherits the VM's `torch 2.14.1+cu130` (the same torch NDIF's
  servers run) instead of re-downloading CUDA torch; only `transformers==5.24.0` is installed
  into the venv and shadows the system copy inside it. Measured in-child:
  `VENV transformers 5.24.0 torch 2.14.1+cu130`, and the system interpreter afterwards still
  reported `SYSTEM_AFTER transformers 5.24.1` — the system env was not modified.
- **Why 5.24.0 exactly:** first release containing the `inkling2_loop` model class
  (`Inkling2LoopForConditionalGeneration`); also the version pinned on NDIF's servers
  (nnsight 0.8.4 / torch 2.14.1 / transformers 5.24.0, per the looped-lens-challenge
  `pyproject.toml` in `/home/dev/code/sandbox/looped-lens-challenge/`), so locally-built
  traces and NDIF traces see identical module trees.
- **Two load gotchas found by measurement (bake into Stage 1):**
  1. `attn_implementation="sdpa"` is rejected: *"Inkling2LoopForConditionalGeneration does not
     support an attention implementation through …scaled_dot_product_attention yet"* — load
     with `attn_implementation="eager"` (attempt 3 failed at 0.0 GB allocated on this).
  2. transformers 5.24.0 warns `Unknown quantization type, got modelopt … Hence, we will skip
     the quantization` for this checkpoint's `quantization_config`; the custom NVFP4/MXFP8
     expert tensors are handled by the model's own modeling code via `hf_quant_config.json`,
     not by a transformers quantizer. Do not "fix" this by deleting `quantization_config`.

## 2. Resolved model ids (weights · config · tokenizer), SHAs, licence

Both canonical repos resolved on the first try via the HF API (`GET /api/models/<id>` → 200,
no 404s); the ids below are the exact strings to pin. The lowercase spelling
`thinkingmachines/inkling-2-mini` used in NDIF blog code resolves to the same repo.

| Repo id | Revision SHA (pin this) | Licence | Config verified in-venv |
|---|---|---|---|
| `thinkingmachines/Inkling-2-Mini` | `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` | Apache-2.0 | ✅ `AutoConfig` OK |
| `thinkingmachines/TML-d24-varloop-research` | `422ff4f8301c1e26ffbc3ec999a16f4bb450e78c` | Apache-2.0 | ✅ `AutoConfig` + `AutoProcessor` OK |

- Both: `architectures=["Inkling2LoopForConditionalGeneration"]`, `model_type=inkling2_loop`,
  pipeline `image-text-to-text`, library `transformers`. Tokenizer/processor:
  `Inkling2Processor` wrapping `TokenizersBackend` (vocab_size 199998 reported by the
  tokenizer backend; config `vocab_size=201024`), files present in each repo:
  `config.json`, `model.safetensors.index.json`, `tokenizer.json` (26.2 MB),
  `tokenizer_config.json`, `special_tokens_map.json`, `processor_config.json`,
  `tiktoken/tokenizer.model`, `hf_quant_config.json`, `generation_config.json`,
  `chat_template.jinja`, plus weights (below) and a separate `mtp.safetensors` (0.64 GB,
  multi-token-prediction head — not part of the main load attempt).
- **The two repos differ (config diff, measured):** identical architecture/weights layout;
  text-config `loop_config.is_varloop` is `false` (Inkling 2 Mini, fixed) vs `true`
  (TML-d24-varloop-research, pass count choosable at inference), plus a
  `tool_call_author_name_mode` key. Everything else in `config.json` is the same.
- **Config (identical for both):** text `hidden_size=2304`, `num_hidden_layers=24`,
  `vocab_size=201024`, 24 attention heads / 8 KV heads, `head_dim=128`,
  128 routed experts, 8 experts/token, `intermediate_size=1152`, `sconv_kernel_size=4`,
  `n_layers_per_attn_res_block=6`; vision tower hidden 1024, 23 layers, 16 heads.
  `loop_config = {core_start: 6, core_end: 18, num_passes: 3, gate_rank: 64, is_varloop: …}`:
  prelude layers 0–5 once, middle layers 6–17 looped (3 passes ⇒ 48 layer-visits/token),
  final layers 18–23 once. TML-d24 was trained at 1–5 passes (post-trained at 3).
- **Parameter count:** 26,388,646,440 total parameter elements (≈26.4B; HF safetensors
  metadata: BF16 1.93B, FP8-E4M3 4.08B, packed U8 20.38B, F32 0.25M). Vendor figures:
  26.4B total, 3.4B active at 1 pass, +≈1.0B effective active per extra pass
  (5.4B at 3 passes). There is **no single residual stream**: state at a visit is split
  across the active 6-layer block, completed 6-layer blocks, and (passes ≥2) the
  cross-pass message bank — any Stage-1 patch must move all three components.
- **Weights on disk:** `model-00001-of-00001.safetensors` 19,526,019,168 B (19.53 GB;
  experts NVFP4, last four layers MXFP8, remainder BF16) + `mtp.safetensors` 635,801,416 B
  = 20.16 GB total. Expert tensors are custom-packed (`…experts.w13_weight` +
  `_amax`/`_scale`/`_outer_scale_denominator`), 1,244 tensors indexed.

## 3. 4-bit load feasibility on a 24 GB L4 — measured: does NOT fit

Card: Colab L4, `torch.cuda` total 23.659 GB (22.03 GiB usable per torch's OOM message).
Native checkpoint load (`AutoModelForImageTextToText.from_pretrained(…, revision=<SHA>,
dtype="auto", device_map="cuda", attn_implementation="eager")`, TML-d24), three attempts:

| Attempt | Outcome | Numbers (verbatim from child) |
|---|---|---|
| sdpa load | `ValueError` before allocation | peak_allocated 0.0 GB — wrong attn impl (§1) |
| eager, default allocator | `OutOfMemoryError` during load | peak_allocated **22.37 GB**, allocated 20.10 GB, reserved 22.39 GB; tried +1.27 GiB with 983 MiB free |
| eager + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | `OutOfMemoryError` at the very end of load | peak_allocated **23.23 GB**, allocated 22.25 GB (torch: 21.57 GiB allocated, 224.81 MiB reserved-unallocated); tried +28 MiB with **29.12 MiB free** |

**Verdict: the native 4-bit (NVFP4/MXFP8) load does not fit a 24 GB L4 in transformers.**
The packed weights alone (20.16 GB on disk) expand to >21.5 GiB allocated by load end —
the card is exhausted *before any forward pass*, leaving nothing for activations, the
48-visit KV caches, or dequant workspace. This matches the vendor requirement
("at least 32 GB of GPU or unified memory", model card §2) and the earlier feasibility
audit (`docs/mech-interp-feasibility.md`: 19.53 GB checkpoint, 32 GB+ recommended).

Calculated footprints for the alternatives (26,388,646,440 params):

- **BF16 dequantized:** 52.78 GB — no.
- **Hypothetical uniform bitsandbytes-NF4 requantization:** 13.19 GB raw + scales/overhead
  + any BF16-kept tensors (e.g. the 463M-param embedding/head at BF16 = 0.93 GB) ⇒
  ≈14–16 GB weights — would fit, **but is not loadable from this checkpoint as-is**: the
  experts are custom NVFP4-packed tensors, not standard Linear weights; NF4 requantization
  would require dequantizing to BF16 first (≈52.8 GB host RAM transient) and would replace
  the MoE expert modules with bnb wrappers, changing the very hook/patch semantics Stage 1
  exists to test. Not attempted (and not recommended as the faithful path).
- **GGUF Q4_K_M via llama.cpp** (`unsloth/Inkling-2-Mini-GGUF`, 16.6 GB): fits an L4, but
  gives black-box generation only — no per-visit hooks. Useless for Stage 1.
- **CPU offload** (`device_map="auto"` spilling experts to host RAM): would load, at the
  cost of per-token PCIe expert traffic and messy patch semantics. Not recommended.

**Stage-1 consequence: run white-box work on NDIF (§4), not on a local L4.** A local GPU
would need ≥32 GB VRAM (e.g. RTX 5090 class) using the §1 venv recipe unchanged.

## 4. NDIF / nnsight remote white-box — exact requirements

- **Signup URL:** https://login.ndif.us — create a free account, copy the API key.
  Save it with `nnsight login` (writes `~/.config/nnsight/config.yaml`), or
  `export NDIF_API_KEY=…`, or `CONFIG.API.APIKEY = …` in-process; verify with
  `nnsight whoami` (prints the account's access tags).
- **Key required for these models? Yes — for any remote trace, both models.** NDIF's own
  Inkling post loads both hosted models with a key
  (`CONFIG.set_default_api_key("YOUR_NDIF_API_KEY")`, `TransformersModel(…, remote=True)`;
  requires `nnsight==0.8.3/0.8.4` + `transformers>=5.24.0` client-side — use the §1 pins
  with `nnsight==0.8.4`). No account was created and no CAPTCHA was touched in this stage.
- **Trusted access / gated approval needed? Not for Stage 1's core operations.** Any key can
  read/write activations, `.source`, generation, sessions, `model.edit()`, LoRA adapters,
  and run `loss.backward()` reading `.grad` of activations. **Trusted access** (granted by
  the NDIF team; ask on https://discord.gg/6uFJmCSwW7 stating the need) is required only
  for: reading model **weight values**, changing weights / optimizers over model params,
  weight gradients, `torch.autograd.grad` / `create_graph=True` / hooks on model-read
  values, and loading `trust_remote_code` models (not these — the class ships in
  transformers 5.24.0). Note the older Inkling blog's steering snippet reads an
  `lm_head.weight` row (weight values ⇒ trusted) and its gradient snippet uses `.grad`
  (allowed); Stage 1 donor-swap avoids weight reads entirely by transporting saved
  activations between traces, so a standard free key suffices. No per-model gated approval
  exists for either repo (both Apache-2.0, ungated on HF; `trust_remote_code=false` on
  their NDIF deployments).
- **Unauthenticated/public readouts — tested one:** `GET https://api.ndif.us/status`
  answers **without any key** (200, full deployments JSON). Measured 2026-12-11:
  - `thinkingmachines/Inkling-2-Mini` (`image-text-to-text`, HOT, RUNNING, pinned,
    dtype bfloat16, execution_timeout 600 s): **21 replicas**, revision `main`.
    (Plus one stray WARM `text-generation` deployment of the same repo.)
  - `thinkingmachines/TML-d24-varloop-research`: **COLD** — listed on disk, not loaded;
    the first remote trace provisions/loads it (longer first job; there is no separate
    load call). `GET /whoami` unauthenticated returns `{"email":null,"tags":[]}`.
  No unauthenticated *model trace* exists — `remote=True` execution requires the key.
- **Pass-count caveat (varloop on NDIF):** locally `llm.config.loop_num_passes = p` sets
  the pass count per forward; remote requests run with the pass count configured on the
  hosted deployment (NDIF blog). Stage 1 must confirm the hosted TML-d24 pass count
  (checklist item, §5) rather than assuming `num_passes=3` from config.
- **If Angad grabs the free key, precise steps:** (1) https://login.ndif.us → sign up →
  copy API key; (2) in the §1-style venv: `pip install "nnsight==0.8.4" "transformers==5.24.0"`;
  (3) `nnsight login` and paste the key (or export `NDIF_API_KEY`); (4) sanity-check
  `nnsight whoami` + `nnsight.status()` until both repo ids appear; (5) only if a later
  test needs weight values / `autograd.grad`, request trusted access on the NDIF Discord.
  The key gates: all remote traces on both models, per-job time limits (600 s on the
  Inkling replicas), and account runtime allowance. It does **not** gate HF downloads
  (repos are public) or the public `/status` readout above.

## 5. READY-TO-RUN Stage 1 plan — 4-test causal faithfulness benchmark

Setup for all tests: NDIF `remote=True` sessions (chunked <600 s/job), both models pinned
by revision SHA (§2); prompts = paired clean/corrupt sets where donor and recipient differ
by exactly one entity/operand (CounterFact-style pairs, N=100 pairs, pre-registered);
patch = full visit state (active block + completed blocks + cross-pass messages/message
bank, per the NDIF patching pattern — never the active block alone); record at every
visit 0–47 (48 visits at 3 passes); paired bootstrap 95% CIs per visit and per pass.
First checklist item: confirm hosted TML-d24 `loop_num_passes` on NDIF before any varloop
run (Inkling is fixed at 3). Host-side client uses the §1 venv + `nnsight==0.8.4`; no
Colab CU is consumed by NDIF traces.

| # | Test | Concrete metric (per visit) | Control | Compute estimate (NDIF, 0 Colab CU) |
|---|---|---|---|---|
| 1 | **Donor-state swap** — donor (answer X) state patched into recipient (answer Y) at visit *v* | Flip rate: recipient final top-1 = X; mean Δlogprob(X−Y) at final token | Self-patch (donor→itself = identity, must be bit-identical output); final-visit patch sanity (must flip) | 100 pairs × (1 donor + 1 recipient trace) + 48 patched traces/pair ≈ 5,000 short forwards ≈ 30–60 min queued across 21 Inkling replicas |
| 2 | **Prompt ablation** — key entity masked/replaced ("someone") in the *same* prompt; then donor patch rescue | Δlogprob(correct answer) intact − ablated; rescue Δlogprob after patch | Length-matched benign edit (synonym/format) expecting ≈0 Δ | 100 × (intact + ablated + patched@best-visit) ≈ 300 traces + small sweep ≈ 300 patched traces ≈ 10–20 min |
| 3 | **Counterfactual edit** — minimal edit that changes the correct answer (entity/operand swap); edited-donor state patched into original at visit *v* | Edited-answer adoption rate (final top-1 = edited answer); mean Δlogprob(edited−original) | Patch from edited prompt at visit 0 (expect no adoption); norm-matched random patch (= test 4) | Mirrors test 1 on the edited pair set: ≈5,000 forwards ≈ 30–60 min |
| 4 | **Random-state floor** — Gaussian full state, norm-matched per component to the donor state (fixed seed), patched identically | Donor/edited-answer top-1 rate + mean correct-prob (expect ≈0, cf. Phase-6 logit floor 0.000) | Is the control for tests 1 & 3; plus permuted-donor (unrelated prompt's real state) as the stronger floor | 1 patched trace per (pair × visit) on a 20-pair subset ≈ 960 forwards ≈ 5–10 min |

Total Stage-1 estimate: ≈1.5–2.5 h of NDIF wall-clock (queued; chunk every job <600 s),
0 Colab CU, no local GPU — provided a free NDIF key is in place (§4). Decision rule
(pre-register before running): a visit/pass is called *causally faithful* only if
test-1/3 flip ≥ test-4 floor with the paired-bootstrap CI excluding the floor, and
test-2 ablation drops the answer that the same visit's patch restores.

## 6. GPU accounting and teardown

Accounts checked before any launch (both idle): `gillsdelhi` **141.94 CU, Active 0**;
`mac_pro` (via MacBook) **336.74 CU, Active 0**. Ran on `gillsdelhi` only (local creds);
`mac_pro` was queried read-only and never launched on.

Four wrapper runs, each with a bash `trap EXIT` teardown (stop session → two usage
readings → sessions list), a hard 1500 s exec timeout, inner heartbeat every 15 s, and a
1200 s child subprocess timeout:

1. `new --gpu L4` → backend HTTP 503 (no session, no charge).
2. Session created; venv `ensurepip` failure (§1) — no model work attempted.
3. Session created; venv + config/processor OK; load rejected on `sdpa` (§1) at 0.0 GB.
4. Eager load attempts (§3): OOM during load, twice (default allocator; expandable
   segments). No forward pass was ever reached — by design there is no benchmark here.

Final run's post-teardown readings, verbatim (both):

```
Current balance: 141.94 compute units
Usage rate: 0.00/hr
Active assignments: 0
```
```
Current balance: 141.94 compute units
Usage rate: 0.00/hr
Active assignments: 0
```
with `[colab] No active sessions found on server.` **Spend: 141.94 → 141.94 = Δ 0.00 CU**
against the 4.0 CU hard cap (each successful session lived ~2 min; balance unchanged at
every reading). `mac_pro` final check also Active 0 / 336.74 CU. No session remains
active on either account; the in-VM venv and downloaded weights died with their VMs.

**Gate stop:** Stage 0 ends here. Next action is Angad's free NDIF key (§4) or a ≥32 GB
local GPU (§3); Stage 1 (§5) starts only on that decision.

*End of Stage 0.*
