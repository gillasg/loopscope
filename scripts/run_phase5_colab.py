#!/usr/bin/env python3
"""LoopScope Phase-5 runner for a Colab L4 VM (weights VM-only).

Stages (selected with LOOPSCOPE_STAGE; each saves JSON into LOOPSCOPE_OUT):
  smoke        versions, loop-call structure, forward timing 1..4 loops,
               hook sanity checks (beta=1 = stock, beta=0 = source replica,
               rho=1 = source distribution)
  select       Task A grid on the Phase 1-3 selection set (100 prompts)
  eval         Task A pre-registered picks + nulls on the held-out 100,
               evaluated once
  halt_select  Task B threshold sweep on the selection set
  halt_eval    Task B chosen threshold on the held-out 100 with real timing

Pre-registered plan: reports/phase5-preregistration.json (written before the
run, uploaded with the code). Manual greedy decode re-forwards the whole
short sequence each step (use_cache=False), exactly as Phases 1-4.
"""
import argparse
import json
import os
import sys
import time

SRC = os.environ.get("LOOPSCOPE_SRC", "/content/loopscope/src")
sys.path.insert(0, SRC)
OUT = os.environ.get("LOOPSCOPE_OUT", "/content/loopscope_out")
PROMPTS_PATH = os.environ.get("LOOPSCOPE_PROMPTS",
                              "/content/loopscope/prompts/prompts.json")
HELD_PATH = os.environ.get("LOOPSCOPE_PROMPTS_HELD",
                           "/content/loopscope/prompts/prompts_heldout.json")
PREREG_PATH = os.environ.get(
    "LOOPSCOPE_PREREG",
    "/content/loopscope/reports/phase5-preregistration.json")
MODEL_ID = "Nanbeige/Nanbeige4.3-3B"
NP = 22
MAX_NEW = 10
DEVICE = os.environ.get("LOOPSCOPE_DEVICE", "cuda")
SYNC = os.environ.get("LOOPSCOPE_NO_SYNC") != "1" \
    and DEVICE.startswith("cuda")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from loopscope.prompts import load_prompts, score_generation  # noqa: E402


def log(*a):
    print(*a, flush=True)


def save_json(name, obj):
    os.makedirs(OUT, exist_ok=True)
    tmp = os.path.join(OUT, name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, os.path.join(OUT, name))
    log("saved", name)


_HB = {"stage": "", "note": "", "t0": time.time()}


def heartbeat():
    """Heartbeat thread so a silent remote kernel is never a blind wait."""
    import threading

    def loop():
        while True:
            time.sleep(20)
            log(f"[hb] stage={_HB['stage']} note={_HB['note']} "
                f"elapsed={time.time() - _HB['t0']:.0f}s")
    threading.Thread(target=loop, daemon=True).start()


def load_prereg():
    with open(PREREG_PATH) as f:
        return json.load(f)


def load_model():
    import transformers
    log("t0 import ok", round(time.time() - _HB["t0"], 1))
    log("transformers", transformers.__version__, "torch", torch.__version__,
        "cuda", torch.cuda.is_available(),
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
    log("loading tokenizer", round(time.time() - _HB["t0"], 1))
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    log("tokenizer ok", round(time.time() - _HB["t0"], 1))
    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, trust_remote_code=True, torch_dtype=torch.bfloat16,
            attn_implementation="sdpa")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, trust_remote_code=True, dtype=torch.bfloat16,
            attn_implementation="sdpa")
    log("weights loaded", round(time.time() - _HB["t0"], 1))
    if next(model.parameters()).dtype != torch.bfloat16:
        model = model.to(torch.bfloat16)
    model = model.cuda().eval()
    log("param dtype", next(model.parameters()).dtype,
        "params(alloc GB)", round(torch.cuda.memory_allocated() / 1e9, 2))
    return tok, model


def parts(model):
    base = model.model
    return base, list(base.layers), base.norm, model.lm_head


def encode(tok, text):
    return tok(text, add_special_tokens=False)["input_ids"]


def correct_token_id(tok, expected):
    ids = tok(" " + expected, add_special_tokens=False)["input_ids"]
    return ids[0]


def set_loops(model, loops):
    model.config.num_loops = loops


def detect_head_per_loop(model, tok, prompt_text):
    base, layers, norm, head = parts(model)
    cnt = {"head": 0}
    h = head.register_forward_hook(
        lambda m, i, o: cnt.__setitem__("head", cnt["head"] + 1))
    old = model.config.num_loops
    set_loops(model, 2)
    try:
        with torch.no_grad():
            model(input_ids=torch.tensor([encode(tok, prompt_text)],
                                         device=DEVICE), use_cache=False)
    finally:
        set_loops(model, old)
        h.remove()
    return cnt["head"] == 2


# ------------------------------------------------------------------ hooks
class _Steer:
    def attach(self):
        raise NotImplementedError

    def detach(self):
        for h in getattr(self, "_h", []):
            h.remove()
        self._h = []

    def reset(self):
        raise NotImplementedError


class LayerAnchor(_Steer):
    """Layer-wise residual anchoring.

    On call index c of every physical layer: out <- anchor + beta*(out - anchor)
    where anchor is that layer's output during the source loop (call index
    `source`).  beta=0 makes the target loop an exact replica of the source
    loop; beta=1 is stock.

    null=None        real anchor
    null="rand_dir"  per-token norm-matched fixed-seed Gaussian direction
    null="rand_perm" dimension permutation of the real anchor (norms exact)
    """

    def __init__(self, layers, beta, source=1, targets=(2,), null=None,
                 seed=20261221):
        self.layers = list(layers)
        self.beta = float(beta)
        self.source = int(source)
        self.targets = tuple(targets)
        self.null = null
        self.seed = int(seed)
        self._h = []
        self._unit = [None] * len(self.layers)
        self._perm = None
        self.reset()

    def _null_anchor(self, anchor, li):
        if self.null is None:
            return anchor
        if self.null == "rand_perm":
            if self._perm is None:
                rng = np.random.default_rng(self.seed + 7)
                self._perm = torch.as_tensor(
                    rng.permutation(anchor.shape[-1]), device=anchor.device)
            return anchor.index_select(-1, self._perm)
        if self._unit[li] is None:
            g = torch.Generator(device="cpu")
            g.manual_seed(self.seed * 1000 + li)
            u = torch.randn(anchor.shape[-1], generator=g, dtype=torch.float32)
            u = u / u.norm().clamp_min(1e-9)
            self._unit[li] = u.to(anchor.device)
        scale = anchor.float().norm(dim=-1, keepdim=True)
        return (scale * self._unit[li].float().unsqueeze(0)).to(anchor.dtype)

    def _factory(self, li):
        def hook(module, inputs, output):
            c = self._calls[li]
            self._calls[li] += 1
            hidden = output[0] if isinstance(output, tuple) else output
            if c == self.source:
                self._src[li] = hidden.detach()
                return output
            if c in self.targets and self._src[li] is not None:
                anchor = self._null_anchor(self._src[li], li)
                new = anchor + self.beta * (hidden - anchor)
                self.applied += 1
                if isinstance(output, tuple):
                    return (new,) + tuple(output[1:])
                return new
            return output
        return hook

    def attach(self):
        for i, layer in enumerate(self.layers):
            self._h.append(layer.register_forward_hook(self._factory(i)))
        self.reset()
        return self

    def reset(self):
        self._calls = [0] * len(self.layers)
        self._src = [None] * len(self.layers)
        self.applied = 0


class EntryDamp(_Steer):
    """Damped recurrence: blend the input residual of the first layer.

    On the target loops' calls: in <- (1-gamma)*in + gamma*in_ref, where
    in_ref is the same input during the source loop.  gamma=1 replaces the
    entry with the source entry; gamma=0 is stock.
    """

    def __init__(self, first_layer, gamma, source=1, targets=(2,)):
        self.mod = first_layer
        self.gamma = float(gamma)
        self.source = int(source)
        self.targets = tuple(targets)
        self._h = []
        self.reset()

    def _pre(self, module, inputs):
        c = self._calls
        self._calls += 1
        if c == self.source:
            self._ref = inputs[0].detach()
            return None
        if c in self.targets and self._ref is not None:
            x = inputs[0]
            new = (1.0 - self.gamma) * x + self.gamma * self._ref
            self.applied += 1
            return (new,) + tuple(inputs[1:])
        return None

    def attach(self):
        self._h.append(self.mod.register_forward_pre_hook(self._pre))
        self.reset()
        return self

    def reset(self):
        self._calls = 0
        self._ref = None
        self.applied = 0


def _matvec_chunked(W, x, chunk=16384):
    """logits = W @ x for a single (hid,) fp32 vector, chunked in bf16."""
    V = W.shape[0]
    out = torch.empty(V, dtype=torch.float32, device=x.device)
    for s in range(0, V, chunk):
        out[s:s + chunk] = W[s:s + chunk].float() @ x
    return out


class LogitBlend(_Steer):
    """Per-loop blend of next-token distributions.

    Captures the source loop's readout vector at the final norm (call index
    `source_norm`) and, at the target loop's lm_head call, replaces the last
    position's logits with log((1-rho)*p_target + rho*p_source).
    """

    def __init__(self, norm, lm_head, rho, head_per_loop=True, source_norm=1,
                 targets=(2,)):
        self.norm = norm
        self.head = lm_head
        self.rho = float(rho)
        self.head_per_loop = bool(head_per_loop)
        self.source_norm = int(source_norm)
        self.targets = tuple(targets)
        self.W = lm_head.weight.detach()
        self._h = []
        self.reset()

    def _norm_hook(self, module, inputs, output):
        c = self._norm_calls
        self._norm_calls += 1
        if c == self.source_norm:
            self._src = output.detach()[0, -1, :].float()
        return output

    def _head_hook(self, module, inputs, output):
        c = self._head_calls
        self._head_calls += 1
        apply = (c in self.targets) if self.head_per_loop else True
        if self._src is None or not apply:
            return output
        p_src = torch.softmax(_matvec_chunked(self.W, self._src), dim=-1)
        p_tgt = torch.softmax(output[0, -1, :].float(), dim=-1)
        mix = (1.0 - self.rho) * p_tgt + self.rho * p_src
        new = output.clone()
        new[0, -1, :] = torch.log(mix.clamp_min(1e-30)).to(output.dtype)
        self.applied += 1
        return new

    def attach(self):
        self._h.append(self.norm.register_forward_hook(self._norm_hook))
        self._h.append(self.head.register_forward_hook(self._head_hook))
        self.reset()
        return self

    def reset(self):
        self._norm_calls = 0
        self._head_calls = 0
        self._src = None
        self.applied = 0


class DiscoRelEntry(_Steer):
    """Phase-4 DiscoLoop baseline: add the lm_head expectation of the
    loop-2 readout back into the state entering loop 3 at relative norm 1.0.
    """

    CHUNK = 16384

    def __init__(self, norm, lm_head_weight, rel=1.0):
        self.norm = norm
        self.W = lm_head_weight.detach()
        self.rel = float(rel)
        self._h = []
        self.reset()

    def _project(self, state):
        shape = state.shape
        x = state.float().reshape(-1, shape[-1])
        V = self.W.shape[0]
        lg = torch.empty(x.shape[0], V, dtype=torch.float32, device=x.device)
        for start in range(0, V, self.CHUNK):
            w = self.W[start:start + self.CHUNK].float()
            lg[:, start:start + self.CHUNK] = x @ w.T
        p = torch.softmax(lg, dim=-1)
        acc = torch.zeros_like(x)
        for start in range(0, V, self.CHUNK):
            w = self.W[start:start + self.CHUNK].float()
            acc += p[:, start:start + self.CHUNK] @ w
        return acc.reshape(shape).to(state.dtype)

    def _hook(self, module, inputs, output):
        idx = self._call
        self._call += 1
        if idx != 1:
            return output
        proj = self._project(output)
        scale = (output.float().norm(dim=-1, keepdim=True) /
                 proj.float().norm(dim=-1, keepdim=True).clamp_min(1e-9))
        self.applied += 1
        return output + (self.rel * scale * proj).to(output.dtype)

    def attach(self):
        self._h.append(self.norm.register_forward_hook(self._hook))
        self.reset()
        return self

    def reset(self):
        self._call = 0
        self.applied = 0


# ------------------------------------------------------------- generation
def _sync():
    if SYNC:
        torch.cuda.synchronize()


def _forward(model, ids):
    _sync()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids], device=DEVICE),
                    use_cache=False)
    _sync()
    return out, time.perf_counter() - t0


def greedy(tok, model, prompt_ids, loops=2, steerers=(), max_new=MAX_NEW,
           want_probs=False):
    """Stock greedy decode. Returns (tokens, step_seconds, step_probs)."""
    eos = tok.eos_token_id
    old = model.config.num_loops
    set_loops(model, loops)
    cur = list(prompt_ids)
    gen, secs, probs = [], [], []
    try:
        for _ in range(max_new):
            for s in steerers:
                s.reset()
            out, dt = _forward(model, cur)
            secs.append(dt)
            lg = out.logits[0, -1].float()
            if want_probs:
                p = torch.softmax(lg, dim=-1)
                probs.append({"top_prob": float(p.max().item()),
                              "entropy": float(
                                  -(p * torch.log(p.clamp_min(1e-30))).sum().item())})
            nxt = int(lg.argmax().item())
            gen.append(nxt)
            cur.append(nxt)
            if nxt == eos or "\n" in tok.decode([nxt]):
                break
    finally:
        set_loops(model, old)
    return gen, secs, probs


def greedy_adaptive(tok, model, prompt_ids, tau_h, hard_loops, hard_steerers,
                    max_new=MAX_NEW):
    """Per-token halting: loop 1 first; if entropy > tau_h re-run the prefix at
    hard_loops with the hard-path intervention. Returns tokens, per-step
    records and the measured wall time of the whole decode."""
    eos = tok.eos_token_id
    old = model.config.num_loops
    cur = list(prompt_ids)
    gen, steps = [], []
    t_start = time.perf_counter()
    try:
        for _ in range(max_new):
            set_loops(model, 1)
            for s in hard_steerers:
                s.reset()
            out, dt1 = _forward(model, cur)
            lg = out.logits[0, -1].float()
            p = torch.softmax(lg, dim=-1)
            ent = float(-(p * torch.log(p.clamp_min(1e-30))).sum().item())
            top_p = float(p.max().item())
            nxt = int(lg.argmax().item())
            path = 1
            dt2 = 0.0
            if ent > tau_h:
                set_loops(model, hard_loops)
                for s in hard_steerers:
                    s.reset()
                out2, dt2 = _forward(model, cur)
                nxt = int(out2.logits[0, -1].argmax().item())
                path = hard_loops
            steps.append({"entropy": ent, "top_prob": top_p,
                          "exit_loop": path, "t1": round(dt1, 5),
                          "t2": round(dt2, 5), "token": nxt})
            gen.append(nxt)
            cur.append(nxt)
            if nxt == eos or "\n" in tok.decode([nxt]):
                break
    finally:
        set_loops(model, old)
    return gen, steps, time.perf_counter() - t_start


def run_gen_set(prompts, tok, model, loops, indices, tag, steerers=(),
                max_new=MAX_NEW, want_probs=False):
    recs = []
    t0 = time.time()
    for k, idx in enumerate(indices):
        p = prompts[idx]
        _HB["note"] = f"{tag} {k + 1}/{len(indices)}"
        for s in steerers:
            s.attach()
        t_wall = time.perf_counter()
        try:
            gen, secs, probs = greedy(tok, model, encode(tok, p["prompt"]),
                                      loops=loops, steerers=steerers,
                                      max_new=max_new, want_probs=want_probs)
        finally:
            for s in steerers:
                s.detach()
        wall = time.perf_counter() - t_wall
        text = tok.decode(gen, skip_special_tokens=True)
        rec = {"index": idx, "id": p["id"], "category": p["category"],
               "subtype": p.get("subtype"), "expected": p["expected"],
               "generated": text, "n_decode_steps": len(gen),
               "generated_token_ids": gen,
               "step_seconds": [round(s, 5) for s in secs],
               "seconds": round(float(np.sum(secs)), 5),
               "wall_s": round(wall, 5),
               **score_generation(text, p["expected"])}
        if probs:
            rec["step_probs"] = probs
        recs.append(rec)
        if (k + 1) % 25 == 0:
            log(tag, k + 1, "/", len(indices), f"{time.time()-t0:.0f}s")
    return recs


def first_token_rows(prompts, tok, model, indices, loops, steerers=()):
    rows = []
    for idx in indices:
        p = prompts[idx]
        cid = correct_token_id(tok, p["expected"])
        for s in steerers:
            s.attach()
        old = model.config.num_loops
        set_loops(model, loops)
        try:
            out, _ = _forward(model, encode(tok, p["prompt"]))
        finally:
            set_loops(model, old)
            for s in steerers:
                s.detach()
        pr = torch.softmax(out.logits[0, -1].float(), dim=-1)
        rows.append({"index": idx, "top1_id": int(pr.argmax().item()),
                     "top1_correct": bool(int(pr.argmax().item()) == cid),
                     "correct_prob": float(pr[cid].item())})
    return rows


def rate(recs, key="contains"):
    return float(np.mean([bool(r[key]) for r in recs])) if recs else None


# ------------------------------------------------------------------ smoke
def stage_smoke(orig, held, tok, model):
    base, layers, norm, lm_head = parts(model)
    out = {"model": MODEL_ID, "n_layers": len(layers),
           "blocks": [type(l).__name__ for l in layers[:2]],
           "head": type(lm_head).__name__}
    counts = {}
    timings = {}
    cnt = {"layer": 0, "norm": 0, "head": 0}
    handles = [layers[0].register_forward_hook(
                   lambda m, i, o: cnt.__setitem__("layer", cnt["layer"] + 1)),
               norm.register_forward_hook(
                   lambda m, i, o: cnt.__setitem__("norm", cnt["norm"] + 1)),
               lm_head.register_forward_hook(
                   lambda m, i, o: cnt.__setitem__("head", cnt["head"] + 1))]
    try:
        for loops in (1, 2, 3, 4):
            set_loops(model, loops)
            cnt.update({"layer": 0, "norm": 0, "head": 0})
            ids = encode(tok, orig[0]["prompt"])
            _, dt = _forward(model, ids)
            counts[f"loops{loops}"] = dict(cnt)
            times = []
            for idx in range(2, 8):
                _, dt2 = _forward(model, encode(tok, orig[idx]["prompt"]))
                times.append(dt2)
            timings[f"loops{loops}"] = {
                "first_s": round(dt, 4),
                "mean_s": round(float(np.mean(times)), 4),
                "median_s": round(float(np.median(times)), 4)}
            log("SMOKE loops", loops, timings[f"loops{loops}"],
                counts[f"loops{loops}"])
    finally:
        for h in handles:
            h.remove()
        set_loops(model, 2)
    out["calls"] = counts
    out["timing"] = timings
    head_per_loop = counts["loops2"]["head"] == 2
    out["head_per_loop"] = head_per_loop

    idx = 0
    ids = encode(tok, orig[idx]["prompt"])
    set_loops(model, 1)
    with torch.no_grad():
        z1 = model(input_ids=torch.tensor([ids], device=DEVICE),
                   use_cache=False).logits[0, -1].float()
    set_loops(model, 2)
    with torch.no_grad():
        z2 = model(input_ids=torch.tensor([ids], device=DEVICE),
                   use_cache=False).logits[0, -1].float()
    set_loops(model, 3)
    with torch.no_grad():
        z3 = model(input_ids=torch.tensor([ids], device=DEVICE),
                   use_cache=False).logits[0, -1].float()

    def run_with(steerer, loops):
        steerer.attach()
        set_loops(model, loops)
        try:
            with torch.no_grad():
                z = model(input_ids=torch.tensor([ids], device=DEVICE),
                          use_cache=False).logits[0, -1].float()
        finally:
            steerer.detach()
        return z, steerer.applied

    a1, ap1 = run_with(LayerAnchor(layers, 1.0, source=1, targets=(2,)), 3)
    a0, ap0 = run_with(LayerAnchor(layers, 0.0, source=1, targets=(2,)), 3)
    ad, apd = run_with(LayerAnchor(layers, 0.25, source=1, targets=(2,),
                                   null="rand_dir"), 3)
    app, appp = run_with(LayerAnchor(layers, 0.25, source=1, targets=(2,),
                                     null="rand_perm"), 3)
    dr1, drp = run_with(EntryDamp(layers[0], 1.0, source=1, targets=(2,)), 3)
    bl1, blp = run_with(LogitBlend(norm, lm_head, 1.0,
                                   head_per_loop=head_per_loop,
                                   source_norm=1, targets=(2,)), 3)
    dc, dcp = run_with(DiscoRelEntry(norm, lm_head.weight, 1.0), 3)
    out["sanity"] = {
        "stock_top1": {"loop1": int(z1.argmax()), "loop2": int(z2.argmax()),
                       "loop3": int(z3.argmax())},
        "lra_beta1_maxdiff_vs_stock3": float((a1 - z3).abs().max().item()),
        "lra_beta1_top1_matches_stock3": bool(int(a1.argmax()) == int(z3.argmax())),
        "lra_beta0_top1": int(a0.argmax()),
        "lra_beta0_matches_stock2": bool(int(a0.argmax()) == int(z2.argmax())),
        "lra_rand_perm_changes_top1": bool(int(app.argmax()) != int(a0.argmax())),
        "lra_rand_dir_changes_top1": bool(int(ad.argmax()) != int(a0.argmax())),
        "entry_damp_gamma1_top1": int(dr1.argmax()),
        "entry_damp_gamma1_matches_stock2": bool(int(dr1.argmax()) == int(z2.argmax())),
        "plb_rho1_maxdiff_softmax_vs_stock2": float(
            (torch.softmax(bl1, -1) - torch.softmax(z2, -1)).abs().max().item()),
        "plb_rho1_top1_matches_stock2": bool(int(bl1.argmax()) == int(z2.argmax())),
        "disco_top1": int(dc.argmax()),
        "applied": {"lra_beta1": ap1, "lra_beta0": ap0, "lra_rand_dir": apd,
                    "lra_rand_perm": appp, "entry_damp": drp,
                    "plb": blp, "disco": dcp},
        "expected_applied": {"lra": len(layers), "entry_damp": 1,
                             "plb": 1, "disco": 1},
    }
    log("SANITY", json.dumps(out["sanity"], indent=1))
    for name, prompt in (("orig", orig[0]), ("held", held[0])):
        gen2, _, _ = greedy(tok, model, encode(tok, prompt["prompt"]), loops=2)
        gen3, _, _ = greedy(tok, model, encode(tok, prompt["prompt"]), loops=3)
        out["sanity"][f"gen2_{name}"] = tok.decode(gen2)
        out["sanity"][f"gen3_{name}"] = tok.decode(gen3)
    save_json("smoke_p5.json", out)
    return out


# --------------------------------------------------------------- task A
def build_condition(kind, cfg, mp):
    base, layers, norm, head, head_per_loop = mp
    if kind == "stock":
        return None, cfg["loops"]
    if kind == "lra":
        return LayerAnchor(layers, cfg["beta"], source=cfg["source"],
                           targets=tuple(cfg["targets"]),
                           null=cfg.get("null"),
                           seed=cfg.get("seed", 20261221)), cfg["loops"]
    if kind == "dr":
        return EntryDamp(layers[0], cfg["gamma"], source=cfg["source"],
                         targets=tuple(cfg["targets"])), cfg["loops"]
    if kind == "plb":
        return LogitBlend(norm, head, cfg["rho"],
                          head_per_loop=head_per_loop,
                          source_norm=cfg["source"],
                          targets=tuple(cfg["targets"])), cfg["loops"]
    if kind == "disco":
        return DiscoRelEntry(norm, head.weight, cfg["rel"]), cfg["loops"]
    raise ValueError(kind)


def run_condition(prompts, tok, model, mp, name, kind, cfg,
                  want_probs=False):
    steerer, loops = build_condition(kind, cfg, mp)
    return run_gen_set(prompts, tok, model, loops, list(range(len(prompts))),
                       name, steerers=(steerer,) if steerer else (),
                       want_probs=want_probs)


def grid_from_prereg(prereg):
    fam = prereg["task_a"]["families"]
    out = []
    for cell in ("lra3", "lra4", "dr3", "dr4", "plb3", "plb4"):
        g = fam["lra" if cell.startswith("lra") else
                "dr" if cell.startswith("dr") else "plb"]["grid_" + cell]
        loops = 3 if cell.endswith("3") else 4
        for key in ("beta", "gamma", "rho"):
            if key not in g:
                continue
            for val in g[key]:
                tag = str(val).replace(".", "")
                name = {"beta": "b", "gamma": "g", "rho": "r"}[key] + tag
                if key == "beta":
                    cfg = {"beta": val, "source": 1,
                           "targets": g["targets"], "loops": loops}
                    kind = "lra"
                elif key == "gamma":
                    cfg = {"gamma": val, "source": 1,
                           "targets": g["targets"], "loops": loops}
                    kind = "dr"
                else:
                    cfg = {"rho": val, "source": 1,
                           "targets": g["targets"], "loops": loops}
                    kind = "plb"
                out.append((f"{cell}_{name}", kind, cfg))
    return out


def _knob(name):
    """Numeric knob value encoded at the end of a condition name (b025 -> 0.25)."""
    import re
    m = re.search(r"_[bgr](\d+)$", name)
    if not m:
        return 0.0
    digits = m.group(1)
    # 0 -> 0.0, 05 -> 0.5, 025 -> 0.25, 10 -> 1.0, 09 -> 0.9
    return int(digits) / (10 ** max(0, len(digits) - 1))


def stage_select(orig, held, tok, model):
    prereg = load_prereg()
    base, layers, norm, lm_head = parts(model)
    head_per_loop = detect_head_per_loop(model, tok, orig[0]["prompt"])
    mp = (base, layers, norm, lm_head, head_per_loop)
    log("head_per_loop", head_per_loop)
    path = os.path.join(OUT, "select_p5.json")
    if os.path.exists(path):
        with open(path) as f:
            result = json.load(f)
    else:
        result = {"selection_set": "prompts.json (n=100)",
                  "head_per_loop": head_per_loop,
                  "conditions": {}, "configs": {}}
    idx = list(range(len(orig)))
    for name, loops, wp in (("stock1", 1, True), ("stock2", 2, False)):
        if name in result["conditions"]:
            continue
        result["conditions"][name] = run_gen_set(
            orig, tok, model, loops, idx, name, want_probs=wp)
        result["configs"][name] = {"kind": "stock", "loops": loops}
        save_json("select_p5.json", result)
        log("SELECT", name, "contains", rate(result["conditions"][name]))

    cells_env = os.environ.get("LOOPSCOPE_CELLS", "").strip()
    want_cells = set(cells_env.split(",")) if cells_env else None
    for name, kind, cfg in grid_from_prereg(prereg):
        if name in result["conditions"]:
            continue
        if want_cells is not None and name.split("_")[0] not in want_cells:
            continue
        try:
            recs = run_condition(orig, tok, model, mp, name, kind, cfg)
        except Exception as exc:
            result["conditions"][name] = {"error": repr(exc)}
            save_json("select_p5.json", result)
            raise
        result["conditions"][name] = recs
        result["configs"][name] = {"kind": kind, **cfg}
        save_json("select_p5.json", result)
        log("SELECT", name, "contains", rate(recs))

    picks = {}
    for cell in ("lra3", "lra4", "dr3", "dr4", "plb3", "plb4"):
        cands = [(n, rate(r)) for n, r in result["conditions"].items()
                 if n.startswith(cell + "_") and isinstance(r, list)]
        if not cands:
            continue
        # Pre-registered rule: highest selection contains, ties broken by the
        # setting closest to the stock end (beta/gamma/rho = 1), i.e. the least
        # invasive intervention.
        top = max(c for _, c in cands)
        tied = [(n, c) for n, c in cands if c >= top - 1e-9]
        best = max(tied, key=lambda t: _knob(t[0]))
        picks[cell] = {"name": best[0], "selection_contains": best[1],
                       "config": result["configs"][best[0]]}
    l3 = [(c, picks[c]) for c in ("lra3", "dr3", "plb3") if c in picks]
    if l3:
        fam, pick = max(l3, key=lambda t: t[1]["selection_contains"])
        picks["hard_path_loop3"] = {"from": fam, **pick}
    result["picks"] = picks
    result["finished"] = True
    save_json("select_p5.json", result)
    log("PICKS", json.dumps(picks, indent=1))
    return result


def stage_eval(orig, held, tok, model):
    prereg = load_prereg()
    with open(os.path.join(OUT, "select_p5.json")) as f:
        sel = json.load(f)
    base, layers, norm, lm_head = parts(model)
    mp = (base, layers, norm, lm_head, bool(sel.get("head_per_loop", True)))
    picks = sel["picks"]
    path = os.path.join(OUT, "eval_p5.json")
    if os.path.exists(path):
        with open(path) as f:
            result = json.load(f)
    else:
        result = {"evaluation_set": "prompts_heldout.json (n=100)",
                  "preregistration": prereg["task_a"]["claims"],
                  "conditions": {}, "configs": {}, "first_token": {}}
    result["picks_used"] = picks
    idx = list(range(len(held)))

    def run(name, kind, cfg, want_probs=False):
        if isinstance(result["conditions"].get(name), list):
            return result["conditions"][name]
        recs = run_condition(held, tok, model, mp, name, kind, cfg,
                             want_probs=want_probs)
        result["conditions"][name] = recs
        result["configs"][name] = {"kind": kind, **cfg}
        save_json("eval_p5.json", result)
        log("EVAL", name, "contains", rate(recs))
        return recs

    groups = os.environ.get("LOOPSCOPE_EVAL_GROUPS", "").strip()
    want = set(groups.split(",")) if groups else {"stock", "disco", "picks",
                                                  "nulls", "ft"}
    if "stock" in want:
        for loops in (1, 2, 3, 4):
            run(f"stock{loops}", "stock", {"loops": loops},
                want_probs=(loops == 1))
    if "disco" in want:
        run("disco_a10", "disco", {"rel": 1.0, "loops": 3})
    names = {}
    for cell in ("lra3", "lra4", "dr3", "dr4", "plb3", "plb4"):
        pick = picks.get(cell)
        if not pick:
            continue
        names[cell] = pick["name"]
        if "picks" in want:
            run(pick["name"], pick["config"]["kind"], pick["config"])
        if pick["config"]["kind"] == "lra" and "nulls" in want:
            for null, tag in (("rand_dir", "rd"), ("rand_perm", "rp")):
                null_cfg = dict(pick["config"])
                null_cfg["null"] = null
                run(f"{pick['name']}_{tag}", "lra", null_cfg)
    result["variant_names"] = names
    for loops in (1, 2):
        key = f"stock{loops}"
        if key in result["first_token"] or "ft" not in want:
            continue
        result["first_token"][key] = first_token_rows(
            held, tok, model, idx, loops)
        save_json("eval_p5.json", result)
        log("FT", key, float(np.mean(
            [r["top1_correct"] for r in result["first_token"][key]])))
    result["finished"] = True
    save_json("eval_p5.json", result)
    log("eval done")
    return result


# --------------------------------------------------------------- task B
def stage_halt_select(orig, held, tok, model):
    prereg = load_prereg()
    with open(os.path.join(OUT, "select_p5.json")) as f:
        sel = json.load(f)
    base, layers, norm, lm_head = parts(model)
    mp = (base, layers, norm, lm_head, bool(sel.get("head_per_loop", True)))
    path = os.path.join(OUT, "halt_select_p5.json")
    if os.path.exists(path):
        with open(path) as f:
            result = json.load(f)
    else:
        result = {"selection_set": "prompts.json (n=100)", "curve": {}}
    if "tau_grid" not in result:
        ent = sorted(s["entropy"] for r in sel["conditions"]["stock1"]
                     for s in r.get("step_probs", []))
        if not ent:
            raise RuntimeError("stock1 selection records carry no step_probs")
        qs = [float(x) for x in os.environ.get(
            "LOOPSCOPE_TAU_QS", "0.10,0.25,0.40,0.55,0.70,0.85").split(",")]
        result["tau_grid"] = [
            {"q": q, "tau_h": ent[min(len(ent) - 1, int(q * len(ent)))]}
            for q in qs]
        result["entropy_stats"] = {
            "n_steps": len(ent), "min": ent[0], "p10": ent[int(.1*len(ent))],
            "p50": ent[int(.5*len(ent))], "p90": ent[int(.9*len(ent))],
            "max": ent[-1]}
        result["stock2_contains"] = rate(sel["conditions"]["stock2"])
        result["stock1_contains"] = rate(sel["conditions"]["stock1"])
        result["selection_rule"] = prereg["task_b"]["selection_rule"]
        save_json("halt_select_p5.json", result)
    hard = sel["picks"]["hard_path_loop3"]
    result["hard_path"] = {"name": hard["name"], "config": hard["config"]}
    log("hard path", hard["name"], hard["config"])
    idx = list(range(len(orig)))

    for pol, depth in (("H2", 2), ("H3", hard["config"]["loops"])):
        only = os.environ.get("LOOPSCOPE_POLICY", "").strip()
        if only and pol != only:
            continue
        for g in result["tau_grid"]:
            key = f"{pol}_q{g['q']}"
            if key in result["curve"]:
                continue
            if pol == "H3":
                steerer, _ = build_condition(hard["config"]["kind"],
                                             hard["config"], mp)
                steerers = (steerer,) if steerer else ()
            else:
                steerers = ()
            for s in steerers:
                s.attach()
            rows = []
            t0 = time.time()
            try:
                for n, i in enumerate(idx):
                    p = orig[i]
                    gen, steps, wall = greedy_adaptive(
                        tok, model, encode(tok, p["prompt"]), g["tau_h"],
                        depth, steerers)
                    text = tok.decode(gen, skip_special_tokens=True)
                    sc = score_generation(text, p["expected"])
                    rows.append({
                        "index": i, "id": p["id"], "category": p["category"],
                        "expected": p["expected"], "generated": text,
                        "contains": sc["contains"], "exact": sc["exact"],
                        "n_steps": len(steps), "wall_s": round(wall, 5),
                        "exit_loops": [s["exit_loop"] for s in steps],
                        "entropy": [round(s["entropy"], 5) for s in steps],
                        "top_prob": [round(s["top_prob"], 6) for s in steps]})
                    if (n + 1) % 25 == 0:
                        log(key, n + 1, "/", len(idx), f"{time.time()-t0:.0f}s")
            finally:
                for s in steerers:
                    s.detach()
            exit_rate = float(np.mean([e == 1 for r in rows
                                       for e in r["exit_loops"]]))
            result["curve"][key] = {
                "policy": pol, "hard_loops": depth, "q": g["q"],
                "tau_h": g["tau_h"], "contains": rate(rows),
                "mean_wall_s": float(np.mean([r["wall_s"] for r in rows])),
                "exit_rate_loop1": exit_rate, "records": rows}
            save_json("halt_select_p5.json", result)
            log("HALT", key, "contains", result["curve"][key]["contains"],
                "exit1", exit_rate, "wall",
                result["curve"][key]["mean_wall_s"])
    stock2 = result["stock2_contains"]
    picks = {}
    n_q = len(result["tau_grid"])
    for pol in ("H2", "H3"):
        cands = [v for v in result["curve"].values() if v["policy"] == pol]
        if len(cands) < n_q:
            log("HALT picks pending for", pol, len(cands), "/", n_q)
            continue
        ok = [c for c in cands if c["contains"] >= stock2 - 0.02]
        if ok:
            pick = min(ok, key=lambda c: c["mean_wall_s"])
            picks[pol] = {"key": f"{pol}_q{pick['q']}", "q": pick["q"],
                          "tau_h": pick["tau_h"], "contains": pick["contains"],
                          "mean_wall_s": pick["mean_wall_s"], "qualified": True}
        else:
            best = max(cands, key=lambda c: c["contains"]) if cands else None
            picks[pol] = {"qualified": False, "key": None,
                          "reason": "no threshold within 0.02 of stock loop-2 "
                                    "contains on the selection set",
                          "best_contains": best["contains"] if best else None}
    result["picks"] = picks
    result["finished"] = True
    save_json("halt_select_p5.json", result)
    log("HALT PICKS", json.dumps(picks, indent=1))
    return result


def stage_halt_eval(orig, held, tok, model):
    with open(os.path.join(OUT, "halt_select_p5.json")) as f:
        hs = json.load(f)
    with open(os.path.join(OUT, "select_p5.json")) as f:
        sel = json.load(f)
    base, layers, norm, lm_head = parts(model)
    mp = (base, layers, norm, lm_head, bool(sel.get("head_per_loop", True)))
    path = os.path.join(OUT, "halt_eval_p5.json")
    if os.path.exists(path):
        with open(path) as f:
            result = json.load(f)
    else:
        result = {"evaluation_set": "prompts_heldout.json (n=100)",
                  "picks_from_selection": hs.get("picks"),
                  "conditions": {}, "timed": {}}
    hard = hs["hard_path"]
    idx = list(range(len(held)))

    for loops in (1, 2):
        key = f"stock{loops}"
        if isinstance(result["conditions"].get(key), list):
            continue
        rows = run_gen_set(held, tok, model, loops, idx, f"stock{loops}_timed")
        result["conditions"][key] = rows
        result["timed"][f"{key}_mean_s"] = float(
            np.mean([r["wall_s"] for r in rows]))
        save_json("halt_eval_p5.json", result)
        log("HALTEVAL", key, "contains", rate(rows),
            "wall", result["timed"][f"{key}_mean_s"])

    for pol in ("H2", "H3"):
        pick = hs["picks"].get(pol) or {}
        if not pick.get("key"):
            continue
        key = f"held_{pick['key']}"
        if isinstance(result["conditions"].get(key), list):
            continue
        depth = 2 if pol == "H2" else hard["config"]["loops"]
        if pol == "H3":
            steerer, _ = build_condition(hard["config"]["kind"],
                                         hard["config"], mp)
            steerers = (steerer,) if steerer else ()
        else:
            steerers = ()
        for s in steerers:
            s.attach()
        rows = []
        t0 = time.time()
        try:
            for n, i in enumerate(idx):
                p = held[i]
                gen, steps, wall = greedy_adaptive(
                    tok, model, encode(tok, p["prompt"]), pick["tau_h"],
                    depth, steerers)
                text = tok.decode(gen, skip_special_tokens=True)
                sc = score_generation(text, p["expected"])
                rows.append({
                    "index": i, "id": p["id"], "category": p["category"],
                    "subtype": p.get("subtype"), "expected": p["expected"],
                    "generated": text, "contains": sc["contains"],
                    "exact": sc["exact"], "n_steps": len(steps),
                    "wall_s": round(wall, 5),
                    "exit_loops": [s["exit_loop"] for s in steps],
                    "entropy": [round(s["entropy"], 5) for s in steps],
                    "top_prob": [round(s["top_prob"], 6) for s in steps]})
                if (n + 1) % 25 == 0:
                    log(key, n + 1, "/", len(idx), f"{time.time()-t0:.0f}s")
        finally:
            for s in steerers:
                s.detach()
        result["conditions"][key] = rows
        result["timed"][f"{key}_mean_s"] = float(
            np.mean([r["wall_s"] for r in rows]))
        save_json("halt_eval_p5.json", result)
        log("HALTEVAL", key, "contains", rate(rows),
            "wall", result["timed"][f"{key}_mean_s"])
    result["finished"] = True
    save_json("halt_eval_p5.json", result)
    return result


def stage_halt_direct(orig, held, tok, model):
    """Descriptive halting sweep with fixed absolute entropy thresholds.

    Used when the selection-set stock-1 records are unavailable (VM reclaimed),
    so no threshold can be tuned without touching the held-out set. tau values
    are declared constants, not fitted to any prompt set.
    """
    taus = [float(x) for x in os.environ.get("LOOPSCOPE_TAU_NATS",
                                             "1.0,2.0,3.0").split(",")]
    with open(os.path.join(OUT, "select_p5.json")) as f:
        sel = json.load(f)
    base, layers, norm, lm_head = parts(model)
    mp = (base, layers, norm, lm_head, bool(sel.get("head_per_loop", True)))
    hard = sel["picks"]["hard_path_loop3"]
    path = os.path.join(OUT, "halt_direct_p5.json")
    if os.path.exists(path):
        with open(path) as f:
            result = json.load(f)
    else:
        result = {"evaluation_set": "prompts_heldout.json (n=100)",
                  "taus_nats": taus, "hard_path": hard,
                  "protocol_note": ("fixed absolute entropy thresholds; no "
                                    "threshold was fitted on this prompt set"),
                  "conditions": {}, "timed": {}}
    idx = list(range(len(held)))

    def run_stock(loops):
        key = f"stock{loops}"
        if isinstance(result["conditions"].get(key), list):
            return
        rows = run_gen_set(held, tok, model, loops, idx, key,
                           want_probs=(loops == 1))
        result["conditions"][key] = rows
        result["timed"][f"{key}_mean_s"] = float(
            np.mean([r["wall_s"] for r in rows]))
        save_json("halt_direct_p5.json", result)
        log("HALT-DIRECT", key, "contains", rate(rows),
            "wall", result["timed"][f"{key}_mean_s"])

    for loops in (1, 2):
        run_stock(loops)
    for pol, depth in (("H2", 2), ("H3", hard["config"]["loops"])):
        only = os.environ.get("LOOPSCOPE_POLICY", "").strip()
        if only and pol != only:
            continue
        for tau in taus:
            key = f"{pol}_tau{tau}"
            if isinstance(result["conditions"].get(key), list):
                continue
            if pol == "H3":
                steerer, _ = build_condition(hard["config"]["kind"],
                                             hard["config"], mp)
                steerers = (steerer,) if steerer else ()
            else:
                steerers = ()
            for s in steerers:
                s.attach()
            rows = []
            t0 = time.time()
            try:
                for n, i in enumerate(idx):
                    p = held[i]
                    _HB["note"] = f"{key} {n + 1}/{len(idx)}"
                    gen, steps, wall = greedy_adaptive(
                        tok, model, encode(tok, p["prompt"]), tau, depth,
                        steerers)
                    text = tok.decode(gen, skip_special_tokens=True)
                    sc = score_generation(text, p["expected"])
                    rows.append({
                        "index": i, "id": p["id"], "category": p["category"],
                        "subtype": p.get("subtype"), "expected": p["expected"],
                        "generated": text, "contains": sc["contains"],
                        "exact": sc["exact"], "n_steps": len(steps),
                        "wall_s": round(wall, 5),
                        "exit_loops": [s["exit_loop"] for s in steps],
                        "entropy": [round(s["entropy"], 5) for s in steps],
                        "top_prob": [round(s["top_prob"], 6) for s in steps]})
                    if (n + 1) % 25 == 0:
                        log(key, n + 1, "/", len(idx), f"{time.time()-t0:.0f}s")
            finally:
                for s in steerers:
                    s.detach()
            result["conditions"][key] = rows
            result["timed"][f"{key}_mean_s"] = float(
                np.mean([r["wall_s"] for r in rows]))
            save_json("halt_direct_p5.json", result)
            log("HALT-DIRECT", key, "contains", rate(rows),
                "wall", result["timed"][f"{key}_mean_s"],
                "exit1", float(np.mean([e == 1 for r in rows
                                        for e in r["exit_loops"]])))
    result["finished"] = True
    save_json("halt_direct_p5.json", result)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default=os.environ.get("LOOPSCOPE_STAGE",
                                                      "smoke"))
    args, _unknown = ap.parse_known_args()  # colab exec appends kernel argv
    stage = args.stage
    _HB["stage"] = stage
    _HB["t0"] = time.time()
    if os.environ.get("LOOPSCOPE_HEARTBEAT") == "1":
        heartbeat()
    log("STAGE", stage, "OUT", OUT)
    orig = load_prompts(PROMPTS_PATH)
    held = load_prompts(HELD_PATH)
    tok, model = load_model()
    if stage == "smoke":
        stage_smoke(orig, held, tok, model)
    elif stage == "select":
        stage_select(orig, held, tok, model)
    elif stage == "eval":
        stage_eval(orig, held, tok, model)
    elif stage == "halt_select":
        stage_halt_select(orig, held, tok, model)
    elif stage == "halt_eval":
        stage_halt_eval(orig, held, tok, model)
    elif stage == "halt_direct":
        stage_halt_direct(orig, held, tok, model)
    else:
        raise SystemExit(f"unknown stage {stage}")
    log("STAGE DONE", stage)


if __name__ == "__main__":
    main()
