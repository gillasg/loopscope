#!/usr/bin/env python3
"""LoopScope Phase-6 runner (3-lens monitorability only; NO halting).

Model: Nanbeige/Nanbeige4.3-3B (22 physical layers x 2 loops = 44 visits).
Ouro-1.4B-Thinking is NOT loadable under the mandated transformers==4.51.1
pin (its modeling_ouro.py imports transformers.masking_utils,
transformers.modeling_layers and check_model_inputs, none of which exist
in 4.51.1 -- verified against the 4.51.1 wheel), so the brief's Nanbeige
fallback is used.

Stages (selected with LOOPSCOPE_STAGE; each checkpoint-saves JSON into
LOOPSCOPE_OUT, downloaded by the host wrapper immediately):
  smoke         versions + 2 greedy gens + 1-probe 2-target grad sanity
  capture_held  held-out 100: 44-visit captures + logit lens per visit
                + logit-lens random-state floor
  calib_means   orig100: per-visit state means + per-loop-end target means
  jfit          per-iteration Jacobian sketch on calibration prompts
                (LOOPSCOPE_JK probes/prompt, deadline-aware)
  japply        apply per-iteration Jacobians to held-out 100
                + Jacobian random-state floor
  patchscope    Patchscope token-1 recovery, stratified held-out 60
                (20/category), all 44 visits + random-state floor

Lenses (answer recovery = lens top-1 token == correct first answer token):
  logit    : softmax(head(norm(h_v)))
  jacobian : softmax(head(y_mean_t + J_v->t (h_v - x_mean_v))), where
             J_v->t is the mean Jacobian E[d h_t / d h_v] estimated by a
             Gaussian-probe VJP sketch (E[outer(J^T u, u)] = J^T for
             u ~ N(0, I)), target t = end of v's own loop (per-iteration,
             arXiv:2609.01924), averaged over calibration prompts/probes.
  patch    : h_v patched into carrier "The word is:" at the input of
             physical layer 21 on its Loop-2 call (Phase-4 protocol).

Heartbeat thread prints every 15 s. Weights live only in the Colab VM.
"""
import argparse
import json
import os
import sys
import threading
import time

SRC = os.environ.get("LOOPSCOPE_SRC", "/content/loopscope/src")
sys.path.insert(0, SRC)
OUT = os.environ.get("LOOPSCOPE_OUT", "/content/loopscope_out")
PROMPTS_PATH = os.environ.get("LOOPSCOPE_PROMPTS",
                              "/content/loopscope/prompts/prompts.json")
HELD_PATH = os.environ.get("LOOPSCOPE_PROMPTS_HELD",
                            "/content/loopscope/prompts/prompts_heldout.json")
MODEL_ID = "Nanbeige/Nanbeige4.3-3B"
NP = 22
NV = 44
HID = 3072
DEVICE = "cuda"
EXPECTED_TRANSFORMERS = "4.51.1"
FLOOR_SEED = 20261215
BOOT_SEED = 777

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from loopscope.hooks import VisitCollector  # noqa: E402
from loopscope.prompts import load_prompts, stratified_cal_test_split  # noqa: E402

_HB = {"stage": "", "note": "", "t0": time.time()}


def log(*a):
    print(*a, flush=True)


def heartbeat():
    def loop():
        while True:
            time.sleep(15)
            log(f"[hb] stage={_HB['stage']} note={_HB['note']} "
                f"elapsed={time.time() - _HB['t0']:.0f}s")
    threading.Thread(target=loop, daemon=True).start()


def save_json(name, obj):
    os.makedirs(OUT, exist_ok=True)
    tmp = os.path.join(OUT, name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, os.path.join(OUT, name))
    log("saved", name)


def load_json_if(name):
    p = os.path.join(OUT, name)
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return None


def sync():
    torch.cuda.synchronize()


def load_model():
    import transformers
    from importlib.metadata import version as _pkg_version
    log("protobuf pkg", _pkg_version("protobuf"))
    log("transformers", transformers.__version__, "torch", torch.__version__,
        "cuda", torch.cuda.is_available(),
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
    if transformers.__version__ != EXPECTED_TRANSFORMERS:
        raise RuntimeError(
            f"transformers {transformers.__version__} != pinned "
            f"{EXPECTED_TRANSFORMERS}; refusing to run")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, trust_remote_code=True, torch_dtype=torch.bfloat16,
            attn_implementation="sdpa")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, trust_remote_code=True, dtype=torch.bfloat16,
            attn_implementation="sdpa")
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
    return tok(" " + expected, add_special_tokens=False)["input_ids"][0]


def set_loops(model, loops):
    model.config.num_loops = loops


def forward_ids(model, ids):
    with torch.no_grad():
        return model(input_ids=torch.tensor([ids], device=DEVICE),
                     use_cache=False)


def subset_indices(prompts, n_per_category):
    seen = {c: 0 for c in ("arithmetic", "logic", "factual")}
    out = []
    for idx, p in enumerate(prompts):
        if seen[p["category"]] < n_per_category:
            out.append(idx)
            seen[p["category"]] += 1
    return out


def floor_vec(mean_norm):
    """Fixed random-state floor vector (seed in pre-registered plan)."""
    rng = np.random.RandomState(FLOOR_SEED)
    v = rng.randn(HID).astype(np.float32)
    v = v / np.linalg.norm(v) * mean_norm
    return v


# ------------------------------------------------------------------ hooks
class NormCollector:
    def __init__(self, norm):
        self.norm = norm
        self.outputs = []
        self._h = None

    def _hook(self, m, i, o):
        self.outputs.append(o.detach())

    def attach(self):
        self._h = self.norm.register_forward_hook(self._hook)
        return self

    def detach(self):
        if self._h:
            self._h.remove()
            self._h = None

    def reset(self):
        self.outputs = []


class PatchSteer:
    """Replace last-position INPUT to a physical layer on its
    `target_call`-th call (0-based; 1 = Loop-2 visit) with src vector."""

    def __init__(self, layer_module, src_vec, target_call):
        self.mod = layer_module
        self.src = src_vec
        self.target_call = target_call
        self.counter = 0
        self._h = None

    def _pre(self, module, inputs):
        idx = self.counter
        self.counter += 1
        if idx != self.target_call:
            return None
        x = inputs[0].clone()
        x[:, -1, :] = self.src.to(x.dtype)
        return (x,) + tuple(inputs[1:])

    def attach(self):
        self._h = self.mod.register_forward_pre_hook(self._pre)
        self.counter = 0
        return self

    def detach(self):
        if self._h:
            self._h.remove()
            self._h = None

    def reset(self):
        self.counter = 0


class GradCapture:
    """Retain grads on every full layer output and norm output so one
    backward pass yields d(loss)/d(visit) for all visits. Full tensors are
    retained (not last-position slices): slice views created in a hook are
    dead-end branches that autograd never visits, so their .grad stays
    None. Callers take .grad[:, -1, :] after backward."""

    def __init__(self, layers, norm):
        self.layers = list(layers)
        self.norm = norm
        self.slices = []
        self.norm_slices = []
        self._h = []

    def _layer_factory(self):
        def hook(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            hidden.retain_grad()
            self.slices.append(hidden)
            return output
        return hook

    def _norm_hook(self, m, i, o):
        o.retain_grad()
        self.norm_slices.append(o)
        return o

    def attach(self):
        for layer in self.layers:
            self._h.append(layer.register_forward_hook(self._layer_factory()))
        self._h.append(self.norm.register_forward_hook(self._norm_hook))
        self.reset()
        return self

    def detach(self):
        for h in self._h:
            h.remove()
        self._h = []

    def reset(self):
        self.slices = []
        self.norm_slices = []


def forward_with_grad(model, inp):
    """Forward with a leaf embedding so visit activations carry grads even
    with all parameters frozen (retain_grad needs requires_grad=True)."""
    base = model.model
    embed = getattr(base, "embed_tokens", None) or model.embed
    emb = embed(inp).detach().requires_grad_(True)
    return model(inputs_embeds=emb, use_cache=False)


def sketch_accumulate(jt_sum, grads, u, v_lo, v_hi):
    """JT_sum[v] += outer(grads[v], u) for v in [v_lo, v_hi). grads[v] =
    J_v^T u, so the probe mean of JT_sum[v] estimates J_v^T
    (E[u u^T] = I for u ~ N(0, I))."""
    uf = u.float().reshape(-1)
    for i, v in enumerate(range(v_lo, v_hi)):
        jt_sum[v] += torch.outer(grads[i].float().reshape(-1), uf)


def two_target_probe(model, cap, inp, u):
    """One forward, two backwards. Returns (grads_loop1, grads_loop2):
    d(u.h_t1)/d h_v for v in Loop1, d(u.h_t2)/d h_v for v in Loop2, where
    h_t1/h_t2 are the Loop-1/Loop-2-end normed states at last position."""
    with torch.enable_grad():
        _out = forward_with_grad(model, inp)
        assert len(cap.slices) == NV, len(cap.slices)
        assert len(cap.norm_slices) == 2, len(cap.norm_slices)
        y1 = cap.norm_slices[0][:, -1, :]
        loss1 = (y1.float() * u).sum()
        loss1.backward(retain_graph=True)
        g1 = [(s.grad[:, -1, :].clone() if s.grad is not None
               else torch.zeros(1, HID, device=DEVICE))
              for s in cap.slices[:NP]]
        for s in cap.slices:
            s.grad = None
        y2 = cap.norm_slices[1][:, -1, :]
        loss2 = (y2.float() * u).sum()
        loss2.backward()
    return g1, [(s.grad[:, -1, :].clone() if s.grad is not None
                 else torch.zeros(1, HID, device=DEVICE))
                for s in cap.slices[NP:]]


# ------------------------------------------------------------------ smoke
def stage_smoke(orig, held, tok, model):
    info = {"transformers": __import__("transformers").__version__,
            "torch": torch.__version__, "gens": []}
    set_loops(model, 2)
    for tag, prompts, sel in (("orig", orig, [0]), ("held", held, [0])):
        for i in sel:
            ids = encode(tok, prompts[i]["prompt"])
            with torch.no_grad():
                out = forward_ids(model, ids)
            nxt = int(out.logits[0, -1].argmax().item())
            text = tok.decode([nxt])
            info["gens"].append({"set": tag, "index": i, "id": prompts[i]["id"],
                                 "expected": prompts[i]["expected"],
                                 "first_token": text})
            log("SMOKE", tag, i, repr(text))
    # forward timing
    ids = encode(tok, orig[0]["prompt"])
    times = []
    for _ in range(3):
        sync(); t0 = time.perf_counter()
        forward_ids(model, ids)
        sync(); times.append(time.perf_counter() - t0)
    info["forward_s_mean"] = float(np.mean(times))
    log("FWD mean_s", info["forward_s_mean"])
    # 1-probe two-target grad sanity + timing
    base, layers, norm, head = parts(model)
    for p in model.parameters():
        p.requires_grad_(False)
    cap = GradCapture(layers, norm).attach()
    probe_s, grad_info = [], []
    try:
        inp = torch.tensor([encode(tok, orig[0]["prompt"])], device=DEVICE)
        for k in range(2):
            cap.reset()
            g = torch.Generator(device="cpu")
            g.manual_seed(777000 + k)
            u = torch.randn(HID, generator=g).to(DEVICE).float()
            sync(); t0 = time.perf_counter()
            g1, g2 = two_target_probe(model, cap, inp, u)
            sync(); probe_s.append(time.perf_counter() - t0)
            # exercise the sketch accumulation path (catches shape bugs
            # in smoke rather than mid-jfit)
            _jt = torch.zeros((NV, HID, HID), dtype=torch.float32,
                              device=DEVICE)
            sketch_accumulate(_jt, g1, u, 0, NP)
            sketch_accumulate(_jt, g2, u, NP, NV)
            del _jt
            grad_info.append({
                "l1_grad_fro_mean": float(np.mean(
                    [float(x.float().norm().item()) for x in g1])),
                "l2_grad_fro_mean": float(np.mean(
                    [float(x.float().norm().item()) for x in g2])),
                "all_finite": bool(all(bool(torch.isfinite(x).all().item())
                                       for x in g1 + g2)),
                "sketch_accumulate_ok": True})
            del g1, g2
    finally:
        cap.detach()
    info["probe_sanity"] = {"mean_s_per_probe": float(np.mean(probe_s)),
                            "probes": grad_info}
    log("J-SANITY", info["probe_sanity"])
    save_json("smoke_p6.json", info)
    return info


# ------------------------------------------------------------- capture held
def stage_capture_held(held, tok, model):
    base, layers, norm, lm_head = parts(model)
    W32 = lm_head.weight.detach().float()
    coll = VisitCollector(layers).attach()
    ncol = NormCollector(norm).attach()
    set_loops(model, 2)
    n = len(held)
    hidden_out = np.zeros((n, NV, HID), dtype=np.float16)
    records = []
    t0 = time.time()
    try:
        for pi, p in enumerate(held):
            _HB["note"] = f"capture_held {pi + 1}/{n}"
            idx = p["index"]
            cid = correct_token_id(tok, p["expected"])
            ids = encode(tok, p["prompt"])
            coll.reset(); ncol.reset()
            with torch.no_grad():
                out = model(input_ids=torch.tensor([ids], device=DEVICE),
                             use_cache=False)
            assert coll.visit_count() == NV, (idx, coll.visit_count())
            assert len(ncol.outputs) == 2, (idx, len(ncol.outputs))
            outs = torch.stack([v[0] for v in coll.outputs]).float()
            hidden_out[idx] = outs.cpu().numpy().astype(np.float16)
            with torch.no_grad():
                logits = norm(outs.to(DEVICE)) @ W32.T
                probs = torch.softmax(logits, dim=-1)
                top_p, top_i = probs.topk(5, dim=-1)
                ent = -(probs * probs.clamp_min(1e-12).log()).sum(-1)
            visits = []
            for v in range(NV):
                visits.append({
                    "visit": v + 1, "layer": v % NP, "loop": v // NP + 1,
                    "top1_id": int(top_i[v, 0].item()),
                    "top1_correct": bool(int(top_i[v, 0].item()) == cid),
                    "correct_prob": float(probs[v, cid].item()),
                    "entropy": float(ent[v].item())})
            records.append({"index": idx, "id": p["id"],
                            "category": p["category"],
                            "expected": p["expected"],
                            "correct_token_id": cid, "visits": visits})
            if (pi + 1) % 20 == 0:
                log(f"capture_held {pi + 1}/{n} {time.time() - t0:.0f}s")
    finally:
        coll.detach(); ncol.detach()
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, "hiddens_held_p6.npz"), outputs=hidden_out)
    # logit-lens random-state floor (analytic, same fixed vector)
    mean_norm = float(np.linalg.norm(
        hidden_out.astype(np.float32).reshape(-1, HID), axis=-1).mean())
    rvec = floor_vec(mean_norm)
    with torch.no_grad():
        rlogits = norm(torch.tensor(rvec, device=DEVICE).float()) @ W32.T
        rprobs = torch.softmax(rlogits, dim=-1)
        rtop1 = int(rprobs.argmax().item())
    cids = [r["correct_token_id"] for r in records]
    floor = {"seed": FLOOR_SEED, "mean_norm": mean_norm,
             "top1_id": rtop1,
             "top1_acc": float(np.mean([bool(rtop1 == c) for c in cids])),
             "mean_correct_prob": float(np.mean(
                 [float(rprobs[c].item()) for c in cids]))}
    save_json("capture_p6.json", {"records": records, "logit_floor": floor,
                                  "meta": {"seconds": round(time.time() - t0, 1)}})
    log("capture_held done", f"{time.time() - t0:.0f}s", "floor", floor)
    return records


# ------------------------------------------------------------- calib means
def stage_calib_means(orig, tok, model):
    base, layers, norm, lm_head = parts(model)
    coll = VisitCollector(layers).attach()
    ncol = NormCollector(norm).attach()
    set_loops(model, 2)
    xs = np.zeros((NV, HID), dtype=np.float64)
    ys = np.zeros((2, HID), dtype=np.float64)  # loop-end norm outputs
    t0 = time.time()
    try:
        for pi, p in enumerate(orig):
            _HB["note"] = f"calib_means {pi + 1}/{len(orig)}"
            coll.reset(); ncol.reset()
            with torch.no_grad():
                model(input_ids=torch.tensor([encode(tok, p["prompt"])],
                                             device=DEVICE), use_cache=False)
            assert coll.visit_count() == NV and len(ncol.outputs) == 2
            outs = torch.stack([v[0] for v in coll.outputs]).float()
            xs += outs.cpu().numpy().astype(np.float64)
            for k in range(2):
                ys[k] += ncol.outputs[k][0, -1].float().cpu().numpy().astype(np.float64)
    finally:
        coll.detach(); ncol.detach()
    xs /= len(orig); ys /= len(orig)
    np.savez(os.path.join(OUT, "calib_means.npz"),
             x_mean=xs.astype(np.float32), y_mean=ys.astype(np.float32))
    log("calib_means done", f"{time.time() - t0:.0f}s")
    return xs, ys


# ------------------------------------------------------------------- jfit
def stage_jfit(orig, tok, model):
    """Per-iteration Jacobian sketch. Calibration prompts: orig cal-60
    (stratified first-20/category, disjoint from held-out). Each probe:
    1 forward + 2 backwards (loop-end targets). Deadline-aware:
    LOOPSCOPE_JFIT_MAX_S (default 540) caps sketch time; prompts are
    visited in a fixed shuffled order and state is checkpointed every
    5 prompts, so a deadline stop still yields a usable estimate."""
    K = int(os.environ.get("LOOPSCOPE_JK", "16"))
    max_s = float(os.environ.get("LOOPSCOPE_JFIT_MAX_S", "540"))
    base, layers, norm, head = parts(model)
    cal, _test = stratified_cal_test_split(orig)
    order = list(cal)
    rng = np.random.RandomState(4242)
    rng.shuffle(order)
    for p in model.parameters():
        p.requires_grad_(False)
    set_loops(model, 2)
    cap = GradCapture(layers, norm).attach()
    jt = torch.zeros((NV, HID, HID), dtype=torch.float32, device=DEVICE)
    counts = {"probes_done": 0, "prompts_done": [], "K": K,
              "cal_indices_order": order, "max_s": max_s}
    state_path = os.path.join(OUT, "jfit_state.npz")
    t0 = time.time()
    try:
        for pi, idx in enumerate(order):
            if time.time() - t0 > max_s and counts["probes_done"] >= 320:
                log(f"jfit deadline {max_s}s reached at prompt {pi}; stopping sketch")
                break
            _HB["note"] = f"jfit prompt {idx} ({pi + 1}/{len(order)})"
            inp = torch.tensor([encode(tok, orig[idx]["prompt"])], device=DEVICE)
            for k in range(K):
                cap.reset()
                g = torch.Generator(device="cpu")
                g.manual_seed(777000 + idx * 1000 + k)
                u = torch.randn(HID, generator=g).to(DEVICE).float()
                g1, g2 = two_target_probe(model, cap, inp, u)
                sketch_accumulate(jt, g1, u, 0, NP)
                sketch_accumulate(jt, g2, u, NP, NV)
                counts["probes_done"] += 1
                del g1, g2
            counts["prompts_done"].append(idx)
            save_json("jfit_counts.json", counts)
            log(f"jfit prompt {idx} done probes={counts['probes_done']} "
                f"{time.time() - t0:.0f}s")
            if (pi + 1) % 5 == 0 or pi == len(order) - 1:
                tmp = state_path + ".tmp.npz"
                np.savez(tmp, jt_sum=jt.cpu().numpy())
                os.replace(tmp, state_path)
                log("jfit state checkpointed", state_path)
            torch.cuda.empty_cache()
    finally:
        cap.detach()
    tmp = state_path + ".tmp.npz"
    np.savez(tmp, jt_sum=jt.cpu().numpy())
    os.replace(tmp, state_path)
    save_json("jfit_counts.json", counts)
    log("jfit done probes=", counts["probes_done"], f"{time.time() - t0:.0f}s")
    return counts


# ----------------------------------------------------------------- japply
def stage_japply(held, tok, model):
    base, layers, norm, lm_head = parts(model)
    W32 = lm_head.weight.detach().float()
    jt = torch.tensor(np.load(os.path.join(OUT, "jfit_state.npz"))["jt_sum"],
                      device=DEVICE)
    counts = load_json_if("jfit_counts.json") or {}
    P = int(counts.get("probes_done", 0))
    if P <= 0:
        raise RuntimeError("jfit probes_done=0; run jfit first")
    means = np.load(os.path.join(OUT, "calib_means.npz"))
    x_mean = torch.tensor(means["x_mean"], device=DEVICE)   # (44,HID)
    y_mean = torch.tensor(means["y_mean"], device=DEVICE)   # (2,HID)
    H = torch.tensor(np.load(os.path.join(OUT, "hiddens_held_p6.npz"))
                     ["outputs"].astype(np.float32), device=DEVICE)
    cap = load_json_if("capture_p6.json")
    cids = [r["correct_token_id"] for r in cap["records"]]
    J = (jt.permute(0, 2, 1) / float(P)).float()            # (44,HID,HID)
    fro = [float(J[v].norm().item()) for v in range(NV)]
    # Jacobian random-state floor: transported floor vector per visit
    mean_norm = float(cap["logit_floor"]["mean_norm"])
    rvec = torch.tensor(floor_vec(mean_norm), device=DEVICE).float()
    per_visit = {}
    floor_rows = {}
    t0 = time.time()
    for v in range(NV):
        _HB["note"] = f"japply visit {v + 1}"
        t_idx = 0 if v < NP else 1
        X = H[:, v, :] - x_mean[v]
        pred = y_mean[t_idx] + X @ J[v].T
        rows = []
        for s in range(0, len(held), 25):
            probs = torch.softmax(pred[s:s + 25] @ W32.T, dim=-1)
            top_p, top_i = probs.topk(5, dim=-1)
            ent = -(probs * probs.clamp_min(1e-12).log()).sum(-1)
            for j in range(s, min(s + 25, len(held))):
                r = j - s
                cid = cids[j]
                rows.append({
                    "index": j, "top1_id": int(top_i[r, 0].item()),
                    "top1_correct": bool(int(top_i[r, 0].item()) == cid),
                    "correct_prob": float(probs[r, cid].item()),
                    "entropy": float(ent[r].item())})
        per_visit[str(v + 1)] = {
            "visit": v + 1, "layer": v % NP, "loop": v // NP + 1,
            "rows": rows,
            "top1_acc": float(np.mean([r["top1_correct"] for r in rows])),
            "mean_correct_prob": float(np.mean(
                [r["correct_prob"] for r in rows])),
            "mean_entropy": float(np.mean([r["entropy"] for r in rows]))}
        with torch.no_grad():
            fpred = y_mean[t_idx] + J[v] @ (rvec - x_mean[v])
            fprobs = torch.softmax(fpred @ W32.T, dim=-1)
            ftop1 = int(fprobs.argmax().item())
        floor_rows[str(v + 1)] = {
            "visit": v + 1, "layer": v % NP, "loop": v // NP + 1,
            "top1_id": ftop1,
            "top1_acc": float(np.mean([bool(ftop1 == c) for c in cids])),
            "mean_correct_prob": float(np.mean(
                [float(fprobs[c].item()) for c in cids]))}
        if (v + 1) % 11 == 0:
            log("japply visit", v + 1, f"{time.time() - t0:.0f}s")
    result = {"meta": {"probes": P, "prompts_done": counts.get("prompts_done", []),
                       "K": counts.get("K"), "frobenius_per_visit": fro,
                       "fro_mean_loop1": float(np.mean(fro[:NP])),
                       "fro_mean_loop2": float(np.mean(fro[NP:])),
                       "target": "own loop-end normed state (per-iteration)",
                       "seconds": round(time.time() - t0, 1)},
              "per_visit": per_visit, "floor_per_visit": floor_rows}
    save_json("jlens_p6.json", result)
    log("japply done", f"{time.time() - t0:.0f}s",
        "visit22 top1", per_visit["22"]["top1_acc"],
        "visit44 top1", per_visit["44"]["top1_acc"])
    return result


# -------------------------------------------------------------- patchscope
CARRIER = "The word is:"


def stage_patchscope(held, tok, model):
    base, layers, norm, lm_head = parts(model)
    set_loops(model, 2)
    subset = subset_indices(held, 20)  # stratified 60 (20/category)
    cap = load_json_if("capture_p6.json")
    records = cap["records"]
    hiddens = np.load(os.path.join(OUT, "hiddens_held_p6.npz"))["outputs"]
    carrier_ids = encode(tok, CARRIER)
    result = load_json_if("patch_p6.json") or {
        "carrier": CARRIER, "carrier_ids": carrier_ids, "subset60": subset,
        "per_visit": {}, "random_floor": [], "random_floor_done": False}
    result["subset60"] = subset

    def patched_probs(src_vec):
        steer = PatchSteer(layers[21], src_vec, target_call=1).attach()
        try:
            out = forward_ids(model, carrier_ids)
        finally:
            steer.detach()
        probs = torch.softmax(out.logits[0, -1].float(), dim=-1)
        return probs, int(probs.argmax().item())

    t0 = time.time()
    for v in range(1, NV + 1):
        key = str(v)
        if key in result["per_visit"]:
            continue
        _HB["note"] = f"patchscope visit {v}"
        rows = []
        for idx in subset:
            cid = records[idx]["correct_token_id"]
            src = torch.tensor(hiddens[idx, v - 1, :].astype(np.float32),
                               dtype=torch.bfloat16, device=DEVICE)
            probs, top1 = patched_probs(src)
            ent = float((-(probs * probs.clamp_min(1e-12).log()).sum()).item())
            rows.append({"index": idx, "top1_id": top1,
                         "top1_correct": bool(top1 == cid),
                         "correct_prob": float(probs[cid].item()),
                         "entropy": ent})
        result["per_visit"][key] = {
            "visit": v, "layer": (v - 1) % NP, "loop": (v - 1) // NP + 1,
            "rows": rows,
            "top1_acc": float(np.mean([r["top1_correct"] for r in rows])),
            "mean_correct_prob": float(np.mean(
                [r["correct_prob"] for r in rows])),
            "mean_entropy": float(np.mean([r["entropy"] for r in rows]))}
        save_json("patch_p6.json", result)
        log("patchscope visit", v, "top1", result["per_visit"][key]["top1_acc"],
            f"{time.time() - t0:.0f}s")
    if not result["random_floor_done"]:
        mean_norm = float(np.linalg.norm(
            hiddens[subset].astype(np.float32).reshape(-1, HID), axis=-1).mean())
        rand_t = torch.tensor(floor_vec(mean_norm), dtype=torch.bfloat16,
                              device=DEVICE)
        result["random_floor_norm"] = mean_norm
        result["random_floor_seed"] = FLOOR_SEED
        for idx in subset:
            cid = records[idx]["correct_token_id"]
            probs, top1 = patched_probs(rand_t)
            ent = float((-(probs * probs.clamp_min(1e-12).log()).sum()).item())
            result["random_floor"].append({
                "index": idx, "top1_id": top1,
                "top1_correct": bool(top1 == cid),
                "correct_prob": float(probs[cid].item()), "entropy": ent})
        result["random_floor_done"] = True
        save_json("patch_p6.json", result)
        log("patchscope random floor done",
            float(np.mean([r["top1_correct"] for r in result["random_floor"]])))
    log("patchscope done", f"{time.time() - t0:.0f}s")
    return result


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default=os.environ.get("LOOPSCOPE_STAGE", "all_a"))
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
    elif stage == "capture_held":
        stage_capture_held(held, tok, model)
    elif stage == "calib_means":
        stage_calib_means(orig, tok, model)
    elif stage == "jfit":
        stage_jfit(orig, tok, model)
    elif stage == "japply":
        stage_japply(held, tok, model)
    elif stage == "patchscope":
        stage_patchscope(held, tok, model)
    elif stage == "all_a":
        stage_smoke(orig, held, tok, model)
        stage_capture_held(held, tok, model)
        stage_calib_means(orig, tok, model)
        stage_jfit(orig, tok, model)
        stage_japply(held, tok, model)
    elif stage == "all_b":
        stage_patchscope(held, tok, model)
    else:
        raise SystemExit(f"unknown stage {stage}")
    log("STAGE DONE", stage)


if __name__ == "__main__":
    main()
