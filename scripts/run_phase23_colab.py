#!/usr/bin/env python3
"""LoopScope Phases 2-3 runner for a Colab L4 VM (weights VM-only).

One process loads the model once and runs, checkpointing JSON after
each section into LOOPSCOPE_OUT:
  introspect   module map (down_proj per layer), attention-output probe
  capture      stock 2-loop: 44-visit residual lens + MLP neuron acts
               (down_proj inputs, last position) + norm boundaries
  neuron_stats loop-differential neuron ranking (paired Loop2-Loop1,
               flip-to-correct subgroup effect, Loop2 correctness assoc)
  regen        gen_full / gen_loop1 (100 each) + single-forward timing
               loops=1 vs 2; ridge tuned-lens confidence at visit 22
  neuron_first first-token causal steering (top candidates + random
               controls): anti-Loop2 (suppress/exaggerate against the
               loop differential) and pro-Loop1 (exaggerate the Loop2
               pattern during Loop1), neuron scaled at down_proj input
  neuron_gen   generation contains for the top-4 candidates
  resid_steer  Loop1 residual steering with mean (Loop2-Loop1) delta
               directions on the hard arithmetic/logic subset
  loop3_diag   Loop3 diagnosis on the Phase-1 hard set: residual norms,
               per-layer cosine vs Loop2, lens curve visits 45-66,
               attention entropy if the model exposes attentions
  loop3_cures  first-token grid (entry scale / entry blend to Loop1 /
               Loop3 residual damping / per-layer RMS rescale to Loop2
               RMS); scalar gate selected on calibration half ONLY;
               generation eval on held-out half incl. Loop4-with-cure

Steering patches ALL positions (activation-engineering style) in the
targeted visit(s) only; the Phase-1 lens/neuron *capture* is last-pos.
Manual greedy decode re-forwards the whole short sequence each step.
"""
import argparse
import json
import os
import random
import sys
import time

SRC = os.environ.get("LOOPSCOPE_SRC", "/content/loopscope/src")
sys.path.insert(0, SRC)
OUT = os.environ.get("LOOPSCOPE_OUT", "/content/loopscope_out")
PROMPTS_PATH = os.environ.get("LOOPSCOPE_PROMPTS", "/content/loopscope/prompts/prompts.json")
MODEL_ID = "Nanbeige/Nanbeige4.3-3B"
NP = 22
NV = 44
HID = 3072
INTER = 10752
SEED = 20261210

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from loopscope.hooks import VisitCollector  # noqa: E402
from loopscope.prompts import (  # noqa: E402
    frames_subsample, load_prompts, score_generation,
    stratified_cal_test_split,
)


def log(*a):
    print(*a, flush=True)


def save_json(name, obj):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f)
    log("saved", name)


def load_model():
    import transformers
    log("transformers", transformers.__version__, "torch", torch.__version__,
        "cuda", torch.cuda.is_available(),
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, trust_remote_code=True, torch_dtype=torch.bfloat16,
            attn_implementation="sdpa")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, trust_remote_code=True, dtype=torch.bfloat16,
            attn_implementation="sdpa")
    model = model.cuda().eval()
    log("params(alloc GB)", round(torch.cuda.memory_allocated() / 1e9, 2))
    return tok, model


def parts(model):
    base = model.model
    return base, list(base.layers), base.norm, model.lm_head


def find_down_projs(layers):
    """layer_idx -> down_proj module (Linear INTER->HID), discovered."""
    out = {}
    for li, layer in enumerate(layers):
        for name, mod in layer.named_modules():
            if name.split(".")[-1] == "down_proj" and \
                    isinstance(mod, torch.nn.Linear) and \
                    mod.in_features == INTER and mod.out_features == HID:
                out[li] = mod
                break
    assert len(out) == NP, (len(out), sorted(out))
    return out


def encode(tok, text):
    return tok(text, add_special_tokens=False)["input_ids"]


def correct_token_id(tok, expected):
    ids = tok(" " + expected, add_special_tokens=False)["input_ids"]
    return ids[0]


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


class MLPCollector:
    """Last-position down_proj inputs (= MLP intermediate activations),
    one per layer call, in call order (44 visits for stock 2 loops)."""

    def __init__(self, down_projs):
        self.down = down_projs  # dict layer->module
        self.acts = []
        self.layer_of_visit = []
        self._handles = []
        self._id2layer = {id(m): li for li, m in down_projs.items()}

    def _make(self, li):
        def pre(module, inputs):
            x = inputs[0]
            self.layer_of_visit.append(li)
            self.acts.append(x[0, -1, :].detach())
            return None
        return pre

    def attach(self):
        for li, m in self.down.items():
            self._handles.append(m.register_forward_pre_hook(self._make(li)))
        return self

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def reset(self):
        self.acts, self.layer_of_visit = [], []


class NeuronSteer:
    """Scale one MLP neuron (down_proj input column) in one loop visit."""

    def __init__(self, down_proj, neuron, target_loop, scale):
        self.mod = down_proj
        self.neuron = neuron
        self.target_loop = target_loop  # 0 = Loop1 visit, 1 = Loop2 visit
        self.scale = scale
        self.counter = 0
        self._h = None

    def _pre(self, module, inputs):
        idx = self.counter
        self.counter += 1
        if idx != self.target_loop:
            return None
        x = inputs[0].clone()
        x[:, :, self.neuron] = x[:, :, self.neuron] * self.scale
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


class ResidualSteer:
    """Add beta*delta[layer] to decoder-layer outputs in Loop1 only."""

    def __init__(self, layers, deltas, layers_on, beta):
        self.layers = layers
        self.deltas = deltas  # dict layer->tensor (3072,) float32 cuda
        self.layers_on = set(layers_on)
        self.beta = beta
        self.counts = {}
        self._handles = []

    def _make(self, li):
        def hook(module, inputs, output):
            c = self.counts.get(li, 0)
            self.counts[li] = c + 1
            if c != 0 or li not in self.layers_on:
                return output
            hidden = output[0] if isinstance(output, tuple) else output
            patched = hidden + (self.beta * self.deltas[li]).to(hidden.dtype)
            if isinstance(output, tuple):
                return (patched,) + tuple(output[1:])
            return patched
        return hook

    def attach(self):
        for i, layer in enumerate(self.layers):
            self._handles.append(layer.register_forward_hook(self._make(i)))
        self.counts = {}
        return self

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def reset(self):
        self.counts = {}


class Loop3Hook:
    """Zero-retrain Loop>=3 interventions.

    mode damp:  out = in + alpha*(out-in) for visits in loop>=3 (all pos)
    mode rms:   rescale out per token to target_rms[layer] in loop>=3
    mode entryscale / blend handled by NormEntry below.
    """

    def __init__(self, layers, mode, alpha=None, target_rms=None):
        self.layers = layers
        self.mode = mode
        self.alpha = alpha
        self.target_rms = target_rms
        self.counts = {}
        self._handles = []

    def _make(self, li):
        def hook(module, inputs, output):
            c = self.counts.get(li, 0)
            self.counts[li] = c + 1
            # per-layer call count: 0=loop1,1=loop2,2=loop3,...
            if c < 2:
                return output
            hidden = output[0] if isinstance(output, tuple) else output
            if self.mode == "damp":
                inp = inputs[0]
                patched = inp + self.alpha * (hidden - inp)
                patched = patched.to(hidden.dtype)
            else:  # rms
                rms = hidden.float().pow(2).mean(-1, keepdim=True).sqrt()
                patched = (hidden.float() * (self.target_rms[li] / rms.clamp_min(1e-6))).to(hidden.dtype)
            if isinstance(output, tuple):
                return (patched,) + tuple(output[1:])
            return patched
        return hook

    def attach(self):
        for i, layer in enumerate(self.layers):
            self._handles.append(layer.register_forward_hook(self._make(i)))
        self.counts = {}
        return self

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def reset(self):
        self.counts = {}


class NormEntry:
    """Modify the norm output ENTERING Loop3. Norm calls per forward:
    call0 = after Loop1 (enters Loop2), call1 = after Loop2 (enters
    Loop3), call2 = after Loop3 (final readout). So entry-to-Loop3
    edits happen at call index 1 (only used with num_loops>=3).

    mode scale: out * alpha
    mode blend: (1-a)*loop1_norm_out + a*out   (a=weight on Loop2 exit)
    """

    def __init__(self, norm, mode, alpha=None, a=None):
        self.norm = norm
        self.mode = mode
        self.alpha = alpha
        self.a = a
        self.call = 0
        self.first_out = None
        self._h = None

    def _hook(self, module, inputs, output):
        idx = self.call
        self.call += 1
        if idx == 0:
            self.first_out = output.detach().clone()
            return output
        if idx != 1:  # call1 = norm output entering Loop3
            return output
        if self.mode == "scale":
            return output * self.alpha
        # blend
        return ((1.0 - self.a) * self.first_out.to(output.dtype)
                + self.a * output)

    def attach(self):
        self._h = self.norm.register_forward_hook(self._hook)
        self.call = 0
        self.first_out = None
        return self

    def detach(self):
        if self._h:
            self._h.remove()
            self._h = None

    def reset(self):
        self.call = 0
        self.first_out = None


class DiscoEntry:
    """DiscoLoop-style projection entering Loop3 (norm call1).

    probs = softmax(normed_state @ W_lmhead.T)   (state already normed
    at the norm output); proj = probs @ W_lmhead  (expected lm_head-row
    vector, hidden-dim); entering-Loop3 state = orig + alpha * proj.
    source="loop2": probs from the Loop2-exit normed state itself.
    source="loop1": probs from the Loop1-exit normed state (call0),
    added to the Loop2-exit state entering Loop3.
    """

    def __init__(self, norm, lm_head_weight, alpha, source="loop2"):
        self.norm = norm
        self.W = lm_head_weight  # (vocab, HID) bf16 on cuda
        self.Wf = lm_head_weight.float().detach()  # cached fp32 copy
        self.alpha = alpha
        self.source = source
        self.call = 0
        self.first_out = None
        self._h = None

    def _project(self, state):
        logits = state.float() @ self.Wf.T
        probs = torch.softmax(logits, dim=-1)
        return (probs @ self.Wf).to(state.dtype)

    def _hook(self, module, inputs, output):
        idx = self.call
        self.call += 1
        if idx == 0:
            self.first_out = output.detach().clone()
            return output
        if idx != 1:  # entering Loop3
            return output
        src = self.first_out if (self.source == "loop1"
                                 and self.first_out is not None) else output
        return output + self.alpha * self._project(src)

    def attach(self):
        self._h = self.norm.register_forward_hook(self._hook)
        self.call = 0
        self.first_out = None
        return self

    def detach(self):
        if self._h:
            self._h.remove()
            self._h = None

    def reset(self):
        self.call = 0
        self.first_out = None


class MultiNeuronSteer:
    """Scale several MLP neurons (per-layer lists) in one loop visit.
    spec: dict layer -> (neuron_list, scale); target_loop 0/1."""

    def __init__(self, down_projs, spec, target_loop):
        self.down = down_projs
        self.spec = spec
        self.target_loop = target_loop
        self.counters = {}
        self._handles = []

    def _make(self, li, neurons, scale):
        def pre(module, inputs):
            c = self.counters.get(li, 0)
            self.counters[li] = c + 1
            if c != self.target_loop:
                return None
            x = inputs[0].clone()
            scales = scale if isinstance(scale, (list, tuple)) else \
                [scale] * len(neurons)
            for j, s in zip(neurons, scales):
                x[:, :, j] = x[:, :, j] * s
            return (x,) + tuple(inputs[1:])
        return pre

    def attach(self):
        for li, (neurons, scale) in self.spec.items():
            self._handles.append(self.down[li].register_forward_pre_hook(
                self._make(li, neurons, scale)))
        self.counters = {}
        return self

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def reset(self):
        self.counters = {}


class DiscoRelEntry:
    """DiscoLoop add-back with NORM-RELATIVE alpha: entering Loop3,
    out += rel * (||out||_tok / ||proj||_tok) * proj  per token."""

    def __init__(self, norm, lm_head_weight, rel, source="loop2"):
        self.norm = norm
        self.Wf = lm_head_weight.float().detach()
        self.rel = rel
        self.source = source
        self.call = 0
        self.first_out = None
        self._h = None

    def _project(self, state):
        logits = state.float() @ self.Wf.T
        probs = torch.softmax(logits, dim=-1)
        return probs @ self.Wf

    def _hook(self, module, inputs, output):
        idx = self.call
        self.call += 1
        if idx == 0:
            self.first_out = output.detach().clone()
            return output
        if idx != 1:
            return output
        src = self.first_out if (self.source == "loop1"
                                 and self.first_out is not None) else output
        proj = self._project(src)
        scale = (output.float().norm(dim=-1, keepdim=True) /
                 proj.norm(dim=-1, keepdim=True).clamp_min(1e-9))
        return output + (self.rel * scale * proj).to(output.dtype)

    def attach(self):
        self._h = self.norm.register_forward_hook(self._hook)
        self.call = 0
        self.first_out = None
        return self

    def detach(self):
        if self._h:
            self._h.remove()
            self._h = None

    def reset(self):
        self.call = 0
        self.first_out = None


def greedy(tok, model, prompt_ids, steerers=(), max_new=10):
    eos = tok.eos_token_id
    cur = list(prompt_ids)
    gen = []
    for _ in range(max_new):
        for s in steerers:
            s.reset()
        with torch.no_grad():
            out = model(input_ids=torch.tensor([cur], device="cuda"),
                        use_cache=False)
        nxt = int(out.logits[0, -1].argmax().item())
        gen.append(nxt)
        cur.append(nxt)
        piece = tok.decode([nxt])
        if nxt == eos or "\n" in piece:
            break
    return tok.decode(gen, skip_special_tokens=True), gen


def first_token(model, ids, steerers=(), norm_col=None):
    for s in steerers:
        s.reset()
    if norm_col is not None:
        norm_col.reset()
    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids], device="cuda"),
                    use_cache=False)
    return out


def lens_of_normed(vec, W32):
    """vec (,3072) already-normed -> (top1_id, top1_prob, correct_prob...)
    caller supplies correct id separately if needed."""
    logits = vec.float() @ W32.T
    probs = torch.softmax(logits.float(), dim=-1)
    top_p, top_i = probs.topk(5)
    return probs, top_i, top_p


# ---------------------------------------------------------------- stages
def stage_introspect(prompts, tok, model):
    base, layers, norm, lm_head = parts(model)
    info = {"layers_type": type(layers[0]).__name__,
            "layer0_modules": []}
    for name, mod in layers[0].named_modules():
        info["layer0_modules"].append(
            {"name": name, "type": type(mod).__name__,
             "shape": (list(mod.weight.shape) if hasattr(mod, "weight")
                       and hasattr(mod.weight, "shape") else None)})
    downs = find_down_projs(layers)
    info["down_proj_layers"] = sorted(downs)
    # attention probe: does output_attentions surface per-visit tensors?
    att = {"ok": False}
    try:
        ids = encode(tok, prompts[0]["prompt"])
        with torch.no_grad():
            out = model(input_ids=torch.tensor([ids], device="cuda"),
                        use_cache=False, output_attentions=True)
        a = getattr(out, "attentions", None)
        if a is not None:
            att = {"ok": True, "n_entries": len(a),
                   "shapes": [list(x.shape) for x in a[:3]],
                   "last_shape": list(a[-1].shape)}
        else:
            att = {"ok": False, "reason": "attentions is None"}
    except Exception as e:  # noqa: BLE001
        att = {"ok": False, "reason": f"{type(e).__name__}: {e}"}
    info["attention_probe_sdpa"] = att
    # smoke generation
    smoke = []
    for p in prompts[:3]:
        text, _ = greedy(tok, model, encode(tok, p["prompt"]))
        smoke.append({"id": p["id"], "expected": p["expected"], "gen": text})
    info["smoke"] = smoke
    log("INTROSPECT attentions:", att)
    log("SMOKE:", smoke)
    save_json("introspect.json", info)
    return info


def stage_capture(prompts, tok, model):
    base, layers, norm, lm_head = parts(model)
    downs = find_down_projs(layers)
    coll = VisitCollector(layers).attach()
    mlp = MLPCollector(downs).attach()
    ncol = NormCollector(norm).attach()
    W32 = lm_head.weight.detach().float()
    n = len(prompts)
    hidden_out = np.zeros((n, NV, HID), dtype=np.float16)
    mlp_acts = np.zeros((n, NV, INTER), dtype=np.float16)
    records = []
    t0 = time.time()
    try:
        for pi, p in enumerate(prompts):
            idx = p["index"]
            cid = correct_token_id(tok, p["expected"])
            ids = encode(tok, p["prompt"])
            coll.reset(); mlp.reset(); ncol.reset()
            with torch.no_grad():
                out = model(input_ids=torch.tensor([ids], device="cuda"),
                            use_cache=False)
            assert coll.visit_count() == NV, (idx, coll.visit_count())
            assert len(mlp.acts) == NV, (idx, len(mlp.acts))
            assert len(ncol.outputs) == 2, (idx, len(ncol.outputs))
            outs = torch.stack([v[0] for v in coll.outputs]).float()
            acts = torch.stack(mlp.acts).float()
            hidden_out[idx] = outs.cpu().numpy().astype(np.float16)
            mlp_acts[idx] = acts.cpu().numpy().astype(np.float16)
            with torch.no_grad():
                normed = norm(outs.to("cuda")).float()
                logits = normed @ W32.T
                probs = torch.softmax(logits, dim=-1)
                top_p, top_i = probs.topk(5, dim=-1)
                ent = -(probs * probs.clamp_min(1e-12).log()).sum(-1)
                b_probs = torch.softmax((ncol.outputs[0][0, -1].float() @ W32.T), dim=-1)
                f_probs = torch.softmax(out.logits[0, -1].float(), dim=-1)
            b_top_p, b_top_i = b_probs.topk(5)
            f_top_p, f_top_i = f_probs.topk(5)
            def cell(pr_row, ti_row, tp_row, e=None):
                cp = float(pr_row[cid].item())
                rank = int((pr_row > pr_row[cid]).sum().item())
                return {"top1_id": int(ti_row[0]), "top1_prob": float(tp_row[0]),
                        "correct_prob": cp, "correct_rank": rank,
                        "correct_in_top1": bool(int(ti_row[0]) == cid),
                        "entropy": (float(e.item()) if e is not None else None),
                        "top5": [{"id": int(i), "text": tok.decode([int(i)]),
                                  "prob": float(v)} for i, v in zip(ti_row.tolist(), tp_row.tolist())]}
            visits = []
            for v in range(NV):
                c = cell(probs[v], top_i[v], top_p[v], ent[v])
                c.update({"visit": v + 1, "layer": v % NP, "loop": v // NP + 1})
                visits.append(c)
            rec = {"index": idx, "id": p["id"], "category": p["category"],
                   "expected": p["expected"], "correct_token_id": cid,
                   "boundary": cell(b_probs, b_top_i, b_top_p),
                   "final": cell(f_probs, f_top_i, f_top_p),
                   "boundary_top1_id": int(b_top_i[0]),
                   "final_top1_id": int(f_top_i[0]),
                   "prompt_token_len": len(ids),
                   "visits": visits}
            records.append(rec)
            if (pi + 1) % 10 == 0:
                log(f"capture {pi+1}/{n} {time.time()-t0:.0f}s")
    finally:
        coll.detach(); mlp.detach(); ncol.detach()
    np.savez(os.path.join(OUT, "hiddens_p23.npz"), outputs=hidden_out)
    np.savez(os.path.join(OUT, "mlp_acts.npz"), acts=mlp_acts)
    save_json("capture_p23.json", {"records": records,
                                   "meta": {"model": MODEL_ID, "seconds": round(time.time() - t0, 1)}})
    log("capture done", f"{time.time()-t0:.0f}s")


def subgroups(records):
    flip, sc, sw = [], [], []
    for r in records:
        b, f = r["boundary"]["correct_in_top1"], r["final"]["correct_in_top1"]
        if (not b) and f:
            flip.append(r["index"])
        elif b and f:
            sc.append(r["index"])
        elif (not b) and (not f):
            sw.append(r["index"])
    return {"flip_to_correct": flip, "stable_correct": sc, "stable_wrong": sw,
            "degrade": [r["index"] for r in records
                        if r["boundary"]["correct_in_top1"]
                        and not r["final"]["correct_in_top1"]]}


def stage_neuron_stats(prompts, records):
    acts = np.load(os.path.join(OUT, "mlp_acts.npz"))["acts"].astype(np.float32)
    n = acts.shape[0]
    sg = subgroups(records)
    flip = np.array(sg["flip_to_correct"]); sc = np.array(sg["stable_correct"])
    final_correct = np.array([r["final"]["correct_in_top1"] for r in records])
    log("subgroups", {k: len(v) for k, v in sg.items()})
    # per layer block computations (memory-light)
    global_rows, flip_rows, corr_rows = [], [], []
    for layer in range(NP):
        a1 = acts[:, layer, :]          # n x INTER
        a2 = acts[:, layer + NP, :]
        d = a2 - a1
        md = d.mean(0); sd = d.std(0)
        dz = md / np.maximum(sd, 1e-9)
        tstat = dz * np.sqrt(n)
        m1 = a1.mean(0); m2 = a2.mean(0)
        ratio = (m2 + 1e-6) / (np.abs(m1) + 1e-6)
        flip_eff = d[flip].mean(0) - d[sc].mean(0)
        pooled = np.sqrt(0.5 * (d[flip].var(0) + d[sc].var(0)))
        flip_z = flip_eff / np.maximum(pooled, 1e-9)
        corr_eff = a2[final_correct].mean(0) - a2[~final_correct].mean(0)
        corr_pool = np.sqrt(0.5 * (a2[final_correct].var(0) + a2[~final_correct].var(0)))
        corr_z = corr_eff / np.maximum(corr_pool, 1e-9)
        def topk(score, k, extra):
            idxs = np.argpartition(-np.abs(score), k)[:k]
            idxs = idxs[np.argsort(-np.abs(score[idxs]))]
            rows = []
            for j in idxs:
                r = {"layer": layer, "neuron": int(j)}
                r.update(extra(j))
                rows.append(r)
            return rows
        global_rows += topk(dz, 15, lambda j: {
            "mean_act_loop1": float(m1[j]), "mean_act_loop2": float(m2[j]),
            "mean_diff": float(md[j]), "std_diff": float(sd[j]),
            "cohen_dz": float(dz[j]), "t": float(tstat[j]),
            "ratio_mean2_absmean1": float(ratio[j]),
            "flip_z": float(flip_z[j]), "corr_z_loop2": float(corr_z[j])})
        flip_rows += topk(flip_z, 15, lambda j: {
            "mean_act_loop1": float(m1[j]), "mean_act_loop2": float(m2[j]),
            "mean_diff": float(md[j]), "cohen_dz": float(dz[j]),
            "flip_mean_diff": float(d[flip, j].mean()),
            "sc_mean_diff": float(d[sc, j].mean()),
            "flip_effect": float(flip_eff[j]), "flip_z": float(flip_z[j])})
        corr_rows += topk(corr_z, 10, lambda j: {
            "mean_act_loop1": float(m1[j]), "mean_act_loop2": float(m2[j]),
            "mean_diff": float(md[j]), "cohen_dz": float(dz[j]),
            "corr_effect_loop2": float(corr_eff[j]), "corr_z_loop2": float(corr_z[j])})
    def rank(rows, key, k=40):
        return sorted(rows, key=lambda r: -abs(r[key]))[:k]
    out = {"subgroups": sg,
           "n_flip": len(flip), "n_sc": len(sc), "n_sw": len(sg["stable_wrong"]),
           "top_global_dz": rank(global_rows, "cohen_dz"),
           "top_flip_z": rank(flip_rows, "flip_z"),
           "top_corr_z": rank(corr_rows, "corr_z_loop2")}
    # candidates: top8 flip_z distinct + top4 global dz distinct (not already)
    cand, seen = [], set()
    for r in out["top_flip_z"][:8] + out["top_global_dz"]:
        key = (r["layer"], r["neuron"])
        if key in seen:
            continue
        seen.add(key)
        cand.append({"layer": r["layer"], "neuron": r["neuron"],
                     "mean_diff": r["mean_diff"]})
        if len(cand) >= 12:
            break
    out["candidates"] = cand
    save_json("neuron_stats.json", out)
    for c in cand:
        log("CAND", c)
    return out


def run_gen_set(prompts, tok, model, loops, indices, tag, steerers=()):
    old = model.config.num_loops
    model.config.num_loops = loops
    recs = []
    t0 = time.time()
    try:
        for k, idx in enumerate(indices):
            p = prompts[idx]
            t_rec = time.time()
            text, gids = greedy(tok, model, encode(tok, p["prompt"]), steerers)
            recs.append({"index": idx, "id": p["id"], "category": p["category"],
                         "expected": p["expected"], "generated": text,
                         "seconds": round(time.time() - t_rec, 3),
                         "n_decode_steps": len(gids), "generated_token_ids": gids,
                         **score_generation(text, p["expected"])})
            if (k + 1) % 20 == 0:
                log(tag, k + 1, "/", len(indices), f"{time.time()-t0:.0f}s")
    finally:
        model.config.num_loops = old
    return recs


def stage_regen_timing_halting(prompts, tok, model, records):
    base, layers, norm, lm_head = parts(model)
    all_idx = list(range(len(prompts)))
    full = run_gen_set(prompts, tok, model, 2, all_idx, "regen_full")
    save_json("gen_full_p23.json", {"records": full})
    loop1 = run_gen_set(prompts, tok, model, 1, all_idx, "regen_loop1")
    save_json("gen_loop1_p23.json", {"records": loop1})
    # single-forward timing (warm, 40 prompts x 3 reps)
    timing = {}
    for loops in (1, 2):
        old = model.config.num_loops
        model.config.num_loops = loops
        times = []
        try:
            for rep in range(3):
                for idx in all_idx[::3][:34]:
                    ids = encode(tok, prompts[idx]["prompt"])
                    torch.cuda.synchronize(); t_s = time.time()
                    with torch.no_grad():
                        model(input_ids=torch.tensor([ids], device="cuda"),
                              use_cache=False)
                    torch.cuda.synchronize()
                    times.append(time.time() - t_s)
        finally:
            model.config.num_loops = old
        timing[f"loops{loops}"] = {"n_forwards": len(times),
                                   "mean_s": float(np.mean(times)),
                                   "median_s": float(np.median(times))}
        log("TIMING", loops, timing[f"loops{loops}"])
    # ridge tuned lens at visit 22 (fit cal60 -> final hidden is at visit44
    # normed state; here predict final normed state from visit22 raw out)
    data = np.load(os.path.join(OUT, "hiddens_p23.npz"))
    outs = torch.tensor(data["outputs"], dtype=torch.float32)  # 100x44x3072
    cal, test = stratified_cal_test_split(prompts)
    # final normed state = norm(visit44 output) (shared norm, native readout)
    with torch.no_grad():
        fh = norm(outs[:, 43, :].cuda()).cpu()
    W32 = lm_head.weight.detach().float()
    with torch.no_grad():
        final_logits = fh.cuda() @ W32.T
        final_top1 = final_logits.argmax(-1).cpu().tolist()
    tuned = {}
    for visit in (22, 44):
        X = outs[:, visit - 1, :].cuda()
        Xtr = X[cal]; xm = Xtr.mean(0); ym = fh[cal].cuda().mean(0)
        Xc = Xtr - xm; Yc = fh[cal].cuda() - ym
        K = Xc @ Xc.T
        lam = 0.1 * torch.trace(K).item() / len(cal)
        alpha = torch.linalg.solve(
            K + lam * torch.eye(len(cal), device="cuda"), Yc)
        with torch.no_grad():
            pred = (X - xm) @ Xc.T @ alpha + ym
            probs = torch.softmax(pred @ W32.T, dim=-1)
            top_p, top_i = probs.topk(5, dim=-1)
        tuned[f"visit{visit}"] = {
            "lam": lam,
            "top1_id": top_i[:, 0].cpu().tolist(),
            "top1_prob": top_p[:, 0].cpu().tolist(),
            "correct_prob": [float(probs[i, records[i]["correct_token_id"]].item())
                             for i in range(len(prompts))]}
        log("TUNED", visit, "test top1 acc",
            float(np.mean([tuned[f"visit{visit}"]["top1_id"][i] ==
                           records[i]["correct_token_id"] for i in test])))
    out = {"gen_full": full, "gen_loop1": loop1, "single_forward_timing": timing,
           "tuned_lens_visit22_44": {k: {"lam": v["lam"],
                                         "records": [{"index": i,
                                                      "top1_id": v["top1_id"][i],
                                                      "top1_prob": v["top1_prob"][i],
                                                      "correct_prob": v["correct_prob"][i]}
                                                     for i in all_idx]}
                                     for k, v in tuned.items()},
           "cal_indices": cal, "test_indices": test}
    save_json("regen_timing_halting.json", out)
    return out


def steered_first_token(prompts, tok, model, records, steer, indices):
    """steer: NeuronSteer already attached (caller detaches). Returns rows
    with stock/steered boundary+final top1 and correct-token probs."""
    base, layers, norm, lm_head = parts(model)
    W32 = lm_head.weight.detach().float()
    ncol = NormCollector(norm).attach()
    rows = []
    try:
        for idx in indices:
            p = prompts[idx]
            cid = records[idx]["correct_token_id"]
            ids = encode(tok, p["prompt"])
            out = first_token(model, ids, steerers=[steer], norm_col=ncol)
            with torch.no_grad():
                f_probs = torch.softmax(out.logits[0, -1].float(), dim=-1)
                b_probs = torch.softmax(
                    ncol.outputs[0][0, -1].float() @ W32.T, dim=-1) \
                    if len(ncol.outputs) >= 1 else None
            rows.append({
                "index": idx,
                "steered_final_top1": int(f_probs.argmax().item()),
                "steered_final_correct_prob": float(f_probs[cid].item()),
                "steered_boundary_top1": (int(b_probs.argmax().item())
                                          if b_probs is not None else None),
                "steered_boundary_correct_prob": (
                    float(b_probs[cid].item()) if b_probs is not None else None),
                "stock_final_top1": records[idx]["final_top1_id"],
                "stock_boundary_top1": records[idx]["boundary_top1_id"],
                "correct_token_id": cid})
    finally:
        ncol.detach()
    return rows


def flip_summary(rows, records):
    def rate(fn, subset):
        xs = [r for r in rows if r["index"] in subset]
        return (float(np.mean([fn(r) for r in xs])) if xs else None, len(xs))
    all_idx = set(r["index"] for r in rows)
    sg = subgroups(records)
    out = {}
    out["final_correct_rate"] = rate(
        lambda r: r["steered_final_top1"] == r["correct_token_id"], all_idx)[0]
    out["boundary_correct_rate"] = rate(
        lambda r: r["steered_boundary_top1"] == r["correct_token_id"], all_idx)[0]
    out["flip_to_boundary_rate"] = rate(
        lambda r: r["steered_final_top1"] == r["stock_boundary_top1"]
        and r["steered_final_top1"] != r["stock_final_top1"], all_idx)[0]
    out["changed_from_stock_rate"] = rate(
        lambda r: r["steered_final_top1"] != r["stock_final_top1"], all_idx)[0]
    for name in ("flip_to_correct", "stable_correct", "stable_wrong"):
        sub = set(sg[name]) & all_idx
        out[f"{name}_final_correct_rate"] = rate(
            lambda r: r["steered_final_top1"] == r["correct_token_id"], sub)[0]
        out[f"{name}_boundary_correct_rate"] = rate(
            lambda r: r["steered_boundary_top1"] == r["correct_token_id"], sub)[0]
        out[f"{name}_n"] = len(sub)
    return out


def stage_neuron_steering(prompts, tok, model, records, stats):
    base, layers, norm, lm_head = parts(model)
    downs = find_down_projs(layers)
    rng = random.Random(SEED)
    top_flip_set = {(r["layer"], r["neuron"]) for r in stats["top_flip_z"][:300]}
    results = {"candidates": stats["candidates"], "conditions": []}
    all_idx = list(range(len(prompts)))
    t0 = time.time()
    for ci, cand in enumerate(stats["candidates"]):
        layer, neuron = cand["layer"], cand["neuron"]
        up = cand["mean_diff"] >= 0
        anti_scale = 0.0 if up else 2.0
        pro_scale = 2.0 if up else 0.0
        for cond, tloop, scale in (("anti_loop2", 1, anti_scale),
                                   ("pro_loop1", 0, pro_scale)):
            steer = NeuronSteer(downs[layer], neuron, tloop, scale).attach()
            try:
                rows = steered_first_token(prompts, tok, model, records,
                                           steer, all_idx)
            finally:
                steer.detach()
            entry = {"candidate_index": ci, "layer": layer, "neuron": neuron,
                     "mean_diff": cand["mean_diff"], "direction": "up" if up else "down",
                     "condition": cond, "target_loop": tloop + 1, "scale": scale,
                     "summary": flip_summary(rows, records), "rows": rows}
            results["conditions"].append(entry)
            log(f"NEURON {ci} L{layer} n{neuron} {cond} scale={scale} "
                f"finalcorr={entry['summary']['final_correct_rate']:.3f} "
                f"flip2bnd={entry['summary']['flip_to_boundary_rate']:.3f} "
                f"{time.time()-t0:.0f}s")
            save_json("neuron_steering_first.json", results)
    # random controls: top-6 candidates, 2 random same-layer neurons each,
    # anti-Loop2 only, same scale magnitude logic by the candidate direction
    rand_conds = []
    for ci, cand in enumerate(stats["candidates"][:6]):
        layer = cand["layer"]
        up = cand["mean_diff"] >= 0
        scale = 0.0 if up else 2.0
        picks = []
        while len(picks) < 2:
            j = rng.randrange(INTER)
            if (layer, j) not in top_flip_set and all(p[1] != j for p in picks):
                picks.append((layer, j))
        for (ly, j) in picks:
            steer = NeuronSteer(downs[ly], j, 1, scale).attach()
            try:
                rows = steered_first_token(prompts, tok, model, records,
                                           steer, all_idx)
            finally:
                steer.detach()
            entry = {"control_for_candidate": ci, "layer": ly, "neuron": j,
                     "condition": "anti_loop2_random", "scale": scale,
                     "summary": flip_summary(rows, records), "rows": rows}
            rand_conds.append(entry)
            log(f"RANDCTRL cand{ci} L{ly} n{j} finalcorr="
                f"{entry['summary']['final_correct_rate']:.3f}")
            results["random_controls"] = rand_conds
            save_json("neuron_steering_first.json", results)
    return results


def stage_neuron_gen(prompts, tok, model, records, stats, regen):
    base, layers, norm, lm_head = parts(model)
    downs = find_down_projs(layers)
    sg = subgroups(records)
    subset = sorted(set(sg["flip_to_correct"]) | set(sg["stable_wrong"]))
    full_by = {r["index"]: r for r in regen["gen_full"]}
    results = {"subset": subset,
               "stock_full_contains": float(np.mean(
                   [full_by[i]["contains"] for i in subset])),
               "conditions": []}
    for ci, cand in enumerate(stats["candidates"][:4]):
        layer, neuron = cand["layer"], cand["neuron"]
        up = cand["mean_diff"] >= 0
        for cond, tloop, scale in (("anti_loop2", 1, 0.0 if up else 2.0),
                                   ("pro_loop1", 0, 2.0 if up else 0.0)):
            steer = NeuronSteer(downs[layer], neuron, tloop, scale).attach()
            try:
                recs = run_gen_set(prompts, tok, model, 2, subset,
                                   f"n{cand['layer']}_{cond}", steerers=[steer])
            finally:
                steer.detach()
            entry = {"candidate_index": ci, "layer": layer, "neuron": neuron,
                     "condition": cond, "scale": scale,
                     "contains_acc": float(np.mean([r["contains"] for r in recs])),
                     "changed_vs_stock_rate": float(np.mean(
                         [r["generated"] != full_by[r["index"]]["generated"]
                          for r in recs])),
                     "records": recs}
            results["conditions"].append(entry)
            log(f"NEURONGEN cand{ci} {cond} contains={entry['contains_acc']:.3f}")
            save_json("neuron_steering_gen.json", results)
    return results


def hard_mathlogic_indices(records, regen):
    full_by = {r["index"]: r for r in regen["gen_full"]}
    out = []
    for r in records:
        if r["category"] == "factual":
            continue
        if (not full_by[r["index"]]["contains"]) or \
                (not r["final"]["correct_in_top1"]):
            out.append(r["index"])
    return out


def stage_resid_steer(prompts, tok, model, records, regen):
    base, layers, norm, lm_head = parts(model)
    data = np.load(os.path.join(OUT, "hiddens_p23.npz"))
    outs = torch.tensor(data["outputs"], dtype=torch.float32)
    cal, test = stratified_cal_test_split(prompts)
    deltas = {}
    for layer in range(NP):
        d = (outs[cal, layer + NP, :] - outs[cal, layer, :]).mean(0)
        deltas[layer] = d.cuda()
    subset = hard_mathlogic_indices(records, regen)
    full_by = {r["index"]: r for r in regen["gen_full"]}
    results = {"subset": subset,
               "stock_full_contains_on_subset": float(np.mean(
                   [full_by[i]["contains"] for i in subset])),
               "conditions": []}
    conds = [("all_beta0.5", 0.5, list(range(NP))),
             ("all_beta1.0", 1.0, list(range(NP))),
             ("all_beta2.0", 2.0, list(range(NP))),
             ("late17-21_beta1.0", 1.0, list(range(17, 22))),
             ("layer0_beta1.0", 1.0, [0]),
             ("layers18-21_beta1.0", 1.0, list(range(18, 22)))]
    for name, beta, layers_on in conds:
        steer = ResidualSteer(layers, deltas, layers_on, beta).attach()
        try:
            recs = run_gen_set(prompts, tok, model, 2, subset,
                               f"resid_{name}", steerers=[steer])
        finally:
            steer.detach()
        entry = {"condition": name, "beta": beta, "layers_on": layers_on,
                 "contains_acc": float(np.mean([r["contains"] for r in recs])),
                 "exact_acc": float(np.mean([r["exact"] for r in recs])),
                 "changed_vs_stock_rate": float(np.mean(
                     [r["generated"] != full_by[r["index"]]["generated"]
                      for r in recs])),
                 "mean_correct_prob_first": None, "records": recs}
        results["conditions"].append(entry)
        log(f"RESID {name} contains={entry['contains_acc']:.3f} "
            f"(stock {results['stock_full_contains_on_subset']:.3f})")
        save_json("residual_steering.json", results)
    return results


PERT_LAYER = 19


def stage_healing(prompts, tok, model, records, stats, regen):
    """Self-healing test: inject a Loop1 perturbation at layer 19 only
    (structured = mean Loop2-Loop1 delta direction at that layer, or a
    random unit direction, matched norm), then let Loop2 run clean.
    Healing = final top1 correct on the flip-to-correct subset (clean
    Loop1 boundary wrong, clean final correct). Trajectory distance to
    the clean 44-visit trajectory is tracked per visit. Ablation scan:
    suppress each candidate Loop2 neuron (scale 0) on top of the
    structured perturbation and measure the healed-rate drop."""
    base, layers, norm, lm_head = parts(model)
    downs = find_down_projs(layers)
    W32 = lm_head.weight.detach().float()
    data = np.load(os.path.join(OUT, "hiddens_p23.npz"))
    clean_outs = data["outputs"].astype(np.float32)  # 100x44x3072
    cal, _test = stratified_cal_test_split(prompts)
    L = PERT_LAYER
    mean_norm = float(np.linalg.norm(clean_outs[cal, L, :], axis=-1).mean())
    delta = (clean_outs[cal, L + NP, :] - clean_outs[cal, L, :]).mean(0)
    unit_struct = delta / np.linalg.norm(delta)
    rng = np.random.RandomState(SEED)
    rv = rng.randn(HID).astype(np.float32)
    unit_rand = rv / np.linalg.norm(rv)
    sg = subgroups(records)
    flip = sg["flip_to_correct"]
    sw = sg["stable_wrong"]
    subset = sorted(set(flip) | set(sw))
    full_by = {r["index"]: r for r in regen["gen_full"]}
    ncol = NormCollector(norm).attach()
    results = {"pert_layer": L, "mean_resid_norm": mean_norm,
               "direction": "mean(Loop2-Loop1 delta) at layer 19, Loop1 only",
               "flip_subset": flip, "stable_wrong_subset": sw,
               "conditions": [], "ablation_scan": []}

    def run_ft(steerers, indices):
        rows = []
        for idx in indices:
            cid = records[idx]["correct_token_id"]
            ids = encode(tok, prompts[idx]["prompt"])
            out = first_token(model, ids, steerers=steerers, norm_col=ncol)
            with torch.no_grad():
                f_probs = torch.softmax(out.logits[0, -1].float(), dim=-1)
                b_probs = torch.softmax(
                    ncol.outputs[0][0, -1].float() @ W32.T, dim=-1)
            rows.append({"index": idx,
                         "final_top1": int(f_probs.argmax().item()),
                         "final_correct_prob": float(f_probs[cid].item()),
                         "final_correct": bool(int(f_probs.argmax().item()) == cid),
                         "boundary_top1": int(b_probs.argmax().item()),
                         "boundary_correct": bool(int(b_probs.argmax().item()) == cid)})
        return rows

    def summ(rows, indices):
        sub = [r for r in rows if r["index"] in set(indices)]
        return {"n": len(sub),
                "final_correct_rate": float(np.mean([r["final_correct"] for r in sub])),
                "boundary_correct_rate": float(np.mean([r["boundary_correct"] for r in sub])),
                "mean_final_correct_prob": float(np.mean(
                    [r["final_correct_prob"] for r in sub]))}

    def trajectory(steer, indices):
        coll = VisitCollector(layers).attach()
        per_visit_dist = np.zeros(NV); per_visit_cos = np.zeros(NV); cnt = 0
        try:
            for idx in indices:
                ids = encode(tok, prompts[idx]["prompt"])
                coll.reset(); ncol.reset()
                first_token(model, ids, steerers=[steer])
                outs = torch.stack([v[0] for v in coll.outputs]).float().cpu().numpy()
                cl = clean_outs[idx]
                per_visit_dist += np.linalg.norm(outs - cl, axis=-1) / \
                    np.maximum(np.linalg.norm(cl, axis=-1), 1e-9)
                per_visit_cos += (outs * cl).sum(-1) / np.maximum(
                    np.linalg.norm(outs, axis=-1) * np.linalg.norm(cl, axis=-1), 1e-9)
                cnt += 1
        finally:
            coll.detach()
        d = (per_visit_dist / cnt).tolist(); c = (per_visit_cos / cnt).tolist()
        return {"mean_rel_dist_loop1": float(np.mean(d[:NP])),
                "mean_rel_dist_loop2": float(np.mean(d[NP:])),
                "rel_dist_last_visit": float(d[-1]),
                "mean_cos_loop1": float(np.mean(c[:NP])),
                "mean_cos_loop2": float(np.mean(c[NP:])),
                "cos_last_visit": float(c[-1]),
                "per_visit_rel_dist": [round(float(x), 4) for x in d],
                "per_visit_cos": [round(float(x), 4) for x in c]}

    try:
        for name, unit, gamma in (("struct_g0.5", unit_struct, 0.5),
                                  ("struct_g1.0", unit_struct, 1.0),
                                  ("rand_g0.5", unit_rand, 0.5),
                                  ("rand_g1.0", unit_rand, 1.0)):
            vec = torch.tensor(gamma * mean_norm * unit,
                               dtype=torch.float32, device="cuda")
            steer = ResidualSteer(layers, {L: vec}, [L], 1.0).attach()
            try:
                rows = run_ft([steer], subset)
                traj = trajectory(steer, flip) if gamma == 1.0 else None
                gen_recs = run_gen_set(prompts, tok, model, 2, flip,
                                       f"heal_{name}", steerers=[steer]) \
                    if gamma == 1.0 else []
            finally:
                steer.detach()
            e = {"condition": name, "gamma": gamma,
                 "pert_norm": float(gamma * mean_norm),
                 "flip": summ(rows, flip), "stable_wrong": summ(rows, sw),
                 "trajectory_on_flip": traj,
                 "gen_contains_on_flip": (float(np.mean(
                     [r["contains"] for r in gen_recs])) if gen_recs else None),
                 "rows": rows}
            results["conditions"].append(e)
            log(f"HEAL {name} flip_finalcorr={e['flip']['final_correct_rate']:.3f} "
                f"bndcorr={e['flip']['boundary_correct_rate']:.3f} "
                f"traj_last_dist={traj['rel_dist_last_visit'] if traj else None} "
                f"gen={e['gen_contains_on_flip']}")
            save_json("healing.json", results)
        # ablation scan: structured g1.0 perturbation + Loop2 suppression
        vec = torch.tensor(1.0 * mean_norm * unit_struct,
                           dtype=torch.float32, device="cuda")
        pert_only = [e for e in results["conditions"]
                     if e["condition"] == "struct_g1.0"][0]
        base_healed = pert_only["flip"]["final_correct_rate"]
        results["pert_only_healed_rate_flip"] = base_healed
        scan_cands, seen = [], set()
        for c in stats["candidates"][:8] + stats.get("top_corr_z", [])[:12]:
            key = (c["layer"], c["neuron"])
            if key not in seen:
                seen.add(key)
                scan_cands.append({"layer": c["layer"], "neuron": c["neuron"],
                                   "source": "candidate/corr"})
            if len(scan_cands) >= 12:
                break
        py_rng = random.Random(SEED + 7)
        rand_scan = []
        for c in scan_cands[:4]:
            while True:
                j = py_rng.randrange(INTER)
                if (c["layer"], j) not in seen:
                    rand_scan.append({"layer": c["layer"], "neuron": j,
                                      "source": "random_control"})
                    seen.add((c["layer"], j))
                    break
        for cand in scan_cands + rand_scan:
            pert = ResidualSteer(layers, {L: vec}, [L], 1.0).attach()
            neur = NeuronSteer(downs[cand["layer"]], cand["neuron"], 1, 0.0).attach()
            try:
                rows = run_ft([pert, neur], flip)
            finally:
                pert.detach(); neur.detach()
            healed = float(np.mean([r["final_correct"] for r in rows]))
            e = dict(cand)
            e.update({"healed_rate_flip": healed,
                      "healed_drop_vs_pert_only": base_healed - healed,
                      "rows": rows})
            results["ablation_scan"].append(e)
            log(f"HEALSCAN L{cand['layer']} n{cand['neuron']} {cand['source']} "
                f"healed={healed:.3f} drop={base_healed - healed:+.3f}")
            save_json("healing.json", results)
    finally:
        ncol.detach()
    results["stock_contains_on_flip"] = float(np.mean(
        [full_by[i]["contains"] for i in flip]))
    save_json("healing.json", results)
    return results


def stage_loop3_diag(prompts, tok, model, records, introspect):
    base, layers, norm, lm_head = parts(model)
    hard = [r["index"] for r in records
            if r["visits"][-1]["correct_prob"] < 0.5
            or not r["visits"][-1]["correct_in_top1"]]
    coll = VisitCollector(layers).attach()
    ncol = NormCollector(norm).attach()
    W32 = lm_head.weight.detach().float()
    old = model.config.num_loops
    model.config.num_loops = 3
    per_prompt = []
    t0 = time.time()
    try:
        for idx in hard:
            p = prompts[idx]
            cid = records[idx]["correct_token_id"]
            ids = encode(tok, p["prompt"])
            coll.reset(); ncol.reset()
            with torch.no_grad():
                out = model(input_ids=torch.tensor([ids], device="cuda"),
                            use_cache=False)
            nvis = coll.visit_count()
            assert nvis == 3 * NP, (idx, nvis)
            outs = torch.stack([v[0] for v in coll.outputs]).float()
            norms = outs.norm(dim=-1)
            cos_vs_loop2 = []
            for layer in range(NP):
                a = outs[layer + 2 * NP]; b = outs[layer + NP]
                cos_vs_loop2.append(float(torch.nn.functional.cosine_similarity(
                    a, b, dim=0).item()))
            entry_cos = {}
            if len(ncol.outputs) >= 3:
                e = [o[0, -1].float() for o in ncol.outputs[:3]]
                entry_cos = {
                    "loop3entry_vs_loop2entry": float(torch.nn.functional.cosine_similarity(e[2], e[1], dim=0).item()),
                    "loop3entry_vs_loop1entry": float(torch.nn.functional.cosine_similarity(e[2], e[0], dim=0).item()),
                    "loop2entry_vs_loop1entry": float(torch.nn.functional.cosine_similarity(e[1], e[0], dim=0).item()),
                    "entry_norms": [float(x.norm().item()) for x in e]}
            with torch.no_grad():
                l3 = outs[2 * NP:].cuda()
                normed = norm(l3).float()
                logits = normed @ W32.T
                probs = torch.softmax(logits, dim=-1)
                ent = -(probs * probs.clamp_min(1e-12).log()).sum(-1)
                top1 = logits.argmax(-1)
            per_prompt.append({
                "index": idx, "id": p["id"], "category": p["category"],
                "residual_norms": [round(float(x), 3) for x in norms.tolist()],
                "mean_resid_norm_loop1": float(norms[:NP].mean().item()),
                "mean_resid_norm_loop2": float(norms[NP:2 * NP].mean().item()),
                "mean_resid_norm_loop3": float(norms[2 * NP:].mean().item()),
                "cos_loop3_vs_loop2_per_layer": cos_vs_loop2,
                "mean_cos_loop3_vs_loop2": float(np.mean(cos_vs_loop2)),
                "entry_cosines": entry_cos,
                "loop3_lens": [{"visit": 45 + k, "layer": k % NP,
                                "correct_prob": float(probs[k, cid].item()),
                                "top1_correct": bool(int(top1[k]) == cid),
                                "entropy": float(ent[k].item())}
                               for k in range(NP)]})
            log(f"loop3diag {idx} {time.time()-t0:.0f}s")
    finally:
        model.config.num_loops = old
        coll.detach(); ncol.detach()
    # attention entropy on loop3 (best effort; needs exposed attentions)
    attn = {"available": False}
    if introspect.get("attention_probe_sdpa", {}).get("ok"):
        try:
            model.config.num_loops = 3
            vals = []
            for idx in hard[:12]:
                ids = encode(tok, prompts[idx]["prompt"])
                with torch.no_grad():
                    out = model(input_ids=torch.tensor([ids], device="cuda"),
                                use_cache=False, output_attentions=True)
                a = out.attentions
                if a is not None and len(a) >= NP:
                    # last NP entries = final loop (loop3) if per-visit list
                    tail = a[-NP:]
                    ents = []
                    for t in tail:
                        pr = t[0, :, -1, :].float()
                        ent_h = -(pr.clamp_min(1e-12) *
                                  pr.clamp_min(1e-12).log()).sum(-1)
                        ents.append(float(ent_h.mean().item()))
                    vals.append({"index": idx, "n_attn_entries": len(a),
                                 "loop3_attn_entropy_per_layer": ents})
            if vals:
                attn = {"available": True, "n_entries_note":
                        "last 22 entries of attentions tuple (loop3 visits)",
                        "per_prompt": vals}
        except Exception as e:  # noqa: BLE001
            attn = {"available": False, "reason": f"{type(e).__name__}: {e}"}
        finally:
            model.config.num_loops = old
    else:
        attn = {"available": False,
                "reason": "output_attentions not exposed under sdpa "
                          "(see introspect.json); entropy not measured"}
    agg = {}
    if per_prompt:
        agg = {
            "mean_resid_norm_by_loop": {
                "loop1": float(np.mean([r["mean_resid_norm_loop1"] for r in per_prompt])),
                "loop2": float(np.mean([r["mean_resid_norm_loop2"] for r in per_prompt])),
                "loop3": float(np.mean([r["mean_resid_norm_loop3"] for r in per_prompt]))},
            "mean_cos_loop3_vs_loop2": float(np.mean(
                [r["mean_cos_loop3_vs_loop2"] for r in per_prompt])),
            "per_layer_mean_resid_norm": [
                float(np.mean([r["residual_norms"][v] for r in per_prompt]))
                for v in range(3 * NP)],
            "per_layer_mean_cos_l3_vs_l2": [
                float(np.mean([r["cos_loop3_vs_loop2_per_layer"][l]
                               for r in per_prompt])) for l in range(NP)],
            "loop3_lens_mean": [
                {"visit": 45 + k, "layer": k,
                 "mean_correct_prob": float(np.mean(
                     [r["loop3_lens"][k]["correct_prob"] for r in per_prompt])),
                 "frac_top1": float(np.mean(
                     [r["loop3_lens"][k]["top1_correct"] for r in per_prompt])),
                 "mean_entropy": float(np.mean(
                     [r["loop3_lens"][k]["entropy"] for r in per_prompt]))}
                for k in range(NP)]}
    out = {"hard_indices": hard, "per_prompt": per_prompt,
           "aggregate": agg, "attention_entropy": attn}
    save_json("loop3_diag.json", out)
    return out


def loop3_first_token(prompts, tok, model, records, indices, hook):
    old = model.config.num_loops
    model.config.num_loops = 3
    rows = []
    try:
        for idx in indices:
            p = prompts[idx]
            cid = records[idx]["correct_token_id"]
            ids = encode(tok, p["prompt"])
            if hook is not None:
                hook.reset()
            out = first_token(model, ids,
                              steerers=[hook] if hook is not None else [])
            probs = torch.softmax(out.logits[0, -1].float(), dim=-1)
            rows.append({"index": idx,
                         "top1_id": int(probs.argmax().item()),
                         "correct_prob": float(probs[cid].item()),
                         "top1_correct": bool(int(probs.argmax().item()) == cid)})
    finally:
        model.config.num_loops = old
    return rows


def ft_summary(rows):
    return {"n": len(rows),
            "top1_acc": float(np.mean([r["top1_correct"] for r in rows])),
            "mean_correct_prob": float(np.mean([r["correct_prob"] for r in rows]))}


def stage_loop3_cures(prompts, tok, model, records, regen):
    base, layers, norm, lm_head = parts(model)
    hard = [r["index"] for r in records
            if r["visits"][-1]["correct_prob"] < 0.5
            or not r["visits"][-1]["correct_in_top1"]]
    cal = hard[0::2]       # 12 interleaved
    held = hard[1::2]      # 12 interleaved
    # target RMS per layer from calibration prompts' Loop2 visits
    data = np.load(os.path.join(OUT, "hiddens_p23.npz"))
    outs = torch.tensor(data["outputs"], dtype=torch.float32)
    target_rms = {}
    for layer in range(NP):
        v = outs[cal, layer + NP, :]
        target_rms[layer] = float(v.pow(2).mean(-1).sqrt().mean().item())
    full_by = {r["index"]: r for r in regen["gen_full"]}
    results = {"hard_indices": hard, "cal_indices": cal, "held_indices": held,
               "target_rms_loop2_cal": target_rms, "grid": []}
    def add_grid(name, make_hook):
        hook = make_hook()
        if hook is not None:
            hook.attach()
        try:
            r_cal = loop3_first_token(prompts, tok, model, records, cal, hook)
            r_held = loop3_first_token(prompts, tok, model, records, held, hook)
        finally:
            if hook is not None:
                hook.detach()
        e = {"condition": name, "cal": ft_summary(r_cal),
             "held": ft_summary(r_held), "cal_rows": r_cal, "held_rows": r_held}
        results["grid"].append(e)
        log(f"L3CURE {name} cal_cp={e['cal']['mean_correct_prob']:.4f} "
            f"held_cp={e['held']['mean_correct_prob']:.4f} "
            f"held_top1={e['held']['top1_acc']:.3f}")
        save_json("loop3_cures.json", results)
        return e
    add_grid("stock_loop3", lambda: None)
    for a in (0.5, 0.75, 1.25, 1.5):
        add_grid(f"entry_scale{a}", lambda a=a: NormEntry(norm, "scale", alpha=a))
    for a in (0.0, 0.25, 0.5, 0.75):
        add_grid(f"entry_blend_a{a}_toLoop1", lambda a=a: NormEntry(norm, "blend", a=a))
    for al in (0.0, 0.25, 0.5, 0.75):
        add_grid(f"loop3_resid_damp{al}", lambda al=al: Loop3Hook(layers, "damp", alpha=al))
    add_grid("loop3_rms_rescale_to_loop2", lambda: Loop3Hook(layers, "rms", target_rms=target_rms))
    # DiscoLoop projection: probs via lm_head, add alpha*probs@W back
    # into the residual entering Loop3 (source = Loop2 or Loop1 exit)
    for src in ("loop2", "loop1"):
        for al in (0.1, 0.25, 0.5, 1.0):
            add_grid(f"disco_from{src}_a{al}",
                     lambda src=src, al=al: DiscoEntry(
                         norm, lm_head.weight.detach(), al, source=src))
    # learned scalar gate: best damping alpha on CAL only (mean correct prob)
    damp_grid = [e for e in results["grid"] if e["condition"].startswith("loop3_resid_damp")]
    best_damp = max(damp_grid, key=lambda e: e["cal"]["mean_correct_prob"])
    scale_grid = [e for e in results["grid"] if e["condition"].startswith("entry_scale")]
    best_scale = max(scale_grid, key=lambda e: e["cal"]["mean_correct_prob"])
    results["learned_scalar_gate"] = {
        "selected_on": "calibration half (interleaved 12 of hard24), "
                       "mean first-token correct-prob under Loop3",
        "best_resid_damp_alpha": float(best_damp["condition"].replace("loop3_resid_damp", "")),
        "best_resid_damp_condition": best_damp["condition"],
        "best_entry_scale": float(best_scale["condition"].replace("entry_scale", "")),
        "best_entry_scale_condition": best_scale["condition"]}
    disco_grid = [e for e in results["grid"] if e["condition"].startswith("disco_")]
    best_disco = max(disco_grid, key=lambda e: e["cal"]["mean_correct_prob"])
    results["disco_best"] = {
        "condition": best_disco["condition"],
        "selected_on": "calibration half, mean first-token correct-prob (Loop3)",
        "cal": best_disco["cal"], "held_firsttoken": best_disco["held"]}
    # parse source/alpha back out of disco_from{src}_a{alpha}
    _c = best_disco["condition"].replace("disco_from", "")
    disco_src, disco_alpha_s = _c.rsplit("_a", 1)
    results["disco_best"]["source"] = disco_src
    results["disco_best"]["alpha"] = float(disco_alpha_s)
    log("LEARNED GATE", results["learned_scalar_gate"])
    log("DISCO BEST", results["disco_best"])
    save_json("loop3_cures.json", results)
    # generation eval on held-out half
    bd_alpha = results["learned_scalar_gate"]["best_resid_damp_alpha"]
    bs_alpha = results["learned_scalar_gate"]["best_entry_scale"]
    gen_conds = []
    def add_gen(name, loops, make_hook):
        hook = make_hook()
        if hook is not None:
            hook.attach()
        try:
            recs = run_gen_set(prompts, tok, model, loops, held,
                               f"l3cure_{name}", steerers=[hook] if hook else [])
        finally:
            if hook is not None:
                hook.detach()
        e = {"condition": name, "num_loops": loops,
             "contains_acc": float(np.mean([r["contains"] for r in recs])),
             "exact_acc": float(np.mean([r["exact"] for r in recs])),
             "records": recs}
        gen_conds.append(e)
        log(f"L3GEN {name} loops={loops} contains={e['contains_acc']:.3f}")
        results["generation_held"] = gen_conds
        save_json("loop3_cures.json", results)
        return e
    add_gen("stock_loop2", 2, lambda: None)
    add_gen("stock_loop3", 3, lambda: None)
    add_gen("stock_loop4", 4, lambda: None)
    add_gen(f"damp{bd_alpha}_loop3", 3, lambda: Loop3Hook(layers, "damp", alpha=bd_alpha))
    add_gen(f"entryscale{bs_alpha}_loop3", 3, lambda: NormEntry(norm, "scale", alpha=bs_alpha))
    add_gen("rms_rescale_loop3", 3, lambda: Loop3Hook(layers, "rms", target_rms=target_rms))
    add_gen(f"damp{bd_alpha}_loop4", 4, lambda: Loop3Hook(layers, "damp", alpha=bd_alpha))
    add_gen(f"entryscale{bs_alpha}_loop4", 4, lambda: NormEntry(norm, "scale", alpha=bs_alpha))
    _ds, _da = results["disco_best"]["source"], results["disco_best"]["alpha"]
    add_gen(f"disco_from{_ds}_a{_da}_loop3", 3,
            lambda: DiscoEntry(norm, lm_head.weight.detach(), _da, source=_ds))
    add_gen(f"disco_from{_ds}_a{_da}_loop4", 4,
            lambda: DiscoEntry(norm, lm_head.weight.detach(), _da, source=_ds))
    results["generation_held"] = gen_conds
    results["stock_loop2_contains_on_held"] = float(np.mean(
        [full_by[i]["contains"] for i in held]))
    save_json("loop3_cures.json", results)
    return results


def stage_frames_subsample(prompts, stats):
    """Export top-candidate neuron activations for the frames subsample."""
    acts = np.load(os.path.join(OUT, "mlp_acts.npz"))["acts"].astype(np.float32)
    subs = frames_subsample(prompts)
    cand = stats["candidates"][:12]
    rows = []
    for idx in subs:
        rows.append({"index": idx,
                     "neuron_acts": {f"L{c['layer']}_n{c['neuron']}":
                                     [round(float(acts[idx, v, c["neuron"]]), 4)
                                      for v in range(NV)] for c in cand}})
    save_json("frames_neuron_acts.json",
              {"candidates": cand, "prompts": rows})
    return rows


def stage_followup(prompts, tok, model):
    """Targeted follow-ups within the same session/budget:
    F1 healing gamma sweep (structured 0.1/0.25, random 0.25)
    F2 healing ablation scan on the RANDOM g1.0 baseline (heals 72%),
       suppressing candidate Loop2 neurons (the structured-g1.0 scan
       in the main run sat on a 0% floor and is uninformative)
    F3 simultaneous multi-neuron steering (top-8 flip candidates)
       anti-Loop2/pro-Loop1 + matched-layer random control, all 100
    F4 gentle Loop1 residual steering first-token (beta 0.1/0.25 all,
       beta 0.5/1.0 layer19) on hard math/logic + all math/logic
    F5 DiscoLoop norm-ratio measurement + norm-relative alpha grid,
       generation on held-out hard half for the cal-best relative alpha
    """
    base, layers, norm, lm_head = parts(model)
    downs = find_down_projs(layers)
    W32 = lm_head.weight.detach().float()
    with open(os.path.join(OUT, "capture_p23.json")) as f:
        records = json.load(f)["records"]
    with open(os.path.join(OUT, "neuron_stats.json")) as f:
        stats = json.load(f)
    with open(os.path.join(OUT, "regen_timing_halting.json")) as f:
        regen = json.load(f)
    data = np.load(os.path.join(OUT, "hiddens_p23.npz"))
    clean_outs = data["outputs"].astype(np.float32)
    cal, _t = stratified_cal_test_split(prompts)
    L = PERT_LAYER
    mean_norm = float(np.linalg.norm(clean_outs[cal, L, :], axis=-1).mean())
    delta = (clean_outs[cal, L + NP, :] - clean_outs[cal, L, :]).mean(0)
    unit_struct = delta / np.linalg.norm(delta)
    rng_np = np.random.RandomState(SEED)
    rv = rng_np.randn(HID).astype(np.float32)
    unit_rand = rv / np.linalg.norm(rv)
    sg = subgroups(records)
    flip, sw = sg["flip_to_correct"], sg["stable_wrong"]
    subset52 = sorted(set(flip) | set(sw))
    ncol = NormCollector(norm).attach()
    out = {"sections": {}}

    def run_ft(steerers, indices, loops=2):
        old = model.config.num_loops
        model.config.num_loops = loops
        rows = []
        try:
            for idx in indices:
                cid = records[idx]["correct_token_id"]
                ids = encode(tok, prompts[idx]["prompt"])
                o = first_token(model, ids, steerers=steerers, norm_col=ncol)
                with torch.no_grad():
                    fp = torch.softmax(o.logits[0, -1].float(), dim=-1)
                    bp = torch.softmax(ncol.outputs[0][0, -1].float() @ W32.T,
                                       dim=-1) if len(ncol.outputs) else None
                rows.append({"index": idx,
                             "final_top1": int(fp.argmax().item()),
                             "final_correct": bool(int(fp.argmax().item()) == cid),
                             "final_correct_prob": float(fp[cid].item()),
                             "boundary_correct": (bool(int(bp.argmax().item()) == cid)
                                                  if bp is not None else None)})
        finally:
            model.config.num_loops = old
        return rows

    def rate(rows, indices, key="final_correct"):
        sub = [r for r in rows if r["index"] in set(indices)]
        return float(np.mean([r[key] for r in sub])) if sub else None

    def pert_steer(unit, gamma):
        vec = torch.tensor(gamma * mean_norm * unit, dtype=torch.float32,
                           device="cuda")
        return ResidualSteer(layers, {L: vec}, [L], 1.0)

    try:
        # --- F1 gamma sweep ---
        f1 = []
        for name, unit, g in (("struct_g0.1", unit_struct, 0.1),
                              ("struct_g0.25", unit_struct, 0.25),
                              ("rand_g0.25", unit_rand, 0.25),
                              ("rand_g1.0_repro", unit_rand, 1.0)):
            st = pert_steer(unit, g).attach()
            try:
                rows = run_ft([st], subset52)
            finally:
                st.detach()
            e = {"condition": name, "gamma": g,
                 "flip_final_correct": rate(rows, flip),
                 "flip_boundary_correct": rate(rows, flip, "boundary_correct"),
                 "sw_final_correct": rate(rows, sw)}
            f1.append(e)
            log("F1", e)
            out["sections"]["F1_gamma_sweep"] = f1
            save_json("followup.json", out)
        # --- F2 healing ablation on random-g1.0 baseline ---
        vec_r = torch.tensor(1.0 * mean_norm * unit_rand, dtype=torch.float32,
                             device="cuda")
        base_pert = ResidualSteer(layers, {L: vec_r}, [L], 1.0).attach()
        try:
            base_rows = run_ft([base_pert], flip)
        finally:
            base_pert.detach()
        base_healed = rate(base_rows, flip)
        scan_cands, seen = [], set()
        for c in stats["candidates"][:8] + stats.get("top_corr_z", [])[:12]:
            key = (c["layer"], c["neuron"])
            if key not in seen:
                seen.add(key)
                scan_cands.append({"layer": c["layer"], "neuron": c["neuron"],
                                   "source": "candidate"})
            if len(scan_cands) >= 12:
                break
        py_rng = random.Random(SEED + 7)
        for c in scan_cands[:4]:
            while True:
                j = py_rng.randrange(INTER)
                if (c["layer"], j) not in seen:
                    scan_cands.append({"layer": c["layer"], "neuron": j,
                                       "source": "random_control"})
                    seen.add((c["layer"], j))
                    break
        f2 = []
        for cand in scan_cands:
            pert = ResidualSteer(layers, {L: vec_r}, [L], 1.0).attach()
            neur = NeuronSteer(downs[cand["layer"]], cand["neuron"], 1, 0.0).attach()
            try:
                rows = run_ft([pert, neur], flip)
            finally:
                pert.detach(); neur.detach()
            healed = rate(rows, flip)
            e = dict(cand, healed_rate_flip=healed,
                     healed_drop_vs_randpert_only=base_healed - healed)
            f2.append(e)
            log("F2", e)
            out["sections"]["F2_heal_scan_randpert"] = {
                "pert_only_healed_rate_flip": base_healed, "scan": f2}
            save_json("followup.json", out)
        # --- F3 multi-neuron steering ---
        cand8 = stats["candidates"][:8]
        spec_anti, spec_pro = {}, {}
        for c in cand8:
            up = c["mean_diff"] >= 0
            a_spec = spec_anti.setdefault(c["layer"], ([], []))
            a_spec[0].append(c["neuron"])
            a_spec[1].append(0.0 if up else 2.0)
            p_spec = spec_pro.setdefault(c["layer"], ([], []))
            p_spec[0].append(c["neuron"])
            p_spec[1].append(2.0 if up else 0.0)
        mixed = []
        for ly in spec_anti:
            dirs = {c["mean_diff"] >= 0 for c in cand8 if c["layer"] == ly}
            if len(dirs) > 1:
                mixed.append(ly)
        f3 = []
        for name, spec, tloop in (("multi8_anti_loop2", spec_anti, 1),
                                  ("multi8_pro_loop1", spec_pro, 0)):
            st = MultiNeuronSteer(downs, spec, tloop).attach()
            try:
                rows = run_ft([st], list(range(100)))
            finally:
                st.detach()
            changed = float(np.mean(
                [r["final_top1"] != records[r["index"]]["final_top1_id"]
                 for r in rows]))
            e = {"condition": name, "target_loop": tloop + 1,
                 "final_correct_rate": rate(rows, list(range(100))),
                 "flip_final_correct": rate(rows, flip),
                 "sc_final_correct": rate(rows, sg["stable_correct"]),
                 "changed_from_stock_rate": changed,
                 "mean_final_correct_prob": float(np.mean(
                     [r["final_correct_prob"] for r in rows]))}
            f3.append(e)
            log("F3", e)
            out["sections"]["F3_multi_neuron"] = {
                "spec_anti": {str(k): v for k, v in spec_anti.items()},
                "spec_pro": {str(k): v for k, v in spec_pro.items()},
                "mixed_direction_layers": mixed, "conditions": f3}
            save_json("followup.json", out)
        # matched-layer random multi control (anti, scale 0)
        py_rng2 = random.Random(SEED + 11)
        top300 = {(r["layer"], r["neuron"]) for r in stats["top_flip_z"][:300]}
        spec_r = {}
        for c in cand8:
            while True:
                j = py_rng2.randrange(INTER)
                if (c["layer"], j) not in top300:
                    break
            spec_r.setdefault(c["layer"], ([], 0.0))
            spec_r[c["layer"]][0].append(j)
        st = MultiNeuronSteer(downs, spec_r, 1).attach()
        try:
            rows = run_ft([st], list(range(100)))
        finally:
            st.detach()
        e = {"condition": "multi8_random_anti_loop2", "target_loop": 2,
             "final_correct_rate": rate(rows, list(range(100))),
             "flip_final_correct": rate(rows, flip),
             "changed_from_stock_rate": float(np.mean(
                 [r["final_top1"] != records[r["index"]]["final_top1_id"]
                  for r in rows]))}
        f3.append(e)
        log("F3", e)
        out["sections"]["F3_multi_neuron"]["conditions"] = f3
        save_json("followup.json", out)
        # --- F4 gentle residual steering (first-token) ---
        outs_t = torch.tensor(clean_outs, dtype=torch.float32)
        deltas = {layer: (outs_t[cal, layer + NP, :] -
                          outs_t[cal, layer, :]).mean(0).cuda()
                  for layer in range(NP)}
        ml_idx = [r["index"] for r in records if r["category"] != "factual"]
        hard_ml = hard_mathlogic_indices(records, regen)
        f4 = []
        for name, beta, layers_on in (("all_beta0.1", 0.1, list(range(NP))),
                                      ("all_beta0.25", 0.25, list(range(NP))),
                                      ("layer19_beta0.5", 0.5, [19]),
                                      ("layer19_beta1.0", 1.0, [19])):
            st = ResidualSteer(layers, deltas, layers_on, beta).attach()
            try:
                r_hard = run_ft([st], hard_ml)
                r_ml = run_ft([st], ml_idx)
            finally:
                st.detach()
            stock_hard = float(np.mean(
                [records[i]["final"]["correct_in_top1"] for i in hard_ml]))
            stock_ml = float(np.mean(
                [records[i]["final"]["correct_in_top1"] for i in ml_idx]))
            e = {"condition": name, "beta": beta,
                 "hard_ml_final_correct": rate(r_hard, hard_ml),
                 "hard_ml_stock_final_correct": stock_hard,
                 "mathlogic_final_correct": rate(r_ml, ml_idx),
                 "mathlogic_stock_final_correct": stock_ml,
                 "hard_ml_mean_correct_prob": float(np.mean(
                     [r["final_correct_prob"] for r in r_hard]))}
            f4.append(e)
            log("F4", e)
            out["sections"]["F4_gentle_residual"] = f4
            save_json("followup.json", out)
        # --- F5 disco norm ratio + relative alpha ---
        hard = [r["index"] for r in records
                if r["visits"][-1]["correct_prob"] < 0.5
                or not r["visits"][-1]["correct_in_top1"]]
        cal_h, held_h = hard[0::2], hard[1::2]
        Wf = lm_head.weight.detach().float()
        ratios = []
        with torch.no_grad():
            for idx in cal_h[:6]:
                v44 = outs_t[idx, 43, :].cuda()
                state = norm(v44.unsqueeze(0))[0]
                logits = state @ Wf.T
                probs = torch.softmax(logits, dim=-1)
                proj = probs @ Wf
                ratios.append(float(proj.norm().item() / state.norm().item()))
        ratio_mean = float(np.mean(ratios))
        log("F5 disco proj/state norm ratios", ratios, "mean", ratio_mean)
        f5 = {"proj_over_state_norm_cal6": ratios, "mean_ratio": ratio_mean,
              "grid": []}
        for rel in (0.1, 0.5, 1.0, 2.0):
            hk = DiscoRelEntry(norm, lm_head.weight.detach(), rel,
                               source="loop2").attach()
            try:
                r_cal = run_ft([hk], cal_h, loops=3)
                r_held = run_ft([hk], held_h, loops=3)
            finally:
                hk.detach()
            e = {"rel_alpha": rel, "norm_ratio": rel * ratio_mean,
                 "cal_mean_correct_prob": float(np.mean(
                     [r["final_correct_prob"] for r in r_cal])),
                 "cal_top1_acc": rate(r_cal, cal_h),
                 "held_mean_correct_prob": float(np.mean(
                     [r["final_correct_prob"] for r in r_held])),
                 "held_top1_acc": rate(r_held, held_h)}
            f5["grid"].append(e)
            log("F5", e)
            out["sections"]["F5_disco_relative"] = f5
            save_json("followup.json", out)
        best_rel = max(f5["grid"], key=lambda e: e["cal_mean_correct_prob"])
        hk = DiscoRelEntry(norm, lm_head.weight.detach(),
                           best_rel["rel_alpha"], source="loop2").attach()
        try:
            recs = run_gen_set(prompts, tok, model, 3, held_h,
                               "f5_disco_rel", steerers=[hk])
        finally:
            hk.detach()
        f5["best_rel_alpha_by_cal"] = best_rel["rel_alpha"]
        f5["generation_held_loop3"] = {
            "contains_acc": float(np.mean([r["contains"] for r in recs])),
            "records": recs}
        out["sections"]["F5_disco_relative"] = f5
        save_json("followup.json", out)
        log("F5 gen held contains", f5["generation_held_loop3"]["contains_acc"])
    finally:
        ncol.detach()
    save_json("followup.json", out)
    return out


def stage_followup2(prompts, tok, model):
    """G1 layer19 beta sweep first-token; G2 layer19 beta0.5 generation
    contains; G3 DiscoLoop relative-alpha finer grid + generation."""
    base, layers, norm, lm_head = parts(model)
    W32 = lm_head.weight.detach().float()
    with open(os.path.join(OUT, "capture_p23.json")) as f:
        records = json.load(f)["records"]
    with open(os.path.join(OUT, "regen_timing_halting.json")) as f:
        regen = json.load(f)
    data = np.load(os.path.join(OUT, "hiddens_p23.npz"))
    clean_outs = data["outputs"].astype(np.float32)
    cal, _t = stratified_cal_test_split(prompts)
    outs_t = torch.tensor(clean_outs, dtype=torch.float32)
    delta19 = (outs_t[cal, 19 + NP, :] - outs_t[cal, 19, :]).mean(0).cuda()
    delta_norm = float(delta19.norm().item())
    mean_resid_norm19 = float(outs_t[cal, 19, :].norm(dim=-1).mean().item())
    ml_idx = [r["index"] for r in records if r["category"] != "factual"]
    hard_ml = hard_mathlogic_indices(records, regen)
    full_by = {r["index"]: r for r in regen["gen_full"]}
    ncol = NormCollector(norm).attach()
    out = {"delta19_norm": delta_norm, "mean_resid_norm19": mean_resid_norm19,
           "delta19_over_resid_norm": delta_norm / mean_resid_norm19}

    def run_ft(steerers, indices, loops=2):
        old = model.config.num_loops
        model.config.num_loops = loops
        rows = []
        try:
            for idx in indices:
                cid = records[idx]["correct_token_id"]
                ids = encode(tok, prompts[idx]["prompt"])
                o = first_token(model, ids, steerers=steerers, norm_col=ncol)
                with torch.no_grad():
                    fp = torch.softmax(o.logits[0, -1].float(), dim=-1)
                rows.append({"index": idx,
                             "final_correct": bool(int(fp.argmax().item()) == cid),
                             "final_correct_prob": float(fp[cid].item())})
        finally:
            model.config.num_loops = old
        return rows

    def rate(rows):
        return float(np.mean([r["final_correct"] for r in rows]))
    try:
        g1 = []
        for beta in (0.35, 0.5, 0.75):
            st = ResidualSteer(layers, {19: delta19}, [19], beta).attach()
            try:
                r_ml = run_ft([st], ml_idx)
                r_h = run_ft([st], hard_ml)
            finally:
                st.detach()
            e = {"beta": beta, "mathlogic_top1": rate(r_ml),
                 "hard_ml_top1": rate(r_h),
                 "mathlogic_mean_cp": float(np.mean(
                     [r["final_correct_prob"] for r in r_ml]))}
            g1.append(e)
            log("G1", e)
            out["layer19_sweep"] = g1
            save_json("followup2.json", out)
        # G2 generation at beta0.5
        st = ResidualSteer(layers, {19: delta19}, [19], 0.5).attach()
        try:
            rec_h = run_gen_set(prompts, tok, model, 2, hard_ml,
                                "g2_l19b05_hardml", steerers=[st])
            rec_ml = run_gen_set(prompts, tok, model, 2, ml_idx,
                                 "g2_l19b05_ml", steerers=[st])
        finally:
            st.detach()
        out["layer19_beta05_generation"] = {
            "hard_ml_contains": float(np.mean([r["contains"] for r in rec_h])),
            "hard_ml_stock_contains": float(np.mean(
                [full_by[i]["contains"] for i in hard_ml])),
            "mathlogic_contains": float(np.mean([r["contains"] for r in rec_ml])),
            "mathlogic_stock_contains": float(np.mean(
                [full_by[i]["contains"] for i in ml_idx])),
            "hard_ml_changed_rate": float(np.mean(
                [r["generated"] != full_by[r["index"]]["generated"]
                 for r in rec_h])),
            "mathlogic_changed_rate": float(np.mean(
                [r["generated"] != full_by[r["index"]]["generated"]
                 for r in rec_ml])),
            "hard_ml_records": rec_h}
        log("G2", {k: v for k, v in out["layer19_beta05_generation"].items()
                   if not k.endswith("records")})
        save_json("followup2.json", out)
        # G3 disco finer + generation
        hard = [r["index"] for r in records
                if r["visits"][-1]["correct_prob"] < 0.5
                or not r["visits"][-1]["correct_in_top1"]]
        cal_h, held_h = hard[0::2], hard[1::2]
        g3 = []
        for src, rel in (("loop2", 0.75), ("loop2", 1.5), ("loop1", 1.0)):
            hk = DiscoRelEntry(norm, lm_head.weight.detach(), rel,
                               source=src).attach()
            try:
                r_cal = run_ft([hk], cal_h, loops=3)
                r_held = run_ft([hk], held_h, loops=3)
            finally:
                hk.detach()
            e = {"source": src, "rel_alpha": rel,
                 "cal_cp": float(np.mean([r["final_correct_prob"] for r in r_cal])),
                 "cal_top1": rate(r_cal),
                 "held_cp": float(np.mean([r["final_correct_prob"] for r in r_held])),
                 "held_top1": rate(r_held)}
            g3.append(e)
            log("G3", e)
            out["disco_grid2"] = g3
            save_json("followup2.json", out)
        gen3 = []
        for src, rel, loops in (("loop2", 0.5, 3), ("loop2", 1.5, 3),
                                ("loop2", 1.0, 4), ("loop1", 1.0, 3)):
            hk = DiscoRelEntry(norm, lm_head.weight.detach(), rel,
                               source=src).attach()
            try:
                recs = run_gen_set(prompts, tok, model, loops, held_h,
                                   f"g3_disco_{src}{rel}L{loops}", steerers=[hk])
            finally:
                hk.detach()
            e = {"source": src, "rel_alpha": rel, "num_loops": loops,
                 "held_contains": float(np.mean([r["contains"] for r in recs]))}
            gen3.append(e)
            log("G3GEN", e)
            out["disco_generation"] = gen3
            save_json("followup2.json", out)
    finally:
        ncol.detach()
    save_json("followup2.json", out)
    return out


def stage_followup3(prompts, tok, model):
    """H1 layer19 beta0.35 generation; H2 low entry_scale (0.1-0.35,
    motivated by Loop3-entry norm ~208 vs Loop2-entry ~29 measured in
    loop3_diag) first-token cal/held + generation; H3 DiscoLoop rel1.0/
    1.5 generation on the FULL hard24."""
    base, layers, norm, lm_head = parts(model)
    with open(os.path.join(OUT, "capture_p23.json")) as f:
        records = json.load(f)["records"]
    with open(os.path.join(OUT, "regen_timing_halting.json")) as f:
        regen = json.load(f)
    data = np.load(os.path.join(OUT, "hiddens_p23.npz"))
    clean_outs = data["outputs"].astype(np.float32)
    cal, _t = stratified_cal_test_split(prompts)
    outs_t = torch.tensor(clean_outs, dtype=torch.float32)
    delta19 = (outs_t[cal, 19 + NP, :] - outs_t[cal, 19, :]).mean(0).cuda()
    ml_idx = [r["index"] for r in records if r["category"] != "factual"]
    hard_ml = hard_mathlogic_indices(records, regen)
    hard = [r["index"] for r in records
            if r["visits"][-1]["correct_prob"] < 0.5
            or not r["visits"][-1]["correct_in_top1"]]
    cal_h, held_h = hard[0::2], hard[1::2]
    full_by = {r["index"]: r for r in regen["gen_full"]}
    out = {}
    # H1
    st = ResidualSteer(layers, {19: delta19}, [19], 0.35).attach()
    try:
        rec_h = run_gen_set(prompts, tok, model, 2, hard_ml, "h1_l19b035_hard", steerers=[st])
        rec_ml = run_gen_set(prompts, tok, model, 2, ml_idx, "h1_l19b035_ml", steerers=[st])
    finally:
        st.detach()
    out["layer19_beta035_generation"] = {
        "hard_ml_contains": float(np.mean([r["contains"] for r in rec_h])),
        "hard_ml_stock_contains": float(np.mean([full_by[i]["contains"] for i in hard_ml])),
        "mathlogic_contains": float(np.mean([r["contains"] for r in rec_ml])),
        "mathlogic_stock_contains": float(np.mean([full_by[i]["contains"] for i in ml_idx])),
        "hard_ml_records": rec_h}
    log("H1", {k: v for k, v in out["layer19_beta035_generation"].items()
               if not k.endswith("records")})
    save_json("followup3.json", out)
    # H2 low entry scales, first-token
    ncol = NormCollector(norm).attach()
    def run_ft(hook, indices):
        old = model.config.num_loops
        model.config.num_loops = 3
        rows = []
        try:
            for idx in indices:
                cid = records[idx]["correct_token_id"]
                ids = encode(tok, prompts[idx]["prompt"])
                o = first_token(model, ids, steerers=[hook], norm_col=ncol)
                with torch.no_grad():
                    fp = torch.softmax(o.logits[0, -1].float(), dim=-1)
                rows.append({"index": idx,
                             "final_correct": bool(int(fp.argmax().item()) == cid),
                             "final_correct_prob": float(fp[cid].item())})
        finally:
            model.config.num_loops = old
        return rows
    h2 = []
    try:
        for al in (0.1, 0.14, 0.2, 0.35):
            hk = NormEntry(norm, "scale", alpha=al).attach()
            try:
                r_cal = run_ft(hk, cal_h)
                r_held = run_ft(hk, held_h)
            finally:
                hk.detach()
            e = {"entry_scale": al,
                 "cal_cp": float(np.mean([r["final_correct_prob"] for r in r_cal])),
                 "cal_top1": float(np.mean([r["final_correct"] for r in r_cal])),
                 "held_cp": float(np.mean([r["final_correct_prob"] for r in r_held])),
                 "held_top1": float(np.mean([r["final_correct"] for r in r_held]))}
            h2.append(e)
            log("H2", e)
            out["low_entry_scale"] = h2
            save_json("followup3.json", out)
    finally:
        ncol.detach()
    best = max(h2, key=lambda e: e["cal_cp"])
    hk = NormEntry(norm, "scale", alpha=best["entry_scale"]).attach()
    try:
        recs = run_gen_set(prompts, tok, model, 3, held_h, "h2_lowscale_gen",
                           steerers=[hk])
    finally:
        hk.detach()
    out["low_entry_scale_best_gen"] = {
        "entry_scale": best["entry_scale"],
        "held_contains_loop3": float(np.mean([r["contains"] for r in recs]))}
    log("H2GEN", out["low_entry_scale_best_gen"])
    save_json("followup3.json", out)
    # H3 disco full hard24 generation
    h3 = []
    for rel in (1.0, 1.5):
        hk = DiscoRelEntry(norm, lm_head.weight.detach(), rel,
                           source="loop2").attach()
        try:
            recs = run_gen_set(prompts, tok, model, 3, hard, f"h3_disco{rel}",
                               steerers=[hk])
        finally:
            hk.detach()
        e = {"rel_alpha": rel, "num_loops": 3,
             "hard24_contains": float(np.mean([r["contains"] for r in recs])),
             "stock_loop2_contains_hard24": float(np.mean(
                 [full_by[i]["contains"] for i in hard]))}
        h3.append(e)
        log("H3", e)
        out["disco_full_hard24"] = h3
        save_json("followup3.json", out)
    save_json("followup3.json", out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default=os.environ.get("LOOPSCOPE_STAGE", "all"),
                    choices=["all", "introspect", "capture", "neuron_stats",
                             "regen", "neuron_first", "neuron_gen",
                             "resid_steer", "loop3_diag", "loop3_cures",
                             "followup", "followup2", "followup3"])
    args, _ = ap.parse_known_args()
    prompts = load_prompts(PROMPTS_PATH)
    os.makedirs(OUT, exist_ok=True)
    tok, model = load_model()
    if args.stage == "followup":
        stage_followup(prompts, tok, model)
        log("FOLLOWUP DONE")
        return
    if args.stage == "followup2":
        stage_followup2(prompts, tok, model)
        log("FOLLOWUP2 DONE")
        return
    if args.stage == "followup3":
        stage_followup3(prompts, tok, model)
        log("FOLLOWUP3 DONE")
        return
    introspect = stage_introspect(prompts, tok, model)
    if args.stage == "introspect":
        return
    stage_capture(prompts, tok, model)
    with open(os.path.join(OUT, "capture_p23.json")) as f:
        records = json.load(f)["records"]
    stats = stage_neuron_stats(prompts, records)
    regen = stage_regen_timing_halting(prompts, tok, model, records)
    if args.stage in ("capture", "neuron_stats", "regen"):
        return
    stage_neuron_steering(prompts, tok, model, records, stats)
    if args.stage == "neuron_first":
        return
    stage_neuron_gen(prompts, tok, model, records, stats, regen)
    stage_resid_steer(prompts, tok, model, records, regen)
    stage_healing(prompts, tok, model, records, stats, regen)
    stage_loop3_diag(prompts, tok, model, records, introspect)
    stage_loop3_cures(prompts, tok, model, records, regen)
    stage_frames_subsample(prompts, stats)
    log("ALL DONE")


if __name__ == "__main__":
    main()
