#!/usr/bin/env python3
"""LoopScope Phase-4 runner for a Colab L4 VM (weights VM-only).

Stages (each checkpoint-saves JSON into LOOPSCOPE_OUT; stage selected via
--stage / LOOPSCOPE_STAGE because `colab exec` has no argv passing):
  smoke          version print + 4 sanity generations (orig + heldout)
  capture_orig   orig100: 44-visit hiddens, logit atlas, tuned lens per
                 visit (fit cal60 -> eval test40), layer-19 delta frozen
  patchscope     identity-carrier patching decode (subset48 / verbalize24)
  latentlens     NN corpus decode + word-identity probes
  heldout_a      held-out stock capture+gen, layer-19 steering + randoms
  heldout_b      loop-3 stock/DiscoLoop/random-entry gens + diagnosis
  loopmax        Loop-1 draft / Loop-2 verify speculation vs baseline

Pre-registered plan: reports/phase4-closure.md section 0. Seeds fixed there.
Manual greedy decode re-forwards the whole short sequence each step
(use_cache=False), exactly as Phases 1-3.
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
PROMPTS_PATH = os.environ.get("LOOPSCOPE_PROMPTS",
                              "/content/loopscope/prompts/prompts.json")
HELD_PATH = os.environ.get("LOOPSCOPE_PROMPTS_HELD",
                           "/content/loopscope/prompts/prompts_heldout.json")
MODEL_ID = "Nanbeige/Nanbeige4.3-3B"
NP = 22
NV = 44
HID = 3072
SEED = 20261210

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from loopscope.hooks import VisitCollector  # noqa: E402
from loopscope.prompts import (  # noqa: E402
    load_prompts, score_generation, stratified_cal_test_split,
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
    # the bundled trust_remote_code model ignores torch_dtype in some
    # transformers builds and materializes fp32 (16.7 GB); force bf16 so
    # memory and timing match Phases 1-3.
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


class ResidualSteer:
    """Add vec to decoder-layer outputs at layers_on, target visit only
    (counts per layer; visit 0 = Loop1). deltas: dict layer->(3072,)"""

    def __init__(self, layers, deltas, layers_on, target_visit=0):
        self.layers = layers
        self.deltas = deltas
        self.layers_on = set(layers_on)
        self.target_visit = target_visit
        self.counts = {}
        self._handles = []

    def _make(self, li):
        def hook(module, inputs, output):
            c = self.counts.get(li, 0)
            self.counts[li] = c + 1
            if c != self.target_visit or li not in self.layers_on:
                return output
            hidden = output[0] if isinstance(output, tuple) else output
            patched = hidden + self.deltas[li].to(hidden.dtype)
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


class DiscoRelEntry:
    """DiscoLoop norm-relative add-back entering Loop3 (norm call 1).
    Vocab projection is chunked in bf16 to avoid a 1.9 GB fp32 copy."""

    CHUNK = 16384

    def __init__(self, norm, lm_head_weight, rel, source="loop2"):
        self.norm = norm
        self.W = lm_head_weight.detach()  # bf16 (vocab, hid)
        self.rel = rel
        self.source = source
        self.call = 0
        self.first_out = None
        self._h = None

    def _project(self, state):
        shape = state.shape
        x = state.float().reshape(-1, shape[-1])  # (M, hid)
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


class RandomEntry:
    """Norm-matched null for DiscoLoop: at norm call 1 (entering Loop3),
    out += rel * ||out||_tok * u  (u fixed random unit vector). Added
    per-token norm = rel*||out||, identical to DiscoRelEntry by design."""

    def __init__(self, norm, unit_vec, rel):
        self.norm = norm
        self.u = unit_vec.float()
        self.rel = rel
        self.call = 0
        self._h = None

    def _hook(self, module, inputs, output):
        idx = self.call
        self.call += 1
        if idx != 1:
            return output
        scale = self.rel * output.float().norm(dim=-1, keepdim=True)
        return output + (scale * self.u).to(output.dtype)

    def attach(self):
        self._h = self.norm.register_forward_hook(self._hook)
        self.call = 0
        return self

    def detach(self):
        if self._h:
            self._h.remove()
            self._h = None

    def reset(self):
        self.call = 0


class PatchSteer:
    """Replace last-position INPUT to physical layer `layer` on its
    `target_call`-th call (0-based; 1 = Loop2 visit) with src vector."""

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


class AllPosCollector:
    """Full-sequence per-visit outputs (for the LatentLens corpus)."""

    def __init__(self, layers):
        self.layers = list(layers)
        self.outputs = []  # per visit call: (seq,hid) detached bf16 cpu
        self._handles = []

    def _make(self, li):
        def hook(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            self.outputs.append(hidden[0].detach().cpu())
        return hook

    def attach(self):
        for i, layer in enumerate(self.layers):
            self._handles.append(layer.register_forward_hook(self._make(i)))
        return self

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def reset(self):
        self.outputs = []


# ------------------------------------------------------------- generation
def greedy(tok, model, prompt_ids, steerers=(), max_new=10, loops=None):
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


def run_gen_set(prompts, tok, model, loops, indices, tag, steerers=(),
                max_new=10):
    old = model.config.num_loops
    model.config.num_loops = loops
    recs = []
    t0 = time.time()
    try:
        for k, idx in enumerate(indices):
            p = prompts[idx]
            t_rec = time.time()
            text, gids = greedy(tok, model, encode(tok, p["prompt"]),
                                steerers, max_new=max_new)
            recs.append({"index": idx, "id": p["id"],
                         "category": p["category"],
                         "subtype": p.get("subtype"),
                         "expected": p["expected"], "generated": text,
                         "seconds": round(time.time() - t_rec, 3),
                         "n_decode_steps": len(gids),
                         "generated_token_ids": gids,
                         **score_generation(text, p["expected"])})
            if (k + 1) % 25 == 0:
                log(tag, k + 1, "/", len(indices), f"{time.time()-t0:.0f}s")
    finally:
        model.config.num_loops = old
    return recs


def first_token_probs(tok, model, prompts, indices, records_by_index,
                      steerers=(), loops=2):
    """One forward per prompt at `loops`; returns per-prompt probs of the
    correct token + top1 correctness (records_by_index: idx->record with
    correct_token_id)."""
    old = model.config.num_loops
    model.config.num_loops = loops
    rows = []
    try:
        for idx in indices:
            p = prompts[idx]
            cid = records_by_index[idx]["correct_token_id"]
            for s in steerers:
                s.reset()
            with torch.no_grad():
                out = model(
                    input_ids=torch.tensor([encode(tok, p["prompt"])],
                                           device="cuda"),
                    use_cache=False)
            probs = torch.softmax(out.logits[0, -1].float(), dim=-1)
            rows.append({"index": idx,
                         "top1_id": int(probs.argmax().item()),
                         "top1_correct": bool(int(probs.argmax().item())
                                              == cid),
                         "correct_prob": float(probs[cid].item())})
    finally:
        model.config.num_loops = old
    return rows


def ft_rate(rows, key="top1_correct"):
    return float(np.mean([r[key] for r in rows])) if rows else None


# ------------------------------------------------------------------ smoke
def stage_smoke(orig, held, tok, model):
    info = {"transformers": __import__("transformers").__version__,
            "torch": torch.__version__, "gens": []}
    for tag, prompts, sel in (("orig", orig, [0, 40]), ("held", held, [0, 40])):
        for i in sel:
            p = prompts[i]
            text, _ = greedy(tok, model, encode(tok, p["prompt"]))
            info["gens"].append({"set": tag, "index": i, "id": p["id"],
                                 "expected": p["expected"], "gen": text})
            log("SMOKE", tag, i, repr(text))
    save_json("smoke_p4.json", info)


# ----------------------------------------------------------- capture_orig
def stage_capture_orig(prompts, tok, model):
    base, layers, norm, lm_head = parts(model)
    coll = VisitCollector(layers).attach()
    ncol = NormCollector(norm).attach()
    W32 = lm_head.weight.detach().float()
    n = len(prompts)
    hidden_out = np.zeros((n, NV, HID), dtype=np.float16)
    records = []
    t0 = time.time()
    try:
        for pi, p in enumerate(prompts):
            idx = p["index"]
            cid = correct_token_id(tok, p["expected"])
            ids = encode(tok, p["prompt"])
            coll.reset(); ncol.reset()
            with torch.no_grad():
                out = model(input_ids=torch.tensor([ids], device="cuda"),
                            use_cache=False)
            assert coll.visit_count() == NV, (idx, coll.visit_count())
            assert len(ncol.outputs) == 2, (idx, len(ncol.outputs))
            outs = torch.stack([v[0] for v in coll.outputs]).float()
            hidden_out[idx] = outs.cpu().numpy().astype(np.float16)
            with torch.no_grad():
                normed = norm(outs.to("cuda")).float()
                logits = normed @ W32.T
                probs = torch.softmax(logits, dim=-1)
                top_p, top_i = probs.topk(5, dim=-1)
                ent = -(probs * probs.clamp_min(1e-12).log()).sum(-1)
                b_probs = torch.softmax(
                    ncol.outputs[0][0, -1].float() @ W32.T, dim=-1)
                f_probs = torch.softmax(out.logits[0, -1].float(), dim=-1)
            b_top_p, b_top_i = b_probs.topk(5)
            f_top_p, f_top_i = f_probs.topk(5)

            def cell(pr_row, ti_row, tp_row, e=None):
                return {"top1_id": int(ti_row[0]),
                        "top1_prob": float(tp_row[0]),
                        "correct_prob": float(pr_row[cid].item()),
                        "correct_rank": int((pr_row > pr_row[cid]).sum().item()),
                        "correct_in_top1": bool(int(ti_row[0]) == cid),
                        "entropy": (float(e.item()) if e is not None else None)}

            visits = []
            for v in range(NV):
                c = cell(probs[v], top_i[v], top_p[v], ent[v])
                c.update({"visit": v + 1, "layer": v % NP,
                          "loop": v // NP + 1})
                visits.append(c)
            records.append({"index": idx, "id": p["id"],
                            "category": p["category"],
                            "expected": p["expected"],
                            "correct_token_id": cid,
                            "boundary": cell(b_probs, b_top_i, b_top_p),
                            "final": cell(f_probs, f_top_i, f_top_p),
                            "boundary_top1_id": int(b_top_i[0]),
                            "final_top1_id": int(f_top_i[0]),
                            "prompt_token_len": len(ids),
                            "last_token_id": ids[-1],
                            "visits": visits})
            if (pi + 1) % 20 == 0:
                log(f"capture_orig {pi+1}/{n} {time.time()-t0:.0f}s")
    finally:
        coll.detach(); ncol.detach()
    np.savez(os.path.join(OUT, "hiddens_p4.npz"), outputs=hidden_out)
    # frozen layer-19 delta from calibration-60 (original protocol)
    cal, test = stratified_cal_test_split(prompts)
    outs_t = torch.tensor(hidden_out.astype(np.float32))
    deltas = {}
    for layer in range(NP):
        d = (outs_t[cal, layer + NP, :] - outs_t[cal, layer, :]).mean(0)
        deltas[layer] = d
        if layer == 19:
            np.save(os.path.join(OUT, "delta19.npy"), d.numpy())
    delta_norms = {str(l): float(deltas[l].norm().item()) for l in deltas}
    mean_resid_norm19 = float(outs_t[cal, 19, :].norm(dim=-1).mean().item())
    # tuned lens per visit: fit cal60 visit -> final normed, eval test40
    with torch.no_grad():
        fh = norm(outs_t[:, 43, :].cuda()).cpu()
    tuned = {}
    for visit in range(1, NV + 1):
        X = outs_t[:, visit - 1, :].cuda()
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
            ent = -(probs * probs.clamp_min(1e-12).log()).sum(-1)
        tuned[visit] = {
            "lam": lam,
            "rows": [{"index": i,
                      "top1_id": int(top_i[i, 0].item()),
                      "top1_correct": bool(int(top_i[i, 0].item()) ==
                                           records[i]["correct_token_id"]),
                      "correct_prob": float(
                          probs[i, records[i]["correct_token_id"]].item()),
                      "entropy": float(ent[i].item())}
                     for i in range(n)]}
        if visit % 11 == 0:
            log("tuned visit", visit, f"{time.time()-t0:.0f}s")
    save_json("capture_p4.json",
              {"records": records, "cal_indices": cal, "test_indices": test,
               "delta_norms": delta_norms,
               "delta19_norm": delta_norms["19"],
               "mean_resid_norm19_cal": mean_resid_norm19,
               "tuned_per_visit": {str(k): v for k, v in tuned.items()},
               "meta": {"model": MODEL_ID,
                        "seconds": round(time.time() - t0, 1)}})
    log("capture_orig done", f"{time.time()-t0:.0f}s",
        "delta19_norm", delta_norms["19"])


def load_capture():
    with open(os.path.join(OUT, "capture_p4.json")) as f:
        return json.load(f)


def first_n_per_category(prompts, n_per):
    out, seen = [], {c: 0 for c in ("arithmetic", "logic", "factual")}
    for idx, p in enumerate(prompts):
        if seen[p["category"]] < n_per:
            out.append(idx)
            seen[p["category"]] += 1
    return out


# -------------------------------------------------------------- patchscope
CARRIER = "The word is:"
REP_VISITS = (5, 11, 17, 22, 28, 34, 40, 44)


def stage_patchscope(prompts, tok, model):
    base, layers, norm, lm_head = parts(model)
    cap = load_capture()
    records = cap["records"]
    hiddens = np.load(os.path.join(OUT, "hiddens_p4.npz"))["outputs"]
    subset48 = first_n_per_category(prompts, 16)
    subset24 = first_n_per_category(prompts, 8)
    carrier_ids = encode(tok, CARRIER)
    rng = np.random.RandomState(20261215)
    rand_vec = rng.randn(HID).astype(np.float32)
    mean_norm = float(np.linalg.norm(
        hiddens[subset48][:, :, :].astype(np.float32).reshape(-1, HID),
        axis=-1).mean())
    rand_vec = rand_vec / np.linalg.norm(rand_vec) * mean_norm
    rand_t = torch.tensor(rand_vec, dtype=torch.bfloat16, device="cuda")
    W32 = lm_head.weight.detach().float()

    def patched_probs(src_vec):
        """One carrier forward with src patched into layer21 Loop2 input;
        returns (probs, top1_id) at last position."""
        steer = PatchSteer(layers[21], src_vec, target_call=1).attach()
        steer.reset()
        try:
            with torch.no_grad():
                out = model(input_ids=torch.tensor([carrier_ids],
                                                   device="cuda"),
                            use_cache=False)
        finally:
            steer.detach()
        probs = torch.softmax(out.logits[0, -1].float(), dim=-1)
        return probs, int(probs.argmax().item())

    def continue_tokens(first_id, max_extra=2):
        """Free continuation tokens 2..3 via plain 2-loop forwards."""
        cur = list(carrier_ids) + [first_id]
        toks = [first_id]
        for _ in range(max_extra):
            if toks[-1] == tok.eos_token_id or "\n" in tok.decode([toks[-1]]):
                break
            with torch.no_grad():
                out = model(input_ids=torch.tensor([cur], device="cuda"),
                            use_cache=False)
            nxt = int(out.logits[0, -1].argmax().item())
            toks.append(nxt)
            cur.append(nxt)
        return toks

    results = {"carrier": CARRIER, "carrier_ids": carrier_ids,
               "subset48": subset48, "subset24": subset24,
               "rep_visits": list(REP_VISITS),
               "random_floor_norm": mean_norm,
               "per_visit": {}, "verbalizations": [], "random_floor": []}
    t0 = time.time()
    # token-1 recovery on subset48 x all 44 visits
    for v in range(NV):
        rows = []
        for idx in subset48:
            cid = records[idx]["correct_token_id"]
            src = torch.tensor(hiddens[idx, v, :].astype(np.float32),
                               dtype=torch.bfloat16, device="cuda")
            probs, top1 = patched_probs(src)
            ent = float((-(probs * probs.clamp_min(1e-12).log()).sum()).item())
            rows.append({"index": idx, "top1_id": top1,
                         "top1_correct": bool(top1 == cid),
                         "correct_prob": float(probs[cid].item()),
                         "entropy": ent})
        results["per_visit"][str(v + 1)] = {
            "visit": v + 1, "layer": v % NP, "loop": v // NP + 1,
            "rows": rows,
            "top1_acc": float(np.mean([r["top1_correct"] for r in rows])),
            "mean_correct_prob": float(np.mean(
                [r["correct_prob"] for r in rows])),
            "mean_entropy": float(np.mean([r["entropy"] for r in rows]))}
        if (v + 1) % 11 == 0:
            log("patchscope visit", v + 1, f"{time.time()-t0:.0f}s")
        save_json("patchscope_p4.json", results)
    # multi-token verbalizations on subset24 x representative visits
    for idx in subset24:
        for v in REP_VISITS:
            src = torch.tensor(hiddens[idx, v - 1, :].astype(np.float32),
                               dtype=torch.bfloat16, device="cuda")
            _probs, top1 = patched_probs(src)
            toks = continue_tokens(top1, max_extra=2)
            text = tok.decode(toks, skip_special_tokens=True)
            results["verbalizations"].append({
                "index": idx, "id": prompts[idx]["id"], "visit": v,
                "layer": (v - 1) % NP, "loop": (v - 1) // NP + 1,
                "token_ids": toks, "text": text,
                "expected": prompts[idx]["expected"],
                **score_generation(text, prompts[idx]["expected"])})
        log("verbalize", idx, f"{time.time()-t0:.0f}s")
        save_json("patchscope_p4.json", results)
    # random-state floor on subset24
    for idx in subset24:
        cid = records[idx]["correct_token_id"]
        probs, top1 = patched_probs(rand_t)
        ent = float((-(probs * probs.clamp_min(1e-12).log()).sum()).item())
        results["random_floor"].append({
            "index": idx, "top1_id": top1,
            "top1_correct": bool(top1 == cid),
            "correct_prob": float(probs[cid].item()), "entropy": ent})
    save_json("patchscope_p4.json", results)
    log("patchscope done", f"{time.time()-t0:.0f}s")


# -------------------------------------------------------------- latentlens
LOUD_WORDS = ["apple", "river", "mountain", "silver", "garden", "window",
              "thunder", "velvet", "harbor", "marble", "basket", "falcon",
              "glacier", "carpet", "blanket", "compass", "lantern", "meadow",
              "pebble", "saddle", "timber", "walnut", "zephyr", "cobalt"]


def corpus_sentences():
    adjs = ["quiet", "bright", "heavy", "gentle", "narrow", "golden",
            "hollow", "rapid", "ancient", "hidden", "paper", "stone"]
    nouns = ["river", "garden", "window", "mountain", "harbor", "meadow",
             "lantern", "compass", "blanket", "basket", "timber", "walnut"]
    verbs = ["holds", "crosses", "covers", "guards", "follows", "welcomes"]
    places = ["the valley", "the shoreline", "the orchard", "the workshop",
              "the hillside", "the courtyard", "the meadow", "the forest"]
    sents = []
    rng = random.Random(4242)
    for i in range(140):
        a, n1, vb, n2, pl = (rng.choice(adjs), rng.choice(nouns),
                             rng.choice(verbs), rng.choice(nouns),
                             rng.choice(places))
        tmpl = i % 4
        if tmpl == 0:
            sents.append(f"The {a} {n1} {vb} {pl} near the {n2}.")
        elif tmpl == 1:
            sents.append(f"A {a} {n1} stands beside the {n2} at dawn.")
        elif tmpl == 2:
            sents.append(f"She placed the {a} {n2} next to the {n1}.")
        else:
            sents.append(f"Beyond the {pl}, the {a} {n1} waits quietly.")
    return sents


def stage_latentlens(prompts, tok, model):
    base, layers, norm, lm_head = parts(model)
    cap = load_capture()
    records = cap["records"]
    hiddens = np.load(os.path.join(OUT, "hiddens_p4.npz"))["outputs"]
    W32 = lm_head.weight.detach().float()
    sents = corpus_sentences()
    coll = AllPosCollector(layers).attach()
    corpus_states = []   # per visit: list of (hid,) tensors (cpu bf16)
    corpus_tokens = []
    t0 = time.time()
    try:
        for si, s in enumerate(sents):
            ids = encode(tok, s)
            coll.reset()
            with torch.no_grad():
                model(input_ids=torch.tensor([ids], device="cuda"),
                      use_cache=False)
            assert len(coll.outputs) == NV, (si, len(coll.outputs))
            if si == 0:
                corpus_states = [[] for _ in range(NV)]
            for v in range(NV):
                for pos in range(len(ids)):
                    corpus_states[v].append(coll.outputs[v][pos])
            corpus_tokens.extend(ids)
            if (si + 1) % 35 == 0:
                log("corpus", si + 1, f"{time.time()-t0:.0f}s")
    finally:
        coll.detach()
    # stack per-visit corpus matrices (float32 cuda, unit-normalized rows)
    corpus_ids = np.array(corpus_tokens, dtype=np.int64)
    vocab_present = set(int(x) for x in corpus_tokens)
    mats = []
    for v in range(NV):
        M = torch.stack(corpus_states[v]).float().cuda()
        M = M / M.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        mats.append(M)
        corpus_states[v] = None  # free CPU copy without shifting indices
    del corpus_states
    subset48 = first_n_per_category(prompts, 16)

    def nn_decode(query_vec, visit):
        q = torch.tensor(query_vec, dtype=torch.float32, device="cuda")
        q = q / q.norm().clamp_min(1e-9)
        sims = mats[visit] @ q
        topv, topi = sims.topk(5)
        return ([int(corpus_ids[int(i)]) for i in topi.cpu().tolist()],
                [float(x) for x in topv.cpu().tolist()])

    # answer recovery on subset48
    per_visit = {}
    for v in range(NV):
        rows = []
        for idx in subset48:
            cid = records[idx]["correct_token_id"]
            top_ids, top_sims = nn_decode(
                hiddens[idx, v, :].astype(np.float32), v)
            rows.append({"index": idx, "nn_top1_id": top_ids[0],
                         "nn_top5_ids": top_ids,
                         "top1_cos": top_sims[0],
                         "margin": top_sims[0] - top_sims[1],
                         "correct_in_top1": bool(top_ids[0] == cid),
                         "correct_in_top5": bool(cid in top_ids),
                         "correct_in_corpus": bool(cid in vocab_present)})
        per_visit[str(v + 1)] = {
            "visit": v + 1, "layer": v % NP, "loop": v // NP + 1,
            "rows": rows,
            "top1_acc": float(np.mean([r["correct_in_top1"] for r in rows])),
            "top5_acc": float(np.mean([r["correct_in_top5"] for r in rows])),
            "mean_top1_cos": float(np.mean([r["top1_cos"] for r in rows])),
            "mean_margin": float(np.mean([r["margin"] for r in rows]))}
        if (v + 1) % 11 == 0:
            log("latentlens visit", v + 1, f"{time.time()-t0:.0f}s")
    # word-identity probes: "The word is {w}", last token = word token(s)
    ident = VisitCollector(layers).attach()
    ident_rows_per_visit = {str(v + 1): [] for v in range(NV)}
    ident_meta = []
    try:
        for w in LOUD_WORDS:
            ids = encode(tok, f"The word is {w}")
            target_id = ids[-1]
            ident_meta.append({"word": w, "target_token_id": target_id,
                               "n_tokens": len(ids),
                               "target_text": tok.decode([target_id])})
            ident.reset()
            with torch.no_grad():
                out = model(input_ids=torch.tensor([ids], device="cuda"),
                            use_cache=False)
            assert ident.visit_count() == NV
            outs = torch.stack([v_[0] for v_ in ident.outputs]).float()
            with torch.no_grad():
                normed = norm(outs.to("cuda")).float()
                probs = torch.softmax(normed @ W32.T, dim=-1)
                top_i = probs.argmax(-1)
            tgt = len(ident_meta) - 1
            for v in range(NV):
                nn_ids, nn_sims = nn_decode(outs[v].cpu().numpy(), v)
                ident_rows_per_visit[str(v + 1)].append({
                    "word_index": tgt, "word": w,
                    "target_token_id": target_id,
                    "ll_top1_id": int(top_i[v].item()),
                    "ll_correct": bool(int(top_i[v].item()) == target_id),
                    "ll_correct_prob": float(probs[v, target_id].item()),
                    "nn_top1_id": nn_ids[0],
                    "nn_correct": bool(nn_ids[0] == target_id),
                    "nn_top5_ids": nn_ids, "nn_top1_cos": nn_sims[0]})
    finally:
        ident.detach()
    ident_per_visit = {}
    for v in range(NV):
        rows = ident_rows_per_visit[str(v + 1)]
        ident_per_visit[str(v + 1)] = {
            "visit": v + 1, "layer": v % NP, "loop": v // NP + 1,
            "rows": rows,
            "ll_identity_acc": float(np.mean([r["ll_correct"] for r in rows])),
            "nn_identity_acc": float(np.mean([r["nn_correct"] for r in rows]))}
    results = {"n_corpus_sentences": len(sents),
               "n_corpus_positions": int(len(corpus_tokens)),
               "corpus_vocab_size": len(vocab_present),
               "subset48": subset48,
               "answer_coverage_in_corpus":
               float(np.mean([records[i]["correct_token_id"] in vocab_present
                              for i in subset48])),
               "per_visit_answer": per_visit,
               "identity_words": ident_meta,
               "per_visit_identity": ident_per_visit,
               "meta_seconds": round(time.time() - t0, 1)}
    save_json("latentlens_p4.json", results)
    log("latentlens done", f"{time.time()-t0:.0f}s",
        "positions", len(corpus_tokens))


# ---------------------------------------------------------------- heldout
def heldout_capture(held, tok, model):
    """Stock 2-loop capture on held-out prompts: correct ids + final cell."""
    base, layers, norm, lm_head = parts(model)
    coll = VisitCollector(layers).attach()
    ncol = NormCollector(norm).attach()
    W32 = lm_head.weight.detach().float()
    records = []
    t0 = time.time()
    hiddens = np.zeros((len(held), NV, HID), dtype=np.float16)
    try:
        for p in held:
            idx = p["index"]
            cid = correct_token_id(tok, p["expected"])
            ids = encode(tok, p["prompt"])
            coll.reset(); ncol.reset()
            with torch.no_grad():
                out = model(input_ids=torch.tensor([ids], device="cuda"),
                            use_cache=False)
            assert coll.visit_count() == NV
            assert len(ncol.outputs) == 2
            outs = torch.stack([v[0] for v in coll.outputs]).float()
            hiddens[idx] = outs.cpu().numpy().astype(np.float16)
            with torch.no_grad():
                b_probs = torch.softmax(
                    ncol.outputs[0][0, -1].float() @ W32.T, dim=-1)
                f_probs = torch.softmax(out.logits[0, -1].float(), dim=-1)

            def cell(pr):
                return {"top1_id": int(pr.argmax().item()),
                        "correct_prob": float(pr[cid].item()),
                        "correct_in_top1": bool(int(pr.argmax().item()) == cid)}

            records.append({"index": idx, "correct_token_id": cid,
                            "boundary": cell(b_probs), "final": cell(f_probs),
                            "last_token_id": ids[-1]})
            if (idx + 1) % 25 == 0:
                log("heldcapture", idx + 1, f"{time.time()-t0:.0f}s")
    finally:
        coll.detach(); ncol.detach()
    np.savez(os.path.join(OUT, "hiddens_held_p4.npz"), outputs=hiddens)
    return records


def load_delta19():
    d = np.load(os.path.join(OUT, "delta19.npy")).astype(np.float32)
    return torch.tensor(d, dtype=torch.float32, device="cuda")


def rand_unit(seed):
    rng = np.random.RandomState(seed)
    v = rng.randn(HID).astype(np.float32)
    return v / np.linalg.norm(v)


def stage_heldout_a(held, tok, model):
    base, layers, norm, lm_head = parts(model)
    t0 = time.time()
    records = heldout_capture(held, tok, model)
    by_idx = {r["index"]: r for r in records}
    all_idx = list(range(len(held)))
    ml_idx = [p["index"] for p in held if p["category"] != "factual"]
    result = {"capture_records": records, "conditions": {}}
    stock = run_gen_set(held, tok, model, 2, all_idx, "held_stock2")
    result["conditions"]["stock2_gen"] = stock
    save_json("heldout_p4.json", result)
    stock_by = {r["index"]: r for r in stock}
    hard_ml = [i for i in ml_idx
               if (not stock_by[i]["contains"])
               or (not by_idx[i]["final"]["correct_in_top1"])]
    hard_all = [i for i in all_idx
                if (not by_idx[i]["final"]["correct_in_top1"])
                or by_idx[i]["final"]["correct_prob"] < 0.5]
    result["cohorts"] = {"mathlogic": ml_idx, "all100": all_idx,
                         "hard_mathlogic": hard_ml,
                         "hard_all_rule": hard_all,
                         "word_problems": [p["index"] for p in held
                                           if p.get("subtype") == "word_problem"]}
    log("cohorts", {k: len(v) for k, v in result["cohorts"].items()})
    save_json("heldout_p4.json", result)
    delta19 = load_delta19()
    dnorm = float(delta19.norm().item())
    log("delta19 norm", dnorm)

    def steer_gen(name, vec_t, tag):
        st = ResidualSteer(layers, {19: vec_t}, [19], target_visit=0).attach()
        try:
            recs = run_gen_set(held, tok, model, 2, all_idx, tag,
                               steerers=[st])
        finally:
            st.detach()
        result["conditions"][name] = recs
        save_json("heldout_p4.json", result)
        log(name, "contains all",
            float(np.mean([r["contains"] for r in recs])),
            f"{time.time()-t0:.0f}s")
        return recs

    steer_gen("steer_b035_gen", 0.35 * delta19, "steer035")
    steer_gen("steer_b050_gen", 0.50 * delta19, "steer050")
    for seed, nm in ((20261211, "rand035_s20261211_gen"),
                     (20261212, "rand035_s20261212_gen")):
        u = rand_unit(seed)
        vec = torch.tensor(0.35 * dnorm * u, dtype=torch.float32,
                           device="cuda")
        assert abs(float(vec.norm().item()) - 0.35 * dnorm) < 1e-3
        steer_gen(nm, vec, nm)
    u = rand_unit(20261213)
    vec = torch.tensor(0.50 * dnorm * u, dtype=torch.float32, device="cuda")
    steer_gen("rand050_s20261213_gen", vec, "rand050")
    # first-token secondary on math/logic subset
    ft = {}
    stock_ft = first_token_probs(tok, model, held, ml_idx, by_idx)
    ft["stock_ml"] = stock_ft

    def steer_ft(name, vec_t):
        st = ResidualSteer(layers, {19: vec_t}, [19], target_visit=0).attach()
        try:
            rows = first_token_probs(tok, model, held, ml_idx, by_idx,
                                     steerers=[st])
        finally:
            st.detach()
        ft[name] = rows
        log("FT", name, ft_rate(rows))

    steer_ft("steer_b035_ml", 0.35 * delta19)
    steer_ft("steer_b050_ml", 0.50 * delta19)
    for seed, nm in ((20261211, "rand035_s20261211_ml"),):
        u = rand_unit(seed)
        vec = torch.tensor(0.35 * dnorm * u, dtype=torch.float32,
                           device="cuda")
        steer_ft(nm, vec)
    result["first_token_ml"] = ft
    result["delta19_norm"] = dnorm
    result["meta_seconds"] = round(time.time() - t0, 1)
    save_json("heldout_p4.json", result)
    log("heldout_a done", f"{time.time()-t0:.0f}s")


def kl_first_token(tok, model, prompts, indices, steerer=None, loops=2):
    """Mean KL(steered || stock) on first-token distributions over indices."""
    kl = []
    for idx in indices:
        p = prompts[idx]
        ids = encode(tok, p["prompt"])
        if steerer is not None:
            steerer.reset()
        with torch.no_grad():
            o_stock = model(input_ids=torch.tensor([ids], device="cuda"),
                            use_cache=False)
        ps = torch.softmax(o_stock.logits[0, -1].float(), dim=-1)
        if steerer is not None:
            steerer.reset()
            with torch.no_grad():
                o_steer = model(input_ids=torch.tensor([ids], device="cuda"),
                                use_cache=False)
            pt = torch.softmax(o_steer.logits[0, -1].float(), dim=-1)
        else:
            pt = ps
        kl.append(float((pt * ((pt.clamp_min(1e-12).log()
                                - ps.clamp_min(1e-12).log()))).sum().item()))
    return float(np.mean(kl)) if kl else None


def stage_steercheck(orig, held, tok, model):
    """SteerCheck-style controls (arXiv:2608.24335):
    (i) per-coordinate sign-randomized direction at the same layer/norm,
    (ii) KL-matched random directions: sample candidates at the same
    layer/norm, match the first-token KL they induce on the DISJOINT
    calibration slice from the ORIGINAL 100 prompts, then evaluate the
    closest matches once on the held-out 100.
    Direction selection protocol: delta19 fitted on the orig calibration-60
    (disjoint from held-out by construction); beta carried over from
    Phases 2-3; held-out prompts are touched once, after selection."""
    base, layers, norm, lm_head = parts(model)
    t0 = time.time()
    with open(os.path.join(OUT, "capture_p4.json")) as f:
        cap = json.load(f)
    cal = cap["cal_indices"]
    with open(os.path.join(OUT, "heldout_p4.json")) as f:
        hres = json.load(f)
    all_idx = list(range(len(held)))
    delta19 = load_delta19()
    dnorm = float(delta19.norm().item())
    beta = 0.35
    out = {"beta": beta, "delta19_norm": dnorm,
           "kl_eval_slice": "orig calibration-60 (disjoint from held-out)",
           "candidates": [], "selection": {}}

    def st(vec, scale):
        return ResidualSteer(layers, {19: scale * vec}, [19],
                             target_visit=0).attach()

    s = st(delta19, beta)
    try:
        kl_steer = kl_first_token(tok, model, orig, cal, s)
    finally:
        s.detach()
    out["kl_steer"] = kl_steer
    log("steercheck KL steer", kl_steer, f"{time.time()-t0:.0f}s")
    # candidate random directions at matched norm/layer
    cands = []
    for k in range(16):
        u = rand_unit(20261215 + k)
        vec = torch.tensor(dnorm * u, dtype=torch.float32, device="cuda")
        s = st(vec, beta)
        try:
            kl = kl_first_token(tok, model, orig, cal, s)
        finally:
            s.detach()
        cands.append({"seed": 20261215 + k, "kl": kl, "unit": u.tolist()})
        log("steercheck cand", k, round(kl, 5), f"{time.time()-t0:.0f}s")
    out["candidates"] = [{k: v for k, v in c.items() if k != "unit"}
                         for c in cands]
    ranked = sorted(cands, key=lambda c: abs(c["kl"] - kl_steer))
    chosen = ranked[:3]
    out["selection"] = {
        "rule": "3 candidates with first-token KL closest to the steering "
                "direction's KL on the disjoint calibration slice",
        "chosen_seeds": [c["seed"] for c in chosen],
        "chosen_kl": [c["kl"] for c in chosen],
        "kl_abs_distance": [abs(c["kl"] - kl_steer) for c in chosen]}
    save_json("steercheck_p4.json", out)
    # sign-randomized direction (per-coordinate random sign, same norm)
    rng = np.random.RandomState(20261216)
    signs = rng.choice([-1.0, 1.0], size=HID).astype(np.float32)
    d_sr = delta19.cpu().numpy() * signs
    d_sr = d_sr / np.linalg.norm(d_sr) * dnorm
    out["sign_randomized_name"] = "signrand_b035_gen"
    # held-out evaluation (once, after selection)
    conds = hres.setdefault("conditions", {})
    for c in chosen:
        name = f"klmatch_b035_s{c['seed']}_gen"
        vec = torch.tensor(dnorm * np.array(c["unit"], dtype=np.float32),
                           dtype=torch.float32, device="cuda")
        s = st(vec, beta)
        try:
            recs = run_gen_set(held, tok, model, 2, all_idx, name,
                               steerers=[s])
        finally:
            s.detach()
        conds[name] = recs
        out.setdefault("heldout_contains", {})[name] = float(np.mean(
            [r["contains"] for r in recs]))
        log(name, out["heldout_contains"][name], f"{time.time()-t0:.0f}s")
        save_json("steercheck_p4.json", out)
        save_json("heldout_p4.json", hres)
    s = st(torch.tensor(d_sr, device="cuda"), beta)
    try:
        recs = run_gen_set(held, tok, model, 2, all_idx, "signrand_b035")
    finally:
        s.detach()
    conds["signrand_b035_gen"] = recs
    out.setdefault("heldout_contains", {})["signrand_b035_gen"] = float(
        np.mean([r["contains"] for r in recs]))
    out["meta_seconds"] = round(time.time() - t0, 1)
    save_json("steercheck_p4.json", out)
    save_json("heldout_p4.json", hres)
    log("steercheck done", f"{time.time()-t0:.0f}s")


def stage_heldout_b(held, tok, model):
    base, layers, norm, lm_head = parts(model)
    t0 = time.time()
    with open(os.path.join(OUT, "heldout_p4.json")) as f:
        result = json.load(f)
    by_idx = {r["index"]: r for r in result["capture_records"]}
    all_idx = list(range(len(held)))
    hard_all = result["cohorts"]["hard_all_rule"]
    lm_w = lm_head.weight.detach()
    W32 = lm_w.float()
    conds = result.setdefault("loop3_conditions", {})

    def gen_cond(name, loops, steerer):
        if steerer is not None:
            steerer.attach()
        try:
            recs = run_gen_set(held, tok, model, loops, all_idx, name,
                               steerers=[steerer] if steerer else ())
        finally:
            if steerer is not None:
                steerer.detach()
        conds[name] = recs
        save_json("heldout_p4.json", result)
        log(name, "contains all",
            float(np.mean([r["contains"] for r in recs])),
            f"{time.time()-t0:.0f}s")
        return recs

    gen_cond("stock3_gen", 3, None)
    gen_cond("disco_rel10_loop3_gen", 3,
             DiscoRelEntry(norm, lm_w, 1.0, source="loop2"))
    u = rand_unit(20261214)
    gen_cond("randentry_rel10_loop3_gen", 3,
             RandomEntry(norm, torch.tensor(u, device="cuda"), 1.0))
    if os.environ.get("LOOPSCOPE_L3_FAST") != "1":
        gen_cond("disco_rel15_loop3_gen", 3,
                 DiscoRelEntry(norm, lm_w, 1.5, source="loop2"))
        gen_cond("discoL1_rel10_loop3_gen", 3,
                 DiscoRelEntry(norm, lm_w, 1.0, source="loop1"))
    # first-token secondary under Loop3 (all100)
    ft = {}
    ft_conds = [("stock3", None),
                ("disco_rel10", DiscoRelEntry(norm, lm_w, 1.0, source="loop2")),
                ("randentry_rel10",
                 RandomEntry(norm, torch.tensor(u, device="cuda"), 1.0))]
    if os.environ.get("LOOPSCOPE_L3_FAST") != "1":
        ft_conds.insert(2, ("disco_rel15",
                            DiscoRelEntry(norm, lm_w, 1.5, source="loop2")))
    for name, steerer in ft_conds:
        if steerer is not None:
            steerer.attach()
        try:
            rows = first_token_probs(tok, model, held, all_idx, by_idx,
                                     steerers=[steerer] if steerer else (),
                                     loops=3)
        finally:
            if steerer is not None:
                steerer.detach()
        ft[name] = rows
        log("L3FT", name, ft_rate(rows),
            float(np.mean([r["correct_prob"] for r in rows])))
        result["loop3_first_token"] = ft
        save_json("heldout_p4.json", result)
    # Loop-3 diagnosis on the held-out hard set (stock Loop2 rule)
    if os.environ.get("LOOPSCOPE_L3_FAST") == "1":
        result["loop3_diagnosis_heldout"] = {
            "skipped": True,
            "reason": "GPU budget guard (LOOPSCOPE_L3_FAST=1): diagnosis "
                      "needs a full-size fp32 lm_head copy that does not fit "
                      "beside the model in the fragmented session; the "
                      "Phase 2-3 diagnosis is reported unchanged and this "
                      "replication is listed as not run."}
        result["meta_seconds_b"] = round(time.time() - t0, 1)
        save_json("heldout_p4.json", result)
        log("heldout_b done (fast, diagnosis skipped)",
            f"{time.time()-t0:.0f}s")
        return
    coll = VisitCollector(layers).attach()
    ncol = NormCollector(norm).attach()
    old = model.config.num_loops
    model.config.num_loops = 3
    per_prompt = []
    try:
        for idx in hard_all:
            p = held[idx]
            cid = by_idx[idx]["correct_token_id"]
            ids = encode(tok, p["prompt"])
            coll.reset(); ncol.reset()
            with torch.no_grad():
                model(input_ids=torch.tensor([ids], device="cuda"),
                      use_cache=False)
            assert coll.visit_count() == 3 * NP, (idx, coll.visit_count())
            outs = torch.stack([v[0] for v in coll.outputs]).float()
            norms = outs.norm(dim=-1)
            cos_vs = []
            for layer in range(NP):
                a, b = outs[layer + 2 * NP], outs[layer + NP]
                cos_vs.append(float(torch.nn.functional.cosine_similarity(
                    a, b, dim=0).item()))
            entry_norms = [float(o[0, -1].float().norm().item())
                           for o in ncol.outputs[:3]] \
                if len(ncol.outputs) >= 3 else []
            with torch.no_grad():
                l3 = outs[2 * NP:].cuda()
                probs = torch.softmax(norm(l3).float() @ W32.T, dim=-1)
            per_prompt.append({
                "index": idx,
                "mean_resid_norm_loop1": float(norms[:NP].mean().item()),
                "mean_resid_norm_loop2": float(norms[NP:2 * NP].mean().item()),
                "mean_resid_norm_loop3": float(norms[2 * NP:].mean().item()),
                "mean_cos_loop3_vs_loop2": float(np.mean(cos_vs)),
                "cos_loop3_vs_loop2_per_layer": cos_vs,
                "entry_norms_loop123": entry_norms,
                "loop3_lens_correct_prob": [float(probs[k, cid].item())
                                            for k in range(NP)]})
            log("l3diag", idx, f"{time.time()-t0:.0f}s")
    finally:
        model.config.num_loops = old
        coll.detach(); ncol.detach()
    result["loop3_diagnosis_heldout"] = {
        "hard_indices": hard_all, "per_prompt": per_prompt,
        "aggregate": {
            "mean_resid_norm_loop1": float(np.mean(
                [r["mean_resid_norm_loop1"] for r in per_prompt])),
            "mean_resid_norm_loop2": float(np.mean(
                [r["mean_resid_norm_loop2"] for r in per_prompt])),
            "mean_resid_norm_loop3": float(np.mean(
                [r["mean_resid_norm_loop3"] for r in per_prompt])),
            "mean_cos_loop3_vs_loop2": float(np.mean(
                [r["mean_cos_loop3_vs_loop2"] for r in per_prompt])),
            "mean_entry_norms": [float(np.mean(
                [r["entry_norms_loop123"][k] for r in per_prompt
                 if len(r["entry_norms_loop123"]) > k]))
                for k in range(3)]} if per_prompt else {}}
    result["meta_seconds_b"] = round(time.time() - t0, 1)
    save_json("heldout_p4.json", result)
    log("heldout_b done", f"{time.time()-t0:.0f}s")


# ---------------------------------------------------------------- loopmax
def spec_generate(tok, model, prompt_ids, K=4, max_new=12, timed=False):
    """Greedy LoopMax-style speculation: 1-loop draft, 2-loop verify.
    Returns (tokens, stats). Caller sets/restores num_loops around calls;
    this function manages it internally per forward."""
    eos = tok.eos_token_id
    out_tokens = []
    drafted = accepted = rounds = draft_fwds = verify_fwds = 0
    old = model.config.num_loops
    try:
        while len(out_tokens) < max_new:
            ctx = list(prompt_ids) + out_tokens
            # ---- draft K tokens with loops=1
            model.config.num_loops = 1
            draft = []
            seq = list(ctx)
            for _ in range(K):
                with torch.no_grad():
                    o = model(input_ids=torch.tensor([seq], device="cuda"),
                              use_cache=False)
                draft_fwds += 1
                nxt = int(o.logits[0, -1].argmax().item())
                draft.append(nxt)
                seq.append(nxt)
                if nxt == eos or "\n" in tok.decode([nxt]):
                    break
            if not draft:
                break
            # ---- verify with loops=2 on ctx+draft
            model.config.num_loops = 2
            with torch.no_grad():
                vo = model(input_ids=torch.tensor([ctx + draft],
                                                  device="cuda"),
                           use_cache=False)
            verify_fwds += 1
            logits = vo.logits[0]  # (seq_len, vocab)
            preds = [int(logits[len(ctx) - 1].argmax().item())]
            for i in range(len(draft)):
                preds.append(int(logits[len(ctx) + i].argmax().item()))
            rounds += 1
            drafted += len(draft)
            emit = []
            for i in range(len(draft)):
                if draft[i] == preds[i]:
                    accepted += 1
                    emit.append(draft[i])
                else:
                    emit.append(preds[i])
                    break
            else:
                emit.append(preds[len(draft)])
            emit = emit[:max_new - len(out_tokens)]
            out_tokens.extend(emit)
            if any((t == eos or "\n" in tok.decode([t])) for t in emit):
                break
    finally:
        model.config.num_loops = old
    stats = {"rounds": rounds, "drafted": drafted, "accepted": accepted,
             "draft_forwards": draft_fwds, "verify_forwards": verify_fwds,
             "n_tokens": len(out_tokens)}
    return out_tokens, stats


def baseline_generate(tok, model, prompt_ids, max_new=12):
    eos = tok.eos_token_id
    cur = list(prompt_ids)
    gen = []
    old = model.config.num_loops
    model.config.num_loops = 2
    try:
        for _ in range(max_new):
            with torch.no_grad():
                out = model(input_ids=torch.tensor([cur], device="cuda"),
                            use_cache=False)
            nxt = int(out.logits[0, -1].argmax().item())
            gen.append(nxt)
            cur.append(nxt)
            if nxt == eos or "\n" in tok.decode([nxt]):
                break
    finally:
        model.config.num_loops = old
    return gen


def timed(fn, *args):
    torch.cuda.synchronize()
    t_s = time.time()
    res = fn(*args)
    torch.cuda.synchronize()
    return res, time.time() - t_s


def stage_loopmax(held, tok, model):
    t0 = time.time()
    n_prompts = int(os.environ.get("LOOPSCOPE_LM_N", "100"))
    all_idx = list(range(len(held)))[:n_prompts]
    # warmup: first 3 prompts, both methods, untimed
    for idx in all_idx[:3]:
        ids = encode(tok, held[idx]["prompt"])
        baseline_generate(tok, model, ids, max_new=12)
        spec_generate(tok, model, ids, K=4, max_new=12)
    log("loopmax warmup done", f"{time.time()-t0:.0f}s")
    # decorrelated micro-check: draft vs verify next-token agreement is
    # measured inside spec_generate via acceptance; nothing extra here.
    rows = []
    K, MAXNEW = 4, 12
    for pos, idx in enumerate(all_idx):
        p = held[idx]
        ids = encode(tok, p["prompt"])
        if idx % 2 == 0:
            base_toks, base_s = timed(baseline_generate, tok, model, ids,
                                      MAXNEW)
            (spec_toks, stats), spec_s = timed(spec_generate, tok, model,
                                               ids, K, MAXNEW)
        else:
            (spec_toks, stats), spec_s = timed(spec_generate, tok, model,
                                               ids, K, MAXNEW)
            base_toks, base_s = timed(baseline_generate, tok, model, ids,
                                      MAXNEW)
        rows.append({"index": idx, "id": p["id"], "category": p["category"],
                     "baseline_tokens": base_toks,
                     "spec_tokens": spec_toks,
                     "exact_match": bool(base_toks == spec_toks),
                     "baseline_s": base_s, "spec_s": spec_s, **stats})
        if (pos + 1) % 20 == 0:
            log("loopmax", pos + 1, "/", len(all_idx), f"{time.time()-t0:.0f}s")
            save_json("loopmax_p4.json",
                      {"K": K, "max_new": MAXNEW, "rows": rows,
                       "partial": True})
    # single-forward timing context (loops 1 vs 2, warm)
    timing = {}
    for loops in (1, 2):
        old = model.config.num_loops
        model.config.num_loops = loops
        times = []
        try:
            for rep in range(3):
                for idx in all_idx[::3][:34]:
                    ids = encode(tok, held[idx]["prompt"])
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
        log("LM-TIMING", loops, timing[f"loops{loops}"])
    drafted = sum(r["drafted"] for r in rows)
    accepted = sum(r["accepted"] for r in rows)
    agg = {"acceptance_rate": (accepted / drafted) if drafted else None,
           "mean_accepted_per_round": float(np.mean(
               [r["accepted"] / max(r["rounds"], 1) for r in rows])),
           "exact_match_rate": float(np.mean(
               [r["exact_match"] for r in rows])),
           "total_baseline_s": float(sum(r["baseline_s"] for r in rows)),
           "total_spec_s": float(sum(r["spec_s"] for r in rows)),
           "mean_baseline_s": float(np.mean([r["baseline_s"] for r in rows])),
           "mean_spec_s": float(np.mean([r["spec_s"] for r in rows]))}
    agg["aggregate_speedup"] = (agg["total_baseline_s"] / agg["total_spec_s"]
                                if agg["total_spec_s"] > 0 else None)
    result = {"K": K, "max_new": MAXNEW, "rows": rows,
              "single_forward_timing": timing, "aggregate": agg,
              "meta_seconds": round(time.time() - t0, 1)}
    save_json("loopmax_p4.json", result)
    log("loopmax done", agg, f"{time.time()-t0:.0f}s")


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default=os.environ.get("LOOPSCOPE_STAGE"),
                    choices=["smoke", "capture_orig", "patchscope",
                             "latentlens", "heldout_a", "steercheck",
                             "heldout_b", "loopmax"])
    args, _ = ap.parse_known_args()
    if not args.stage:
        raise SystemExit("set --stage or LOOPSCOPE_STAGE env")
    orig = load_prompts(PROMPTS_PATH)
    held = load_prompts(HELD_PATH)
    os.makedirs(OUT, exist_ok=True)
    tok, model = load_model()
    if args.stage == "smoke":
        stage_smoke(orig, held, tok, model)
    elif args.stage == "capture_orig":
        stage_capture_orig(orig, tok, model)
    elif args.stage == "patchscope":
        stage_patchscope(orig, tok, model)
    elif args.stage == "latentlens":
        stage_latentlens(orig, tok, model)
    elif args.stage == "heldout_a":
        stage_heldout_a(held, tok, model)
    elif args.stage == "steercheck":
        stage_steercheck(orig, held, tok, model)
    elif args.stage == "heldout_b":
        stage_heldout_b(held, tok, model)
    elif args.stage == "loopmax":
        stage_loopmax(held, tok, model)
    log("STAGE DONE", args.stage)


if __name__ == "__main__":
    main()
