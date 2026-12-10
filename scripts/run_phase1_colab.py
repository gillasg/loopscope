#!/usr/bin/env python3
"""Staged LoopScope Phase-1 runner for a Colab L4 VM (weights VM-only).

Stages (each loads the model fresh from the VM HF cache):
  capture        44-visit hook capture + logit lens for all prompts
  gen_full       greedy manual decode, num_loops=2
  gen_loop1      greedy manual decode, num_loops=1 (early-exit Loop 1)
  gen_loop3      greedy decode, num_loops=3, hard subset only
  donor          donor-swap interventions (32 recipients)
  zero           zero-ablation interventions (same 32 recipients)
  tuned          ridge dual tuned lens (cal 60 / test 40), torch batched
  smoke          3-prompt capture+generate sanity printout

Manual decode re-forwards the whole short sequence (no KV cache), so it
is immune to the HF loop KV-slot semantics question; sequences are short
and early-stop on newline/eos.
"""
import argparse
import json
import os
import sys
import time

SRC = os.environ.get("LOOPSCOPE_SRC", "/content/loopscope/src")
sys.path.insert(0, SRC)
OUT = os.environ.get("LOOPSCOPE_OUT", "/content/loopscope_out")
PROMPTS_PATH = os.environ.get("LOOPSCOPE_PROMPTS", "/content/loopscope/prompts/prompts.json")
MODEL_ID = "Nanbeige/Nanbeige4.3-3B"
NUM_PHYSICAL = 22
NUM_VISITS = 44

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from loopscope.hooks import LoopPatcher, VisitCollector  # noqa: E402
from loopscope.prompts import (  # noqa: E402
    donor_subset, load_prompts, select_donor_indices, score_generation,
    stratified_cal_test_split,
)


def log(*a):
    print(*a, flush=True)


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


def correct_token_id(tok, expected):
    ids = tok(" " + expected, add_special_tokens=False)["input_ids"]
    return ids[0], ids


def encode(tok, text):
    return tok(text, add_special_tokens=False)["input_ids"]


def lens_block(normed_logits, correct_id, tok):
    """logits: (..., vocab) float tensor -> top5/prob/rank/entropy dict."""
    probs = torch.softmax(normed_logits.float(), dim=-1)
    top_probs, top_ids = probs.topk(5, dim=-1)
    cp = probs[..., correct_id] if correct_id is not None else None
    ent = -(probs * probs.clamp_min(1e-12).log()).sum(-1)
    return probs, top_ids, top_probs, cp, ent


def stage_capture(prompts, tok, model, limit=None):
    base, layers, norm, lm_head = parts(model)
    collector = VisitCollector(layers).attach()
    norm_outputs = []
    h_norm = norm.register_forward_hook(
        lambda m, i, o: norm_outputs.append(o.detach()))
    records = []
    W32 = lm_head.weight.detach().float()  # reused for every lens matmul
    hidden_out = np.zeros((len(prompts), NUM_VISITS, 3072), dtype=np.float16)
    hidden_in = np.zeros((len(prompts), NUM_VISITS, 3072), dtype=np.float16)
    final_hidden = np.zeros((len(prompts), 3072), dtype=np.float32)
    boundary_hidden = np.zeros((len(prompts), 3072), dtype=np.float32)
    correct_ids = []
    sel = prompts[:limit] if limit else prompts
    t0 = time.time()
    try:
        for pi, p in enumerate(sel):
            idx = p["index"]
            cid, all_ids = correct_token_id(tok, p["expected"])
            correct_ids.append(cid)
            ids = encode(tok, p["prompt"])
            collector.reset()
            norm_outputs.clear()
            with torch.no_grad():
                out = model(input_ids=torch.tensor([ids], device="cuda"),
                            use_cache=False)
            assert collector.visit_count() == NUM_VISITS, \
                (idx, collector.visit_count())
            assert collector.layer_of_visit == list(range(22)) * 2
            assert len(norm_outputs) == 2, len(norm_outputs)
            outs = torch.stack([v[0] for v in collector.outputs]).float()  # 44x3072
            ins = torch.stack([v[0] for v in collector.inputs]).float()
            hidden_out[idx] = outs.cpu().numpy().astype(np.float16)
            hidden_in[idx] = ins.cpu().numpy().astype(np.float16)
            fh = (out.last_hidden_state[0, -1].float()
                  if hasattr(out, "last_hidden_state")
                  else norm_outputs[-1][0, -1].float())  # transformers v5
            final_hidden[idx] = fh.cpu().numpy()
            bnd = norm_outputs[0][0, -1].float()
            boundary_hidden[idx] = bnd.cpu().numpy()
            # logit lens: final norm (shared) + lm_head on every visit output
            with torch.no_grad():
                normed = norm(outs.to("cuda")).float()
                logits = normed @ W32.T  # 44 x vocab
                probs, top_ids, top_p, cp, ent = lens_block(logits, cid, tok)
                b_logits = (bnd.cuda() @ W32.T)
                b_probs = torch.softmax(b_logits.float(), dim=-1)
                b_top = b_probs.topk(5)
            visits = []
            for v in range(NUM_VISITS):
                rank = int((probs[v] > cp[v]).sum().item())
                visits.append({
                    "visit": v + 1, "layer": v % 22, "loop": v // 22 + 1,
                    "top5": [{"id": int(i), "text": tok.decode([int(i)]),
                              "prob": float(pr)}
                             for i, pr in zip(top_ids[v].tolist(), top_p[v].tolist())],
                    "correct_prob": float(cp[v].item()),
                    "correct_rank": rank,
                    "correct_in_top1": bool(int(top_ids[v][0]) == cid),
                    "correct_in_top5": bool(rank < 5),
                    "entropy": float(ent[v].item()),
                })
            b_rank = int((b_probs > b_probs[cid]).sum().item())
            boundary = {
                "top5": [{"id": int(i), "text": tok.decode([int(i)]), "prob": float(pr)}
                         for i, pr in zip(b_top.indices.tolist(), b_top.values.tolist())],
                "correct_prob": float(b_probs[cid].item()),
                "correct_rank": b_rank,
                "correct_in_top1": bool(int(b_top.indices[0]) == cid),
                "correct_in_top5": bool(b_rank < 5),
            }
            records.append({
                "index": idx, "id": p["id"], "category": p["category"],
                "expected": p["expected"], "correct_token_id": cid,
                "correct_token_piece": tok.decode([cid]),
                "prompt_token_len": len(ids),
                "visits": visits, "loop1_boundary": boundary,
                "final_top1_id": visits[-1]["top5"][0]["id"],
            })
            if (pi + 1) % 10 == 0 or limit:
                log(f"capture {pi+1}/{len(sel)} elapsed={time.time()-t0:.0f}s")
    finally:
        collector.detach()
        h_norm.remove()
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, "hiddens.npz"),
                        outputs=hidden_out, inputs=hidden_in,
                        final_hidden=final_hidden, boundary=boundary_hidden,
                        correct_ids=np.array(correct_ids))
    np.savez(os.path.join(OUT, "lm_head_norm.npz"),
             lm_head=lm_head.weight.detach().cpu().float().numpy().astype(np.float16),
             norm_w=norm.weight.detach().cpu().float().numpy(),
             eps=np.array([model.config.rms_norm_eps]))
    with open(os.path.join(OUT, "capture_lens.json"), "w") as f:
        json.dump({"records": records,
                   "meta": {"visits_asserted": NUM_VISITS,
                            "model": MODEL_ID}}, f)
    log("capture done", len(records), f"{time.time()-t0:.0f}s")


def greedy_generate(tok, model, prompt_ids, max_new=10, patcher=None):
    eos = tok.eos_token_id
    cur = list(prompt_ids)
    gen = []
    for _ in range(max_new):
        if patcher is not None:
            patcher.reset_counter()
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


def run_generations(prompts, tok, model, loops, indices, tag, patcher=None,
                    donor_map=None):
    base, layers, norm, lm_head = parts(model)
    old = model.config.num_loops
    model.config.num_loops = loops
    results = []
    t0 = time.time()
    try:
        for k, idx in enumerate(indices):
            p = prompts[idx]
            ids = encode(tok, p["prompt"])
            t_rec = time.time()
            text, gen_ids = greedy_generate(tok, model, ids, patcher=patcher)
            rec = {"index": idx, "id": p["id"], "category": p["category"],
                   "expected": p["expected"], "generated": text,
                   "seconds": round(time.time() - t_rec, 3),
                   "n_decode_steps": len(gen_ids),
                   "generated_token_ids": gen_ids, **score_generation(text, p["expected"])}
            if donor_map is not None:
                d = donor_map[idx]
                rec["donor_index"] = d
                rec["donor_expected"] = prompts[d]["expected"]
                rec["flips_to_donor"] = score_generation(text, prompts[d]["expected"])["contains"]
            results.append(rec)
            if (k + 1) % 10 == 0:
                log(tag, k + 1, "/", len(indices), f"{time.time()-t0:.0f}s")
    finally:
        model.config.num_loops = old
    with open(os.path.join(OUT, f"gen_{tag}.json"), "w") as f:
        json.dump({"tag": tag, "num_loops": loops, "records": results}, f)
    log(tag, "done", len(results), f"{time.time()-t0:.0f}s")


def hard_indices():
    with open(os.path.join(OUT, "capture_lens.json")) as f:
        cap = json.load(f)["records"]
    out = []
    for r in cap:
        v44 = r["visits"][-1]
        if v44["correct_prob"] < 0.5 or not v44["correct_in_top1"]:
            out.append(r["index"])
    return out


def intervention(prompts, tok, model, mode):
    base, layers, norm, lm_head = parts(model)
    data = np.load(os.path.join(OUT, "hiddens.npz"))
    hidden_out = data["outputs"]  # 100 x 44 x 3072 float16
    recipients = donor_subset(prompts)
    donors = select_donor_indices(prompts, recipients)
    results = []
    t0 = time.time()
    for k, idx in enumerate(recipients):
        p = prompts[idx]
        if mode == "donor":
            d = donors[idx]
            repl = [torch.tensor(hidden_out[d, ly, :], device="cuda",
                                 dtype=torch.bfloat16) for ly in range(22)]
            patcher = LoopPatcher(layers, 22, repl, mode="donor").attach()
        else:
            patcher = LoopPatcher(layers, 22, None, mode="zero").attach()
        try:
            ids = encode(tok, p["prompt"])
            t_rec = time.time()
            text, gen_ids = greedy_generate(tok, model, ids, patcher=patcher)
        finally:
            patcher.detach()
        rec = {"index": idx, "id": p["id"], "category": p["category"],
               "expected": p["expected"], "generated": text,
               "seconds": round(time.time() - t_rec, 3),
               "n_decode_steps": len(gen_ids),
               "generated_token_ids": gen_ids,
               **score_generation(text, p["expected"])}
        if mode == "donor":
            d = donors[idx]
            rec["donor_index"] = d
            rec["donor_expected"] = prompts[d]["expected"]
            rec["flips_to_donor"] = score_generation(text, prompts[d]["expected"])["contains"]
        results.append(rec)
        log(mode, k + 1, "/", len(recipients), f"{time.time()-t0:.0f}s")
    with open(os.path.join(OUT, f"gen_{mode}.json"), "w") as f:
        json.dump({"tag": mode, "records": results}, f)
    log(mode, "done", len(results))


def rms_norm(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def stage_tuned(prompts):
    data = np.load(os.path.join(OUT, "hiddens.npz"))
    outputs = torch.tensor(data["outputs"], dtype=torch.float32)  # 100x44x3072
    final_h = torch.tensor(data["final_hidden"], dtype=torch.float32)
    correct_ids = data["correct_ids"].astype(int).tolist()
    lh = np.load(os.path.join(OUT, "lm_head_norm.npz"))
    W = torch.tensor(lh["lm_head"], dtype=torch.float32).cuda()  # vocab x 3072
    norm_w = torch.tensor(lh["norm_w"], dtype=torch.float32).cuda()
    eps = float(lh["eps"][0])
    cal, test = stratified_cal_test_split(prompts)
    log("tuned cal", len(cal), "test", len(test))
    with torch.no_grad():
        final_logits = final_h.cuda() @ W.T
        final_probs = torch.softmax(final_logits, dim=-1)
        final_top1 = final_logits.argmax(-1).cpu().tolist()
    per_visit = []
    Xall = outputs.permute(1, 0, 2)  # visit x prompt x hidden
    for v in range(NUM_VISITS):
        X = Xall[v].cuda()
        Xc_tr = X[cal]
        xm = Xc_tr.mean(0)
        ym = final_h[cal].cuda().mean(0)
        Xc = Xc_tr - xm
        Yc = final_h[cal].cuda() - ym
        K = Xc @ Xc.T
        lam = 0.1 * torch.trace(K).item() / len(cal)
        alpha = torch.linalg.solve(K + lam * torch.eye(len(cal), device="cuda"), Yc)
        with torch.no_grad():
            pred = (X[test] - xm) @ Xc.T @ alpha + ym  # final-normed space
            logits = pred @ W.T
            probs = torch.softmax(logits, dim=-1)
            top1 = logits.argmax(-1).cpu().tolist()
            # logit-lens baseline on same held-out prompts
            ll_logits = rms_norm(X[test], norm_w, eps) @ W.T
            ll_top1 = ll_logits.argmax(-1).cpu().tolist()
            ll_probs = torch.softmax(ll_logits, dim=-1)
        rec = {
            "visit": v + 1, "layer": v % 22, "loop": v // 22 + 1, "lam": lam,
            "tuned_top1_agreement_final": float(np.mean(
                [top1[i] == final_top1[test[i]] for i in range(len(test))])),
            "tuned_accuracy": float(np.mean(
                [top1[i] == correct_ids[test[i]] for i in range(len(test))])),
            "tuned_correct_prob": float(np.mean(
                [probs[i, correct_ids[test[i]]].item() for i in range(len(test))])),
            "logitlens_top1_agreement_final": float(np.mean(
                [ll_top1[i] == final_top1[test[i]] for i in range(len(test))])),
            "logitlens_accuracy": float(np.mean(
                [ll_top1[i] == correct_ids[test[i]] for i in range(len(test))])),
            "logitlens_correct_prob": float(np.mean(
                [ll_probs[i, correct_ids[test[i]]].item() for i in range(len(test))])),
        }
        per_visit.append(rec)
        if (v + 1) % 11 == 0:
            log("tuned visit", v + 1)
    out = {"method": "per-visit ridge-dual affine regression visit->final_hidden",
           "lam_rule": "0.1*trace(K)/n", "n_cal": len(cal), "n_test": len(test),
           "cal_indices": cal, "test_indices": test, "per_visit": per_visit}
    with open(os.path.join(OUT, "tuned_results.json"), "w") as f:
        json.dump(out, f)
    log("tuned done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default=os.environ.get("LOOPSCOPE_STAGE"),
                    choices=["capture", "gen_full", "gen_loop1", "gen_loop3",
                             "donor", "zero", "tuned", "smoke"])
    args, _unknown = ap.parse_known_args()  # colab kernel passes its own argv
    if not args.stage:
        raise SystemExit("set --stage or LOOPSCOPE_STAGE env")
    prompts = load_prompts(PROMPTS_PATH)
    os.makedirs(OUT, exist_ok=True)
    if args.stage == "tuned":
        stage_tuned(prompts)
        return
    tok, model = load_model()
    if args.stage == "smoke":
        stage_capture(prompts, tok, model, limit=3)
        for p in prompts[:3]:
            text, _ = greedy_generate(tok, model, encode(tok, p["prompt"]))
            log("SMOKE", p["id"], "expected=", p["expected"], "gen=", repr(text))
        return
    if args.stage == "capture":
        stage_capture(prompts, tok, model)
    elif args.stage == "gen_full":
        run_generations(prompts, tok, model, 2, list(range(100)), "full")
    elif args.stage == "gen_loop1":
        run_generations(prompts, tok, model, 1, list(range(100)), "loop1")
    elif args.stage == "gen_loop3":
        idx = hard_indices()
        log("hard subset count", len(idx))
        run_generations(prompts, tok, model, 3, idx, "loop3")
    elif args.stage in ("donor", "zero"):
        intervention(prompts, tok, model, args.stage)


if __name__ == "__main__":
    main()
