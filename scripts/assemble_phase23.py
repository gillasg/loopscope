#!/usr/bin/env python3
"""Aggregate Phase 2-3 raw Colab outputs into phase23 metrics + frames.
Stdlib only. Usage:
  python3 scripts/assemble_phase23.py RAW_DIR OUT_DIR [CU_START CU_END]
RAW_DIR: downloaded p23 JSONs (capture_p23, neuron_stats,
neuron_steering_first/gen, residual_steering, regen_timing_halting,
loop3_diag, loop3_cures, frames_neuron_acts, introspect).
"""
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopscope.prompts import CATEGORIES, frames_subsample, load_prompts  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def load(raw, name, default=None):
    p = os.path.join(raw, name)
    if not os.path.exists(p):
        return default
    with open(p) as f:
        return json.load(f)


def agg_gen(recs):
    out = {"n": len(recs),
           "exact_acc": mean([1.0 if r["exact"] else 0.0 for r in recs]),
           "contains_acc": mean([1.0 if r["contains"] else 0.0 for r in recs]),
           "mean_seconds": mean([r.get("seconds", 0.0) for r in recs])}
    for c in CATEGORIES:
        sub = [r for r in recs if r["category"] == c]
        out[c] = {"n": len(sub),
                  "contains_acc": mean([1.0 if r["contains"] else 0.0 for r in sub])}
    return out


def halting_curve(records, full_by, loop1_by, conf_key, indices, label):
    """Policy: halt after Loop1 iff confidence >= tau.
    Halted -> Loop1 generation (contains) / boundary first-token.
    Not halted -> full generation. Expected time from per-prompt secs."""
    idx = [i for i in indices if i in full_by and i in loop1_by]
    confs = sorted(conf_key(r) for r in records if r["index"] in set(idx))
    full_acc = mean([1.0 if full_by[i]["contains"] else 0.0 for i in idx])
    full_time = mean([full_by[i]["seconds"] for i in idx])
    loop1_time = mean([loop1_by[i]["seconds"] for i in idx])
    taus = []
    if confs:
        for q in range(0, 101, 5):
            taus.append(confs[min(len(confs) - 1, int(q / 100 * len(confs)))])
        taus = sorted(set(taus))
    points = []
    rec_by = {r["index"]: r for r in records}
    for tau in taus:
        halted = [i for i in idx if conf_key(rec_by[i]) >= tau]
        not_h = [i for i in idx if i not in set(halted)]
        acc = (sum(1.0 if loop1_by[i]["contains"] else 0.0 for i in halted)
               + sum(1.0 if full_by[i]["contains"] else 0.0 for i in not_h)) / len(idx)
        ft_acc = (sum(1.0 if rec_by[i]["boundary"]["correct_in_top1"] else 0.0 for i in halted)
                  + sum(1.0 if rec_by[i]["final"]["correct_in_top1"] else 0.0 for i in not_h)) / len(idx)
        exp_t = (sum(loop1_by[i]["seconds"] for i in halted)
                 + sum(full_by[i]["seconds"] for i in not_h)) / len(idx)
        points.append({"tau": tau, "halt_frac": len(halted) / len(idx),
                       "n_halt": len(halted),
                       "policy_contains_acc": acc,
                       "policy_firsttoken_acc": ft_acc,
                       "expected_mean_seconds": exp_t,
                       "saving_vs_full_frac": 1 - exp_t / full_time,
                       "accuracy_loss_vs_full": full_acc - acc})
    return {"label": label, "n": len(idx),
            "full_contains_acc": full_acc,
            "fixed_loop1_contains_acc": mean(
                [1.0 if loop1_by[i]["contains"] else 0.0 for i in idx]),
            "fixed_loop1_saving_frac": 1 - loop1_time / full_time,
            "curve": points}


def main():
    raw = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "reports", "_raw_p23")
    outdir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "reports")
    cu_start = float(sys.argv[3]) if len(sys.argv) > 3 else None
    cu_end = float(sys.argv[4]) if len(sys.argv) > 4 else None
    prompts = load_prompts(os.path.join(ROOT, "prompts", "prompts.json"))
    cap = load(raw, "capture_p23.json", {"records": []})["records"]
    rec_by = {r["index"]: r for r in cap}
    metrics = {"model": "Nanbeige/Nanbeige4.3-3B",
               "cu": {"start": cu_start, "end": cu_end,
                      "delta": (cu_start - cu_end) if cu_start is not None and cu_end is not None else None},
               "files_present": {}}
    for name in ("introspect.json", "neuron_stats.json", "neuron_steering_first.json",
                 "neuron_steering_gen.json", "residual_steering.json", "healing.json",
                 "followup.json", "followup2.json", "followup3.json",
                 "regen_timing_halting.json", "loop3_diag.json", "loop3_cures.json",
                 "frames_neuron_acts.json"):
        metrics["files_present"][name] = os.path.exists(os.path.join(raw, name))

    regen = load(raw, "regen_timing_halting.json", {}) or {}
    if regen:
        full = regen["gen_full"]; loop1 = regen["gen_loop1"]
        full_by = {r["index"]: r for r in full}
        loop1_by = {r["index"]: r for r in loop1}
        metrics["generation_timing"] = {
            "full": agg_gen(full), "loop1": agg_gen(loop1),
            "single_forward": regen.get("single_forward_timing")}
        # per-category timing
        for c in CATEGORIES:
            metrics["generation_timing"][c] = {
                "full_mean_s": mean([r["seconds"] for r in full if r["category"] == c]),
                "loop1_mean_s": mean([r["seconds"] for r in loop1 if r["category"] == c])}
        metrics["generation_timing"]["measured_saving_frac_all"] = \
            1 - metrics["generation_timing"]["loop1"]["mean_seconds"] / \
            metrics["generation_timing"]["full"]["mean_seconds"]
        # halting: native boundary top1 prob (all 100, no fitting)
        metrics["halting_native_boundary"] = halting_curve(
            cap, full_by, loop1_by,
            lambda r: r["boundary"]["top1_prob"], list(range(100)),
            "native Loop1-boundary top1 prob, all 100 prompts")
        # halting: tuned-lens visit22 top1 prob on held-out test40 only
        tuned = regen.get("tuned_lens_visit22_44", {}).get("visit22", {})
        if tuned:
            tmap = {r["index"]: r for r in tuned["records"]}
            test_idx = regen.get("test_indices", [])
            # inject tuned prob as boundary-like confidence via wrapper records
            wrap = []
            for r in cap:
                rr = dict(r)
                rr["_tuned_top1_prob"] = tmap[r["index"]]["top1_prob"]
                wrap.append(rr)
            metrics["halting_tuned_visit22_test40"] = halting_curve(
                wrap, full_by, loop1_by,
                lambda r: r["_tuned_top1_prob"], test_idx,
                "ridge tuned-lens visit22 top1 prob (fit cal60), test40 only")

    stats = load(raw, "neuron_stats.json")
    if stats:
        metrics["neuron_discovery"] = {
            "subgroups": stats["subgroups"],
            "top_global_dz": stats["top_global_dz"][:20],
            "top_flip_z": stats["top_flip_z"][:20],
            "top_corr_z": stats.get("top_corr_z", [])[:20],
            "candidates": stats["candidates"]}
    nf = load(raw, "neuron_steering_first.json")
    if nf:
        conds = []
        for e in nf.get("conditions", []):
            e2 = {k: e[k] for k in e if k != "rows"}
            e2["rows_n"] = len(e.get("rows", []))
            conds.append(e2)
        rctrl = []
        for e in nf.get("random_controls", []):
            e2 = {k: e[k] for k in e if k != "rows"}
            rctrl.append(e2)
        metrics["neuron_steering_first_token"] = {
            "conditions": conds, "random_controls": rctrl,
            "random_control_means": {
                "final_correct_rate": mean([r["summary"]["final_correct_rate"] for r in rctrl]),
                "flip_to_boundary_rate": mean([r["summary"]["flip_to_boundary_rate"] for r in rctrl]),
                "changed_from_stock_rate": mean([r["summary"]["changed_from_stock_rate"] for r in rctrl])}}
        # stock first-token rates for reference
        metrics["neuron_steering_first_token"]["stock"] = {
            "final_correct_rate": mean([1.0 if r["final"]["correct_in_top1"] else 0.0 for r in cap]),
            "boundary_correct_rate": mean([1.0 if r["boundary"]["correct_in_top1"] else 0.0 for r in cap])}
    ng = load(raw, "neuron_steering_gen.json")
    if ng:
        metrics["neuron_steering_generation"] = {
            k: ng[k] for k in ("subset", "stock_full_contains") if k in ng}
        metrics["neuron_steering_generation"]["conditions"] = [
            {k: v for k, v in e.items() if k != "records"} for e in ng.get("conditions", [])]
    rs = load(raw, "residual_steering.json")
    if rs:
        metrics["loop1_residual_steering"] = {
            "subset": rs["subset"],
            "stock_full_contains_on_subset": rs["stock_full_contains_on_subset"],
            "conditions": [{k: v for k, v in e.items() if k != "records"}
                           for e in rs.get("conditions", [])]}
    heal = load(raw, "healing.json")
    if heal:
        metrics["self_healing"] = {
            "pert_layer": heal.get("pert_layer"),
            "mean_resid_norm": heal.get("mean_resid_norm"),
            "direction": heal.get("direction"),
            "n_flip": len(heal.get("flip_subset", [])),
            "n_stable_wrong": len(heal.get("stable_wrong_subset", [])),
            "pert_only_healed_rate_flip": heal.get("pert_only_healed_rate_flip"),
            "stock_contains_on_flip": heal.get("stock_contains_on_flip"),
            "conditions": [{k: v for k, v in e.items() if k != "rows"}
                           for e in heal.get("conditions", [])],
            "ablation_scan": [{k: v for k, v in e.items() if k != "rows"}
                              for e in heal.get("ablation_scan", [])]}
        scan = heal.get("ablation_scan", [])
        cand_scan = [e for e in scan if e.get("source") != "random_control"]
        rand_scan = [e for e in scan if e.get("source") == "random_control"]
        metrics["self_healing"]["ablation_summary"] = {
            "candidate_mean_healed": mean([e["healed_rate_flip"] for e in cand_scan]),
            "candidate_max_drop": max([e["healed_drop_vs_pert_only"] for e in cand_scan],
                                      default=None),
            "random_mean_healed": mean([e["healed_rate_flip"] for e in rand_scan]),
            "random_max_drop": max([e["healed_drop_vs_pert_only"] for e in rand_scan],
                                   default=None)}
    diag = load(raw, "loop3_diag.json")
    if diag:
        metrics["loop3_diagnosis"] = {
            "hard_indices": diag["hard_indices"],
            "aggregate": diag.get("aggregate"),
            "attention_entropy": diag.get("attention_entropy")}
    cures = load(raw, "loop3_cures.json")
    if cures:
        metrics["loop3_cures"] = {
            "hard_indices": cures["hard_indices"],
            "cal_indices": cures["cal_indices"],
            "held_indices": cures["held_indices"],
            "learned_scalar_gate": cures.get("learned_scalar_gate"),
            "disco_best": cures.get("disco_best"),
            "stock_loop2_contains_on_held": cures.get("stock_loop2_contains_on_held"),
            "grid": [{k: v for k, v in e.items() if not k.endswith("_rows")}
                     for e in cures.get("grid", [])],
            "generation_held": [{k: v for k, v in e.items() if k != "records"}
                                for e in cures.get("generation_held", [])]}

    fu = load(raw, "followup.json")
    if fu:
        metrics["followup"] = fu.get("sections", {})
    fu2 = load(raw, "followup2.json")
    if fu2:
        e = {k: v for k, v in fu2.items() if not k.endswith("_records")}
        if "layer19_beta05_generation" in e:
            e["layer19_beta05_generation"] = {
                k: v for k, v in e["layer19_beta05_generation"].items()
                if not k.endswith("_records")}
        metrics["followup2"] = e
    fu3 = load(raw, "followup3.json")
    if fu3:
        e = {k: v for k, v in fu3.items()}
        if "layer19_beta035_generation" in e:
            e["layer19_beta035_generation"] = {
                k: v for k, v in e["layer19_beta035_generation"].items()
                if not k.endswith("_records")}
        metrics["followup3"] = e

    with open(os.path.join(outdir, "phase23-metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)
        f.write("\n")

    # frames <10MB: 24 prompts x 44 visits top5 + top-neuron acts
    nacts = load(raw, "frames_neuron_acts.json", {"prompts": [], "candidates": []})
    acts_by = {r["index"]: r["neuron_acts"] for r in nacts.get("prompts", [])}
    frames = {"model": metrics["model"],
              "note": "24 prompts x 44 visits top5 + top-12 differential-neuron "
                      "activations per visit (LoopScope Phases 2-3)",
              "candidates": nacts.get("candidates", []),
              "prompts": []}
    for idx in frames_subsample(prompts):
        r, p = rec_by[idx], prompts[idx]
        frames["prompts"].append({
            "index": idx, "id": p["id"], "category": p["category"],
            "prompt": p["prompt"], "expected": p["expected"],
            "correct_token_piece": r.get("visits", [{}])[0].get("top5", [{}])[0].get("text"),
            "boundary": r["boundary"], "final": r["final"],
            "neuron_acts_top12": acts_by.get(idx, {}),
            "visits": [{"visit": v["visit"], "layer": v["layer"], "loop": v["loop"],
                        "top5": v["top5"], "correct_prob": v["correct_prob"],
                        "correct_in_top1": v["correct_in_top1"],
                        "correct_rank": v["correct_rank"],
                        "entropy": v["entropy"]} for v in r["visits"]]})
    fp = os.path.join(outdir, "loopscope-frames-p23.json")
    with open(fp, "w") as f:
        json.dump(frames, f)
        f.write("\n")
    print("phase23-metrics.json + loopscope-frames-p23.json written to", outdir)
    print("frames size MB", round(os.path.getsize(fp) / 1e6, 2))
    print("metrics size KB", round(os.path.getsize(
        os.path.join(outdir, "phase23-metrics.json")) / 1e3, 1))


if __name__ == "__main__":
    main()
