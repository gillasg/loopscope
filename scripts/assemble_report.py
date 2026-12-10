#!/usr/bin/env python3
"""Aggregate raw Colab stage outputs into reports/metrics.json and
reports/loopscope-frames.json. Stdlib only.

Usage: python3 scripts/assemble_report.py RAW_DIR OUT_DIR
RAW_DIR contains capture_lens.json, gen_full.json, gen_loop1.json,
gen_loop3.json, gen_donor.json, gen_zero.json, tuned_results.json.
"""
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopscope.prompts import CATEGORIES, frames_subsample, load_prompts  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def agg_gen(records, indices=None):
    recs = [r for r in records if indices is None or r["index"] in set(indices)]
    out = {"n": len(recs),
           "exact_acc": mean([1.0 if r["exact"] else 0.0 for r in recs]),
           "contains_acc": mean([1.0 if r["contains"] else 0.0 for r in recs]),
           "mean_seconds": mean([r.get("seconds", 0.0) for r in recs]),
           "mean_decode_steps": mean([r.get("n_decode_steps", 0) for r in recs])}
    for c in CATEGORIES:
        sub = [r for r in recs if r["category"] == c]
        out[c] = {"n": len(sub),
                  "exact_acc": mean([1.0 if r["exact"] else 0.0 for r in sub]),
                  "contains_acc": mean([1.0 if r["contains"] else 0.0 for r in sub])}
    return out


def main():
    raw = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "reports", "_raw")
    outdir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "reports")

    def load(name):
        with open(os.path.join(raw, name)) as f:
            return json.load(f)

    prompts = load_prompts(os.path.join(ROOT, "prompts", "prompts.json"))
    cap = load("capture_lens.json")["records"]
    gen_full = load("gen_full.json")["records"]
    gen_loop1 = load("gen_loop1.json")["records"]
    gen_loop3 = load("gen_loop3.json")["records"]
    gen_donor = load("gen_donor.json")["records"]
    gen_zero = load("gen_zero.json")["records"]
    tuned = load("tuned_results.json")

    metrics = {"model": "Nanbeige/Nanbeige4.3-3B", "n_prompts": len(cap)}

    # --- lens emergence curves -------------------------------------------
    def curve(records):
        visits = []
        for v in range(44):
            cell = [r["visits"][v] for r in records]
            visits.append({
                "visit": v + 1, "layer": v % 22, "loop": v // 22 + 1,
                "mean_correct_prob": mean([c["correct_prob"] for c in cell]),
                "frac_top1": mean([1.0 if c["correct_in_top1"] else 0.0 for c in cell]),
                "frac_in_top5": mean([1.0 if c.get(
                    "correct_in_top5", c["correct_rank"] < 5) else 0.0 for c in cell]),
                "mean_entropy": mean([c["entropy"] for c in cell]),
            })
        first_top1, first_top5 = [], []
        for r in records:
            f1 = next((i + 1 for i, c in enumerate(r["visits"]) if c["correct_in_top1"]), None)
            f5 = next((i + 1 for i, c in enumerate(r["visits"])
                       if c.get("correct_in_top5", c["correct_rank"] < 5)), None)
            first_top1.append(f1)
            first_top5.append(f5)
        def summ(vals):
            got = [v for v in vals if v is not None]
            return {"n_reached": len(got), "frac_reached": len(got) / len(vals),
                    "median_first_visit": statistics.median(got) if got else None,
                    "mean_first_visit": mean(got)}
        boundary_cell = [r["loop1_boundary"] for r in records]
        return {"visits": visits, "first_top1": summ(first_top1),
                "first_top5": summ(first_top5),
                "loop1_boundary": {
                    "frac_top1": mean([1.0 if c["correct_in_top1"] else 0.0 for c in boundary_cell]),
                    "mean_correct_prob": mean([c["correct_prob"] for c in boundary_cell])}}

    metrics["lens"] = {"overall": curve(cap)}
    for c in CATEGORIES:
        metrics["lens"][c] = curve([r for r in cap if r["category"] == c])

    # --- compute vs verify profile ---------------------------------------
    profile = []
    for layer in range(22):
        p1 = mean([r["visits"][layer]["correct_prob"] for r in cap])
        p2 = mean([r["visits"][layer + 22]["correct_prob"] for r in cap])
        profile.append({"layer": layer, "p_loop1": p1, "p_loop2": p2, "gain": p2 - p1})
    metrics["compute_vs_verify_profile"] = profile

    # --- generations ------------------------------------------------------
    metrics["generation"] = {
        "full_loop2": agg_gen(gen_full),
        "early_exit_loop1": agg_gen(gen_loop1),
    }
    full_by = {r["index"]: r for r in gen_full}
    loop1_by = {r["index"]: r for r in gen_loop1}
    both = [i for i in full_by if i in loop1_by]
    metrics["generation"]["loop1_vs_full"] = {
        "n": len(both),
        "full_contains_acc": mean([1.0 if full_by[i]["contains"] else 0.0 for i in both]),
        "loop1_contains_acc": mean([1.0 if loop1_by[i]["contains"] else 0.0 for i in both]),
        "mean_seconds_full": mean([full_by[i].get("seconds", 0.0) for i in both]),
        "mean_seconds_loop1": mean([loop1_by[i].get("seconds", 0.0) for i in both]),
        "theoretical_compute_saving_frac": 0.5,
    }
    f_sec, l_sec = (metrics["generation"]["loop1_vs_full"]["mean_seconds_full"],
                    metrics["generation"]["loop1_vs_full"]["mean_seconds_loop1"])
    metrics["generation"]["loop1_vs_full"]["measured_time_saving_frac"] = \
        (1 - l_sec / f_sec) if f_sec else None

    # --- loop3 on hard subset ---------------------------------------------
    hard_idx = [r["index"] for r in gen_loop3]
    metrics["loop3"] = {
        "hard_definition": "visit44 correct_prob < 0.5 OR visit44 top1 != correct token",
        "n_hard": len(hard_idx), "hard_indices": hard_idx,
        "hard_full": agg_gen(gen_full, hard_idx),
        "hard_loop3": agg_gen(gen_loop3),
    }

    # --- donor / zero ------------------------------------------------------
    for tag, recs in (("donor_swap", gen_donor), ("zero_ablation", gen_zero)):
        idxs = [r["index"] for r in recs]
        entry = {"patched": agg_gen(recs),
                 "full_on_same_subset": agg_gen(gen_full, idxs)}
        if tag == "donor_swap":
            entry["flip_to_donor_rate"] = mean(
                [1.0 if r.get("flips_to_donor") else 0.0 for r in recs])
            entry["flip_to_donor_among_full_correct"] = mean(
                [1.0 if r.get("flips_to_donor") else 0.0 for r in recs
                 if full_by[r["index"]]["contains"]])
        metrics[tag] = entry

    # --- tuned lens --------------------------------------------------------
    pv = tuned["per_visit"]
    def at(visit):
        return next(x for x in pv if x["visit"] == visit)
    metrics["tuned_lens"] = {
        "method": tuned["method"], "lam_rule": tuned["lam_rule"],
        "n_cal": tuned["n_cal"], "n_test": tuned["n_test"],
        "per_visit": pv,
        "mean_over_visits": {
            "tuned_accuracy": mean([x["tuned_accuracy"] for x in pv]),
            "logitlens_accuracy": mean([x["logitlens_accuracy"] for x in pv]),
            "tuned_agreement": mean([x["tuned_top1_agreement_final"] for x in pv]),
            "logitlens_agreement": mean([x["logitlens_top1_agreement_final"] for x in pv]),
        },
        "loop1_exit_visit22": at(22), "final_visit44": at(44),
    }

    with open(os.path.join(outdir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)
        f.write("\n")

    # --- frames (viewer-ready subsample) -----------------------------------
    sub = frames_subsample(prompts)
    frames = {"model": metrics["model"], "note": "24 prompts x 44 visits top5",
              "prompts": []}
    cap_by = {r["index"]: r for r in cap}
    for idx in sub:
        r, p = cap_by[idx], prompts[idx]
        frames["prompts"].append({
            "index": idx, "id": p["id"], "category": p["category"],
            "prompt": p["prompt"], "expected": p["expected"],
            "correct_token_piece": r["correct_token_piece"],
            "loop1_boundary": r["loop1_boundary"],
            "visits": [{"visit": v["visit"], "layer": v["layer"], "loop": v["loop"],
                        "top5": v["top5"], "correct_prob": v["correct_prob"],
                        "correct_in_top1": v["correct_in_top1"],
                        "entropy": v["entropy"]} for v in r["visits"]],
        })
    with open(os.path.join(outdir, "loopscope-frames.json"), "w") as f:
        json.dump(frames, f)
        f.write("\n")
    print("metrics.json + loopscope-frames.json written to", outdir)
    print("frames size MB", round(os.path.getsize(
        os.path.join(outdir, "loopscope-frames.json")) / 1e6, 2))


if __name__ == "__main__":
    main()
