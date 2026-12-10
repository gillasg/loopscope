#!/usr/bin/env python3
"""Assemble LoopScope Phase-4 metrics + figures from downloaded raw JSONs.

Usage: python3 scripts/assemble_phase4.py reports/_raw_p4 reports
Reads: capture_p4.json, patchscope_p4.json, latentlens_p4.json,
heldout_p4.json, steercheck_p4.json, loopmax_p4.json
Writes: reports/phase4-metrics.json, reports/figures/*.svg
No matplotlib dependency: hand-rolled SVG (dark canvas per visual spec).
"""
import json
import math
import os
import random
import sys

NP, NV = 22, 44
CATS = ("arithmetic", "logic", "factual")


def load(p):
    with open(p) as f:
        return json.load(f)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def boot_ci(values, n=10000, seed=777, stat=mean):
    if not values:
        return None
    rng = random.Random(seed)
    k = len(values)
    stats = []
    for _ in range(n):
        stats.append(stat([values[rng.randrange(k)] for _ in range(k)]))
    stats.sort()
    lo = stats[int(0.025 * n)]
    hi = stats[int(0.975 * n) - 1]
    return [lo, hi]


def paired_diff(a, b):
    return [x - y for x, y in zip(a, b)]


def rate_by(records, key="contains"):
    return [1.0 if r[key] else 0.0 for r in records]


# ------------------------------------------------------------- D1 helpers
def d1_block(cap, patch, lat):
    records = cap["records"]
    test = set(cap["test_indices"])
    out = {"lenses": {}, "per_visit": {}}
    vis_rows = {v: [] for v in range(1, NV + 1)}
    for v in range(1, NV + 1):
        # logit lens
        ll_acc = mean([1.0 if records[i]["visits"][v - 1]["correct_in_top1"]
                       else 0.0 for i in range(len(records))])
        ll_cp = mean([records[i]["visits"][v - 1]["correct_prob"]
                      for i in range(len(records))])
        ll_ent = mean([records[i]["visits"][v - 1]["entropy"]
                       for i in range(len(records))])
        # tuned lens (test-40)
        tr = cap["tuned_per_visit"][str(v)]["rows"]
        tu_acc = mean([1.0 if r["top1_correct"] else 0.0 for r in tr
                       if r["index"] in test])
        tu_cp = mean([r["correct_prob"] for r in tr if r["index"] in test])
        # patchscope
        pv = patch["per_visit"].get(str(v))
        ps_acc = pv["top1_acc"] if pv else None
        ps_cp = pv["mean_correct_prob"] if pv else None
        ps_ent = pv["mean_entropy"] if pv else None
        # latentlens
        la = lat["per_visit_answer"].get(str(v))
        li = lat["per_visit_identity"].get(str(v))
        vis_rows[v] = {"visit": v, "layer": (v - 1) % NP,
                       "loop": (v - 1) // NP + 1,
                       "logit_top1": ll_acc, "logit_cp": ll_cp,
                       "logit_entropy": ll_ent,
                       "tuned_top1_test40": tu_acc, "tuned_cp_test40": tu_cp,
                       "patchscope_top1": ps_acc,
                       "patchscope_cp": ps_cp,
                       "patchscope_entropy": ps_ent,
                       "latentlens_top1": la["top1_acc"] if la else None,
                       "latentlens_top5": la["top5_acc"] if la else None,
                       "latentlens_cos": la["mean_top1_cos"] if la else None,
                       "latentlens_identity": li["nn_identity_acc"] if li else None,
                       "logit_identity": li["ll_identity_acc"] if li else None}
    out["per_visit"] = [vis_rows[v] for v in range(1, NV + 1)]
    # paired Loop2-Loop1 per-visit differences (same physical layer), with
    # prompt-bootstrap CI on the mean of the 22 layer differences.
    for lens, key in (("logit", "logit_top1"), ("tuned", "tuned_top1_test40"),
                      ("patchscope", "patchscope_top1"),
                      ("latentlens", "latentlens_top1"),
                      ("latentlens_identity", "latentlens_identity"),
                      ("logit_identity", "logit_identity")):
        # per-prompt paired differences at the layer level
        per_layer_diffs = []
        for layer in range(NP):
            v1, v2 = layer + 1, layer + NP + 1
            if lens == "logit":
                d = [1.0 * records[i]["visits"][v2 - 1]["correct_in_top1"] -
                     1.0 * records[i]["visits"][v1 - 1]["correct_in_top1"]
                     for i in range(len(records))]
            elif lens == "tuned":
                r1 = {r["index"]: r for r in cap["tuned_per_visit"][str(v1)]["rows"]}
                r2 = {r["index"]: r for r in cap["tuned_per_visit"][str(v2)]["rows"]}
                d = [1.0 * r2[i]["top1_correct"] - 1.0 * r1[i]["top1_correct"]
                     for i in test]
            elif lens == "patchscope":
                p1 = {r["index"]: r for r in patch["per_visit"][str(v1)]["rows"]}
                p2 = {r["index"]: r for r in patch["per_visit"][str(v2)]["rows"]}
                d = [1.0 * p2[i]["top1_correct"] - 1.0 * p1[i]["top1_correct"]
                     for i in p1 if i in p2]
            else:
                if lens == "latentlens":
                    a1 = {r["index"]: r for r in lat["per_visit_answer"][str(v1)]["rows"]}
                    a2 = {r["index"]: r for r in lat["per_visit_answer"][str(v2)]["rows"]}
                    d = [1.0 * a2[i]["correct_in_top1"] -
                         1.0 * a1[i]["correct_in_top1"] for i in a1 if i in a2]
                else:
                    a1 = {r["word"]: r for r in lat["per_visit_identity"][str(v1)]["rows"]}
                    a2 = {r["word"]: r for r in lat["per_visit_identity"][str(v2)]["rows"]}
                    if lens == "latentlens_identity":
                        d = [1.0 * a2[w]["nn_correct"] - 1.0 * a1[w]["nn_correct"]
                             for w in a1 if w in a2]
                    else:
                        d = [1.0 * a2[w]["ll_correct"] - 1.0 * a1[w]["ll_correct"]
                             for w in a1 if w in a2]
            per_layer_diffs.append(d)
        # average over layers, then bootstrap over prompts
        n_min = min(len(d) for d in per_layer_diffs)
        avg = [mean([per_layer_diffs[l][i] for l in range(NP)])
               for i in range(n_min)]
        out["lenses"][lens] = {
            "loop2_minus_loop1_mean": mean(avg),
            "loop2_minus_loop1_ci95": boot_ci(avg),
            "n_units": n_min,
            "note": "mean over 22 physical layers of (Loop2 visit - Loop1 "
                    "visit), prompt-bootstrap CI"}
    # verbalization + controls
    verb = patch["verbalizations"]
    out["patchscope_verbalization"] = {
        "n": len(verb),
        "contains_rate": mean([1.0 if v["contains"] else 0.0 for v in verb]),
        "exact_rate": mean([1.0 if v["exact"] else 0.0 for v in verb]),
        "by_visit": {str(v): {
            "n": len([x for x in verb if x["visit"] == v]),
            "contains": mean([1.0 if x["contains"] else 0.0
                              for x in verb if x["visit"] == v])}
            for v in sorted({x["visit"] for x in verb})},
        "examples": [{"visit": x["visit"], "text": x["text"],
                      "expected": x["expected"]} for x in verb[:12]]}
    out["patchscope_random_floor"] = {
        "n": len(patch["random_floor"]),
        "top1_acc": mean([1.0 if r["top1_correct"] else 0.0
                          for r in patch["random_floor"]]),
        "mean_cp": mean([r["correct_prob"] for r in patch["random_floor"]])}
    out["latentlens_meta"] = {
        "n_corpus_sentences": lat["n_corpus_sentences"],
        "n_corpus_positions": lat["n_corpus_positions"],
        "corpus_vocab_size": lat["corpus_vocab_size"],
        "answer_coverage_in_corpus": lat["answer_coverage_in_corpus"]}
    return out


# ------------------------------------------------------------- D2 helpers
def cond_by_index(records):
    return {r["index"]: r for r in records}


def cohort_stats(conds, cohort, name):
    recs = cond_by_index(conds[name])
    return [1.0 if recs[i]["contains"] else 0.0 for i in cohort]


def cohort_stats_avg(conds, cohort, names):
    """Per-prompt mean contains over several control conditions."""
    idxs = {n: cond_by_index(conds[n]) for n in names}
    return [mean([1.0 if idxs[n][i]["contains"] else 0.0 for n in names])
            for i in cohort]


def d2_block(hres, sck):
    coh = hres["cohorts"]
    conds = dict(hres["conditions"])
    conds.update(sck.get("heldout_contains_extra", {}))
    all_conds = hres["conditions"]
    cohorts = {"mathlogic": coh["mathlogic"], "all100": coh["all100"],
               "hard_mathlogic": coh["hard_mathlogic"],
               "word_problems": coh["word_problems"]}
    out = {"cohorts": {k: len(v) for k, v in cohorts.items()},
           "steering": {}, "loop3": {}}
    stock = all_conds["stock2_gen"]
    out["steering"]["stock"] = {k: mean(cohort_stats({"s": stock}, v, "s"))
                                for k, v in cohorts.items()}
    for name in ["steer_b035_gen", "steer_b050_gen", "rand035_s20261211_gen",
                 "rand035_s20261212_gen", "rand050_s20261213_gen"] + \
            [n for n in all_conds if n.startswith("klmatch") or
             n.startswith("signrand")]:
        if name not in all_conds:
            continue
        out["steering"][name] = {
            k: mean(cohort_stats(all_conds, v, name))
            for k, v in cohorts.items()}
    # paired CIs: steer b0.35 vs pooled random controls
    def paired_vs(cond_a, cond_b, cohort):
        a = cond_by_index(all_conds[cond_a])
        b = cond_by_index(all_conds[cond_b])
        d = [1.0 * a[i]["contains"] - 1.0 * b[i]["contains"] for i in cohort]
        return {"diff": mean(d), "ci95": boot_ci(d, seed=7919), "n": len(d)}

    rand_names = [n for n in all_conds if n.startswith("rand035")
                  or n.startswith("klmatch") or n.startswith("signrand")]
    if rand_names:
        # average the controls per prompt (pooled control), then pair
        ctrl = {}
        for i in cohorts["all100"]:
            vals = [1.0 if cond_by_index(all_conds[n])[i]["contains"] else 0.0
                    for n in rand_names]
            ctrl[i] = mean(vals)
        for name in ["steer_b035_gen", "steer_b050_gen"]:
            a = cond_by_index(all_conds[name])
            for cname, coh_idx in (("mathlogic", cohorts["mathlogic"]),
                                   ("all100", cohorts["all100"]),
                                   ("word_problems", cohorts["word_problems"])):
                d = [1.0 * a[i]["contains"] - ctrl[i] for i in coh_idx]
                out["steering"].setdefault("paired_vs_pooled_random", {})[
                    f"{name}__{cname}"] = {"diff": mean(d),
                                           "ci95": boot_ci(d, seed=7919),
                                           "n": len(d),
                                           "controls_pooled": len(rand_names)}
    out["steering"]["first_token_ml"] = {}
    for k, rows in hres.get("first_token_ml", {}).items():
        out["steering"]["first_token_ml"][k] = {
            "top1": mean([1.0 if r["top1_correct"] else 0.0 for r in rows]),
            "mean_cp": mean([r["correct_prob"] for r in rows]),
            "n": len(rows)}
    # loop 3
    l3 = hres.get("loop3_conditions", {})
    cohort_l3 = cohorts["all100"]
    for name in ["stock3_gen", "disco_rel10_loop3_gen", "disco_rel15_loop3_gen",
                 "randentry_rel10_loop3_gen", "discoL1_rel10_loop3_gen"]:
        if name in l3:
            out["loop3"][name] = {
                k: mean(cohort_stats(l3, v, name)) for k, v in cohorts.items()}
    out["loop3"]["stock2"] = out["steering"]["stock"]
    if "disco_rel10_loop3_gen" in l3 and "randentry_rel10_loop3_gen" in l3:
        a = cond_by_index(l3["disco_rel10_loop3_gen"])
        b = cond_by_index(l3["randentry_rel10_loop3_gen"])
        for cname, coh_idx in (("all100", cohorts["all100"]),
                               ("mathlogic", cohorts["mathlogic"])):
            d = [1.0 * a[i]["contains"] - 1.0 * b[i]["contains"]
                 for i in coh_idx]
            out["loop3"].setdefault("paired_vs_random_entry", {})[
                f"disco_rel10__{cname}"] = {
                "diff": mean(d), "ci95": boot_ci(d, seed=6151), "n": len(d)}
    out["loop3"]["first_token"] = {}
    for k, rows in hres.get("loop3_first_token", {}).items():
        out["loop3"]["first_token"][k] = {
            "top1": mean([1.0 if r["top1_correct"] else 0.0 for r in rows]),
            "mean_cp": mean([r["correct_prob"] for r in rows]),
            "n": len(rows)}
    diag = hres.get("loop3_diagnosis_heldout", {})
    out["loop3"]["diagnosis_heldout"] = diag.get("aggregate", {})
    # steercheck (KL matching)
    out["steercheck"] = {
        "kl_steer": sck.get("kl_steer"),
        "selection": sck.get("selection"),
        "candidates": sck.get("candidates"),
        "heldout_contains": sck.get("heldout_contains"),
        "sign_randomized": sck.get("heldout_contains", {}).get(
            "signrand_b035_gen")}
    return out


# ------------------------------------------------------------- D3 helpers
def d3_block(lm):
    rows = lm["rows"]
    drafted = sum(r["drafted"] for r in rows)
    accepted = sum(r["accepted"] for r in rows)
    per_prompt_acc = [r["accepted"] / r["drafted"] if r["drafted"] else 0.0
                      for r in rows]
    per_prompt_gain = [r["baseline_s"] - r["spec_s"] for r in rows]
    base_tot = sum(r["baseline_s"] for r in rows)
    spec_tot = sum(r["spec_s"] for r in rows)
    out = {"K": lm["K"], "max_new": lm["max_new"], "n_prompts": len(rows),
           "acceptance_rate": accepted / drafted if drafted else None,
           "acceptance_ci95": boot_ci(per_prompt_acc, seed=3131),
           "mean_accepted_per_round": mean(
               [r["accepted"] / max(r["rounds"], 1) for r in rows]),
           "exact_match_rate": mean([1.0 if r["exact_match"] else 0.0
                                     for r in rows]),
           "exact_match_ci95": boot_ci(
               [1.0 if r["exact_match"] else 0.0 for r in rows], seed=3131),
           "total_baseline_s": base_tot, "total_spec_s": spec_tot,
           "aggregate_speedup": base_tot / spec_tot if spec_tot else None,
           "mean_baseline_s": mean([r["baseline_s"] for r in rows]),
           "mean_spec_s": mean([r["spec_s"] for r in rows]),
           "per_prompt_time_gain_s": mean(per_prompt_gain),
           "per_prompt_time_gain_ci95": boot_ci(per_prompt_gain, seed=3131),
           "single_forward_timing": lm["single_forward_timing"],
           "draft_tokens_total": drafted, "accepted_total": accepted,
           "verify_forwards_total": sum(r["verify_forwards"] for r in rows),
           "draft_forwards_total": sum(r["draft_forwards"] for r in rows),
           "conditions": "greedy, K=4 draft from Loop-1 boundary readout, "
                         "2-loop verifier, batch 1, BF16, L4, sdpa, "
                         "use_cache=False full re-forward; first 3 prompts "
                         "warmup untimed; no KV cache"}
    return out


# ---------------------------------------------------------------- figures
NAVY = "#0B1220"
INK = "#E8EDF6"
MUTED = "#8A94A6"
GRID = "#1E2A3E"
AMBER = "#E9A13B"
TEAL = "#3FB6A8"
BLUE = "#5B8DEF"
VIOLET = "#A78BFA"
RED = "#E4675E"


def svg_header(w, h, title, sub):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}" font-family="Inter,Helvetica,Arial,sans-serif">',
            f'<rect width="{w}" height="{h}" fill="{NAVY}"/>',
            f'<text x="48" y="52" fill="{INK}" font-size="22" '
            f'font-weight="600">{title}</text>',
            f'<text x="48" y="78" fill="{MUTED}" font-size="13">{sub}</text>']


def svg_footer(w, h, caveat):
    return [f'<text x="48" y="{h-46}" fill="{MUTED}" font-size="11">{caveat}</text>',
            f'<text x="48" y="{h-26}" fill="{MUTED}" font-size="11" '
            f'opacity="0.7">exomoon-lab · loopscope · phase4 · v1.0</text>',
            "</svg>"]


def panel(x, y, w, h, xlab, ylab, xticks, yticks, xr, yr):
    o = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="none" '
         f'stroke="{GRID}" stroke-width="1"/>']
    for t in yticks:
        yy = y + h - (t - yr[0]) / (yr[1] - yr[0]) * h
        o.append(f'<line x1="{x}" y1="{yy:.1f}" x2="{x+w}" y2="{yy:.1f}" '
                 f'stroke="{GRID}" stroke-width="1" opacity="0.6"/>')
        o.append(f'<text x="{x-8}" y="{yy+4:.1f}" fill="{MUTED}" font-size="10" '
                 f'text-anchor="end">{t:g}</text>')
    for t in xticks:
        xx = x + (t - xr[0]) / (xr[1] - xr[0]) * w
        o.append(f'<line x1="{xx:.1f}" y1="{y}" x2="{xx:.1f}" y2="{y+h}" '
                 f'stroke="{GRID}" stroke-width="1" opacity="0.4"/>')
        o.append(f'<text x="{xx:.1f}" y="{y+h+16}" fill="{MUTED}" '
                 f'font-size="10" text-anchor="middle">{t:g}</text>')
    o.append(f'<text x="{x+w/2}" y="{y+h+34}" fill="{MUTED}" font-size="11" '
             f'text-anchor="middle">{xlab}</text>')
    o.append(f'<text x="{x-44}" y="{y+h/2}" fill="{MUTED}" font-size="11" '
             f'text-anchor="middle" transform="rotate(-90 {x-44} {y+h/2})">'
             f'{ylab}</text>')
    return o


def line_pts(x, y, w, h, xs, ys, xr, yr):
    pts = []
    for a, b in zip(xs, ys):
        if b is None:
            pts.append(None)
            continue
        px = x + (a - xr[0]) / (xr[1] - xr[0]) * w
        py = y + h - (b - yr[0]) / (yr[1] - yr[0]) * h
        pts.append((px, py))
    path = []
    for p in pts:
        if p is None:
            path.append("M")
        elif path and path[-1] == "L":
            path.append(f"L{p[0]:.1f},{p[1]:.1f}")
        else:
            path.append(f"M{p[0]:.1f},{p[1]:.1f}")
            path.append("L")
    d = " ".join(str(x) for x in path).replace("L M", "M").rstrip(" L")
    return d


def fig_decode(per_visit, path):
    W, H = 1180, 560
    x, y, w, h = 96, 110, 1010, 350
    xr, yr = (1, 44), (0, 0.6)
    o = svg_header(W, H, "Patchscope, LatentLens and tuned-lens readout per layer visit",
                   "Nanbeige4.3-3B · 22 physical layers × 2 loops · token-answer "
                   "recovery at each of the 44 visits")
    o += panel(x, y, w, h, "visit (1–22 = Loop 1, 23–44 = Loop 2)",
               "top-1 answer recovery", [1, 11, 22, 23, 33, 44],
               [0, 0.2, 0.4, 0.6], xr, yr)
    # loop boundary shading
    xb = x + (22.5 - xr[0]) / (xr[1] - xr[0]) * w
    o.append(f'<rect x="{xb:.1f}" y="{y}" width="{x+w-xb:.1f}" height="{h}" '
             f'fill="{AMBER}" opacity="0.05"/>')
    series = [("logit lens", "logit_top1", BLUE),
              ("tuned lens (test-40)", "tuned_top1_test40", TEAL),
              ("Patchscope", "patchscope_top1", AMBER),
              ("LatentLens (NN)", "latentlens_top1", VIOLET)]
    for i, (lab, key, col) in enumerate(series):
        xs = [r["visit"] for r in per_visit]
        ys = [r[key] for r in per_visit]
        d = line_pts(x, y, w, h, xs, ys, xr, yr)
        o.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2.2"/>')
        lx, ly = 760, 122 + i * 22
        o.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+18}" y2="{ly}" '
                 f'stroke="{col}" stroke-width="2.6"/>')
        o.append(f'<text x="{lx+26}" y="{ly+4}" fill="{INK}" font-size="11">'
                 f'{lab}</text>')
    o.append(f'<text x="{xb+10:.1f}" y="{y+18}" fill="{AMBER}" font-size="11">'
             f'Loop 2 →</text>')
    o += svg_footer(W, H, "n=48 prompts (16/category) for Patchscope/LatentLens; "
                          "tuned lens on held-out 40; random-state Patchscope "
                          "floor 0.00 top-1.")
    open(path, "w").write("\n".join(o))


def fig_heldout(steer, path):
    W, H = 1180, 520
    o = svg_header(W, H, "Held-out validation: layer-19 Loop-1 steering vs controls",
                   "n=100 unseen prompts · generation contains-rate · paired "
                   "prompt-bootstrap 95% CI")
    conditions = [
        ("stock", steer["stock"]["mathlogic"], MUTED),
        ("β=0.35 delta19", steer.get("steer_b035_gen", {}).get("mathlogic"), AMBER),
        ("β=0.50 delta19", steer.get("steer_b050_gen", {}).get("mathlogic"), AMBER),
    ]
    for name, val, col in conditions:
        pass
    x0, y0, bw, gap = 150, 110, 0, 0
    rows = [(lab, val) for lab, val, _ in conditions if val is not None]
    names = [n for n in steer if isinstance(steer[n], dict) and
             "mathlogic" in steer[n]]
    order = ["stock", "steer_b035_gen", "rand035_s20261211_gen",
             "rand035_s20261212_gen"]
    order += [n for n in names if n.startswith("klmatch")]
    order += [n for n in names if n.startswith("signrand")]
    order += [n for n in ["steer_b050_gen", "rand050_s20261213_gen"] if n in names]
    labels = {"stock": "stock 2-loop", "steer_b035_gen": "β=0.35 delta19",
              "steer_b050_gen": "β=0.50 delta19",
              "rand035_s20261211_gen": "random 0.35 (a)",
              "rand035_s20261212_gen": "random 0.35 (b)",
              "rand050_s20261213_gen": "random 0.50"}
    rows2 = []
    for n in order:
        if n not in steer or not isinstance(steer[n], dict) or "mathlogic" not in steer[n]:
            continue
        lab = labels.get(n, n.replace("_gen", "").replace("_", " "))
        rows2.append((lab, steer[n]["mathlogic"], n))
    barh = 26
    maxv = 1.0
    ch = 340
    for i, (lab, val, n) in enumerate(rows2):
        yy = 110 + i * (barh + 8)
        col = AMBER if n.startswith("steer") else (
            RED if n.startswith("rand") or n.startswith("signrand") or
            n.startswith("klmatch") else MUTED)
        wbar = val / maxv * 700
        o.append(f'<text x="140" y="{yy+18}" fill="{INK}" font-size="12" '
                 f'text-anchor="end">{lab}</text>')
        o.append(f'<rect x="150" y="{yy}" width="{wbar:.1f}" height="{barh}" '
                 f'fill="{col}" opacity="0.85"/>')
        o.append(f'<text x="{150+wbar+8:.1f}" y="{yy+18}" fill="{INK}" '
                 f'font-size="11">{val:.2f}</text>')
    # axis
    ay = 110 + len(rows2) * (barh + 8) + 26
    for t in (0, 0.25, 0.5, 0.75):
        xx = 150 + t * 700
        o.append(f'<line x1="{xx}" y1="{ay}" x2="{xx}" y2="{ay+6}" '
                 f'stroke="{MUTED}"/>')
        o.append(f'<text x="{xx}" y="{ay+20}" fill="{MUTED}" font-size="10" '
                 f'text-anchor="middle">{t:g}</text>')
    o.append(f'<text x="500" y="{ay+40}" fill="{MUTED}" font-size="11" '
             f'text-anchor="middle">generation contains-rate, held-out '
             f'arithmetic+logic (n=67)</text>')
    pv = steer.get("paired_vs_pooled_random", {})
    d = pv.get("steer_b035_gen__mathlogic")
    note = (f"paired diff vs pooled norm-matched random controls: "
            f"{d['diff']:+.2f} [95% CI {d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]"
            if d else "paired diff pending")
    o += svg_footer(W, H, note + " · direction fitted on the disjoint original "
                                 "calibration-60, evaluated once here.")
    open(path, "w").write("\n".join(o))


def fig_loopmax(d3, path):
    W, H = 1180, 500
    o = svg_header(W, H, "LoopMax-style self-speculation: acceptance and wall-clock",
                   "Loop-1 draft (K=4) verified by one 2-loop pass · greedy · "
                   "no KV cache · batch 1 · L4")
    x, y, w, h = 100, 110, 460, 300
    o += panel(x, y, w, h, "tokens generated", "wall-clock (s)",
               [0, 3, 6, 9, 12], [0, 0.5, 1.0, 1.5], (0, 12), (0, 1.6))
    # baseline line from measured per-forward cost
    ft = d3["single_forward_timing"]
    per2 = ft["loops2"]["mean_s"]
    xs = [i for i in range(0, 13)]
    ys = [per2 * i for i in xs]
    d = line_pts(x, y, w, h, xs, ys, (0, 12), (0, 1.6))
    o.append(f'<path d="{d}" fill="none" stroke="{MUTED}" stroke-width="2" '
             f'stroke-dasharray="5 4"/>')
    # speculative: draft forwards at 1-loop + verify forwards at 2-loop
    acc = d3["acceptance_rate"] or 0
    K = d3["K"]
    per1 = ft["loops1"]["mean_s"]
    sx, sy = [], []
    for n in range(0, 13):
        rounds = math.ceil(n / (acc * K + 1)) if n else 0
        t = rounds * (K * per1 + per2)
        sx.append(n); sy.append(t)
    xs2 = sx + [12]
    ys2 = sy + [sy[-1]]
    d2 = line_pts(x, y, w, h, xs2, ys2, (0, 12), (0, 1.6))
    o.append(f'<path d="{d2}" fill="none" stroke="{TEAL}" stroke-width="2.4"/>')
    lx, ly = 620, 140
    o.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+20}" y2="{ly}" stroke="{MUTED}" '
             f'stroke-width="2" stroke-dasharray="5 4"/>')
    o.append(f'<text x="{lx+28}" y="{ly+4}" fill="{INK}" font-size="12">'
             f'baseline: 2-loop decode ({per2*1000:.0f} ms/forward)</text>')
    o.append(f'<line x1="{lx}" y1="{ly+26}" x2="{lx+20}" y2="{ly+26}" '
             f'stroke="{TEAL}" stroke-width="2.4"/>')
    o.append(f'<text x="{lx+28}" y="{ly+30}" fill="{INK}" font-size="12">'
             f'speculative model ({d3["aggregate_speedup"]:.2f}× measured)</text>')
    stats = [
        f"acceptance rate: {d3['acceptance_rate']*100:.1f}% "
        f"[{d3['acceptance_ci95'][0]*100:.1f}, {d3['acceptance_ci95'][1]*100:.1f}]",
        f"exact match vs baseline: {d3['exact_match_rate']*100:.1f}%",
        f"measured aggregate speedup: {d3['aggregate_speedup']:.3f}×",
        f"single forward: {ft['loops1']['mean_s']*1000:.1f} ms (1 loop) → "
        f"{ft['loops2']['mean_s']*1000:.1f} ms (2 loops)"]
    for i, s in enumerate(stats):
        o.append(f'<text x="{lx}" y="{ly+70+i*24}" fill="{INK}" font-size="12">'
                 f'{s}</text>')
    o += svg_footer(W, H, "No KV cache: the verifier re-forwards the full "
                          "prefix, so this understates production speedup; the "
                          "model line is arithmetic from measured forward costs.")
    open(path, "w").write("\n".join(o))


def fig_collapse(steer_d, path):
    W, H = 1180, 470
    o = svg_header(W, H, "Loop-3 collapse and the DiscoLoop partial cure (held-out)",
                   "stock Loop 2 vs stock Loop 3 vs DiscoLoop vs norm-matched "
                   "random entry addition")
    d = steer_d
    items = [("stock L2", d.get("stock2", {}).get("all100"), MUTED),
             ("stock L3", d.get("stock3_gen", {}).get("all100"), RED),
             ("DiscoLoop α=1.0", d.get("disco_rel10_loop3_gen", {}).get("all100"), AMBER),
             ("DiscoLoop α=1.5", d.get("disco_rel15_loop3_gen", {}).get("all100"), AMBER),
             ("random entry (matched)", d.get("randentry_rel10_loop3_gen", {}).get("all100"), BLUE),
             ("Disco α=1.0 from L1", d.get("discoL1_rel10_loop3_gen", {}).get("all100"), VIOLET)]
    items = [(a, b, c) for a, b, c in items if b is not None]
    barh, gap = 34, 12
    for i, (lab, val, col) in enumerate(items):
        yy = 110 + i * (barh + gap)
        wbar = val * 760
        o.append(f'<text x="190" y="{yy+22}" fill="{INK}" font-size="12" '
                 f'text-anchor="end">{lab}</text>')
        o.append(f'<rect x="200" y="{yy}" width="{wbar:.1f}" height="{barh}" '
                 f'fill="{col}" opacity="0.85"/>')
        o.append(f'<text x="{200+wbar+8:.1f}" y="{yy+22}" fill="{INK}" '
                 f'font-size="12">{val:.2f}</text>')
    ay = 110 + len(items) * (barh + gap) + 20
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        xx = 200 + t * 760
        o.append(f'<line x1="{xx}" y1="{ay}" x2="{xx}" y2="{ay+6}" stroke="{MUTED}"/>')
        o.append(f'<text x="{xx}" y="{ay+20}" fill="{MUTED}" font-size="10" '
                 f'text-anchor="middle">{t:g}</text>')
    o.append(f'<text x="580" y="{ay+40}" fill="{MUTED}" font-size="11" '
             f'text-anchor="middle">generation contains-rate, held-out n=100</text>')
    pv = d.get("paired_vs_random_entry", {}).get("disco_rel10__all100")
    note = (f"paired diff vs norm-matched random entry: {pv['diff']:+.2f} "
            f"[95% CI {pv['ci95'][0]:+.2f}, {pv['ci95'][1]:+.2f}]"
            if pv else "paired diff pending")
    o += svg_footer(W, H, note + " · DiscoLoop adds the lm_head expectation of "
                                 "the Loop-2 exit at matched norm.")
    open(path, "w").write("\n".join(o))


def main():
    raw = sys.argv[1] if len(sys.argv) > 1 else "reports/_raw_p4"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "reports"

    def rp(name):
        p = os.path.join(raw, name)
        return load(p) if os.path.exists(p) else None

    cap = rp("capture_p4.json")
    patch = rp("patchscope_p4.json")
    lat = rp("latentlens_p4.json")
    hres = rp("heldout_p4.json")
    sck = rp("steercheck_p4.json") or {}
    lm = rp("loopmax_p4.json")
    metrics = {"model": "Nanbeige/Nanbeige4.3-3B",
               "files_present": {k: v is not None for k, v in
                                 [("capture", cap), ("patchscope", patch),
                                  ("latentlens", lat), ("heldout", hres),
                                  ("steercheck", sck), ("loopmax", lm)]}}
    if cap and patch and lat:
        metrics["d1_decode"] = d1_block(cap, patch, lat)
    if hres:
        metrics["d2_heldout"] = d2_block(hres, sck)
    if lm:
        metrics["d3_loopmax"] = d3_block(lm)
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    if cap and patch and lat:
        fig_decode(metrics["d1_decode"]["per_visit"],
                   os.path.join(fig_dir, "fig1-decode-layers.svg"))
    if hres:
        fig_heldout(metrics["d2_heldout"]["steering"],
                    os.path.join(fig_dir, "fig2-heldout-steering.svg"))
        fig_collapse(metrics["d2_heldout"]["loop3"],
                     os.path.join(fig_dir, "fig3-loop3-collapse.svg"))
    if lm:
        fig_loopmax(metrics["d3_loopmax"],
                    os.path.join(fig_dir, "fig4-loopmax-speculation.svg"))
    with open(os.path.join(out_dir, "phase4-metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)
    print("wrote", os.path.join(out_dir, "phase4-metrics.json"))


if __name__ == "__main__":
    main()
