#!/usr/bin/env python3
"""LoopScope Phase-6 assembler: bootstrap CIs + white-background SVG figures.

Inputs (raw JSONs downloaded from the Colab VM):
  reports/phase6-raw/capture_p6.json   (logit lens, held100 + floor)
  reports/phase6-raw/jlens_p6.json     (per-iteration Jacobian lens + floor)
  reports/phase6-raw/patch_p6.json     (Patchscope, stratified 60 + floor)
  reports/phase6-raw/jfit_counts.json  (sketch probe accounting)
Optional: reports/phase6-raw/smoke_p6.json

Outputs:
  reports/phase6-metrics.json
  reports/figures/fig6-lens-curves.svg  (top-1 recovery vs visit, 3 lenses)
  reports/figures/fig6-paired-deltas.svg (paired deltas with 95% CIs)

Bootstrap: paired per-prompt resampling, 10,000 replicates, seed 777,
95% percentile CIs. Per-loop scores average the 22 visits of the loop
within each prompt first, then bootstrap over prompts.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = os.path.join(ROOT, "reports", "phase6-raw")
REP = os.path.join(ROOT, "reports")
FIG = os.path.join(REP, "figures")
NP = 22
NV = 44
SEED = 777
B = 10000


def load(name):
    with open(os.path.join(RAW, name)) as f:
        return json.load(f)


def boot_ci(vals, rng):
    """vals: (n,) per-prompt values. Returns (mean, lo, hi) 95% CI."""
    vals = np.asarray(vals, dtype=np.float64)
    n = len(vals)
    idx = rng.randint(0, n, size=(B, n))
    means = vals[idx].mean(axis=1)
    return float(vals.mean()), float(np.percentile(means, 2.5)), \
        float(np.percentile(means, 97.5))


def main():
    cap = load("capture_p6.json")
    jl = load("jlens_p6.json")
    pa = load("patch_p6.json")
    jf = load("jfit_counts.json")
    smoke = None
    sp = os.path.join(RAW, "smoke_p6.json")
    if os.path.exists(sp):
        with open(sp) as f:
            smoke = json.load(f)
    rng = np.random.RandomState(SEED)

    # ---- per-prompt x per-visit top1 matrices
    recs = sorted(cap["records"], key=lambda r: r["index"])
    logit = np.zeros((100, NV))
    for r in recs:
        for v in range(NV):
            logit[r["index"], v] = 1.0 if r["visits"][v]["top1_correct"] else 0.0
    jac = np.zeros((100, NV))
    for vs, cell in jl["per_visit"].items():
        v = int(vs) - 1
        for row in cell["rows"]:
            jac[row["index"], v] = 1.0 if row["top1_correct"] else 0.0
    subset = pa["subset60"]
    patch = np.full((len(subset), NV), np.nan)
    pos = {idx: i for i, idx in enumerate(subset)}
    for vs, cell in pa["per_visit"].items():
        v = int(vs) - 1
        for row in cell["rows"]:
            patch[pos[row["index"]], v] = 1.0 if row["top1_correct"] else 0.0
    logit60 = logit[subset]
    jac60 = jac[subset]

    def loop_mean(mat, loop):  # loop 1 -> visits 0:22, loop 2 -> 22:44
        a, b = (0, NP) if loop == 1 else (NP, NV)
        return mat[:, a:b].mean(axis=1)

    # ---- per-visit recovery with CIs
    def per_visit(mat):
        out = []
        for v in range(NV):
            m, lo, hi = boot_ci(mat[:, v], rng)
            out.append({"visit": v + 1, "layer": v % NP, "loop": v // NP + 1,
                        "top1_acc": m, "ci95": [lo, hi]})
        out2 = out
        return out2

    per_visit_data = {
        "logit_lens_n100": per_visit(logit),
        "jacobian_lens_n100": per_visit(jac),
        "patchscope_n60": per_visit(patch),
    }

    # ---- per-loop means with CIs
    def loop_stats(mat):
        res = {}
        for loop in (1, 2):
            m, lo, hi = boot_ci(loop_mean(mat, loop), rng)
            res[f"loop{loop}"] = {"mean": m, "ci95": [lo, hi]}
        d = loop_mean(mat, 2) - loop_mean(mat, 1)
        m, lo, hi = boot_ci(d, rng)
        res["loop2_minus_loop1"] = {"mean": m, "ci95": [lo, hi]}
        return res

    loops = {
        "logit_lens_n100": loop_stats(logit),
        "jacobian_lens_n100": loop_stats(jac),
        "logit_lens_n60": loop_stats(logit60),
        "jacobian_lens_n60": loop_stats(jac60),
        "patchscope_n60": loop_stats(patch),
    }

    # ---- paired deltas (per prompt, loop-mean differences)
    def paired(mat_a, mat_b, loop=None):
        if loop is None:
            d = mat_a.mean(axis=1) - mat_b.mean(axis=1)
            tag = "all_visits_mean"
        else:
            d = loop_mean(mat_a, loop) - loop_mean(mat_b, loop)
            tag = f"loop{loop}"
        m, lo, hi = boot_ci(d, rng)
        return {"comparison": tag, "diff": m, "ci95": [lo, hi]}

    deltas = {}
    for loop in (1, 2, None):
        key = "all" if loop is None else f"loop{loop}"
        deltas[f"jacobian_minus_logit_n100_{key}"] = paired(jac, logit, loop)
        deltas[f"jacobian_minus_logit_n60_{key}"] = paired(jac60, logit60, loop)
        deltas[f"patchscope_minus_logit_n60_{key}"] = paired(patch, logit60, loop)
        deltas[f"jacobian_minus_patchscope_n60_{key}"] = paired(jac60, patch, loop)

    # ---- floors
    jac_floor = jl.get("floor_per_visit", {})
    def floor_loop(loop):
        a, b = (1, NP + 1) if loop == 1 else (NP + 1, NV + 1)
        vals = [jac_floor[str(v)]["top1_acc"] for v in range(a, b)
                if str(v) in jac_floor]
        return float(np.mean(vals)) if vals else None
    patch_floor_acc = float(np.mean([r["top1_correct"]
                                     for r in pa.get("random_floor", [])])) \
        if pa.get("random_floor") else None
    floors = {
        "logit_lens": {"top1_acc": cap["logit_floor"]["top1_acc"],
                       "mean_correct_prob": cap["logit_floor"]["mean_correct_prob"],
                       "seed": cap["logit_floor"]["seed"]},
        "jacobian_lens": {"loop1_mean_top1_acc": floor_loop(1),
                          "loop2_mean_top1_acc": floor_loop(2),
                          "per_visit": jac_floor},
        "patchscope": {"top1_acc_n60": patch_floor_acc,
                       "seed": pa.get("random_floor_seed"),
                       "norm": pa.get("random_floor_norm")},
    }

    # ---- Jacobian degeneracy diagnostics (constant-token collapse check)
    from collections import Counter
    cids = [r["correct_token_id"] for r in recs]
    majority_id, majority_n = Counter(cids).most_common(1)[0]
    jac_diag = {}
    for v in (1, 11, 22, 44):
        rows = jl["per_visit"][str(v)]["rows"]
        jac_diag[f"visit{v}"] = {
            "distinct_top1": len(set(r["top1_id"] for r in rows)),
            "majority_top1_frac": float(np.mean(
                [r["top1_id"] == majority_id for r in rows])),
            "mean_correct_prob": jl["per_visit"][str(v)]["mean_correct_prob"],
            "mean_entropy": jl["per_visit"][str(v)]["mean_entropy"]}
    logit_cp = {v: float(np.mean([r["visits"][v - 1]["correct_prob"]
                                  for r in recs])) for v in (1, 11, 22, 44)}

    metrics = {
        "majority_token_baseline": {
            "token_id": majority_id, "freq_n100": majority_n,
            "note": ("top-1 accuracy of always predicting the most frequent "
                     "correct token; the Jacobian-lens argmax collapses to "
                     "this token at most visits (see jacobian_diagnostics)")},
        "jacobian_diagnostics": jac_diag,
        "logit_mean_correct_prob_by_visit": logit_cp,
        "model": "Nanbeige/Nanbeige4.3-3B",
        "model_note": ("Ouro-1.4B-Thinking not loadable under pinned "
                       "transformers==4.51.1 (modeling_ouro.py imports "
                       "transformers.masking_utils / modeling_layers / "
                       "check_model_inputs, absent in 4.51.1); Nanbeige "
                       "fallback per brief."),
        "n_layers": NP, "loops": 2, "visits": NV,
        "eval_set": "prompts_heldout.json (n=100; Patchscope stratified 60)",
        "calibration": "prompts.json cal-60 (disjoint from held-out)",
        "jacobian": {"probes_done": jf.get("probes_done"),
                     "prompts_done": jf.get("prompts_done"),
                     "K_per_prompt": jf.get("K"),
                     "meta": jl.get("meta", {})},
        "smoke": smoke,
        "per_visit": per_visit_data,
        "per_loop": loops,
        "paired_deltas": deltas,
        "floors_random_state": floors,
        "bootstrap": {"reps": B, "seed": SEED,
                      "method": "paired per-prompt percentile bootstrap"},
    }
    os.makedirs(FIG, exist_ok=True)
    with open(os.path.join(REP, "phase6-metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)
    print("wrote phase6-metrics.json")

    # ---- figure 1: recovery curves (white background)
    W, H = 980, 520
    ml, mr, mt, mb = 70, 20, 40, 60
    pw, ph = W - ml - mr, H - mt - mb
    x0, x1 = 1, NV
    def X(v):
        return ml + (v - x0) / (x1 - x0) * pw
    def Y(a):
        return mt + ph - a * ph
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
         f'style="background:#ffffff;font-family:sans-serif">']
    s.append(f'<text x="{W/2:.0f}" y="22" font-size="16" text-anchor="middle" '
             f'fill="#000">Answer-token top-1 recovery by visit '
             f'(held-out prompts)</text>')
    # loop bands
    s.append(f'<rect x="{X(1):.1f}" y="{mt}" width="{X(NP)-X(1):.1f}" '
             f'height="{ph}" fill="#f2f2f2"/>')
    s.append(f'<rect x="{X(NP+1):.1f}" y="{mt}" width="{X(NV)-X(NP+1):.1f}" '
             f'height="{ph}" fill="#ffffff"/>')
    s.append(f'<line x1="{X(NP+0.5):.1f}" y1="{mt}" x2="{X(NP+0.5):.1f}" '
             f'y2="{mt+ph}" stroke="#999" stroke-width="1"/>')
    s.append(f'<text x="{X(11):.1f}" y="{mt+ph+18}" font-size="12" '
             f'text-anchor="middle" fill="#000">Loop 1 (layers 0-21)</text>')
    s.append(f'<text x="{X(33):.1f}" y="{mt+ph+18}" font-size="12" '
             f'text-anchor="middle" fill="#000">Loop 2 (layers 0-21)</text>')
    for a in (0.0, 0.25, 0.5, 0.75, 1.0):
        s.append(f'<line x1="{ml}" y1="{Y(a):.1f}" x2="{ml+pw}" y2="{Y(a):.1f}" '
                 f'stroke="#ddd" stroke-width="1"/>')
        s.append(f'<text x="{ml-8}" y="{Y(a)+4:.1f}" font-size="11" '
                 f'text-anchor="end" fill="#000">{a:.2f}</text>')
    s.append(f'<text x="18" y="{mt+ph/2:.0f}" font-size="12" fill="#000" '
             f'transform="rotate(-90 18 {mt+ph/2:.0f})" text-anchor="middle">'
             f'top-1 answer recovery</text>')
    series = [
        ("logit_lens_n100", logit.mean(axis=0), "#1f77b4", "Logit lens (n=100)"),
        ("jacobian_lens_n100", jac.mean(axis=0), "#d62728",
         "Jacobian lens, per-iteration (n=100)"),
        ("patchscope_n60", patch.mean(axis=0), "#2ca02c",
         "Patchscope (n=60)"),
    ]
    for _k, vals, col, _lab in series:
        pts = " ".join(f"{X(v+1):.1f},{Y(float(vals[v])):.1f}" for v in range(NV))
        s.append(f'<polyline points="{pts}" fill="none" stroke="{col}" '
                 f'stroke-width="2"/>')
    lx = ml + 12
    for _k, _v, col, lab in series:
        s.append(f'<line x1="{lx}" y1="{mt+8}" x2="{lx+22}" y2="{mt+8}" '
                 f'stroke="{col}" stroke-width="3"/>')
        s.append(f'<text x="{lx+28}" y="{mt+12}" font-size="12" '
                 f'fill="#000">{lab}</text>')
        lx += 250
    s.append(f'<text x="{ml}" y="{mt+ph+42}" font-size="11" fill="#000">'
             f'Note: red (Jacobian) curve is degenerate - its argmax collapses '
             f'to one shared numeric first-token (45/100 prompts); see report. '
             f'Patchscope n=60, others n=100.</text>')
    s.append('</svg>')
    with open(os.path.join(FIG, "fig6-lens-curves.svg"), "w") as f:
        f.write("\n".join(s))
    print("wrote fig6-lens-curves.svg")

    # ---- figure 2: paired deltas forest (white background)
    rows = []
    for loop in (1, 2):
        rows.append((f"Loop{loop}: Jac - Logit (n=100)",
                     deltas[f"jacobian_minus_logit_n100_loop{loop}"]))
        rows.append((f"Loop{loop}: Patch - Logit (n=60)",
                     deltas[f"patchscope_minus_logit_n60_loop{loop}"]))
        rows.append((f"Loop{loop}: Jac - Patch (n=60)",
                     deltas[f"jacobian_minus_patchscope_n60_loop{loop}"]))
    for name, mat in (("Logit L2-L1 (n=100)", logit),
                      ("Jac L2-L1 (n=100)", jac),
                      ("Patch L2-L1 (n=60)", patch)):
        if "Patch" in name:
            d = loop_mean(mat, 2) - loop_mean(mat, 1)
        else:
            d = loop_mean(mat, 2) - loop_mean(mat, 1)
        m, lo, hi = boot_ci(d, rng)
        rows.append((name, {"diff": m, "ci95": [lo, hi]}))
    W2, H2 = 980, 60 + 34 * len(rows) + 60
    ml2, mr2 = 300, 40
    pw2 = W2 - ml2 - mr2
    lo_all = min(r[1]["ci95"][0] for r in rows)
    hi_all = max(r[1]["ci95"][1] for r in rows)
    pad = 0.05 * max(hi_all - lo_all, 0.1)
    xmin, xmax = lo_all - pad, hi_all + pad

    def X2(v):
        return ml2 + (v - xmin) / (xmax - xmin) * pw2
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W2}" height="{H2}" '
         f'style="background:#ffffff;font-family:sans-serif">']
    s.append(f'<text x="{W2/2:.0f}" y="24" font-size="16" text-anchor="middle" '
             f'fill="#000">Paired deltas in answer recovery '
             f'(95% bootstrap CI)</text>')
    top = 44
    s.append(f'<line x1="{X2(0):.1f}" y1="{top-8}" x2="{X2(0):.1f}" '
             f'y2="{top + 34*len(rows)}" stroke="#000" stroke-width="1"/>')
    for i, (lab, d) in enumerate(rows):
        y = top + 16 + i * 34
        m, (lo, hi) = d["diff"], d["ci95"]
        col = "#d62728" if "Jac -" in lab else ("#2ca02c" if "Patch -" in lab
                                                else "#1f77b4")
        s.append(f'<text x="{ml2-10}" y="{y}" font-size="12" '
                 f'text-anchor="end" fill="#000">{lab}</text>')
        s.append(f'<line x1="{X2(lo):.1f}" y1="{y-4}" x2="{X2(hi):.1f}" '
                 f'y2="{y-4}" stroke="{col}" stroke-width="2"/>')
        s.append(f'<line x1="{X2(lo):.1f}" y1="{y-9}" x2="{X2(lo):.1f}" '
                 f'y2="{y+1}" stroke="{col}" stroke-width="2"/>')
        s.append(f'<line x1="{X2(hi):.1f}" y1="{y-9}" x2="{X2(hi):.1f}" '
                 f'y2="{y+1}" stroke="{col}" stroke-width="2"/>')
        s.append(f'<circle cx="{X2(m):.1f}" cy="{y-4}" r="4" fill="{col}"/>')
        s.append(f'<text x="{X2(hi)+8:.1f}" y="{y}" font-size="11" '
                 f'fill="#000">{m:+.3f} [{lo:+.3f}, {hi:+.3f}]</text>')
    s.append(f'<text x="{X2(0):.1f}" y="{top + 34*len(rows) + 24}" '
             f'font-size="11" text-anchor="middle" fill="#000">0</text>')
    s.append('</svg>')
    with open(os.path.join(FIG, "fig6-paired-deltas.svg"), "w") as f:
        f.write("\n".join(s))
    print("wrote fig6-paired-deltas.svg")


if __name__ == "__main__":
    main()
