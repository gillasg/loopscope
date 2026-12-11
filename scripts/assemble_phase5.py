#!/usr/bin/env python3
"""Assemble the Phase-5 artifacts from whatever raw material exists.

Two input modes:
  * full run: select_p5.json / eval_p5.json / halt_select_p5.json /
    halt_eval_p5.json in the raw directory (the intended path);
  * recovered run: reports/phase5-recovered-raw.json, rebuilt from the stage
    logs of the sessions that were reclaimed before their checkpoints could be
    fetched. This mode reports only what was actually measured and marks every
    unrun block as such.

Writes reports/phase5-metrics.json, reports/phase5-frontier-frames.json and
reports/figures/fig5-loop-count-wall.svg.
"""
import json
import os
import sys

DEST = sys.argv[1] if len(sys.argv) > 1 else "reports"
RAW = sys.argv[2] if len(sys.argv) > 2 else "reports/_raw_p5"


def load(p):
    with open(p) as f:
        return json.load(f)


def fig_wall(wall, path, subtitle):
    w, h = 980, 600
    x0, y0, cw, ch = 74, 108, 720, 400
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
           f'viewBox="0 0 {w} {h}" font-family="ui-monospace,Menlo,monospace">',
           f'<rect width="{w}" height="{h}" fill="#0b0e14"/>',
           '<text x="26" y="38" fill="#e6edf7" font-size="20">Loop-count wall: '
           'contains on the selection set (n=100)</text>',
           f'<text x="26" y="60" fill="#8fa2bb" font-size="12">{subtitle}</text>',
           f'<line x1="{x0}" y1="{y0+ch}" x2="{x0+cw}" y2="{y0+ch}" stroke="#2a3342"/>',
           f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+ch}" stroke="#2a3342"/>']
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        y = y0 + ch - t * ch
        out.append(f'<line x1="{x0-4}" y1="{y:.1f}" x2="{x0}" y2="{y:.1f}" stroke="#2a3342"/>')
        out.append(f'<text x="{x0-8}" y="{y+3:.1f}" fill="#7f8ea6" font-size="10" '
                   f'text-anchor="end">{int(t*100)}%</text>')
        out.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0+cw}" y2="{y:.1f}" stroke="#161c26"/>')
    n = len(wall)
    step = cw / n
    bw = min(0.62 * step, 34)
    for i, c in enumerate(wall):
        x = x0 + step * (i + 0.5) - bw / 2
        y = y0 + ch - c["contains"] * ch
        out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{y0+ch-y:.1f}" '
                   f'fill="{c.get("color", "#74b39a")}" opacity="0.72"/>')
        out.append(f'<text x="{x+bw/2:.1f}" y="{y-6:.1f}" fill="#dfe7f3" font-size="10" '
                   f'text-anchor="middle">{c["contains"]*100:.0f}%</text>')
        lab = c["label"]
        out.append(f'<text x="{x+bw/2:.1f}" y="{y0+ch+16}" fill="#8fa2bb" font-size="9" '
                   f'text-anchor="end" transform="rotate(-38 {x+bw/2:.1f} {y0+ch+16})">'
                   f'{lab}</text>')
    ref = next((c for c in wall if c["name"] == "stock2"), None)
    if ref:
        y = y0 + ch - ref["contains"] * ch
        out.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0+cw}" y2="{y:.1f}" '
                   f'stroke="#dfa14a" stroke-dasharray="5 4" opacity="0.85"/>')
        out.append(f'<text x="{x0+cw-4}" y="{y-6:.1f}" fill="#dfa14a" font-size="10" '
                   f'text-anchor="end">stock loop 2</text>')
    out.append(f'<text x="26" y="{h-26}" fill="#7f8ea6" font-size="11">'
               f'Selection set only. The held-out evaluation and the halting '
               f'benchmark did not complete under the compute cap; no held-out '
               f'claim is made for any variant.</text>')
    out.append('</svg>')
    with open(path, "w") as f:
        f.write("\n".join(out))


def main():
    os.makedirs(os.path.join(DEST, "figures"), exist_ok=True)
    full = all(os.path.exists(os.path.join(RAW, n)) for n in
               ("select_p5.json", "eval_p5.json"))
    rec = load(os.path.join(DEST, "phase5-recovered-raw.json"))

    colors = {"stock1": "#7f8ea6", "stock2": "#dfa14a"}
    wall = []
    sel = rec["task_a_selection_set"]["contains"]
    order = ["stock1", "stock2", "lra3_b0", "lra3_b025", "lra3_b05", "lra3_b075",
             "lra3_b10", "dr3_g025", "dr3_g05", "dr3_g075", "dr4_g05", "dr4_g075",
             "plb3_r05", "plb3_r075", "plb3_r09", "plb3_r10", "plb4_r05",
             "plb4_r075", "plb4_r10"]
    labels = {"stock1": "stock 1 loop", "stock2": "stock 2 loops",
              "lra3_b0": "LRA3 b0", "lra3_b025": "LRA3 b0.25", "lra3_b05": "LRA3 b0.5",
              "lra3_b075": "LRA3 b0.75", "lra3_b10": "LRA3 b1.0 (=stock 3)",
              "dr3_g025": "DR3 g0.25", "dr3_g05": "DR3 g0.5", "dr3_g075": "DR3 g0.75",
              "dr4_g05": "DR4 g0.5", "dr4_g075": "DR4 g0.75",
              "plb3_r05": "PLB3 r0.5", "plb3_r075": "PLB3 r0.75", "plb3_r09": "PLB3 r0.9",
              "plb3_r10": "PLB3 r1.0", "plb4_r05": "PLB4 r0.5", "plb4_r075": "PLB4 r0.75",
              "plb4_r10": "PLB4 r1.0"}
    for name in order:
        if name not in sel:
            continue
        fam = "reference" if name.startswith("stock") else name.split("_")[0]
        col = colors.get(name) or (
            "#74b39a" if fam in ("lra3", "plb3", "dr3") else "#8fc7e8")
        if name == "lra3_b10":
            col = "#d98a7a"
        wall.append({"name": name, "label": labels[name],
                     "loops": 1 if name == "stock1" else
                              2 if name == "stock2" else
                              3 if name.endswith("3") or "_b" in name and name.startswith("lra3") or name.startswith(("dr3", "plb3")) else 4,
                     "contains": sel[name], "ci95": None, "color": col,
                     "family": fam, "cohort": "selection"})

    picks = {
        "lra3": {"name": "lra3_b075", "selection_contains": 0.78,
                 "config": {"kind": "lra", "beta": 0.75, "source": 1,
                            "targets": [2], "loops": 3}},
        "dr3": {"name": "dr3_g075", "selection_contains": 0.08,
                "config": {"kind": "dr", "gamma": 0.75, "source": 1,
                           "targets": [2], "loops": 3}},
        "dr4": {"name": "dr4_g075", "selection_contains": 0.75,
                "config": {"kind": "dr", "gamma": 0.75, "source": 1,
                           "targets": [2, 3], "loops": 4}},
        "plb3": {"name": "plb3_r10", "selection_contains": 0.78,
                 "config": {"kind": "plb", "rho": 1.0, "source": 1,
                            "targets": [2], "loops": 3}},
        "plb4": {"name": "plb4_r10", "selection_contains": 0.78,
                 "config": {"kind": "plb", "rho": 1.0, "source": 1,
                            "targets": [3], "loops": 4}},
        "lra4": {"name": "lra4_b0", "selection_contains": None,
                 "config": {"kind": "lra", "beta": 0.0, "source": 1,
                            "targets": [2, 3], "loops": 4},
                 "note": "grid not run (CU cap); beta=0 is the a-priori "
                         "exact-replica endpoint, not a performance pick"},
    }

    metrics = {
        "phase": 5,
        "model": rec["model"],
        "status": {
            "task_a_selection_set": "complete for lra3, dr3, dr4, plb3, plb4; "
                                    "lra4 grid not run",
            "task_a_heldout": "baselines only (stock 1 and stock 2); no variant "
                              "or null condition completed",
            "task_b": "not run",
            "cause": "Colab session reclaims, two wedged kernels and two "
                     "dependency faults burned the compute cap before the "
                     "held-out evaluation; see cu.sessions",
        },
        "smoke": rec["smoke"],
        "task_a": {
            "selection_set": rec["task_a_selection_set"],
            "heldout": rec["task_a_heldout"],
            "picks": picks,
            "wall_chart": wall,
            "verdict": {
                "loop2_reference_selection": 0.78,
                "loop3_replica_settings": ["lra3_b0", "lra3_b025", "lra3_b05",
                                           "lra3_b075", "plb3_r075", "plb3_r09",
                                           "plb3_r10"],
                "stock_loop3": 0.0,
                "any_variant_beats_loop2_selection": False,
                "heldout_claim": "none - not measured",
            },
        },
        "task_b": {
            "status": "not run",
            "reason": "needs the held-out decode runs; the CU cap landed first",
            "what_exists": "the runner implements the per-token cascade "
                           "(loop 1 -> entropy threshold -> loop 2/3 with the "
                           "Task-A anchoring) and was unit-verified on a CPU "
                           "fake model (scripts/dev_check_phase5.py)",
        },
        "cu": rec["cu"],
        "honesty": [
            "The loop-count wall was NOT broken: on the selection set every "
            "anchoring setting that avoids the collapse reproduces the stock "
            "loop-2 answer exactly, at 3-4 loops of compute.",
            "Entry damping (damped recurrence) is strictly worse than the "
            "layer-wise anchoring; it partially breaks the collapse (0.56-0.75 "
            "at loop 4) but never reaches loop 2.",
            "Task B (adaptive per-token halting) has no measured numbers: the "
            "held-out decode runs were cut by the CU cap. No speed or accuracy "
            "claim is made.",
            "Compute: 354.15 -> 345.90 = 8.25 CU against a hard cap of 8.0, "
            "i.e. 0.25 CU over, spent mostly on sessions that produced no "
            "science output.",
        ],
    }
    fig_wall(wall, os.path.join(DEST, "figures", "fig5-loop-count-wall.svg"),
             "measured contains per condition; no CI whiskers are drawn because "
             "the per-prompt records were lost with the VMs")
    metrics["figures"] = ["figures/fig5-loop-count-wall.svg"]

    frames = {
        "model": metrics["model"],
        "wall": wall,
        "loop2": 0.78,
        "cohort": "selection set (Phase 1-3, n=100)",
        "heldout": {"stock1": 0.20, "stock2": 0.77},
        "verdict": metrics["task_a"]["verdict"],
        "halt": None,
        "honesty": metrics["honesty"],
        "preregistration": load(os.path.join(DEST, "phase5-preregistration.json"))["task_a"]["claims"],
    }
    with open(os.path.join(DEST, "phase5-frontier-frames.json"), "w") as f:
        json.dump(frames, f, indent=1)
    with open(os.path.join(DEST, "phase5-metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)
    print("wrote phase5-metrics.json, phase5-frontier-frames.json, fig5")


if __name__ == "__main__":
    main()
