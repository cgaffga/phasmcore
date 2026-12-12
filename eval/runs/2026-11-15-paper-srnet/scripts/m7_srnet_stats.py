"""Paper statistics for the matched SRNet design ablations (plan M7), from the per-image test scores.

Arms at 0.20 (frame bits per nzAC), each the release with one design element changed (ablation
build, ../2026-11-09-paper-m0/README.md "Ablation build"):
- m7-rclamp: costs on the rounded and clamped 8-bit pixels (what the reference J-UNIWARD code reads);
- m7-round: costs on the rounded, unclamped pixels;
- m7-nomix: one code width per layer (no mixed widths);
- m7-nopair: unkeyed bit-plane pairs (s = 0).
Seed 42, 30 epochs, each initialised from the release's 0.30 checkpoint (phasm-p3000-s42) like the
release's own 0.20 run (phasm-p2000-s42), on the same split, so all five runs share their test
images (4,795 pairs).

Per run: as srnet_stats.py (AUC with a 95 % bootstrap CI over test images, P_E at the trained rule,
P_E(min), TPR at FPR <= 1e-2 / 1e-3, best epoch). Paired: arm - release (dAUC, dP_E(0.5),
dTPR@1e-2; paired bootstrap on the common images, as srnet_stats.paired). Positive dAUC = the
ablated arm is easier to detect.
Scores: test_logits.json (rescore_logits.py) for every run since 2026-12-10 (the M7 runs were
rescored in the GPU tail); before that the M7 runs had only the stored probabilities, whose ties
at 1.0 made the TPR at low FPR a lower bound. The AUC and P_E(0.5) are the same from either.
One default_rng(7) serves all runs in a fixed order, so the CIs repeat exactly.

Usage: m7_srnet_stats.py [--boot 1000] [--out ../results/srnet_m7_stats.json]
Prints markdown tables.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from srnet_stats import RUNS, f, paired, run_stats  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results" / "srnet_m7_stats.json"
REF = "phasm-p2000-s42"
ARMS = ["m7-rclamp-p2000-s42", "m7-round-p2000-s42", "m7-nomix-p2000-s42", "m7-nopair-p2000-s42"]
LABEL = {REF: "release", "m7-rclamp-p2000-s42": "rclamp", "m7-round-p2000-s42": "round",
         "m7-nomix-p2000-s42": "nomix", "m7-nopair-p2000-s42": "nopair"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    rng = np.random.default_rng(7)
    jobs = [j for j in [REF] + ARMS if (RUNS / j / "results.json").exists()]
    runs = {j: run_stats(j, rng, a.boot) for j in jobs}
    pairs = {j: paired(j, REF, rng, a.boot) for j in jobs if j != REF}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"boot": a.boot, "reference": REF, "runs": runs, "paired_vs_release": pairs},
                                indent=1) + "\n")

    print("\n### M7 matched SRNet at 0.20, seed 42\n\n| arm | n | scores | AUC | P_E(0.5) | P_E(min) "
          "| TPR@1e-2 | best epoch |")
    print("|---|---|---|---|---|---|---|---|")
    for j in jobs:
        r = runs[j]
        print(f"| {LABEL[j]} | {r['n']:,} | {r['scores'].split('_')[1].split('.')[0]} | {f(r['auc'], r['auc_ci'])} | "
              f"{f(r['pe'], r['pe_ci'])} | {r['pe_min']:.3f} | {r['tpr_1e-2']:.3f} | {r['best_epoch']} |")
    print("\n| arm - release | n | dAUC | dP_E(0.5) | dTPR@1e-2 |\n|---|---|---|---|---|")
    for j, p in pairs.items():
        print(f"| {LABEL[j]} | {p['n']:,} | {f(p['dauc'], p['dauc_ci'], 4, True)} | "
              f"{f(p['dpe'], p['dpe_ci'], 4, True)} | {f(p['dtpr_1e-2'], p['dtpr_1e-2_ci'], 3, True)} |")
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
