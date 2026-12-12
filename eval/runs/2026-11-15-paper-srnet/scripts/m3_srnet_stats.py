"""Paper statistics for the matched SRNet shadow check (plan M3), from the per-image test scores.

Arms: m3-sh0 (no shadow), m3-sh1 (one shadow message), m3-sh3 (three), all embedded on the same
M3 covers at a payload, so the three runs at one payload share their test images (pairs 4,693 at
0.20, 4,275 at 0.10, 4,277 at 0.05). sh3 has no 0.05 run (it does not fit enough covers there).
Seed 42, 30 epochs, each run initialised from the M1 release checkpoint one payload step up
(queue_srnet.py).

Per run: as srnet_stats.py (AUC with a 95 % bootstrap CI over test images, P_E at the trained rule,
P_E(min), TPR at FPR <= 1e-2 / 1e-3, best epoch). Paired per payload: sh1 - sh0, sh3 - sh0 and
sh3 - sh1 (dAUC, dP_E(0.5), dTPR@1e-2; paired bootstrap on the common images, thresholds re-derived
per replicate as in srnet_stats.paired). Positive dAUC = the shadow arm is easier to detect.
Scores: test_logits.json (rescore_logits.py) when present, else test_scores.json, per run.
One default_rng(7) serves all runs in a fixed order (runs by payload then arm, then the pairs), so
the CIs repeat exactly for the same set of finished runs.

Usage: m3_srnet_stats.py [--boot 1000] [--out ../results/srnet_m3_stats.json]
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

OUT = Path(__file__).resolve().parent.parent / "results" / "srnet_m3_stats.json"
ARMS = ["m3-sh0", "m3-sh1", "m3-sh3"]
LABEL = {"m3-sh0": "no shadow", "m3-sh1": "1 shadow", "m3-sh3": "3 shadows"}
CODES = ["p2000", "p1000", "p0500"]
PAIRS = [("m3-sh1", "m3-sh0"), ("m3-sh3", "m3-sh0"), ("m3-sh3", "m3-sh1")]
SEED = 42


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    rng = np.random.default_rng(7)
    jobs = {(arm, code): f"{arm}-{code}-s{SEED}" for code in CODES for arm in ARMS
            if (RUNS / f"{arm}-{code}-s{SEED}" / "results.json").exists()}
    runs = {j: run_stats(j, rng, a.boot) for j in jobs.values()}
    pairs: dict[str, dict] = {}
    for code in CODES:
        for x, ref in PAIRS:
            if (x, code) in jobs and (ref, code) in jobs:
                pairs.setdefault(code, {})[f"{x}_vs_{ref}"] = paired(jobs[(x, code)], jobs[(ref, code)], rng, a.boot)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"boot": a.boot, "seed": SEED, "runs": runs, "paired": pairs}, indent=1) + "\n")

    print(f"\n### M3 matched SRNet, seed {SEED}\n\n| payload | arm | n | scores | AUC | P_E(0.5) | P_E(min) "
          "| TPR@1e-2 | TPR@1e-3 | best epoch |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for code in CODES:
        for arm in ARMS:
            if (arm, code) not in jobs:
                continue
            r = runs[jobs[(arm, code)]]
            print(f"| {int(code[1:]) / 10000:.2f} | {LABEL[arm]} | {r['n']:,} | {r['scores'].split('_')[1].split('.')[0]} | "
                  f"{f(r['auc'], r['auc_ci'])} | {f(r['pe'], r['pe_ci'])} | {r['pe_min']:.3f} | {r['tpr_1e-2']:.3f} | "
                  f"{r['tpr_1e-3']:.3f} | {r['best_epoch']} |")
    print("\n| payload | pair | n | dAUC | dP_E(0.5) | dTPR@1e-2 |\n|---|---|---|---|---|---|")
    for code in CODES:
        for key, p in pairs.get(code, {}).items():
            x, ref = key.split("_vs_")
            print(f"| {int(code[1:]) / 10000:.2f} | {LABEL[x]} - {LABEL[ref]} | {p['n']:,} | "
                  f"{f(p['dauc'], p['dauc_ci'], 4, True)} | {f(p['dpe'], p['dpe_ci'], 4, True)} | "
                  f"{f(p['dtpr_1e-2'], p['dtpr_1e-2_ci'], 3, True)} |")
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
