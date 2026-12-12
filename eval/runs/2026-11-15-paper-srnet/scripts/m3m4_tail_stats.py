"""Paper statistics for the SRNet runs of the last data block's second queue (2026-12-09/10), on logits.

- M4 count: m4-sh1v2-{s1000,s0500,b64}-s42, one shadow (cover) against two (stego) at a shadow size of
  0.10 / 0.05 / 64 B (../2026-11-09-paper-m0/RESULTS.md §10.6). Per run.
- M3 seeds: m3-sh{0,1}-p2000-s{42,43,44}; per run and paired sh1 - sh0 per seed (RESULTS.md §8.4).
Per run as srnet_stats.run_stats (AUC with the fixed bootstrap, P_E at the trained rule, P_E(min),
TPR at FPR <= 1e-2 / 1e-3, best epoch); paired as srnet_stats.paired. Scores: test_logits.json
(rescore_logits.py) when present. One default_rng(7) in a fixed order.

Usage: m3m4_tail_stats.py [--boot 1000] [--out ../results/srnet_m3m4_tail_stats.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from srnet_stats import RUNS, f, paired, run_stats  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results" / "srnet_m3m4_tail_stats.json"
M4 = ["m4-sh1v2-s1000-s42", "m4-sh1v2-s0500-s42", "m4-sh1v2-b64-s42"]
SEEDS = [42, 43, 44]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    rng = np.random.default_rng(7)
    m3 = [f"m3-sh{k}-p2000-s{s}" for s in SEEDS for k in (0, 1)]
    jobs = [j for j in M4 + m3 if (RUNS / j / "results.json").exists()]
    runs = {j: run_stats(j, rng, a.boot) for j in jobs}
    pairs = {f"s{s}": paired(f"m3-sh1-p2000-s{s}", f"m3-sh0-p2000-s{s}", rng, a.boot) for s in SEEDS
             if f"m3-sh1-p2000-s{s}" in runs and f"m3-sh0-p2000-s{s}" in runs}
    d = np.array([p["dauc"] for p in pairs.values()])
    seed_summary = {"dauc_mean": float(d.mean()), "dauc_sd": float(d.std(ddof=1)) if d.size > 1 else None, "n_seeds": int(d.size)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"boot": a.boot, "runs": runs, "m3_paired_sh1_vs_sh0": pairs,
                                 "m3_seed_summary": seed_summary}, indent=1) + "\n")
    print("\n| run | n | scores | AUC | P_E(0.5) | P_E(min) | TPR@1e-2 | TPR@1e-3 | best epoch |")
    print("|---|---|---|---|---|---|---|---|---|")
    for j in jobs:
        r = runs[j]
        print(f"| {j} | {r['n']:,} | {r['scores'].split('_')[1].split('.')[0]} | {f(r['auc'], r['auc_ci'])} | "
              f"{f(r['pe'], r['pe_ci'])} | {r['pe_min']:.3f} | {r['tpr_1e-2']:.3f} | {r['tpr_1e-3']:.3f} | {r['best_epoch']} |")
    print("\n| M3 seed | n | dAUC sh1 - sh0 | dP_E(0.5) | dTPR@1e-2 |\n|---|---|---|---|---|")
    for s, p in pairs.items():
        print(f"| {s} | {p['n']:,} | {f(p['dauc'], p['dauc_ci'], 4, True)} | {f(p['dpe'], p['dpe_ci'], 4, True)} | "
              f"{f(p['dtpr_1e-2'], p['dtpr_1e-2_ci'], 3, True)} |")
    print(f"\nseed mean dAUC {seed_summary['dauc_mean']:+.4f} sd {seed_summary['dauc_sd']}")
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
