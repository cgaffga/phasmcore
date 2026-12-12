"""Paper statistics for the M2 SRNet (exact side information against plain), from the per-image test scores.

Arms: m2-q<QF>-N (plain Phasm on the cover JPEG) and m2-q<QF>-X (the CLI on the PNG precover: exact
side information), on the M2 covers the release's writer made from the raw BOSSbase PGMs at QF75
and QF92 (campaign/sets/boss-m2). QF75: N and X at 0.20 / 0.10 / 0.05, X at 0.25 / 0.30 / 0.40;
QF92: N and X at 0.20, X at 0.25. Seed 42, 30 epochs, each run initialised from the M1 release
seed-42 checkpoint one payload step up (queue_srnet.py), QF92 from the QF75 0.30 checkpoint.

Per run: as srnet_stats.py (AUC with a 95 % bootstrap CI over test images, P_E at the trained rule,
P_E(min), TPR at FPR <= 1e-2 / 1e-3, best epoch), plus the validation P_E at epoch 0, at the best
epoch and at the last epoch (how far training moved from the initial checkpoint).
Paired (common test images, paired bootstrap, thresholds re-derived per replicate as in
srnet_stats.paired):
- X - N at the same payload (QF75 0.20 / 0.10 / 0.05, QF92 0.20);
- X at a higher payload - N at a lower one, on the same covers: X 0.25 - N 0.20 (the exact-SI
  maximum nzAC/4 against the plain maximum nzAC/5, both QFs), and at QF75 X 0.40 - N 0.20,
  X 0.20 - N 0.10, X 0.10 - N 0.05 (twice the payload).
Negative dAUC = X is harder to detect. Scores: test_logits.json (rescore_logits.py) when present,
else test_scores.json, per run. One default_rng(7) serves all runs in a fixed order (RUNS_ORDER,
then PAIRS), so the CIs repeat exactly for the same set of finished runs.

Usage: m2_srnet_stats.py [--boot 1000] [--out ../results/srnet_m2_stats.json]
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

OUT = Path(__file__).resolve().parent.parent / "results" / "srnet_m2_stats.json"
SEED = 42
RUNS_ORDER = [(75, "N", "p2000"), (75, "X", "p2000"), (75, "N", "p1000"), (75, "X", "p1000"),
              (75, "N", "p0500"), (75, "X", "p0500"), (75, "X", "p2500"), (75, "X", "p3000"),
              (75, "X", "p4000"), (92, "N", "p2000"), (92, "X", "p2000"), (92, "X", "p2500")]
PAIRS = [  # (QF, X code, N code)
    (75, "p2000", "p2000"), (75, "p1000", "p1000"), (75, "p0500", "p0500"), (92, "p2000", "p2000"),
    (75, "p2500", "p2000"), (92, "p2500", "p2000"),
    (75, "p4000", "p2000"), (75, "p2000", "p1000"), (75, "p1000", "p0500"),
]


def job(q: int, arm: str, code: str) -> str:
    return f"m2-q{q}-{arm}-{code}-s{SEED}"


def pay(code: str) -> str:
    return f"{int(code[1:]) / 10000:.2f}"


def val_curve(j: str) -> dict:
    h = json.loads((RUNS / j / "results.json").read_text())["history"]
    vp = [e["val_pe"] for e in h]
    return {"val_pe_ep0": vp[0], "val_pe_min": min(vp), "val_pe_last": vp[-1]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    rng = np.random.default_rng(7)
    have = [k for k in RUNS_ORDER if (RUNS / job(*k) / "results.json").exists()]
    runs = {job(*k): {**run_stats(job(*k), rng, a.boot), **val_curve(job(*k))} for k in have}
    pairs: dict[str, dict] = {}
    for q, cx, cn in PAIRS:
        jx, jn = job(q, "X", cx), job(q, "N", cn)
        if jx in runs and jn in runs:
            pairs[f"q{q}_X{cx}_vs_N{cn}"] = paired(jx, jn, rng, a.boot)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"boot": a.boot, "seed": SEED, "runs": runs, "paired": pairs}, indent=1) + "\n")

    print(f"\n### M2 SRNet, seed {SEED}\n\n| QF | payload | arm | n | AUC [95 % CI] | P_E(0.5) | P_E(min) "
          "| TPR@1e-2 | TPR@1e-3 | best epoch | val P_E ep 0 / best / last |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for q, arm, code in sorted(have, key=lambda k: (k[0], -int(k[2][1:]), k[1])):
        r = runs[job(q, arm, code)]
        print(f"| {q} | {pay(code)} | {arm} | {r['n']:,} | {f(r['auc'], r['auc_ci'])} | {r['pe']:.3f} | "
              f"{r['pe_min']:.3f} | {r['tpr_1e-2']:.3f} | {r['tpr_1e-3']:.3f} | {r['best_epoch']} | "
              f"{r['val_pe_ep0']:.3f} / {r['val_pe_min']:.3f} / {r['val_pe_last']:.3f} |")
    print("\n| QF | pair | n | dAUC | dP_E(0.5) | dTPR@1e-2 |\n|---|---|---|---|---|---|")
    for key, p in pairs.items():
        q, x, n = key.split("_", 2)[0][1:], key.split("_")[1][1:], key.split("_vs_")[1][1:]
        print(f"| {q} | X {pay(x)} − N {pay(n)} | {p['n']:,} | {f(p['dauc'], p['dauc_ci'], 4, True)} | "
              f"{f(p['dpe'], p['dpe_ci'], 4, True)} | {f(p['dtpr_1e-2'], p['dtpr_1e-2_ci'], 3, True)} |")
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
