"""Paper statistics for the JIN-SRNet runs, computed the same way as srnet_stats.py for the SRNet block.

It uses srnet_stats.py's functions on campaign/jin/runs (logit scores, test_logits.json).

Per finished run (results.json present):
- AUC with a 95 % bootstrap CI over the test images;
- P_E at logit 0 (the trained rule), with its CI;
- P_E(min);
- TPR at FPR <= 1e-2 and <= 1e-3;
- the best epoch.

Paired, per payload: juni-pub minus the release on their common test images (paired bootstrap).
The pairs are the direct runs <arm>-<code>-s42 and, at 0.05, the chain pair
<arm>-p0500-from-p1000-s42 (README §6.2). The 0.05 J-UNIWARD runs from the JIN weights
(seeds 42 and 43) never finished, so they have no results.json and are skipped.
The QF95 pair (campaign/jin-qf95/runs, 0.20, README §6.1) draws from its own bootstrap stream
(seed 2095), so adding it leaves every QF75 number unchanged (QF75: seed 2026, as before). Its JSON
keys carry a "qf95/" prefix.

The shadow count runs (run_jin_m4_count.sh, 2026-12-10; claims VI-M4-16 / -17): JIN-SRNet trained on
the primary alone (sh0 = the release at 0.10) against the primary plus one shadow (sh1) at 0.10 and at
64 B, from the release's 0.10 detector. Stored under runs.<job> (m4-sh0v1-p1000-{s1000,b64}-s42) with
the same fields (AUC [CI], P_E, P_E(min), TPR@1e-2 / 1e-3 on logits), plus test / shadow / init. Each
count run draws from its own bootstrap stream (COUNT_SEEDS), so neither a missing count run nor the
other one moves any number, and the QF75 / QF95 numbers above are unchanged. A count run without
results.json + test_logits.json (still training) is skipped and listed under "pending".

Usage: jin_stats.py [--boot 1000] [--out ../results/jin_stats.json]
It prints markdown tables. Run it again as more runs finish.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "srnet_stats", HERE.parents[1] / "2026-11-15-paper-srnet" / "scripts" / "srnet_stats.py")
ss = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ss)
RUNDIRS = {75: Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign/jin/runs"),
           95: Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign/jin-qf95/runs")}
SEEDS = {75: 2026, 95: 2095}
ss.RUNS = RUNDIRS[75]
OUT = HERE.parent / "results" / "jin_stats.json"
PAYLOAD = {"p2000": "0.20", "p1000": "0.10", "p0500": "0.05"}
# (QF, code, run-name suffix, protocol label)
POINTS = [(75, "p2000", "p2000-s42", "JIN"), (75, "p1000", "p1000-s42", "JIN"), (75, "p0500", "p0500-s42", "JIN"),
          (75, "p0500", "p0500-from-p1000-s42", "0.10 chain"), (95, "p2000", "p2000-s42", "JIN")]
# shadow count runs (QF75): job -> (bootstrap seed, shadow size)
COUNT_SEEDS = {"m4-sh0v1-p1000-s1000-s42": (2410, "0.10"), "m4-sh0v1-p1000-b64-s42": (2464, "64 B")}


def key(qf: int, name: str) -> str:
    return name if qf == 75 else f"qf{qf}/{name}"


def done(job: str) -> bool:
    return (ss.RUNS / job / "results.json").exists() and (ss.RUNS / job / "test_logits.json").exists()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    rngs = {qf: np.random.default_rng(seed) for qf, seed in SEEDS.items()}
    runs, pairs = {}, {}
    print("| run | QF | payload | init | n | AUC [95 % CI] | P_E (logit 0) [CI] | P_E(min) | TPR@1e-2 | TPR@1e-3 | best epoch |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for qf, code, suf, init in POINTS:
        ss.RUNS = RUNDIRS[qf]
        for arm in ("phasm", "juni-pub"):
            job = f"{arm}-{suf}"
            if not done(job):
                continue
            r = ss.run_stats(job, rngs[qf], a.boot)
            r["qf"], r["payload"], r["init"] = qf, PAYLOAD[code], init
            runs[key(qf, job)] = r
            print(f"| {ss.LABEL[arm]} | {qf} | {PAYLOAD[code]} | {init} | {r['n']} | {ss.f(r['auc'], r['auc_ci'])} | "
                  f"{ss.f(r['pe'], r['pe_ci'])} | {r['pe_min']:.3f} | {r['tpr_1e-2']:.3f} | {r['tpr_1e-3']:.3f} | "
                  f"{r['best_epoch']} |")
    print()
    print("| QF | payload | init | n | dAUC juni-pub - release [CI] | dP_E [CI] | dTPR@1e-2 [CI] |")
    print("|---|---|---|---|---|---|---|")
    for qf, code, suf, init in POINTS:
        ss.RUNS = RUNDIRS[qf]
        x, ref = f"juni-pub-{suf}", f"phasm-{suf}"
        if not (done(x) and done(ref)):
            continue
        p = ss.paired(x, ref, rngs[qf], a.boot)
        p["qf"], p["payload"], p["init"] = qf, PAYLOAD[code], init
        pairs[key(qf, f"{x} - {ref}")] = p
        print(f"| {qf} | {PAYLOAD[code]} | {init} | {p['n']} | {ss.f(p['dauc'], p['dauc_ci'], sign=True)} | "
              f"{ss.f(p['dpe'], p['dpe_ci'], sign=True)} | {ss.f(p['dtpr_1e-2'], p['dtpr_1e-2_ci'], sign=True)} |")
    print()
    print("| count run (QF75, primary alone vs + one shadow) | shadow | n | AUC [95 % CI] | P_E (logit 0) [CI] | P_E(min) | TPR@1e-2 | TPR@1e-3 | best epoch |")
    print("|---|---|---|---|---|---|---|---|---|")
    ss.RUNS = RUNDIRS[75]
    pending = []
    for job, (seed, size) in COUNT_SEEDS.items():
        if not done(job):
            pending.append(job)
            continue
        r = ss.run_stats(job, np.random.default_rng(seed), a.boot)
        r.update({"qf": 75, "test": "sh0 vs sh1 (primary alone at 0.10 vs primary + one shadow)", "shadow": size,
                  "init": "phasm-p1000-s42 best.pt", "boot_seed": seed})
        runs[job] = r
        print(f"| {job} | {size} | {r['n']} | {ss.f(r['auc'], r['auc_ci'])} | {ss.f(r['pe'], r['pe_ci'])} | "
              f"{r['pe_min']:.3f} | {r['tpr_1e-2']:.3f} | {r['tpr_1e-3']:.3f} | {r['best_epoch']} |")
    for job in pending:
        print(f"| {job} | {COUNT_SEEDS[job][1]} | pending (no results.json / test_logits.json yet) | | | | | | |")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out = {"boot": a.boot, "runs": runs, "paired": pairs}
    if pending:
        out["pending"] = pending
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
