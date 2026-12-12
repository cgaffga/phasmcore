"""Paper statistics for the SRNet block (plan P4), from the per-image test scores.

Scores: the logit difference z1 - z0 from rescore_logits.py (test_logits.json) when present,
else the stored softmax P(stego) (test_scores.json), which saturates at 1.0 and then ties at
the top (TPR at low FPR reads 0). The two are the same ranking apart from those ties, and
d >= 0 is the same rule as P >= 0.5.

Per finished run (campaign/srnet/runs/<arm>-<code>-s<seed>/results.json present):
- n test pairs;
- AUC with a 95 % bootstrap CI over test images (the headline number);
- P_E at the trained classifier's own rule, P(stego) >= 0.5 (fixed before the test set is seen;
  equals results.json test_pe_at_0.5), with its CI;
- P_E(min): min over thresholds on the test set itself (biased low; kept for the literature);
- TPR at FPR <= 1e-2 and <= 1e-3: at most floor(level * n) false alarms among the test covers
  (about 48 and 4 covers at n = 4,800, so the 1e-3 column is noisy);
- best epoch (validation P_E).
Paired, per payload and seed: every J-UNIWARD arm against the release on the images both runs
share (all arms at one payload share their test images). dAUC = arm - release, dP_E(0.5) and
dTPR at FPR <= 1e-2 (each run's threshold re-derived from its own covers in every replicate),
paired bootstrap (one resample of the images per replicate, applied to both runs; thresholds
fixed). For juni-dmatch also the gap release - juni-same / juni-pub, the rest release - dmatch,
and the share of the gap it closes (as RESULTS.md §8.4 of 2026-11-09-paper-m0).
Across seeds, once a run exists for more than one seed: mean and sd of AUC and of each paired
dAUC. The bootstrap CIs resample test images only, not training runs: the seed spread is the
training-run variance they leave out.
Bootstrap AUC: campaign_stats.auc_boot (fixed 2026-12-08): a test image drawn m times no longer puts
m^2 same-image cover-stego comparisons into the unpaired AUC (the CIs had sat slightly high).

Usage: srnet_stats.py [--boot 1000] [--out ../results/srnet_stats.json] [--seeds 42,43,44]
Prints markdown tables.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "2026-11-09-paper-m0" / "scripts"))
from campaign_stats import auc, auc_boot, pe_at, pe_min, thr_fpr  # noqa: E402

RUNS = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign/srnet/runs")
OUT = Path(__file__).resolve().parent.parent / "results" / "srnet_stats.json"
ARMS = ["phasm", "juni-pub", "juni-same", "juni-dmatch"]
LABEL = {"phasm": "release", "juni-pub": "juni-pub", "juni-same": "juni-same", "juni-dmatch": "juni-dmatch"}
CODES = ["p4000", "p3000", "p2000", "p1500", "p1000", "p0500", "p0200"]


def source(job: str) -> str:
    """Logit differences (rescore_logits.py) when present, else the stored probabilities."""
    return "test_logits.json" if (RUNS / job / "test_logits.json").exists() else "test_scores.json"


def load(job: str) -> dict[str, tuple[float, float]]:
    return {r[0]: (float(r[1]), float(r[2])) for r in json.loads((RUNS / job / source(job)).read_text())}


def tpr_at(neg, pos, level):
    return float((pos > thr_fpr(neg, level)).mean())


def ci(v):
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def run_stats(job: str, rng, boot: int) -> dict:
    d = load(job)
    names = sorted(d)
    neg = np.array([d[n][0] for n in names])
    pos = np.array([d[n][1] for n in names])
    res = json.loads((RUNS / job / "results.json").read_text())
    n = len(names)
    t = 0.0 if source(job) == "test_logits.json" else 0.5
    a_bs, p_bs = [], []
    for _ in range(boot):
        i = rng.integers(0, n, n)
        a_bs.append(auc_boot(neg, pos, i))
        p_bs.append(pe_at(neg[i], pos[i], t))
    return {"scores": source(job), "n": n, "auc": auc(neg, pos), "auc_ci": ci(a_bs), "pe": pe_at(neg, pos, t), "pe_ci": ci(p_bs),
            "pe_min": pe_min(neg, pos)[0], "tpr_1e-2": tpr_at(neg, pos, 1e-2), "tpr_1e-3": tpr_at(neg, pos, 1e-3),
            "best_epoch": res["best_epoch"], "best_val_pe": res["best_val_pe"],
            "epochs": len(res["history"])}


def paired(job_x: str, job_ref: str, rng, boot: int) -> dict:
    """x - ref on common images, paired bootstrap."""
    X, R = load(job_x), load(job_ref)
    names = sorted(set(X) & set(R))
    n = len(names)
    xn, xp = np.array([X[k][0] for k in names]), np.array([X[k][1] for k in names])
    rn, rp = np.array([R[k][0] for k in names]), np.array([R[k][1] for k in names])
    tx = 0.0 if source(job_x) == "test_logits.json" else 0.5
    tr = 0.0 if source(job_ref) == "test_logits.json" else 0.5
    da = auc(xn, xp) - auc(rn, rp)
    dp = pe_at(xn, xp, tx) - pe_at(rn, rp, tr)
    dt = tpr_at(xn, xp, 1e-2) - tpr_at(rn, rp, 1e-2)
    a_bs, p_bs, t_bs = [], [], []
    for _ in range(boot):
        i = rng.integers(0, n, n)
        a_bs.append(auc_boot(xn, xp, i) - auc_boot(rn, rp, i))
        p_bs.append(pe_at(xn[i], xp[i], tx) - pe_at(rn[i], rp[i], tr))
        t_bs.append(tpr_at(xn[i], xp[i], 1e-2) - tpr_at(rn[i], rp[i], 1e-2))
    return {"n": n, "dauc": da, "dauc_ci": ci(a_bs), "dpe": dp, "dpe_ci": ci(p_bs),
            "dtpr_1e-2": dt, "dtpr_1e-2_ci": ci(t_bs)}


def f(x, ci_=None, nd=3, sign=False):
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    if ci_ is not None:
        s += f" [{ci_[0]:+.{nd}f}, {ci_[1]:+.{nd}f}]" if sign else f" [{ci_[0]:.{nd}f}, {ci_[1]:.{nd}f}]"
    return s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--seeds", default="42,43,44")
    a = ap.parse_args()
    rng = np.random.default_rng(7)
    seeds = [int(s) for s in a.seeds.split(",")]
    jobs = {(arm, code, s): f"{arm}-{code}-s{s}" for arm in ARMS for code in CODES for s in seeds
            if (RUNS / f"{arm}-{code}-s{s}" / "results.json").exists()}
    runs = {j: run_stats(j, rng, a.boot) for j in jobs.values()}
    pairs: dict[str, dict] = {}
    dmatch: dict[str, dict] = {}
    for code in CODES:
        for s in seeds:
            ref = jobs.get(("phasm", code, s))
            if ref is None:
                continue
            key = f"{code}-s{s}"
            pairs[key] = {arm: paired(jobs[(arm, code, s)], ref, rng, a.boot)
                          for arm in ARMS[1:] if (arm, code, s) in jobs}
            if ("juni-dmatch", code, s) in jobs:
                dm = jobs[("juni-dmatch", code, s)]
                rest = paired(ref, dm, rng, a.boot)
                dmatch[key] = {"rest": rest}
                for base in ("juni-same", "juni-pub"):
                    if (base, code, s) in jobs:
                        gap = paired(ref, jobs[(base, code, s)], rng, a.boot)
                        dmatch[key][f"gap_{base}"] = gap
                        dmatch[key][f"closed_{base}"] = 1 - rest["dauc"] / gap["dauc"] if gap["dauc"] else None
    across = defaultdict(dict)
    for (arm, code, s), j in jobs.items():
        across[f"{arm}-{code}"].setdefault("auc", []).append(runs[j]["auc"])
        across[f"{arm}-{code}"].setdefault("seeds", []).append(s)
    for key, pr in pairs.items():
        code = key.split("-s")[0]
        for arm, p in pr.items():
            across[f"{arm}-{code}"].setdefault("dauc_vs_release", []).append(p["dauc"])
    for v in across.values():
        for k in ("auc", "dauc_vs_release"):
            if k in v and len(v[k]) > 1:
                v[f"{k}_mean"], v[f"{k}_sd"] = float(np.mean(v[k])), float(np.std(v[k], ddof=1))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"boot": a.boot, "runs": runs, "paired_vs_release": pairs, "dmatch": dmatch,
                                 "across_seeds": across}, indent=1) + "\n")

    for s in seeds:
        rows = [(arm, code) for code in CODES for arm in ARMS if (arm, code, s) in jobs]
        if not rows:
            continue
        print(f"\n### Seed {s}\n\n| payload | arm | n | AUC | P_E(0.5) | P_E(min) | TPR@1e-2 | TPR@1e-3 | best epoch |")
        print("|---|---|---|---|---|---|---|---|---|")
        for arm, code in rows:
            r = runs[jobs[(arm, code, s)]]
            print(f"| {int(code[1:]) / 10000:.2f} | {LABEL[arm]} | {r['n']:,} | {f(r['auc'], r['auc_ci'])} | "
                  f"{f(r['pe'], r['pe_ci'])} | {r['pe_min']:.3f} | {r['tpr_1e-2']:.3f} | {r['tpr_1e-3']:.3f} | "
                  f"{r['best_epoch']} |")
        print("\n| payload | arm | dAUC (arm - release) | dP_E(0.5) | dTPR@1e-2 |\n|---|---|---|---|---|")
        for code in CODES:
            for arm, p in pairs.get(f"{code}-s{s}", {}).items():
                print(f"| {int(code[1:]) / 10000:.2f} | {LABEL[arm]} | {f(p['dauc'], p['dauc_ci'], 4, True)} | "
                      f"{f(p['dpe'], p['dpe_ci'], 4, True)} | {f(p['dtpr_1e-2'], p['dtpr_1e-2_ci'], 3, True)} |")
        print("\n| payload | gap: release - juni-same | gap: release - juni-pub | rest: release - juni-dmatch "
              "| closed (same) | closed (pub) |\n|---|---|---|---|---|---|")
        for code in CODES:
            dm = dmatch.get(f"{code}-s{s}")
            if dm:
                gs, gp, r = dm["gap_juni-same"], dm["gap_juni-pub"], dm["rest"]
                print(f"| {int(code[1:]) / 10000:.2f} | {f(gs['dauc'], gs['dauc_ci'], 4, True)} | "
                      f"{f(gp['dauc'], gp['dauc_ci'], 4, True)} | {f(r['dauc'], r['dauc_ci'], 4, True)} | "
                      f"{dm['closed_juni-same']:.0%} | {dm['closed_juni-pub']:.0%} |")
    multi = {k: v for k, v in across.items() if "auc_sd" in v}
    if multi:
        print("\n### Across seeds\n\n| run | seeds | AUC mean ± sd | dAUC vs release mean ± sd |\n|---|---|---|---|")
        for k, v in multi.items():
            d = f"{v['dauc_vs_release_mean']:+.4f} ± {v['dauc_vs_release_sd']:.4f}" if "dauc_vs_release_sd" in v else ""
            print(f"| {k} | {','.join(map(str, v['seeds']))} | {v['auc_mean']:.3f} ± {v['auc_sd']:.3f} | {d} |")
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
