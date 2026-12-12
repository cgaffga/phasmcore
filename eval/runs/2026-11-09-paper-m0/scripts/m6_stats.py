"""M6 photo-level statistics from the tile scores of m6_score.py (maintainer form 2026-12-01).

Per arm, payload and photo, three pooled statistics of the photo's tile logits (z1 - z0):
mean, top-10 % mean (the mean of the largest ceil(n / 10)), max. The attacker's choice: for test
fold k, the statistic with the best AUC on the other two folds' test photos (each scored by its own
fold's detector), applied to fold k; the test fold never chooses.

Reported per arm and payload: the payload (median bits per nzAC and KB of frame), tile AUC (all tiles, mean over
folds), and per photo statistic and for the attacker's choice the photo AUC as the MEAN OF THE
PER-FOLD AUCs (each fold's own detector on its 200 test photos: the three detectors are calibrated
differently, so one AUC over all 600 out-of-fold scores would understate them; that pooled value
is kept as "pooled_auc"), with a 95 % bootstrap CI of that mean (2,000 resamples of photos within
each fold), the per-fold AUCs, and P_E = the mean over folds of min over thresholds of
(P_FA + P_MD) / 2 (the attacker's best threshold, optimistic for the attacker, as in R3.8).
Cover and stego are the same photos; the AUC is the unpaired cover-vs-stego AUC.

Bootstrap (fixed 2026-12-07): a resample draws photos, each with its cover and its stego. A photo
drawn m times would put m^2 same-photo comparisons into the unpaired AUC instead of the m the
estimate has (one per copy), and a stego scores above its own cover far more often than above
another photo's cover, so the first version's CIs sat about 0.002 above the estimate (bootstrap
median 0.0018 above it at every payload of arm A). boot_auc() drops those extra m^2 - m comparisons;
the bootstrap median then equals the estimate. Diagnostic "same_photo_up": the share of photos
whose stego statistic is above its own cover's (the paired view; an attacker never has the cover).

  m6_stats.py [--scores campaign/m6/scores] [--json results/m6_stats.json] [--arms A,B]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

C = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign")
RES = Path(__file__).resolve().parent.parent / "results"
CODES = ["comfort", "caution", "p0250", "p0500", "p1000", "max"]
POOLS = ("mean", "top10", "max")


def auc(neg: np.ndarray, pos: np.ndarray) -> float:
    r = rankdata(np.concatenate([neg, pos]))
    return float((r[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos)))


def boot_auc(neg: np.ndarray, pos: np.ndarray, idx: np.ndarray) -> float:
    """Unpaired AUC of the resampled photos idx, without the extra comparisons between the copies of
    one photo: a photo drawn m times keeps its m own-cover pairs (one per copy, as in the estimate),
    not m^2."""
    n = len(idx)
    r = rankdata(np.concatenate([neg[idx], pos[idx]]))
    u_stat = r[n:].sum() - n * (n + 1) / 2
    uniq, m = np.unique(idx, return_counts=True)
    h = (pos[uniq] > neg[uniq]) + 0.5 * (pos[uniq] == neg[uniq])
    extra = m * m - m
    return float((u_stat - (extra * h).sum()) / (n * n - extra.sum()))


def min_pe(neg: np.ndarray, pos: np.ndarray) -> float:
    t = np.unique(np.concatenate([neg, pos]))
    pfa = (neg[None, :] >= t[:, None]).mean(1)
    pmd = (pos[None, :] < t[:, None]).mean(1)
    return float(min(0.5, (0.5 * (pfa + pmd)).min()))


def pooled(npz: Path) -> dict[str, dict[str, float]]:
    d = np.load(npz)
    out: dict[str, dict[str, float]] = {}
    names, z = d["names"], d["z"]
    order = np.argsort(names, kind="stable")
    names, z = names[order], z[order]
    bounds = np.flatnonzero(np.r_[True, names[1:] != names[:-1], True])
    for i, j in zip(bounds[:-1], bounds[1:]):
        v = np.sort(z[i:j])[::-1]
        out[str(names[i])] = {"mean": float(v.mean()), "top10": float(v[: math.ceil(len(v) / 10)].mean()),
                              "max": float(v[0])}
    return out


def tile_z(npz: Path) -> np.ndarray:
    return np.load(npz)["z"]


def payload_info(arm: str, code: str) -> dict:
    p = C / "sets/m6" / arm / f"stats_{code}.tsv"
    if not p.exists():
        return {}
    rows = list(csv.DictReader(open(p), delimiter="\t"))
    rate = np.array([float(r["p"]) for r in rows])
    kb = np.array([int(r["target_m"]) / 8 / 1024 for r in rows])
    return {"rate_median": float(np.median(rate)), "kb_median": float(np.median(kb)),
            "kb_range": [float(kb.min()), float(kb.max())]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=Path, default=C / "m6/scores")
    ap.add_argument("--json", type=Path, default=RES / "m6_stats.json")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--arms", default="A,B", help="comma-separated arms (A,B)")
    a = ap.parse_args()
    rng = np.random.default_rng(20261201)
    out = {}
    print("| arm | payload | bits/nzAC (median) | KB (median) | tile AUC | photo AUC mean / top10 / max "
          "| attacker's choice AUC [95 % CI] | per fold | P_E |")
    print("|---|---|---|---|---|---|---|---|---|")
    for arm in a.arms.split(","):
        folds = [k for k in range(3) if (a.scores / f"{arm}-f{k}" / "cover.npz").exists()]
        if not folds:
            continue
        cov = {k: pooled(a.scores / f"{arm}-f{k}" / "cover.npz") for k in folds}
        for code in CODES:
            if not all((a.scores / f"{arm}-f{k}" / f"{code}.npz").exists() for k in folds):
                continue
            stg = {k: pooled(a.scores / f"{arm}-f{k}" / f"{code}.npz") for k in folds}
            per = {}  # fold -> pool -> (neg, pos)
            for k in folds:
                names = sorted(set(cov[k]) & set(stg[k]))
                per[k] = {s: (np.array([cov[k][n][s] for n in names]), np.array([stg[k][n][s] for n in names]))
                          for s in POOLS}
            fold_auc = {k: {s: auc(*per[k][s]) for s in POOLS} for k in folds}
            choice = {}
            for k in folds:
                others = [j for j in folds if j != k] or [k]
                choice[k] = max(POOLS, key=lambda s: np.mean([fold_auc[j][s] for j in others]))
            neg = {s: np.concatenate([per[k][s][0] for k in folds]) for s in POOLS}
            pos = {s: np.concatenate([per[k][s][1] for k in folds]) for s in POOLS}
            cn = np.concatenate([per[k][choice[k]][0] for k in folds])
            cp = np.concatenate([per[k][choice[k]][1] for k in folds])
            boots = []
            for _ in range(a.boot):
                v = []
                for k in folds:
                    n_, p_ = per[k][choice[k]]
                    i = rng.integers(0, len(n_), len(n_))  # the same photos as cover and stego
                    v.append(boot_auc(n_, p_, i))
                boots.append(np.mean(v))
            lo, hi = np.percentile(boots, [2.5, 97.5])
            mean_auc = float(np.mean([fold_auc[k][choice[k]] for k in folds]))
            tz = float(np.mean([auc(tile_z(a.scores / f"{arm}-f{k}" / "cover.npz"),
                                    tile_z(a.scores / f"{arm}-f{k}" / f"{code}.npz")) for k in folds]))
            r = {"n_photos": int(len(cn)), "folds": folds, "payload": payload_info(arm, code), "tile_auc": tz,
                 "photo_auc": {s: float(np.mean([fold_auc[k][s] for k in folds])) for s in POOLS},
                 "pooled_auc": {s: auc(neg[s], pos[s]) for s in POOLS},
                 "choice": {str(k): choice[k] for k in folds},
                 "choice_auc": mean_auc, "choice_auc_ci95": [float(lo), float(hi)],
                 "choice_auc_per_fold": {str(k): fold_auc[k][choice[k]] for k in folds},
                 "choice_pooled_auc": auc(cn, cp),
                 "same_photo_up": float(np.mean(cp > cn)),
                 "choice_pe": float(np.mean([min_pe(*per[k][choice[k]]) for k in folds]))}
            out[f"{arm}_{code}"] = r
            pi = r["payload"]
            print(f"| {arm} | {code} | {pi.get('rate_median', float('nan')):.4f} | {pi.get('kb_median', float('nan')):.1f} "
                  f"| {tz:.3f} | " + " / ".join(f"{r['photo_auc'][s]:.3f}" for s in POOLS)
                  + f" | {r['choice_auc']:.3f} [{lo:.3f}, {hi:.3f}] | "
                  + " / ".join(f"{v:.3f}" for v in r["choice_auc_per_fold"].values())
                  + f" | {r['choice_pe']:.3f} |")
    a.json.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
