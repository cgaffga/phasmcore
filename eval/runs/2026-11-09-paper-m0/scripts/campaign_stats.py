"""Paper-campaign statistics from per-image held-out detector scores (plan P4).

Input: the npz files detect.py writes (<model>_<arm>.npz: names, seed, fold, s_cover,
s_stego; one row per image per seed, scores held out by 5-fold CV, 3 seeds).
Reworked 2026-11-09 after the main session's protocol review:

- AUC (threshold-free) is the headline number.
- pe: P_E of the trained model's own decision rule, fixed before the test fold is seen:
  FLD ensemble (mean LDA decision value, balanced training) at 0, XGB (balanced training)
  at probability 0.5. Unbiased: a blind detector gives 0.5 on average (it can exceed 0.5).
  (A threshold borrowed from the other folds' held-out scores was tried first and dropped:
  every fold refits its model, and the FLD scores' offset drifts between folds by as much
  as the cover-stego gap, checked 2026-11-09 on the v3.1 gate scores.)
- Report P_E as the bracket pe_min (with its null floor) .. pe: the rule's threshold misses
  the optimum by the fold drift (pe can overstate stealth), pe_min picks its threshold on the
  test fold (understates it). AUC stays the headline.
- pe_min: the classical min over thresholds on the test fold itself, kept for comparison
  with earlier numbers and the literature. It is biased low at this n (about 300 pairs per
  fold); `pe_min_null` is its value for a blind detector at the same fold sizes (simulated,
  N(0,1) scores), so read pe_min against that floor, not against 0.5.
- tpr: the test fold's empirical ROC read at FPR <= 1e-2 (at most floor(0.01 n) false
  alarms among its covers). With ~300 covers per fold that is ~3 false alarms: noisy at
  n = 1500, meant for the 10k sets.
- 95 % CIs: bootstrap over images, ONE resample of the image set per replicate, applied to
  every seed and fold (the 3 seeds reuse the same images) and, for paired differences, to
  every arm. Thresholds stay fixed at their values on the original data.
- Paired differences to the reference arm (the first): bootstrap CI of dAUC and dP_E (pe),
  and the fold-level mean with the Nadeau-Bengio corrected standard error
  sqrt(var * (1/J + n_test/n_train)), J = 15.
- Bootstrap AUC (fixed 2026-12-08, the error first found in m6_stats.py on 2026-12-07): a resample
  draws images, each with its cover and its stego. An image drawn m times put m^2 same-image
  comparisons into the unpaired AUC instead of the m the estimate has (one per copy), and a stego
  scores above its own cover more often than above another image's cover, so the CIs sat high by
  about (P(stego above own cover) - AUC) / n_test. auc_boot() drops the extra m^2 - m
  comparisons. CAMPAIGN_BOOT_OLD=1 reproduces the old CIs from the same resamples (boot_audit.py).

CLI: campaign_stats.py <scores dir> <out.json> --arms ref,a,b --models fld,xgb [--boot 1000]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

SEEDS = (2026, 12345, 99)
FPR_LEVEL = 1e-2
RULE = {"fld": 0.0, "xgb": 0.5, "ens": 0.0, "mlp": 0.0}  # each model's own decision threshold (balanced training; ens = majority vote; mlp = logit)


def pe_min(neg, pos):
    """(min over thresholds of (P_FA + P_MD)/2, threshold), rule 'stego iff score >= t'."""
    s = np.concatenate([neg, pos])
    lab = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    o = np.argsort(-s, kind="mergesort")
    s, lab = s[o], lab[o]
    tp, fp = np.cumsum(lab), np.cumsum(1 - lab)
    last = np.r_[s[1:] != s[:-1], True]
    v = 0.5 * (fp[last] / len(neg) + 1 - tp[last] / len(pos))
    j = int(np.argmin(v))
    if v[j] >= 0.5:
        return 0.5, float("inf")
    return float(v[j]), float(s[last][j])


def pe_at(neg, pos, t):
    return float(0.5 * ((neg >= t).mean() + (pos < t).mean()))


def auc(neg, pos):
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([neg, pos]))
    return float((r[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


# False (env CAMPAIGN_BOOT_OLD=1): the pre-2026-12-08 bootstrap AUC, kept for boot_audit.py only
BOOT_FIX = os.environ.get("CAMPAIGN_BOOT_OLD", "") != "1"


def auc_boot(neg, pos, idx):
    """Unpaired AUC of the resampled images idx (indices into neg and pos, which belong to the same
    images): a copy keeps its own cover-stego pair, but the m^2 - m comparisons between the copies
    of one image drawn m times are dropped, so own pairs keep the share they have in the estimate."""
    if not BOOT_FIX:
        return auc(neg[idx], pos[idx])
    from scipy.stats import rankdata
    n = len(idx)
    r = rankdata(np.concatenate([neg[idx], pos[idx]]))
    u_stat = r[n:].sum() - n * (n + 1) / 2
    uniq, m = np.unique(idx, return_counts=True)
    h = (pos[uniq] > neg[uniq]) + 0.5 * (pos[uniq] == neg[uniq])
    extra = m * m - m
    return float((u_stat - (extra * h).sum()) / (n * n - extra.sum()))


def thr_fpr(neg, level=FPR_LEVEL):
    """Threshold with at most floor(level * n) false alarms under 'stego iff score > thr'."""
    k = int(np.floor(level * len(neg)))
    srt = np.sort(neg)[::-1]
    return float(srt[k]) if k < len(srt) else -np.inf


def load(npz_path, names_ref=None):
    """Per-seed arrays indexed by image (sorted names): fold, s_cover, s_stego."""
    z = np.load(npz_path, allow_pickle=False)
    names = np.array(sorted(set(z["names"].tolist()))) if names_ref is None else names_ref
    pos = {n: i for i, n in enumerate(names)}
    out = {}
    for s in SEEDS:
        m = z["seed"] == s
        idx = np.array([pos[n] for n in z["names"][m]])
        f = np.full(len(names), -1)
        sc = np.full(len(names), np.nan)
        ss = np.full(len(names), np.nan)
        f[idx], sc[idx], ss[idx] = z["fold"][m], z["s_cover"][m], z["s_stego"][m]
        assert (f >= 0).all(), f"{npz_path}: seed {s} misses images"
        out[s] = (f, sc, ss)
    return names, out


def fold_table(arm, t_rule):
    """Per (seed, fold): image indices, the fold's thresholds, fold statistics."""
    rows = []
    for s in SEEDS:
        f, sc, ss = arm[s]
        for k in range(5):
            te = f == k
            c, st = sc[te], ss[te]
            pm, _ = pe_min(c, st)
            t_fa = thr_fpr(c)
            rows.append({"seed": s, "fold": k, "idx": np.where(te)[0], "t_fa": t_fa,
                         "auc": auc(c, st), "pe": pe_at(c, st, t_rule), "pe_min": pm,
                         "tpr": float((st > t_fa).mean()), "n_test": int(te.sum()), "n_train": int((~te).sum())})
    return rows


KEYS = ("auc", "pe", "tpr")


def replicate(arm, rows, counts, t_rule):
    acc = np.zeros(len(KEYS))
    for r in rows:
        f, sc, ss = arm[r["seed"]]
        i = np.repeat(r["idx"], counts[r["idx"]])
        c, s = sc[i], ss[i]
        acc += [auc_boot(sc, ss, i), pe_at(c, s, t_rule), float((s > r["t_fa"]).mean())]
    return acc / len(rows)


_NULL = {}


def pe_min_null(n, sims=2000):
    """Mean pe_min of a blind detector (N(0,1) scores) with n covers and n stegos per fold."""
    if n not in _NULL:
        rng = np.random.default_rng(12345)
        _NULL[n] = float(np.mean([pe_min(rng.standard_normal(n), rng.standard_normal(n))[0] for _ in range(sims)]))
    return _NULL[n]


def summarize(arms: dict[str, dict], t_rule: float, n_boot=1000, seed=7):
    """arms: ordered {name: per-seed arrays}; the first is the reference. t_rule: the
    model's decision threshold (RULE)."""
    names = list(arms)
    n_img = len(next(iter(arms.values()))[SEEDS[0]][0])
    tables = {a: fold_table(arms[a], t_rule) for a in names}
    rng = np.random.default_rng(seed)
    boot = np.zeros((n_boot, len(names), len(KEYS)))
    for b in range(n_boot):
        counts = np.bincount(rng.integers(0, n_img, n_img), minlength=n_img)  # one resample for all
        for j, a in enumerate(names):
            boot[b, j] = replicate(arms[a], tables[a], counts, t_rule)
    res = {"n_images": n_img, "arms": names, "reference": names[0], "bootstrap": n_boot,
           "fpr_level": FPR_LEVEL, "decision_threshold": t_rule}
    nt = int(np.mean([r["n_test"] for r in tables[names[0]]]))
    for j, a in enumerate(names):
        t = tables[a]
        d = {}
        for q, key in enumerate(KEYS):
            v = np.array([r[key] for r in t])
            d[key] = {"mean": float(v.mean()), "sd_folds": float(v.std()),
                      "ci95": [float(np.percentile(boot[:, j, q], 2.5)), float(np.percentile(boot[:, j, q], 97.5))]}
        pm = np.array([r["pe_min"] for r in t])
        d["pe_min"] = {"mean": float(pm.mean()), "sd_folds": float(pm.std()), "null_floor": pe_min_null(nt)}
        d["tpr"]["note"] = f"~{int(np.floor(FPR_LEVEL * nt))} false alarms per fold: noisy at this n"
        res[a] = d
    ref = names[0]
    paired = {}
    for j, a in enumerate(names[1:], start=1):
        p = {}
        for q, key in ((0, "auc"), (1, "pe")):
            diff = boot[:, j, q] - boot[:, 0, q]
            fv = np.array([r[key] for r in tables[a]]) - np.array([r[key] for r in tables[ref]])
            ntr = np.mean([r["n_train"] for r in tables[ref]])
            se_nb = float(np.sqrt(fv.var(ddof=1) * (1 / len(fv) + nt / ntr)))
            p["d" + key] = {"mean": float(fv.mean()), "ci95": [float(np.percentile(diff, 2.5)),
                                                                float(np.percentile(diff, 97.5))],
                            "se_nadeau_bengio": se_nb}
        paired[a] = p
    res["paired_vs_" + ref] = paired
    return res


def line(tag, model, a, d):
    return (f"{tag} {model} {a}: AUC {d['auc']['mean']:.4f} [{d['auc']['ci95'][0]:.4f}, {d['auc']['ci95'][1]:.4f}]"
            f"  P_E {d['pe']['mean']:.4f} [{d['pe']['ci95'][0]:.4f}, {d['pe']['ci95'][1]:.4f}]"
            f"  P_E(min) {d['pe_min']['mean']:.4f} (null {d['pe_min']['null_floor']:.4f})"
            f"  TPR@1e-2 {d['tpr']['mean']:.3f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("scores", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--models", default="fld,xgb")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    arm_names = a.arms.split(",")
    res = {}
    for model in a.models.split(","):
        names, first = load(a.scores / f"{model}_{arm_names[0]}.npz")
        arms = {arm_names[0]: first}
        for arm in arm_names[1:]:
            _, arms[arm] = load(a.scores / f"{model}_{arm}.npz", names)
        r = summarize(arms, RULE[model], a.boot)
        res[model] = r
        for arm in arm_names:
            print(line(a.out.stem, model, arm, r[arm]), flush=True)
        for arm, p in r["paired_vs_" + arm_names[0]].items():
            print(f"  {model} {arm} - {arm_names[0]}: dAUC {p['dauc']['mean']:+.4f} "
                  f"[{p['dauc']['ci95'][0]:+.4f}, {p['dauc']['ci95'][1]:+.4f}]  dP_E {p['dpe']['mean']:+.4f} "
                  f"[{p['dpe']['ci95'][0]:+.4f}, {p['dpe']['ci95'][1]:+.4f}]", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
