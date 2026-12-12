"""Paper campaign M4, informed white-box coercer: does the key add anything to a trained detector?

The informed coercer = the best outsider detector + whatever the surrendered key yields. This
fuses the held-out per-image scores of the existing M4 trained detectors
(eval/runs/2026-11-09-paper-m0/scores/m4_<model>_p1000-<size>_ref<K>/*_sh<K'>.npz: the cover arm
is sh<K>, the stego arm sh<K'>; the mean over the 3 seeds' held-out scores per image) with the
coercer's key-derived per-image statistics from a run of run_m4_whitebox.py (S2u/S2wa/S2wb
z-scores; log pi_sum, the key-informed prediction of the primary's change count). Logistic
regression, 5-fold CV over images (both arms of an image in one fold), standardized features.
Reports AUC of the score alone and of each fusion on the same images, and the paired dAUC with a
95 % bootstrap CI (images resampled, campaign_stats.auc_boot).

Caveat: in M4 the primary is always 0.10 bpnzAC, so pi_sum is computable without the key too
(nzAC of the stego and the fixed rate); "score + log pi_sum" measures per-image normalisation by
the expected primary change count, which in production only the key provides (the payload size).

Usage: fuse_trained.py <run dir> [--models gfr,dctr] [--sizes s1000,b64] [--boot 1000]
Writes <run>/fusion.json and prints a table.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0/scripts")
sys.path.insert(0, str(SCRIPTS))
from campaign_stats import auc, auc_boot  # noqa: E402

SCORES = SCRIPTS.parent / "scores"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze_m4_whitebox import fnum, load_tsv, name_key, ratio  # noqa: E402

FEATS = {
    "S2": lambda r: [ratio(r["e_u"], r["e_u_se"]), ratio(r["eps_wa"], r["eps_wa_se"]),
                     ratio(r["eps_wb"], r["eps_wb_se"])],
    "logpi": lambda r: [math.log(max(fnum(r["pi_sum"]), 1e-9))],
}
VARIANTS = {"score": [], "score+S2": ["S2"], "score+logpi": ["logpi"], "score+S2+logpi": ["S2", "logpi"]}


def scores_for(model: str, size: str, neg: str, pos: str):
    k_neg = int(neg.split("_")[0][2:])
    k_pos = int(pos.split("_")[0][2:])
    d = SCORES / f"m4_{model}_p1000-{size}_ref{k_neg}"
    f = sorted(d.glob(f"*_sh{k_pos}.npz"))
    if not f:
        return None
    z = np.load(f[0], allow_pickle=False)
    acc: dict[str, list] = {}
    for n, sc, ss in zip(z["names"], z["s_cover"], z["s_stego"]):
        acc.setdefault(str(n), []).append((sc, ss))
    return {n: (float(np.mean([a for a, _ in v])), float(np.mean([b for _, b in v]))) for n, v in acc.items()}


def cv_fused(X: np.ndarray, y: np.ndarray, img: np.ndarray, seed: int = 2026) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    uniq = np.unique(img)
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(uniq, rng.permutation(len(uniq)) % 5))
    folds = np.array([fold_of[i] for i in img])
    out = np.full(len(y), np.nan)
    for f in range(5):
        tr, te = folds != f, folds == f
        sc = StandardScaler().fit(X[tr])
        m = LogisticRegression(C=1.0, max_iter=1000).fit(sc.transform(X[tr]), y[tr])
        out[te] = m.decision_function(sc.transform(X[te]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("--models", default="gfr,dctr")
    ap.add_argument("--sizes", default="b64,s0250,s0500,s1000")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    per = a.run / "per_image"
    data = {f.stem: load_tsv(f) for f in per.glob("*.tsv")}
    rng = np.random.default_rng(11)
    out = {}
    for size in a.sizes.split(","):
        labs = [x for x in ["sh0"] + [f"sh{k}_{size}" for k in (1, 2, 3)] if x in data]
        for neg, pos in zip(labs, labs[1:]):
            for model in a.models.split(","):
                sc = scores_for(model, size, neg, pos)
                if sc is None:
                    continue
                A, B = data[neg], data[pos]
                names = sorted((n for n in set(A) & set(B) & set(sc)
                                if A[n]["decode_ok"] == "1" and B[n]["decode_ok"] == "1"), key=name_key)
                if len(names) < 20:
                    continue
                res = {"n": len(names)}
                held = {}
                for vname, groups in VARIANTS.items():
                    rows, ys, imgs = [], [], []
                    for i, n in enumerate(names):
                        for lab, r, s in ((0, A[n], sc[n][0]), (1, B[n], sc[n][1])):
                            f = [s] + [x for g in groups for x in FEATS[g](r)]
                            rows.append(f)
                            ys.append(lab)
                            imgs.append(i)
                    X, y, img = np.array(rows, float), np.array(ys), np.array(imgs)
                    if np.isnan(X).any():
                        X = np.where(np.isnan(X), 0.0, X)
                    d = X[:, 0] if not groups else cv_fused(X, y, img)
                    held[vname] = (d[y == 0], d[y == 1])  # aligned by image (rows interleaved)
                    res[vname] = {"auc": auc(*held[vname])}
                n = len(names)
                base = held["score"]
                for vname in VARIANTS:
                    if vname == "score":
                        continue
                    dd = []
                    for _ in range(a.boot):
                        idx = rng.integers(0, n, n)
                        dd.append(auc_boot(*held[vname], idx) - auc_boot(*base, idx))
                    res[vname]["dauc"] = res[vname]["auc"] - res["score"]["auc"]
                    res[vname]["dauc_ci95"] = [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))]
                key = f"{size}:{model}:{neg}_vs_{pos}"
                out[key] = res
                line = " ".join(
                    f"{v} {res[v]['auc']:.3f}" + (f" (d {res[v]['dauc']:+.3f} [{res[v]['dauc_ci95'][0]:+.3f}, "
                                                  f"{res[v]['dauc_ci95'][1]:+.3f}])" if "dauc" in res[v] else "")
                    for v in VARIANTS)
                print(f"{key} n={n}: {line}", flush=True)
    (a.run / "fusion.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
