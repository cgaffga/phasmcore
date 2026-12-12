"""M4, the quantitative (payload-estimating) coercer (plan M4, the estimate-N attacker; maintainer form
2026-12-08). The coercer holds the surrendered primary (its message, so its frame bits m_primary) and
asks whether the image carries more than that: they estimate the total payload with a quantitative
steganalyser and compare it with the payload the surrendered message explains.

Estimator: ridge regression of the payload (frame bits per non-zero AC of the stego, x100) on the
standardised DCTR+GFR features (25,000-d), trained on the RELEASE ONLY: covers (payload 0) and the
release at 0.02 / 0.05 / 0.10 / 0.20 / 0.40, on 3,000 names of the SRNet split's train part (6 rows
each); the ridge parameter is chosen on 1,000 names of its validation part (mean squared error over
the same 6 levels). It never sees a shadow. Solved in the dual (eigendecomposition of the kernel).
Coercer statistic per image: d = estimate - 100 * m_primary / nzAC(stego), with nzAC counted on the
stego itself (the coercer has no cover).
Evaluated on the 4,800 test names of the split (none of them trained on):
- the estimator's accuracy on the release (mean and sd of the estimate per level);
- per shadow size: AUC of d for primary alone vs one shadow (sh0 vs sh1) and one vs two shadows (sh1
  vs sh2), plus two vs three where it exists, 95 % CIs over images (campaign_stats.auc_boot);
- a rule the coercer can set without any shadow data: flag when d is above its 95th / 99th
  percentile on primary-only images of the validation names; the share of test images flagged per arm.

  python -I scripts/m4_quant.py [--out results/m4_quant.json] [--workers 4]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import campaign_stats as cs  # noqa: E402

C = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign")
F10, FM4 = C / "feat/boss75-10k/rich", C / "feat/boss75-10k-m4/rich"
S10, SM4 = C / "sets/boss75-10k", C / "sets/boss75-10k-m4"
SPLIT = HERE.parents[1] / "2026-11-15-paper-srnet" / "split" / "boss10k_srnet_split.json"
LEVELS = ["p0200", "p0500", "p1000", "p2000", "p4000"]
SIZES = {"p1000-s1000": ["sh0", "sh1", "sh2"], "p1000-s0500": ["sh0", "sh1", "sh2", "sh3"],
         "p1000-s0250": ["sh0", "sh1", "sh2", "sh3"], "p1000-b64": ["sh0", "sh1", "sh2", "sh3"]}


def tsv(p: Path) -> dict[str, dict]:
    return {r["name"]: r for r in csv.DictReader(open(p), delimiter="\t")}


def stem(n: str) -> str:
    return n[:-4] if n.endswith(".jpg") else n


def load(d: Path, names: list[str]) -> np.ndarray:
    return np.stack([np.load(d / f"{n}.npy") for n in names]).astype(np.float32)


def nzac(path: str) -> int:
    import jpeglib
    y = jpeglib.read_dct(path).Y
    return int(np.count_nonzero(y.reshape(-1, 64)[:, 1:]))


def m4_dir(arm: str, code: str, feat: bool) -> Path:
    if arm == "sh0":
        return (F10 / "phasm" / "p1000") if feat else (S10 / "phasm" / "p1000")
    return (FM4 / arm / code) if feat else (SM4 / arm / code)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE.parent / "results" / "m4_quant.json")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-train", type=int, default=3000)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--smoke", action="store_true", help="300 test names, one shadow size")
    a = ap.parse_args()
    t0 = time.time()
    split = json.loads(SPLIT.read_text())
    have = {p.stem for p in (F10 / "cover").glob("*.npy")}
    for lv in LEVELS:
        have &= {p.stem for p in (F10 / "phasm" / lv).glob("*.npy")}
    train = [stem(n) for n in split["train"] if stem(n) in have][: a.n_train]
    val = [stem(n) for n in split["val"] if stem(n) in have][: a.n_val]
    test_all = [stem(n) for n in split["test"]][: 300 if a.smoke else None]
    rate = {lv: {n: 100 * int(r["m"]) / int(r["nzac"]) for n, r in ((stem(k), v) for k, v in
                 tsv(S10 / "phasm" / f"stats_{lv}.tsv").items())} for lv in LEVELS}

    def block(names: list[str]) -> tuple[np.ndarray, np.ndarray]:
        X = [load(F10 / "cover", names)] + [load(F10 / "phasm" / lv, names) for lv in LEVELS]
        y = [np.zeros(len(names))] + [np.array([rate[lv][n] for n in names]) for lv in LEVELS]
        return np.vstack(X), np.concatenate(y)

    Xtr, ytr = block(train)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr = (Xtr - mu) / sd
    ym = ytr.mean()
    print(f"train {Xtr.shape} ({time.time() - t0:.0f} s)", flush=True)
    K = (Xtr @ Xtr.T).astype(np.float64) / Xtr.shape[1]  # float32 product: no float64 copy of Xtr
    ev, U = np.linalg.eigh(K)
    del K
    Uy = U.T @ (ytr - ym)
    Xva, yva = block(val)
    Xva = (Xva - mu) / sd
    Kva = (Xva @ Xtr.T).astype(np.float64) / Xtr.shape[1]
    best = None
    for lam in np.logspace(-4, 2, 13):
        alpha = U @ (Uy / (ev + lam))
        mse = float(np.mean((Kva @ alpha + ym - yva) ** 2))
        print(f"  lambda {lam:.1e}: val MSE {mse:.4f}", flush=True)
        if best is None or mse < best[1]:
            best = (lam, mse)
    lam = best[0]
    alpha = U @ (Uy / (ev + lam))
    w = (Xtr.T @ alpha.astype(np.float32)).astype(np.float64) / Xtr.shape[1]  # primal weights (standardised features)
    del U, Kva, Xva
    predict = lambda X: ((X - mu) / sd).astype(np.float64) @ w + ym  # noqa: E731
    res = {"lambda": float(lam), "val_mse": best[1], "n_train": len(train), "n_val": len(val), "accuracy": {},
           "tests": {}, "rules": {}}

    # accuracy on the release (test names)
    tnames = [n for n in test_all if n in have]
    est_c = predict(load(F10 / "cover", tnames))
    res["accuracy"]["cover"] = {"true": 0.0, "mean": float(est_c.mean()), "sd": float(est_c.std())}
    for lv in LEVELS:
        e = predict(load(F10 / "phasm" / lv, tnames))
        tr = np.array([rate[lv][n] for n in tnames])
        res["accuracy"][lv] = {"true_mean": float(tr.mean()), "mean": float(e.mean()), "sd": float(e.std()),
                               "mae": float(np.mean(np.abs(e - tr)))}
        print(f"accuracy {lv}: true {tr.mean():.3f} est {e.mean():.3f} sd {e.std():.3f}", flush=True)

    # the coercer's statistic on the M4 arms
    rng = np.random.default_rng(20261208)
    with ProcessPoolExecutor(a.workers) as ex:
        for code, arms in (list(SIZES.items())[:1] if a.smoke else SIZES.items()):
            names = None
            for arm in arms:
                s = {p.stem for p in m4_dir(arm, code, True).glob("*.npy")}
                names = s if names is None else names & s
            vnames = sorted(n for n in names if n in set(val))
            names = sorted(n for n in names if n in set(test_all))
            mprim = {}
            for arm in arms[1:]:
                for n, r in tsv(SM4 / f"stats_{arm}_{code}.tsv").items():
                    mprim.setdefault(stem(n), int(r["m_primary"]))
            sh0 = tsv(S10 / "phasm" / "stats_p1000.tsv")
            for n, r in sh0.items():
                assert mprim.get(stem(n), int(r["m"])) == int(r["m"]), f"{n}: primary differs between arms"
            d = {}
            for arm in arms:
                nz = list(ex.map(nzac, [str(m4_dir(arm, code, False) / f"{n}.jpg") for n in names], chunksize=32))
                e = predict(load(m4_dir(arm, code, True), names))
                d[arm] = e - 100 * np.array([mprim[n] for n in names]) / np.array(nz)
            # the coercer's rule from primary-only validation images (no shadow data)
            nzv = list(ex.map(nzac, [str(m4_dir("sh0", code, False) / f"{n}.jpg") for n in vnames], chunksize=32))
            dv = predict(load(m4_dir("sh0", code, True), vnames)) - 100 * np.array([mprim[n] for n in vnames]) / np.array(nzv)
            thr = {q: float(np.percentile(dv, q)) for q in (95, 99)}
            res["rules"][code] = {"n_val": len(vnames), "thresholds": thr,
                                  "flagged": {arm: {str(q): float(np.mean(d[arm] > t)) for q, t in thr.items()} for arm in arms},
                                  "d_mean": {arm: float(d[arm].mean()) for arm in arms}}
            for lo, hi in zip(arms[:-1], arms[1:]):
                n = len(names)
                bs = [cs.auc_boot(d[lo], d[hi], rng.integers(0, n, n)) for _ in range(a.boot)]
                key = f"{code}_{lo}_vs_{hi}"
                res["tests"][key] = {"n": n, "auc": cs.auc(d[lo], d[hi]),
                                     "auc_ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                     "above_own": float(np.mean(d[hi] > d[lo]))}
                r = res["tests"][key]
                print(f"{key}: n {n} AUC {r['auc']:.4f} [{r['auc_ci95'][0]:.4f}, {r['auc_ci95'][1]:.4f}]  "
                      f"flag@99 {res['rules'][code]['flagged'][hi]['99']:.3f} vs {res['rules'][code]['flagged'][lo]['99']:.3f}",
                      flush=True)
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(f"done in {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
