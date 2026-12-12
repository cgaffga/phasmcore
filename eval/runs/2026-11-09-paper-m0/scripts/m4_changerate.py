"""M4, the change-rate coercer (claims sheet VI-M4-19, PENDING-COUNT; RESULTS §10.4: the information
is the change count, the white-box oracle changes / Σπ separates the layers at AUC 0.97-1.00).

The coercer does not hold the cover but holds the surrendered primary: its passphrase, so its frame
bits m_primary and (with the public J-UNIWARD costs of the stego) Σπ, the Gibbs prediction of the
primary's change count. They estimate the image's total change rate with a quantitative
steganalyser and compare it with the change rate the surrendered primary explains.

Estimator (as m4_quant.py's payload estimator, only the target differs): ridge regression of the
change rate (embedding changes per non-zero AC of the cover, x100, from the encoder's stats) on the
standardised DCTR+GFR features (25,000-d), trained on the RELEASE ONLY: covers (0) and the release at
0.02 / 0.05 / 0.10 / 0.20 / 0.40, 3,000 names of the SRNet split's train part; the ridge parameter is
chosen on its validation names (807 with every level) by mean squared error. It never sees a shadow.
Solved in the dual on the same kernel as m4_quant.py (LDL^T solve per lambda), so the payload estimator of §10.5 is refitted
here too (same names, same lambda grid; its numbers must reproduce results/m4_quant.json) and both
statistics are compared on identical names and identical bootstrap resamples.

Statistic per image: d = r_hat - E, both x100 per nzAC of the stego (counted on the stego; the
coercer has no cover):
  r_hat  the estimated change rate;
  E      the primary's expected change rate. Two variants, both computable by the coercer:
         sigma_pi  E = 100 * c * Σπ / nzAC. Σπ per image from the white-box run (§10.4,
                   campaign/m4_whitebox/full/per_image/<arm>.tsv column pi_sum: the stego's costs,
                   lambda set so the ternary entropy equals the decoded m). c = median of
                   changes / Σπ of the release on primary-only validation images (the coercer's
                   own covers): the coder's excess over the Gibbs prediction.
         curve     E = 100 * m_primary * cpb(m_primary / nzAC) / nzAC, cpb(r) = the release's
                   changes per frame bit as a quadratic in log r, fitted on the training names at
                   0.02-0.40 (encoder stats). Uses only the message length.
         The variant reported as `auc` is chosen before any shadow image is seen: the one whose E
         predicts the release's actual change rate better (RMSE) on primary-only validation images.
         Both are stored under `variants`.
Evaluated on the split's test names (the 4,800, minus covers a set excludes), as m4_quant.py:
- the estimator's accuracy on the release per level;
- per shadow size: AUC [95 % image bootstrap] of d for sh0 vs sh1, sh1 vs sh2, sh2 vs sh3 (adjacent)
  and sh0 vs sh2, sh0 vs sh3, the arm with more shadows positive; the same for the payload
  estimator's d on the same names; the paired difference (rate - payload) on the same resamples.
  Adjacent tests draw their resamples from m4_quant.py's stream (seed 20261208, same order), so
  the payload rows reproduce m4_quant.json's CIs exactly; the none-vs-K tests use seed 20261210;
- the rule without shadow data: flag when d exceeds its 95th / 99th percentile on primary-only
  validation images; the share of test images flagged per arm.

Memory (light, beside the campaign queues): the training block is standardised in place, the kernel
and the block are parked in memmaps under the scratch dir, and the dual ridge systems are solved by one
symmetric LDL^T factorisation per lambda (the same systems m4_quant.py solves through an eigendecomposition),
so the peak is about 3.5 GB. Threads: set OMP/VECLIB to 2 when launching.
  nohup nice -n 19 env VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2 <eval venv python> -I \
      scripts/m4_changerate.py --workers 2 > campaign/logs/m4_changerate.log 2>&1 &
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
import m4_quant as mq  # noqa: E402

WB = mq.C / "m4_whitebox" / "full" / "per_image"
SCRATCH = Path("/Volumes/EXTDISK/tmp/phasm-marketing/paper-pending/m4_changerate")


def wb_table(arm: str, code: str) -> dict[str, dict]:
    lab = "sh0" if arm == "sh0" else f"{arm}_{code.split('-')[1]}"
    return {r["name"]: r for r in csv.DictReader(open(WB / f"{lab}.tsv"), delimiter="\t")}


def load_into(out: np.ndarray, row0: int, d: Path, names: list[str]) -> None:
    for i, n in enumerate(names):
        out[row0 + i] = np.load(d / f"{n}.npy")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE.parent / "results" / "m4_changerate.json")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--n-train", type=int, default=3000)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--smoke", action="store_true", help="400 train names, 300 test names, one shadow size, scratch output")
    a = ap.parse_args()
    if a.smoke:
        a.n_train, a.out = 400, SCRATCH / "m4_changerate_smoke.json"
    SCRATCH.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    split = json.loads(mq.SPLIT.read_text())
    have = {p.stem for p in (mq.F10 / "cover").glob("*.npy")}
    for lv in mq.LEVELS:
        have &= {p.stem for p in (mq.F10 / "phasm" / lv).glob("*.npy")}
    train = [mq.stem(n) for n in split["train"] if mq.stem(n) in have][: a.n_train]
    val = [mq.stem(n) for n in split["val"] if mq.stem(n) in have][: a.n_val]
    test_all = [mq.stem(n) for n in split["test"]][: 300 if a.smoke else None]
    stats = {lv: {mq.stem(k): v for k, v in mq.tsv(mq.S10 / "phasm" / f"stats_{lv}.tsv").items()} for lv in mq.LEVELS}
    pay = {lv: {n: 100 * int(r["m"]) / int(r["nzac"]) for n, r in stats[lv].items()} for lv in mq.LEVELS}
    chg = {lv: {n: 100 * int(r["changes"]) / int(r["nzac"]) for n, r in stats[lv].items()} for lv in mq.LEVELS}

    def targets(names: list[str]) -> tuple[np.ndarray, np.ndarray]:
        yp = [np.zeros(len(names))] + [np.array([pay[lv][n] for n in names]) for lv in mq.LEVELS]
        yc = [np.zeros(len(names))] + [np.array([chg[lv][n] for n in names]) for lv in mq.LEVELS]
        return np.concatenate(yp), np.concatenate(yc)

    def block(names: list[str]) -> np.ndarray:
        dim = np.load(mq.F10 / "cover" / f"{names[0]}.npy").shape[0]
        X = np.empty((6 * len(names), dim), np.float32)
        for j, d in enumerate([mq.F10 / "cover"] + [mq.F10 / "phasm" / lv for lv in mq.LEVELS]):
            load_into(X, j * len(names), d, names)
        return X

    # ---- training kernel (m4_quant.py's arithmetic, in place to bound memory)
    Xtr = block(train)
    ytr = {"payload": None, "rate": None}
    ytr["payload"], ytr["rate"] = targets(train)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    np.subtract(Xtr, mu, out=Xtr)
    np.divide(Xtr, sd, out=Xtr)
    dim = Xtr.shape[1]
    print(f"train {Xtr.shape} ({time.time() - t0:.0f} s)", flush=True)
    # The kernel K = Xtr Xtr^T / d (float32 product, then float64, as m4_quant.py) is kept on disk; the
    # ridge systems (K + lambda I) alpha = y - mean(y) are solved by one symmetric LDL^T factorisation per lambda
    # of the grid (both targets at once). Same linear systems as m4_quant.py's eigendecomposition, at
    # about 3.5 GB peak instead of ~8.5 GB (the first run with scipy's eigh swapped on the shared machine).
    n_tr = Xtr.shape[0]
    K32 = Xtr @ Xtr.T
    k_path = SCRATCH / "k.f64"
    Kmm = np.memmap(k_path, np.float64, "w+", shape=(n_tr, n_tr))
    for i in range(0, n_tr, 2000):
        Kmm[i:i + 2000] = K32[i:i + 2000].astype(np.float64) / dim
    Kmm.flush()
    del K32, Kmm
    Xva = block(val)
    yva = {}
    yva["payload"], yva["rate"] = targets(val)
    np.subtract(Xva, mu, out=Xva)
    np.divide(Xva, sd, out=Xva)
    Kva32 = Xva @ Xtr.T
    Kva = Kva32.astype(np.float64)
    del Kva32, Xva
    Kva /= dim
    mm_path = SCRATCH / "xtr.f32"
    mm = np.memmap(mm_path, np.float32, "w+", shape=Xtr.shape)
    mm[:] = Xtr
    mm.flush()
    shape = Xtr.shape
    del Xtr, mm
    print(f"kernel done ({time.time() - t0:.0f} s); LDL^T solve per lambda", flush=True)
    import scipy.linalg as sla
    tg = ("payload", "rate")
    yms = {t: float(ytr[t].mean()) for t in tg}
    Y = np.stack([ytr[t] - yms[t] for t in tg], 1)
    grid, alphas = {t: [] for t in tg}, []
    lams = np.logspace(-4, 2, 13)
    for lam in lams:
        A = np.array(np.memmap(k_path, np.float64, "r", shape=(n_tr, n_tr)))
        A.flat[:: n_tr + 1] += lam
        # A symmetric (A.T is A, F-ordered: no copy). Symmetric LDL^T (sytrf), not Cholesky: the float32
        # kernel is PSD only to rounding, so K + lambda I is indefinite at the smallest lambdas.
        al = sla.solve(A.T, Y, assume_a="sym", overwrite_a=True, check_finite=False)
        del A
        alphas.append(al)
        for j, t in enumerate(tg):
            mse = float(np.mean((Kva @ al[:, j] + yms[t] - yva[t]) ** 2))
            grid[t].append([float(lam), mse])
        print(f"  lambda {lam:.1e}: val MSE payload {grid['payload'][-1][1]:.4f} rate {grid['rate'][-1][1]:.4f} "
              f"({time.time() - t0:.0f} s)", flush=True)
    k_path.unlink()
    Xtr = np.memmap(mm_path, np.float32, "r", shape=shape)
    W, fit = {}, {}
    for j, tgt in enumerate(tg):
        b = int(np.argmin([g[1] for g in grid[tgt]]))
        alpha = alphas[b][:, j]
        W[tgt] = (Xtr.T @ alpha.astype(np.float32)).astype(np.float64) / dim
        fit[tgt] = {"lambda": float(lams[b]), "val_mse": grid[tgt][b][1], "ym": yms[tgt], "grid": grid[tgt],
                    "solver": "symmetric LDL^T solve per lambda (dual ridge)"}
        print(f"{tgt}: lambda {lams[b]:.3g} val MSE {grid[tgt][b][1]:.4f}", flush=True)
    del Kva, Xtr, alphas
    mm_path.unlink()
    Wm = np.stack([W["payload"], W["rate"]], 1)
    ym = np.array([fit["payload"]["ym"], fit["rate"]["ym"]])

    def predict(d: Path, names: list[str]) -> np.ndarray:
        """(n, 2): payload and change-rate estimates x100."""
        out = np.empty((len(names), 2))
        for i in range(0, len(names), 500):
            X = mq.load(d, names[i:i + 500])
            out[i:i + 500] = ((X - mu) / sd).astype(np.float64) @ Wm + ym
        return out

    res = {"estimator": {"payload": {k: v for k, v in fit["payload"].items() if k != "ym"},
                         "rate": {k: v for k, v in fit["rate"].items() if k != "ym"}},
           "n_train": len(train), "n_val": len(val), "accuracy": {}, "calibration": {}, "tests": {}, "rules": {}}

    # ---- accuracy on the release (test names)
    tnames = [n for n in test_all if n in have]
    e = predict(mq.F10 / "cover", tnames)
    res["accuracy"]["cover"] = {"true": 0.0, "payload_mean": float(e[:, 0].mean()), "payload_sd": float(e[:, 0].std()),
                                "rate_mean": float(e[:, 1].mean()), "rate_sd": float(e[:, 1].std())}
    for lv in mq.LEVELS:
        e = predict(mq.F10 / "phasm" / lv, tnames)
        tc = np.array([chg[lv][n] for n in tnames])
        tp = np.array([pay[lv][n] for n in tnames])
        res["accuracy"][lv] = {"rate_true_mean": float(tc.mean()), "rate_mean": float(e[:, 1].mean()),
                               "rate_sd": float(e[:, 1].std()), "rate_mae": float(np.mean(np.abs(e[:, 1] - tc))),
                               "rate_resid_sd": float(np.std(e[:, 1] - tc)),
                               "payload_true_mean": float(tp.mean()), "payload_mean": float(e[:, 0].mean()),
                               "payload_sd": float(e[:, 0].std()), "payload_resid_sd": float(np.std(e[:, 0] - tp))}
        print(f"accuracy {lv}: rate true {tc.mean():.3f} est {e[:, 1].mean():.3f} resid sd {np.std(e[:, 1] - tc):.3f}; "
              f"payload resid sd {np.std(e[:, 0] - tp):.3f}", flush=True)

    # ---- the coder's changes per frame bit vs rate (curve variant), from the training names
    r_tr, c_tr = [], []
    for lv in mq.LEVELS:
        for n in train:
            s = stats[lv][n]
            r_tr.append(int(s["m"]) / int(s["nzac"]))
            c_tr.append(int(s["changes"]) / int(s["m"]))
    lr = np.log(np.array(r_tr))
    coef = np.polyfit(lr, np.array(c_tr), 2)
    cpb = lambda r: np.polyval(coef, np.log(r))  # noqa: E731
    res["calibration"]["curve_coef_log_rate_quadratic"] = [float(x) for x in coef]
    res["calibration"]["curve_cpb_at"] = {f"{r:.2f}": float(cpb(r)) for r in (0.02, 0.05, 0.10, 0.20, 0.40)}

    rng = np.random.default_rng(20261208)       # m4_quant.py's stream: adjacent tests, same order
    rng_x = np.random.default_rng(20261210)     # none-vs-K tests
    chosen = None
    with ProcessPoolExecutor(a.workers) as ex:
        for code, arms in (list(mq.SIZES.items())[:1] if a.smoke else mq.SIZES.items()):
            names = None
            for arm in arms:
                s = {p.stem for p in mq.m4_dir(arm, code, True).glob("*.npy")}
                names = s if names is None else names & s
            vnames = sorted(n for n in names if n in set(val))
            names = sorted(n for n in names if n in set(test_all))
            mprim = {}
            for arm in arms[1:]:
                for n, r in mq.tsv(mq.SM4 / f"stats_{arm}_{code}.tsv").items():
                    mprim.setdefault(mq.stem(n), int(r["m_primary"]))
            sh0 = mq.tsv(mq.S10 / "phasm" / "stats_p1000.tsv")
            for n, r in sh0.items():
                assert mprim.get(mq.stem(n), int(r["m"])) == int(r["m"]), f"{n}: primary differs between arms"
            wb = {arm: wb_table(arm, code) for arm in arms}

            def stat(arm: str, nm: list[str], nz: np.ndarray, est: np.ndarray) -> dict[str, np.ndarray]:
                mp = np.array([mprim[n] for n in nm], dtype=np.float64)
                for n in nm:
                    assert int(wb[arm][n]["m"]) == mprim[n], f"{arm} {n}: white-box m differs from m_primary"
                spi = np.array([float(wb[arm][n]["pi_sum"]) for n in nm])
                return {"payload": est[:, 0] - 100 * mp / nz,
                        "rate_sigma_pi": est[:, 1] - 100 * c_pi * spi / nz,
                        "rate_curve": est[:, 1] - 100 * mp * cpb(mp / nz) / nz}

            # calibration on primary-only validation images (the coercer's own covers): c and the choice
            nzv = np.array(list(ex.map(mq.nzac, [str(mq.m4_dir("sh0", code, False) / f"{n}.jpg") for n in vnames],
                                       chunksize=32)), dtype=np.float64)
            tv = np.array([int(sh0[n + ".jpg" if n + ".jpg" in sh0 else n]["changes"]) for n in vnames], dtype=np.float64)
            spv = np.array([float(wb["sh0"][n]["pi_sum"]) for n in vnames])
            mpv = np.array([mprim[n] for n in vnames], dtype=np.float64)
            c_pi = float(np.median(tv / spv))
            rmse = {"sigma_pi": float(np.sqrt(np.mean((100 * c_pi * spv / nzv - 100 * tv / nzv) ** 2))),
                    "curve": float(np.sqrt(np.mean((100 * mpv * cpb(mpv / nzv) / nzv - 100 * tv / nzv) ** 2)))}
            pick = min(rmse, key=rmse.get)
            chosen = chosen or pick
            res["calibration"][code] = {"n_val": len(vnames), "c_sigma_pi": c_pi,
                                        "val_rmse_expected_rate": rmse, "picked": pick,
                                        "true_rate_val_mean": float(np.mean(100 * tv / nzv))}
            print(f"{code}: c {c_pi:.4f}, val RMSE of E: {rmse} -> {pick}", flush=True)

            d = {}
            for arm in arms:
                nz = np.array(list(ex.map(mq.nzac, [str(mq.m4_dir(arm, code, False) / f"{n}.jpg") for n in names],
                                          chunksize=32)), dtype=np.float64)
                d[arm] = stat(arm, names, nz, predict(mq.m4_dir(arm, code, True), names))
            dv = stat("sh0", vnames, nzv, predict(mq.m4_dir("sh0", code, True), vnames))
            rules = {}
            for v in ("rate_sigma_pi", "rate_curve", "payload"):
                thr = {q: float(np.percentile(dv[v], q)) for q in (95, 99)}
                rules[v] = {"thresholds": thr,
                            "flagged": {arm: {str(q): float(np.mean(d[arm][v] > t)) for q, t in thr.items()} for arm in arms},
                            "d_mean": {arm: float(d[arm][v].mean()) for arm in arms}}
            res["rules"][code] = {"n_val": len(vnames), "variants": rules}
            pairs = [(lo, hi, rng) for lo, hi in zip(arms[:-1], arms[1:])] + [("sh0", hi, rng_x) for hi in arms[2:]]
            for lo, hi, g in pairs:
                n = len(names)
                idxs = [g.integers(0, n, n) for _ in range(a.boot)]
                key = f"{code}_{lo}_vs_{hi}"
                t = {"n": n, "variants": {}}
                bs = {}
                for v in ("rate_sigma_pi", "rate_curve", "payload"):
                    bs[v] = np.array([cs.auc_boot(d[lo][v], d[hi][v], i) for i in idxs])
                    t["variants"][v] = {"auc": cs.auc(d[lo][v], d[hi][v]),
                                        "auc_ci95": [float(np.percentile(bs[v], 2.5)), float(np.percentile(bs[v], 97.5))],
                                        "above_own": float(np.mean(d[hi][v] > d[lo][v]))}
                for v in ("rate_sigma_pi", "rate_curve"):
                    diff = bs[v] - bs["payload"]
                    t["variants"][v]["minus_payload"] = {
                        "dauc": t["variants"][v]["auc"] - t["variants"]["payload"]["auc"],
                        "dauc_ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]}
                res["tests"][key] = t
                print(f"{key}: n {n} " + "  ".join(
                    f"{v} {t['variants'][v]['auc']:.4f} [{t['variants'][v]['auc_ci95'][0]:.4f}, {t['variants'][v]['auc_ci95'][1]:.4f}]"
                    for v in ("rate_sigma_pi", "rate_curve", "payload")), flush=True)

    # headline fields: the variant picked on validation (no shadow data), as m4_quant.json's layout
    res["expected_rate"] = chosen
    res["statistic"] = (f"d = estimated change rate - expected primary change rate (x100 per nzAC of the stego); "
                        f"expected rate variant '{chosen}' (picked by validation RMSE on primary-only images)")
    q = json.loads((HERE.parent / "results" / "m4_quant.json").read_text()) if (HERE.parent / "results" / "m4_quant.json").exists() else {}
    for key, t in res["tests"].items():
        v = t["variants"]["rate_" + chosen]
        t.update({"auc": v["auc"], "auc_ci95": v["auc_ci95"], "above_own": v["above_own"],
                  "minus_payload": v["minus_payload"]})
        if key in q.get("tests", {}):
            t["m4_quant_auc"] = q["tests"][key]["auc"]
            t["payload_reproduces_m4_quant"] = abs(q["tests"][key]["auc"] - t["variants"]["payload"]["auc"]) < 5e-4
    for code, r in res["rules"].items():
        r.update(r["variants"]["rate_" + chosen])
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {a.out}; done in {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
