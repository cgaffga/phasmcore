"""Cross-source detection with the rich features (plan M5: BOSSbase <-> ALASKA-2, both directions,
frame-exact sets; replaces the old Table VII). Maintainer form 2026-12-08.

The Kodovsky FLD ensemble (kodovsky_ensemble.py, as detect.py's "ens") is trained on ALL pairs of
the source set (cover vs one stego arm at one payload) and applied to every pair of the target set,
which it never saw. d_sub is searched once, on the first seed of the first arm given (the reference),
and reused for every other fit of the call (the d_sub rule of RESULTS.md §13). 3 seeds (2026, 12345,
99); a seed's target scores are the ensemble's decision values.

Reported per arm (target side): AUC (mean over seeds) with a 95 % bootstrap CI over target images
(one resample of the images per replicate, applied to every seed; campaign_stats.auc_boot), P_E at
the trained rule (decision value 0: the ensemble's majority vote, fixed before the target is seen),
and the share of target images whose stego scores above its own cover. Paired: arm - reference on
the same target images, dAUC and dP_E with the same resamples.

  cross_detect.py --out results/x.json --src-cover D --tgt-cover D
                  --arm phasm=<src stego feat dir>:<tgt stego feat dir> --arm juni-pub=...:...
                  [--boot 1000] [--seeds 2026,12345,99]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import campaign_stats as cs  # noqa: E402
import kodovsky_ensemble as ke  # noqa: E402


def load(d: Path, names: list[str]) -> np.ndarray:
    return np.stack([np.load(d / f"{n}.npy") for n in names]).astype(np.float32)


def names_of(d: Path) -> set[str]:
    return {p.stem for p in d.glob("*.npy")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--src-cover", type=Path, required=True)
    ap.add_argument("--tgt-cover", type=Path, required=True)
    ap.add_argument("--arm", action="append", required=True, help="label=<src stego dir>:<tgt stego dir>")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seeds", default="2026,12345,99")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    arms = []
    for spec in a.arm:
        lab, dirs = spec.split("=", 1)
        s, t = dirs.split(":", 1)
        arms.append((lab, Path(s), Path(t)))
    src_c, tgt_c = names_of(a.src_cover), names_of(a.tgt_cover)
    # the same images for every arm on each side (excluded covers differ per payload, not per arm)
    src_n = sorted(set.intersection(src_c, *[names_of(s) for _, s, _ in arms]))
    tgt_n = sorted(set.intersection(tgt_c, *[names_of(t) for _, _, t in arms]))
    Xc_s, Xc_t = load(a.src_cover, src_n), load(a.tgt_cover, tgt_n)
    res = {"n_src": len(src_n), "n_tgt": len(tgt_n), "seeds": seeds, "reference": arms[0][0], "arms": {}}
    d_sub = None
    scores = {}
    for lab, sdir, tdir in arms:
        Xs_s, Xs_t = load(sdir, src_n), load(tdir, tgt_n)
        per = []
        for seed in seeds:
            t0 = time.time()
            ens = ke.fit(Xc_s, Xs_s, seed, d_sub=d_sub)
            if d_sub is None:
                d_sub = ens.d_sub
                res["d_sub"] = d_sub
            per.append((ens.score(Xc_t), ens.score(Xs_t)))
            print(f"{lab} seed {seed}: d_sub {ens.d_sub}, L {ens.L}, oob {ens.oob:.4f}, "
                  f"target AUC {cs.auc(*per[-1]):.4f} ({time.time() - t0:.0f} s)", flush=True)
        scores[lab] = per
    rng = np.random.default_rng(7)
    n = len(tgt_n)
    labs = [x[0] for x in arms]
    boot = np.zeros((a.boot, len(labs), 2))
    for b in range(a.boot):
        i = rng.integers(0, n, n)
        for k, lab in enumerate(labs):
            boot[b, k, 0] = np.mean([cs.auc_boot(c, s, i) for c, s in scores[lab]])
            boot[b, k, 1] = np.mean([cs.pe_at(c[i], s[i], 0.0) for c, s in scores[lab]])
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    for k, lab in enumerate(labs):
        per = scores[lab]
        res["arms"][lab] = {"auc": float(np.mean([cs.auc(c, s) for c, s in per])), "auc_ci95": ci(boot[:, k, 0]),
                            "auc_per_seed": [cs.auc(c, s) for c, s in per],
                            "pe": float(np.mean([cs.pe_at(c, s, 0.0) for c, s in per])), "pe_ci95": ci(boot[:, k, 1]),
                            "stego_above_own_cover": float(np.mean([np.mean(s > c) for c, s in per]))}
        if k:
            res["arms"][lab]["paired_vs_ref"] = {
                "dauc": res["arms"][lab]["auc"] - res["arms"][labs[0]]["auc"], "dauc_ci95": ci(boot[:, k, 0] - boot[:, 0, 0]),
                "dpe": res["arms"][lab]["pe"] - res["arms"][labs[0]]["pe"], "dpe_ci95": ci(boot[:, k, 1] - boot[:, 0, 1])}
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    for lab in labs:
        r = res["arms"][lab]
        print(f"{a.out.stem} {lab}: AUC {r['auc']:.4f} [{r['auc_ci95'][0]:.4f}, {r['auc_ci95'][1]:.4f}]  "
              f"P_E {r['pe']:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
