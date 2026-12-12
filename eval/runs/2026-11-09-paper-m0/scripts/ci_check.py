"""The fold-level CI check of RESULTS.md §8.5 (maintainer form 2026-12-08: "the CI check").

The campaign's paired CIs (campaign_stats.py) resample test IMAGES only: they leave out the variance
of training (which images trained each fold's model, the seed). For every paired difference the
statistics already carry the fold-level alternative: the Nadeau-Bengio corrected standard error of
the 15 per-fold differences, sqrt(var * (1/J + n_test/n_train)), J = 15 (Nadeau & Bengio 2003, the
standard correction for k-fold cross-validation). This script reads every results/*.json with paired
differences and reports, per model and arm:
  - the bootstrap 95 % CI of dAUC and its half-width,
  - the Nadeau-Bengio 95 % interval (mean +- t(0.975, 14) se, the paper's multiplier since maintainer
    decision 19, 2026-12-11; 1.96 before) and its half-width, and their ratio,
  - whether the two agree on "differs from 0".
Output: results/ci_check.json and a summary of the claims whose significance depends on the choice.
  python -I scripts/ci_check.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent.parent / "results"


Q95 = 2.1447866879169273  # t(0.975, 14): 15 fold-level differences (paper_ci.py, paper_sources.NB_Q95)


def main() -> int:
    rows = []
    for p in sorted(RES.glob("*.json")):
        try:
            js = json.loads(p.read_text())
        except Exception:
            continue
        if not isinstance(js, dict):
            continue
        for model, r in js.items():
            if not isinstance(r, dict):
                continue
            for key, paired in r.items():
                if not key.startswith("paired_vs_") or not isinstance(paired, dict):
                    continue
                for arm, d in paired.items():
                    da = d.get("dauc", {})
                    if "se_nadeau_bengio" not in da or "ci95" not in da:
                        continue
                    m, ci, se = da["mean"], da["ci95"], da["se_nadeau_bengio"]
                    nb = [m - Q95 * se, m + Q95 * se]
                    bh, nh = (ci[1] - ci[0]) / 2, Q95 * se
                    sig_b, sig_n = ci[0] > 0 or ci[1] < 0, nb[0] > 0 or nb[1] < 0
                    rows.append({"result": p.stem, "model": model, "ref": key[len("paired_vs_"):], "arm": arm,
                                 "dauc": m, "boot_ci": ci, "nb_ci": nb, "boot_half": bh, "nb_half": nh,
                                 "ratio": nh / bh if bh > 0 else float("inf"), "sig_boot": sig_b, "sig_nb": sig_n})
    ratios = np.array([r["ratio"] for r in rows if np.isfinite(r["ratio"])])
    by_model = {}
    for r in rows:
        by_model.setdefault(r["model"], []).append(r["ratio"])
    flips = [r for r in rows if r["sig_boot"] != r["sig_nb"]]
    out = {"n_paired": len(rows), "ratio_nb_to_boot": {"median": float(np.median(ratios)),
                                                       "p10": float(np.percentile(ratios, 10)),
                                                       "p90": float(np.percentile(ratios, 90))},
           "ratio_by_model": {k: {"n": len(v), "median": float(np.median(v))} for k, v in by_model.items()},
           "significant_boot_only": [r for r in flips if r["sig_boot"]],
           "significant_nb_only": [r for r in flips if r["sig_nb"]], "rows": rows}
    (RES / "ci_check.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"{len(rows)} paired differences; NB / bootstrap half-width: median {out['ratio_nb_to_boot']['median']:.2f} "
          f"(10-90 %: {out['ratio_nb_to_boot']['p10']:.2f}-{out['ratio_nb_to_boot']['p90']:.2f})")
    for k, v in out["ratio_by_model"].items():
        print(f"  {k}: n {v['n']}, median ratio {v['median']:.2f}")
    print(f"significant under the bootstrap only: {len(out['significant_boot_only'])}; under NB only: "
          f"{len(out['significant_nb_only'])}")
    for r in out["significant_boot_only"]:
        print(f"  {r['result']} {r['model']} {r['arm']}-{r['ref']}: dAUC {r['dauc']:+.4f} boot "
              f"[{r['boot_ci'][0]:+.4f}, {r['boot_ci'][1]:+.4f}] NB [{r['nb_ci'][0]:+.4f}, {r['nb_ci'][1]:+.4f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
