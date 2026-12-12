"""Statistics of the random-key SRNet check (maintainer decision 2026-12-10).

Question: every campaign stego set used one passphrase (and PHASM_DETERMINISTIC_SEED), so every cover
shares the keyed order, the bit-plane pairs and the STC matrices. Feature detectors are
position-free; a CNN might learn key-specific structure and so overstate detectability.
Runs (seed 42, 30 epochs, init phasm-p3000-s42 best.pt, effective lr 1e-4, the SRNet split):
- fixed key:  phasm-p2000-s42     (stego campaign/sets/boss75-10k/phasm/p2000, one passphrase);
- random key: phasm-rk-p2000-s42  (stego campaign/sets/boss75-10k/phasm-rk/p2000, gen_exact.py
  --passphrase-seed 20261210: passphrase = sha256("phasm-paper-campaign/random-key|20261210|<stem>")
  hex, first 32 digits; same binary, messages, salt/nonce seed and covers).
Cross (randomkey_cross.py): each model on the other set's test stego (the covers are the same).

Scores: logit differences d = z1 - z0 (test_logits.json, cross_logits.json); rule d >= 0 (= P >= 0.5).
Per arm on the common test names: AUC, P_E at the rule, P_E(min) (min over thresholds on the test
set, biased low; null floor for this n from campaign_stats.pe_min_null), TPR at FPR <= 1e-2 and 1e-3
(threshold from the arm's own covers, re-derived in every replicate), each with a 95 % bootstrap CI
over test images. Paired differences: one resample of the images per replicate applied to every arm
(campaign_stats.auc_boot, the fixed bootstrap), as srnet_stats.paired; plus dP_E(min).
The CIs resample test images only, not training runs: context in the output gives the seed spread of
the fixed-key run (seeds 42/43/44, srnet_stats.json) and the M7 matched same-init runs at 0.20
(srnet_m7_stats.json), i.e. how far one retraining moves the AUC.

Usage: randomkey_stats.py [--boot 1000] [--out ../results/srnet_randomkey_check.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "2026-11-09-paper-m0" / "scripts"))
from campaign_stats import auc, auc_boot, pe_at, pe_min, pe_min_null, thr_fpr  # noqa: E402

RUNS = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign/srnet/runs")
RES = Path(__file__).resolve().parent.parent / "results"
OUT = RES / "srnet_randomkey_check.json"
FIXED, RK = "phasm-p2000-s42", "phasm-rk-p2000-s42"
ARMS = {  # arm: (model run, description)
    "fixed": (FIXED, "fixed-key model on fixed-key stego (the campaign's run)"),
    "rk": (RK, "random-key model on random-key stego"),
    "fixed_model_rk_stego": (FIXED, "fixed-key model on random-key stego (cross)"),
    "rk_model_fixed_stego": (RK, "random-key model on fixed-key stego (cross)"),
}
DIFFS = {  # x - ref
    "rk_minus_fixed": ("rk", "fixed"),
    "fixed_model_rk_minus_own_stego": ("fixed_model_rk_stego", "fixed"),
    "rk_model_fixed_minus_own_stego": ("rk_model_fixed_stego", "rk"),
}
METRICS = ("auc", "pe", "pe_min", "tpr_1e-2")


def tpr_at(neg, pos, level):
    return float((pos > thr_fpr(neg, level)).mean())


def ci(v):
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def rows_of(arm: str) -> dict[str, tuple[float, float]]:
    if arm in ("fixed", "rk"):
        rows = json.loads((RUNS / ARMS[arm][0] / "test_logits.json").read_text())
    else:
        cl = RUNS / RK / "cross_logits.json"
        if not cl.exists():
            return {}
        key = {"fixed_model_rk_stego": "fixed_model_on_rk_stego", "rk_model_fixed_stego": "rk_model_on_fixed_stego"}[arm]
        rows = json.loads(cl.read_text())[key]
    return {r[0]: (float(r[1]), float(r[2])) for r in rows}


def metrics(neg, pos, idx=None) -> dict:
    if idx is None:
        return {"auc": auc(neg, pos), "pe": pe_at(neg, pos, 0.0), "pe_min": pe_min(neg, pos)[0],
                "tpr_1e-2": tpr_at(neg, pos, 1e-2)}
    n_, p_ = neg[idx], pos[idx]
    return {"auc": auc_boot(neg, pos, idx), "pe": pe_at(n_, p_, 0.0), "pe_min": pe_min(n_, p_)[0],
            "tpr_1e-2": tpr_at(n_, p_, 1e-2)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    data = {arm: rows_of(arm) for arm in ARMS}
    data = {k: v for k, v in data.items() if v}
    names = sorted(set.intersection(*(set(v) for v in data.values())))
    n = len(names)
    arr = {arm: (np.array([d[k][0] for k in names]), np.array([d[k][1] for k in names])) for arm, d in data.items()}
    point = {arm: metrics(*arr[arm]) for arm in arr}
    rng = np.random.default_rng(7)
    boots = {arm: {m: [] for m in METRICS} for arm in arr}
    for _ in range(a.boot):
        i = rng.integers(0, n, n)
        for arm in arr:
            for m, v in metrics(*arr[arm], i).items():
                boots[arm][m].append(v)
    runs = {}
    for arm in arr:
        r = {"model_run": ARMS[arm][0], "what": ARMS[arm][1], "n": n}
        for m in METRICS:
            r[m], r[f"{m}_ci"] = point[arm][m], ci(boots[arm][m])
        r["tpr_1e-3"] = tpr_at(*arr[arm], 1e-3)
        if arm in ("fixed", "rk"):
            res = json.loads((RUNS / ARMS[arm][0] / "results.json").read_text())
            cfg = json.loads((RUNS / ARMS[arm][0] / "config.json").read_text())
            r.update(best_epoch=res["best_epoch"], best_val_pe=res["best_val_pe"], epochs=len(res["history"]),
                     test_pe_at_0_5_stored=res["test_pe_at_0.5"], stego_dir=cfg["args"]["stego_dir"],
                     init_from=cfg["args"]["init_from"], effective_lr=cfg["effective_lr"], pairs=cfg["pairs"],
                     train_hours=sum(h["epoch_seconds"] for h in res["history"]) / 3600)
        runs[arm] = r
    diffs = {}
    for key, (x, ref) in DIFFS.items():
        if x not in arr or ref not in arr:
            continue
        d = {"x": x, "ref": ref, "n": n}
        for m in METRICS:
            d[f"d{m}"] = point[x][m] - point[ref][m]
            d[f"d{m}_ci"] = ci(np.array(boots[x][m]) - np.array(boots[ref][m]))
        diffs[key] = d
    # the stored campaign numbers must be reproduced for the fixed-key run
    st = json.loads((RES / "srnet_stats.json").read_text())["runs"][FIXED]
    assert abs(st["auc"] - runs["fixed"]["auc"]) < 1e-12 and abs(st["pe_min"] - runs["fixed"]["pe_min"]) < 1e-12
    assert abs(st["tpr_1e-2"] - runs["fixed"]["tpr_1e-2"]) < 1e-12 and n == st["n"]
    m7 = json.loads((RES / "srnet_m7_stats.json").read_text())["paired_vs_release"]
    context = {
        "seed_spread_fixed_key_p2000": json.loads((RES / "srnet_stats.json").read_text())["across_seeds"]["phasm-p2000"],
        "m7_same_init_runs_dauc_vs_release": {k: {"dauc": v["dauc"], "dauc_ci": v["dauc_ci"]} for k, v in m7.items()},
        "pe_min_null_floor": pe_min_null(n),
    }
    out = {"boot": a.boot, "n_common_test_pairs": n, "runs": runs, "paired": diffs, "context": context,
           "set": {"random_key": "campaign/sets/boss75-10k/phasm-rk/p2000",
                   "passphrase": "sha256('phasm-paper-campaign/random-key|20261210|<cover stem>').hexdigest()[:32]",
                   "generator": "2026-11-09-paper-m0/scripts/gen_exact.py --passphrase-seed 20261210 (P1, "
                                "PHASM_DETERMINISTIC_SEED=2026, message seed 2026, as the fixed-key set)"}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")

    def f(x, c, nd=3, sign=False):
        fmt = f"{{:{'+' if sign else ''}.{nd}f}}"
        return f"{fmt.format(x)} [{fmt.format(c[0])}, {fmt.format(c[1])}]"
    print(f"n = {n} test pairs; P_E(min) null floor {context['pe_min_null_floor']}\n")
    print("| arm | AUC | P_E(0.5) | P_E(min) | TPR@1e-2 | TPR@1e-3 |\n|---|---|---|---|---|---|")
    for arm, r in runs.items():
        print(f"| {r['what']} | {f(r['auc'], r['auc_ci'])} | {f(r['pe'], r['pe_ci'])} | {f(r['pe_min'], r['pe_min_ci'])} | "
              f"{f(r['tpr_1e-2'], r['tpr_1e-2_ci'])} | {r['tpr_1e-3']:.4f} |")
    print("\n| difference | dAUC | dP_E(0.5) | dP_E(min) | dTPR@1e-2 |\n|---|---|---|---|---|")
    for k, d in diffs.items():
        print(f"| {k} | {f(d['dauc'], d['dauc_ci'], 4, True)} | {f(d['dpe'], d['dpe_ci'], 4, True)} | "
              f"{f(d['dpe_min'], d['dpe_min_ci'], 4, True)} | {f(d['dtpr_1e-2'], d['dtpr_1e-2_ci'], 3, True)} |")
    sp = context["seed_spread_fixed_key_p2000"]
    print(f"\ncontext: fixed-key AUC over seeds {sp['seeds']}: {sp['auc_mean']:.3f} ± {sp['auc_sd']:.3f}; "
          "M7 same-init dAUC: " + ", ".join(f"{k} {v['dauc']:+.4f}" for k, v in context["m7_same_init_runs_dauc_vs_release"].items()))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
