"""G4 analysis: per h and payload, paired per-image ratios of the encoder's distortion and change
count to h = 9 and to h = 7 (median, 95 % percentile bootstrap over images, 4000 resamples,
seed 20261210), the ratio of totals, D/bound, wall time (sanity only), idle positions, and the
h = 9 byte identity against the campaign's release set (P1)."""
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np

RUN = Path("/Volumes/EXTDISK/tmp/phasm-marketing/gaps/hsweep/run")
S = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign/sets/boss75-10k/phasm")
OUT = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0/results/m7_hsweep.json")
HS = ["7", "8", "9", "10", "11", "12"]
CODES = ["p0500", "p1000", "p2000"]
B = 4000
rng = np.random.default_rng(20261210)

with open(RUN / "per_image.tsv") as f:
    rows = list(csv.DictReader(f, delimiter="\t"))
by = {(r["h"], r["code"], r["name"]): r for r in rows}
names_all = sorted({r["name"] for r in rows}, key=int)


def ci_med(x):
    idx = rng.integers(0, len(x), size=(B, len(x)))
    return [float(v) for v in np.percentile(np.median(x[idx], axis=1), [2.5, 97.5])]


def ci_tot(a, b):
    idx = rng.integers(0, len(a), size=(B, len(a)))
    return [float(v) for v in np.percentile(a[idx].sum(1) / b[idx].sum(1), [2.5, 97.5])]


out = {"binary": "campaign/abl5/target/release/phasm (sha256 8faf5ce7ca1d5177eca6f38cf708c6d4ab006354693ca1bd26e6763ca6694b1e), "
                 "v0.6.0 + knobs-v0.6.0 + m2-guard + m9-nodummywet + knobs-m7-hsweep.patch; PHASM_EVAL_STC_H=<h>",
       "covers": "BOSSbase QF75, random subset (subset400.txt: random.Random(20261210).sample of the 9,810 names that carry "
                 "0.05/0.10/0.20), messages exactly as gen_exact.py (seed 2026)",
       "distortion": "encoder's own sum of rho over the applied changes (unrounded J-UNIWARD, v3stats 'distortion'); "
                     "the costs do not depend on h, so ratios across h compare the coder only",
       "decodability": "not tested: the decoder reads h = 9; only h = 9 output is a valid stego",
       "bootstrap": f"percentile, {B} resamples over images, seed 20261210",
       "by_payload": {}, "checks": {}}
for code in CODES:
    names = [n for n in names_all if all((h, code, n) in by for h in HS)]
    g = lambda h, k: np.array([float(by[(h, code, n)][k]) for n in names])
    D = {h: g(h, "distortion") for h in HS}; Ch = {h: g(h, "changes") for h in HS}
    bound = g("9", "bound")
    res = {"n": len(names)}
    for h in HS:
        e = {}
        for ref in ("9", "7"):
            rd, rc = D[h] / D[ref], Ch[h] / Ch[ref]
            e[f"dist_ratio_to_h{ref}_median"] = float(np.median(rd))
            e[f"dist_ratio_to_h{ref}_median_ci95"] = ci_med(rd)
            e[f"dist_ratio_to_h{ref}_totals"] = float(D[h].sum() / D[ref].sum())
            e[f"dist_ratio_to_h{ref}_totals_ci95"] = ci_tot(D[h], D[ref])
            e[f"changes_ratio_to_h{ref}_median"] = float(np.median(rc))
            e[f"changes_ratio_to_h{ref}_median_ci95"] = ci_med(rc)
            e[f"changes_ratio_to_h{ref}_totals"] = float(Ch[h].sum() / Ch[ref].sum())
        db = D[h] / bound
        e["d_over_bound_median"] = float(np.median(db)); e["d_over_bound_median_ci95"] = ci_med(db)
        e["changes_per_bit_median"] = float(np.median(Ch[h] / g(h, "m")))
        e["wall_s_median_sanity"] = float(np.median(g(h, "secs")))
        e["idle_positions_total"] = int(g(h, "idle1").sum() + g(h, "idle2").sum())
        res[f"h{h}"] = e
    out["by_payload"][code] = res
# checks
ok = tot = 0
for (h, code, n), r in by.items():
    if h == "9":
        tot += 1
        ok += r["sha256"] == hashlib.sha256((S / code / f"{n}.jpg").read_bytes()).hexdigest()
out["checks"]["h9_byte_identical_to_campaign_release_set_P1"] = f"{ok}/{tot}"
out["checks"]["idle_positions_all_rows"] = int(sum(int(r["idle1"]) + int(r["idle2"]) for r in rows))
out["checks"]["rows"] = len(rows)
OUT.write_text(json.dumps(out, indent=1))
for code in CODES:
    res = out["by_payload"][code]
    print(f"== {code} n={res['n']}")
    print("h | D/D9 med [CI] | D/D9 totals | D/D7 med [CI] | D/D7 tot | C/C9 med | C/C7 med | D/bound | chg/bit | wall s")
    for h in HS:
        e = res[f"h{h}"]
        print(f"{h:>2} | {e['dist_ratio_to_h9_median']:.4f} [{e['dist_ratio_to_h9_median_ci95'][0]:.4f}, {e['dist_ratio_to_h9_median_ci95'][1]:.4f}] | "
              f"{e['dist_ratio_to_h9_totals']:.4f} | {e['dist_ratio_to_h7_median']:.4f} [{e['dist_ratio_to_h7_median_ci95'][0]:.4f}, {e['dist_ratio_to_h7_median_ci95'][1]:.4f}] | "
              f"{e['dist_ratio_to_h7_totals']:.4f} | {e['changes_ratio_to_h9_median']:.4f} | {e['changes_ratio_to_h7_median']:.4f} | "
              f"{e['d_over_bound_median']:.4f} | {e['changes_per_bit_median']:.4f} | {e['wall_s_median_sanity']:.2f}")
print(out["checks"])
