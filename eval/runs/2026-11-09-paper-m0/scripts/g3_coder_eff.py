"""G3: coder efficiency (m0 RESULTS §3 method) on all 10k BOSSbase QF75 sets.
D/bound = encoder distortion / core's bound_distortion per image (stats_<code>.tsv), median over
images; chg/bit = changes / m per image, median. Same method reproduces §3 on boss75-1500 exactly."""
import csv, json, sys
from pathlib import Path
import numpy as np

S = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign/sets")
RUN = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0")
OUT = RUN / "results" / "coder_eff_10k.json"
CODES = ["empty", "p0200", "p0500", "p1000", "p1500", "p2000", "p3000", "p4000"]
SUB1500 = {ln.strip().removesuffix(".jpg") for ln in (RUN / "cover1500.txt").read_text().split() if ln.strip()}
rng = np.random.default_rng(20261210)
B = 2000


def load(p):
    with open(p) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def summ(rows):
    d = np.array([float(r["distortion"]) for r in rows]); b = np.array([float(r["bound"]) for r in rows])
    c = np.array([float(r["changes"]) for r in rows]); m = np.array([float(r["m"]) for r in rows])
    c2 = np.array([float(r["changes2"]) for r in rows])
    rat, cpb = d / b, c / m
    idx = rng.integers(0, len(rat), size=(B, len(rat)))
    med_bs = np.median(rat[idx], axis=1)
    cpb_bs = np.median(cpb[idx], axis=1)
    q = lambda v, a: [float(x) for x in np.percentile(v, a)]
    return {
        "n": len(rows),
        "d_over_bound_median": float(np.median(rat)),
        "d_over_bound_median_ci95": q(med_bs, [2.5, 97.5]),
        "d_over_bound_iqr": q(rat, [25, 75]),
        "d_over_bound_p5_p95": q(rat, [5, 95]),
        "d_over_bound_mean": float(rat.mean()),
        "d_over_bound_ratio_of_sums": float(d.sum() / b.sum()),
        "changes_per_bit_median": float(np.median(cpb)),
        "changes_per_bit_median_ci95": q(cpb_bs, [2.5, 97.5]),
        "changes_per_bit_iqr": q(cpb, [25, 75]),
        "changes_per_bit_ratio_of_sums": float(c.sum() / m.sum()),
        "layer2_share_median": float(np.median(c2 / np.maximum(c, 1))),
        "rate_median": float(np.median(m / np.array([float(r["nzac"]) for r in rows]))),
    }


out = {"method": "per image: D/bound = distortion / bound (core's bound_distortion on the encoder's own strided "
                  "cost subsample), chg/bit = changes / m (frame bits); median over images, IQR = 25-75th "
                  "percentile over images, CI = 95 % percentile bootstrap of the median over images (2000 "
                  "resamples, seed 20261210). Same definition reproduces RESULTS §3 on sets/boss75-1500 to the "
                  "last digit.",
       "source": "campaign/sets/boss75-10k/<arm>/stats_<code>.tsv (release = phasm, binary P1 sha256 69b5501e...; "
                 "nomix/nopair/rclamp/round = ablation build cea1b220...)",
       "release": {}, "release_1500_subset_in_10k": {}, "release_other_8500": {}, "release_1500_sets": {},
       "arms_p2000_10k": {}}
for code in CODES:
    rows = load(S / "boss75-10k/phasm" / f"stats_{code}.tsv")
    out["release"][code] = summ(rows)
    out["release_1500_subset_in_10k"][code] = summ([r for r in rows if r["name"] in SUB1500])
    out["release_other_8500"][code] = summ([r for r in rows if r["name"] not in SUB1500])
    p15 = S / "boss75-1500/phasm" / f"stats_{code}.tsv"
    if p15.exists():
        out["release_1500_sets"][code] = summ(load(p15))
for arm in ["nomix", "nopair", "rclamp", "round"]:
    out["arms_p2000_10k"][arm] = summ(load(S / "boss75-10k" / arm / "stats_p2000.tsv"))
# paired: does the 10k set reproduce the 1500 set's stats image for image?
r10 = {r["name"]: r for r in load(S / "boss75-10k/phasm/stats_p2000.tsv")}
r15 = load(S / "boss75-1500/phasm/stats_p2000.tsv")
same = sum(all(r10[r["name"]][k] == r[k] for k in ("m", "changes", "changes2", "distortion", "bound")) for r in r15)
out["check_1500_rows_identical_in_10k_p2000"] = f"{same}/{len(r15)}"
OUT.write_text(json.dumps(out, indent=1))
print("payload n | 10k D/b med [CI] IQR | chg/bit med IQR | 1500 D/b, chg/bit | other-8500 D/b")
for code in CODES:
    a, s, o = out["release"][code], out["release_1500_sets"].get(code), out["release_other_8500"][code]
    print(f"{code:6} {a['n']:5d} | {a['d_over_bound_median']:.4f} [{a['d_over_bound_median_ci95'][0]:.4f},{a['d_over_bound_median_ci95'][1]:.4f}]"
          f" IQR {a['d_over_bound_iqr'][0]:.3f}-{a['d_over_bound_iqr'][1]:.3f} | {a['changes_per_bit_median']:.4f}"
          f" IQR {a['changes_per_bit_iqr'][0]:.3f}-{a['changes_per_bit_iqr'][1]:.3f} | "
          f"{s['d_over_bound_median']:.4f} {s['changes_per_bit_median']:.4f} (n {s['n']}) | {o['d_over_bound_median']:.4f} {o['changes_per_bit_median']:.4f}")
for arm, a in out["arms_p2000_10k"].items():
    print(arm, a["n"], f"{a['d_over_bound_median']:.4f}", a["d_over_bound_iqr"], f"{a['changes_per_bit_median']:.4f}")
print(out["check_1500_rows_identical_in_10k_p2000"])
