"""Tables of RESULTS.md §12.4: the coding-loss split at QF95 (M5b), as §8.4 at QF75.

gap  = release − juni-same   (J-UNIWARD with the release's cost input and message length)
rest = release − juni-dmatch (J-UNIWARD at the release's own per-image distortion)
share closed = 1 − rest / gap. Paired AUC differences with the 95 % bootstrap CI over images, from
results/qf95cl_<features>_<code>.json (detect.py, reference arm phasm). juni-pub comes from M5
(results/qf95_<features>_<code>.json); the release's ensembles are refitted per file, so its AUC is
shown from both. The d_sub column is the ensemble's searched subspace size per arm
(release / juni-same / juni-dmatch; searched on the first fold, reused on the other 14 fits).

    python -I scripts/qf95cl_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "results"
FEATS = {"dctr": "DCTR", "gfr": "GFR", "dctrgfr": "DCTR+GFR"}
CODES = {"p1000": "0.10", "p2000": "0.20"}
ARMS = ("phasm", "juni-same", "juni-dmatch")


def ci(x: dict, sign: float = 1.0) -> str:
    m = sign * x["mean"]
    lo, hi = sorted(sign * v for v in x["ci95"])
    return f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]".replace("-", "−")


def main() -> None:
    print("| payload | detector | release | juni-same | juni-dmatch | juni-pub (M5) "
          "| gap: release − juni-same | rest: release − juni-dmatch | share closed | d_sub |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for code, pay in CODES.items():
        for fs, label in FEATS.items():
            j = json.load(open(RES / f"qf95cl_{fs}_{code}.json"))
            e, fits = j["ens"], j["ens_fits"]
            m5 = json.load(open(RES / f"qf95_{fs}_{code}.json"))["ens"]
            auc = {a: e[a]["auc"]["mean"] for a in ARMS}
            pv = e["paired_vs_phasm"]
            gap, rest = -pv["juni-same"]["dauc"]["mean"], -pv["juni-dmatch"]["dauc"]["mean"]
            dsub = " / ".join(str(fits[f"ens_{a}"][0]["d_sub"]) for a in ARMS)
            print(f"| {pay} | {label} | {auc['phasm']:.3f} | {auc['juni-same']:.3f} | {auc['juni-dmatch']:.3f} "
                  f"| {m5['juni-pub']['auc']['mean']:.3f} (release {m5['phasm']['auc']['mean']:.3f}) "
                  f"| {ci(pv['juni-same']['dauc'], -1)} | {ci(pv['juni-dmatch']['dauc'], -1)} "
                  f"| {100 * (1 - rest / gap):.0f} % | {dsub} |")
    print()
    print("ΔP_E (arm − release; > 0 = the arm is harder to detect)")
    print()
    print("| payload | detector | juni-same | juni-dmatch |")
    print("|---|---|---|---|")
    for code, pay in CODES.items():
        for fs, label in FEATS.items():
            pv = json.load(open(RES / f"qf95cl_{fs}_{code}.json"))["ens"]["paired_vs_phasm"]
            print(f"| {pay} | {label} | {ci(pv['juni-same']['dpe'])} | {ci(pv['juni-dmatch']['dpe'])} |")


if __name__ == "__main__":
    main()
