"""Table of the M6 square-root-law check (run_m6_sqrt.sh). Per crop size and payload law it prints:
- the median nzAC of the covers;
- the median rate (frame bits per nzAC);
- AUC and P_E of the DCTR+GFR ensemble (cover vs stego), with CIs;
- the paired dAUC against s3 on the same images.
The square-root law predicts flat AUC across sizes for s3 / s6 and a rising AUC for c05.
  python -I scripts/m6_sqrt_table.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

C = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign")
RES = Path(__file__).resolve().parent.parent / "results"


def column(size: int, name: str, key: str) -> list[float]:
    p = C / "sets/m6sqrt" / f"stats_{size}_{name}.tsv"
    return sorted(float(r[key]) for r in csv.DictReader(open(p), delimiter="\t"))


def median(v: list[float]) -> float:
    return v[len(v) // 2]


def main() -> None:
    print("| crop | median nzAC | law | median bits/nzAC | AUC [95 % CI] | P_E | dAUC vs s3 [95 % CI] |")
    print("|---|---|---|---|---|---|---|")
    for size in (256, 512, 1024, 2048):
        p = RES / f"m6sqrt_{size}.json"
        if not p.exists():
            continue
        e = json.load(open(p))["ens"]
        nz = median(column(size, "s3", "nzac"))
        for name in ("s3", "s6", "c05"):
            a = e[name]["auc"]
            pe = e[name]["pe"]
            pe_v = pe["mean"] if isinstance(pe, dict) else pe
            d = e.get("paired_vs_s3", {}).get(name)
            ds = (f"{d['dauc']['mean']:+.3f} [{d['dauc']['ci95'][0]:+.3f}, {d['dauc']['ci95'][1]:+.3f}]"
                  if d else "(reference)")
            print(f"| {size}² | {nz:,.0f} | {name} | {median(column(size, name, 'p')):.4f} | "
                  f"{a['mean']:.3f} [{a['ci95'][0]:.3f}, {a['ci95'][1]:.3f}] | {pe_v:.3f} | {ds} |")


if __name__ == "__main__":
    main()
