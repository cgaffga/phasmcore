"""Markdown tables for RESULTS.md section 12 (plan M5, BOSSbase QF95) from results/qf95_*.json
(queue_qf95.py / detect.py), next to the QF75 numbers of sections 7 and 8.

Tables: AUC by payload and detector for the release and J-UNIWARD (published code) at QF95, with
the release's QF75 AUC; the paired difference juni-pub - release at QF95 and at QF75 (dAUC, and
dP_E for the ensembles); TPR at 1 % FPR at QF95. AUC = mean over 5 folds x 3 seeds; the paired CIs
are detect.py's bootstrap over images. QF75 sources: results/<det>10k_sim_<code>.json, else
<det>10k_simgrid_<code>.json (hist, 4e-gray). A missing result prints blank.

Usage: python -I qf95_tables.py [--results ../results]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DETS = [("hist", "hist (XGB)"), ("4e", "4e-gray (XGB)"), ("dctr", "DCTR"), ("gfr", "GFR"),
        ("dctrgfr", "DCTR+GFR")]
GRID = ["empty", "p0200", "p0500", "p1000", "p1500", "p2000", "p3000", "p4000"]
REF, ARM = "phasm", "juni-pub"


def block(path: Path) -> tuple[dict, dict] | None:
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    b = d.get("ens") or d.get("xgb")
    if b is None or REF not in b or ARM not in b:
        return None
    return d, b


def q95(res: Path, det: str, code: str):
    return block(res / f"qf95_{det}_{code}.json")


def q75(res: Path, det: str, code: str):
    for kind in ("sim", "simgrid"):
        r = block(res / f"{det}10k_{kind}_{code}.json")
        if r:
            return r
    return None


def pay(code: str) -> str:
    return "empty" if code == "empty" else f"{int(code[1:]) / 10000:.2f}"


def m(x: float, nd: int = 3, sign: bool = False) -> str:
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace("-", "−")


def ci(p: dict, nd: int = 4) -> str:
    lo, hi = p["ci95"]
    return f"{m(p['mean'], nd, True)} [{m(lo, nd, True)}, {m(hi, nd, True)}]"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path(__file__).resolve().parent.parent / "results")
    res = ap.parse_args().results

    print("\n#### AUC (QF95; the release's QF75 AUC in brackets)\n")
    print("| payload | n | arm | " + " | ".join(n for _, n in DETS) + " |")
    print("|---|---|---|" + "---|" * len(DETS))
    for code in GRID:
        ns = [r[0]["n_pairs"] for det, _ in DETS if (r := q95(res, det, code))]
        n = f"{ns[0]:,}" if ns else ""
        for arm in (REF, ARM):
            cells = []
            for det, _ in DETS:
                r = q95(res, det, code)
                if not r:
                    cells.append("")
                    continue
                c = m(r[1][arm]["auc"]["mean"])
                if arm == REF and (r75 := q75(res, det, code)):
                    c += f" ({m(r75[1][REF]['auc']['mean'])})"
                cells.append(c)
            lab = "release" if arm == REF else "juni-pub"
            print(f"| {pay(code) if arm == REF else ''} | {n if arm == REF else ''} | {lab} | " + " | ".join(cells) + " |")

    print("\n#### Paired ΔAUC, juni-pub − release (QF95 | QF75)\n")
    print("| payload | detector | QF95 ΔAUC | QF75 ΔAUC | QF95 ΔP_E | QF75 ΔP_E |")
    print("|---|---|---|---|---|---|")
    for code in GRID:
        for det, name in DETS:
            r = q95(res, det, code)
            if not r:
                continue
            p95 = r[1][f"paired_vs_{REF}"][ARM]
            r75 = q75(res, det, code)
            p75 = r75[1][f"paired_vs_{REF}"][ARM] if r75 else None
            row = [pay(code), name, ci(p95["dauc"]), ci(p75["dauc"]) if p75 else "",
                   ci(p95["dpe"]) if "dpe" in p95 else "",
                   ci(p75["dpe"]) if p75 and "dpe" in p75 else ""]
            print("| " + " | ".join(row) + " |")

    print("\n#### TPR at 1 % FPR (QF95, release / juni-pub)\n")
    print("| payload | " + " | ".join(n for _, n in DETS) + " |")
    print("|---|" + "---|" * len(DETS))
    for code in GRID:
        cells = []
        for det, _ in DETS:
            r = q95(res, det, code)
            t = r and r[1][REF].get("tpr")
            cells.append(f"{m(r[1][REF]['tpr']['mean'])} / {m(r[1][ARM]['tpr']['mean'])}" if t else "")
        print(f"| {pay(code)} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
