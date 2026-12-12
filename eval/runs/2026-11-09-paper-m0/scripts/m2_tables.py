"""Markdown tables for RESULTS.md section 11 (plan M2) from results/m2_*.json (queue_m2.py / detect.py).

Tables: 11.3.1 the decoded-JPEG guard (P, Dg, D; D - Dg paired), 11.3.2 exact side information
against plain on the writer covers (X - N paired), with TPR at 1 % FPR, and 11.3.3 the decoded
JPEGs the guard misses (X25 - N20 paired). AUC = mean over 5 folds x 3 seeds; the paired CIs are
detect.py's bootstrap over images. A missing result prints "-".

Usage: python -I m2_tables.py [--results ../results]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DETS = [("hist", "hist"), ("4e", "4e-gray"), ("dctr", "DCTR"), ("gfr", "GFR")]
GRID = ["p0200", "p0500", "p1000", "p1500", "p2000", "p2500", "p3000", "p4000"]
GUARD = ["p2000", "p1000", "p0500"]
MISSED = ["og75-33", "og75-44", "og95-33", "rs95"]


def load(path: Path) -> tuple[dict, dict] | None:
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    return d, d["ens" if "ens" in d else "xgb"]


def auc(b: dict, arm: str) -> str:
    return f"{b[arm]['auc']['mean']:.3f}"


def diff(b: dict, arm: str, ref: str) -> str:
    p = b[f"paired_vs_{ref}"][arm]["dauc"]
    lo, hi = p["ci95"]
    return f"{p['mean']:+.3f} [{lo:+.3f}, {hi:+.3f}]".replace("-", "−")


def pay(code: str) -> str:
    return f"{int(code[1:]) / 10000:.2f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path(__file__).resolve().parent.parent / "results")
    R = ap.parse_args().results

    print("#### 11.3.1 guard\n\n| payload | detector | P | Dg | D | D − Dg [95 % CI] |\n|---|---|---|---|---|---|")
    for c in GUARD:
        for i, (k, name) in enumerate(DETS):
            p, g = load(R / f"m2_gP_{k}_{c}.json"), load(R / f"m2_gD_{k}_{c}.json")
            cells = [auc(p[1], "P") if p else "-"] + ([auc(g[1], "Dg"), auc(g[1], "D"), diff(g[1], "D", "Dg")]
                                                      if g else ["-"] * 3)
            print(f"| {pay(c) if i == 0 else ''} | {name} | " + " | ".join(cells) + " |")

    print("\n#### 11.3.2 exact SI vs plain\n\n| QF | payload | n | hist N / X | 4e-gray N / X | DCTR N / X | GFR N / X "
          "| X − N DCTR [95 % CI] | X − N GFR [95 % CI] |\n|---|---|---|---|---|---|---|---|---|")
    for qf in ("75", "92"):
        for j, c in enumerate(GRID):
            rs = {k: load(R / f"m2_si{qf}_{k}_{c}.json") for k, _ in DETS}
            n = next((f"{r[0]['n_pairs']:,}" for r in rs.values() if r), "-")
            nx = [f"{auc(r[1], 'N')} / {auc(r[1], 'X')}" if r else "-" for r in rs.values()]
            dx = [diff(rs[k][1], "X", "N") if rs[k] else "-" for k in ("dctr", "gfr")]
            print(f"| {qf if j == 0 else ''} | {pay(c)} | {n} | " + " | ".join(nx + dx) + " |")

    print("\n#### 11.3.2 TPR at 1 % FPR\n\n| QF | payload | DCTR N / X | GFR N / X |\n|---|---|---|---|")
    for qf in ("75", "92"):
        for j, c in enumerate(GRID):
            cells = []
            for k in ("dctr", "gfr"):
                r = load(R / f"m2_si{qf}_{k}_{c}.json")
                cells.append(f"{r[1]['N']['tpr']['mean']:.3f} / {r[1]['X']['tpr']['mean']:.3f}" if r else "-")
            print(f"| {qf if j == 0 else ''} | {pay(c)} | " + " | ".join(cells) + " |")

    print("\n#### 11.3.3 missed decodes\n\n| source | detector | N20 | X20 | X25 | X25 − N20 [95 % CI] |\n|---|---|---|---|---|---|")
    for s in MISSED:
        for i, (k, name) in enumerate(DETS):
            r = load(R / f"m2_{s}_{k}.json")
            cells = [auc(r[1], a) for a in ("N20", "X20", "X25")] + [diff(r[1], "X25", "N20")] if r else ["-"] * 4
            print(f"| {s if i == 0 else ''} | {name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
