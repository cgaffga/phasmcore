"""Tables of the d_sub sensitivity check (scripts/run_dsub_check.sh, RESULTS.md §12.4).

Per QF (75, 95) and feature set (GFR, DCTR+GFR) at payload 0.20: the per-arm d_sub search of the
earlier runs against one d_sub for all arms (1000, 2000). AUC per arm, the paired differences to
the release (juni-pub − release, the headline; gap = release − juni-same; rest = release −
juni-dmatch) with 95 % CIs, and share closed = 1 − rest / gap.

Searched rows come from the earlier files: QF75 <fs>10k_sim_p2000.json (all four arms, 9,992
images); QF95 qf95_<fs>_p2000.json (phasm, juni-pub) and qf95cl_<fs>_p2000.json (phasm,
juni-same, juni-dmatch; the release's ensemble is refitted there, so its AUC shows both).

    python -I scripts/dsub_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "results"
FEATS = {"dctrgfr": "DCTR+GFR", "gfr": "GFR"}
ARMS = ("phasm", "juni-pub", "juni-same", "juni-dmatch")


def load(p: Path):
    return json.load(open(p)) if p.exists() else None


def ci(x: dict, sign: float = 1.0) -> str:
    m = sign * x["mean"]
    lo, hi = sorted(sign * v for v in x["ci95"])
    return f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]".replace("-", "−")


def rows(qf: int, fs: str):
    """(label, {arm: auc}, {arm: paired dauc vs phasm}, {arm: d_sub})"""
    out = []
    if qf == 75:
        j = load(RES / f"{fs}10k_sim_p2000.json")
        if j:
            e = j["ens"]
            out.append(("searched", {a: e[a]["auc"]["mean"] for a in ARMS},
                        {a: e["paired_vs_phasm"][a]["dauc"] for a in ARMS[1:]},
                        {a: j["ens_fits"][f"ens_{a}"][0]["d_sub"] for a in ARMS}))
    else:
        j1, j2 = load(RES / f"qf95_{fs}_p2000.json"), load(RES / f"qf95cl_{fs}_p2000.json")
        if j1 and j2:
            e1, e2 = j1["ens"], j2["ens"]
            auc = {"phasm": e1["phasm"]["auc"]["mean"], "juni-pub": e1["juni-pub"]["auc"]["mean"],
                   "juni-same": e2["juni-same"]["auc"]["mean"], "juni-dmatch": e2["juni-dmatch"]["auc"]["mean"]}
            d = {"juni-pub": e1["paired_vs_phasm"]["juni-pub"]["dauc"],
                 "juni-same": e2["paired_vs_phasm"]["juni-same"]["dauc"],
                 "juni-dmatch": e2["paired_vs_phasm"]["juni-dmatch"]["dauc"]}
            ds = {"phasm": f"{j1['ens_fits']['ens_phasm'][0]['d_sub']}/{j2['ens_fits']['ens_phasm'][0]['d_sub']}",
                  "juni-pub": j1["ens_fits"]["ens_juni-pub"][0]["d_sub"],
                  "juni-same": j2["ens_fits"]["ens_juni-same"][0]["d_sub"],
                  "juni-dmatch": j2["ens_fits"]["ens_juni-dmatch"][0]["d_sub"]}
            out.append(("searched", auc, d, ds))
    for n in (1000, 2000):
        j = load(RES / f"dsub_q{qf}_{fs}_p2000_d{n}.json")
        if j:
            e = j["ens"]
            out.append((f"d_sub {n}", {a: e[a]["auc"]["mean"] for a in ARMS},
                        {a: e["paired_vs_phasm"][a]["dauc"] for a in ARMS[1:]}, {a: n for a in ARMS}))
    return out


def main() -> None:
    print("| QF | detector | d_sub | AUC release / juni-pub / juni-same / juni-dmatch "
          "| juni-pub − release | gap: release − juni-same | rest: release − juni-dmatch | share closed |")
    print("|---|---|---|---|---|---|---|---|")
    for fs, label in FEATS.items():
        for qf in (75, 95):
            for lab, auc, d, ds in rows(qf, fs):
                gap, rest = -d["juni-same"]["mean"], -d["juni-dmatch"]["mean"]
                dlab = lab if lab != "searched" else "searched (" + " / ".join(str(ds[a]) for a in ARMS) + ")"
                print(f"| {qf} | {label} | {dlab} | " + " / ".join(f"{auc[a]:.3f}" for a in ARMS)
                      + f" | {ci(d['juni-pub'])} | {ci(d['juni-same'], -1)} | {ci(d['juni-dmatch'], -1)} "
                      f"| {100 * (1 - rest / gap):.0f} % |")


if __name__ == "__main__":
    main()
