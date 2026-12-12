"""Tables from results/*.json (detect.py output) for RESULTS.md.

Usage: summarize.py <results dir>   -> prints Markdown tables to stdout
One table per comparison file: per arm and model AUC [CI], P_E bracket (min with its null
floor .. rule), TPR at FPR 1e-2; then the paired differences to the reference arm.
"""
import json
import sys
from pathlib import Path

CODE = {"empty": "empty msg", "p0200": "0.02", "p0500": "0.05", "p1000": "0.10", "p1500": "0.15",
        "p2000": "0.20", "p3000": "0.30", "p4000": "0.40"}


def ci(d):
    return f"{d['mean']:.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]"


def main() -> int:
    rdir = Path(sys.argv[1])
    for f in sorted(rdir.glob("*.json")):
        res = json.loads(f.read_text())
        feat, tag, code = f.stem.split("_", 2) if f.stem.count("_") >= 2 else (f.stem, "", "")
        print(f"\n### {f.stem}  ({feat}, {tag}, payload {CODE.get(code, code)}, n = {res.get('n_pairs')})\n")
        print("| model | arm | AUC [95 % CI] | P_E bracket: min (null) .. rule [CI of rule] | TPR @ FPR 1e-2 |")
        print("|---|---|---|---|---|")
        for model in ("fld", "xgb"):
            if model not in res:
                continue
            r = res[model]
            for arm in r["arms"]:
                d = r[arm]
                print(f"| {model} | {arm} | {ci(d['auc'])} | {d['pe_min']['mean']:.3f} ({d['pe_min']['null_floor']:.3f}) .. "
                      f"{ci(d['pe'])} | {d['tpr']['mean']:.3f} |")
        for model in ("fld", "xgb"):
            if model not in res:
                continue
            r = res[model]
            pv = r.get("paired_vs_" + r["reference"], {})
            for arm, p in pv.items():
                print(f"\n{model} {arm} − {r['reference']}: ΔAUC {p['dauc']['mean']:+.4f} "
                      f"[{p['dauc']['ci95'][0]:+.4f}, {p['dauc']['ci95'][1]:+.4f}] (NB se {p['dauc']['se_nadeau_bengio']:.4f}); "
                      f"ΔP_E(rule) {p['dpe']['mean']:+.4f} [{p['dpe']['ci95'][0]:+.4f}, {p['dpe']['ci95'][1]:+.4f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
