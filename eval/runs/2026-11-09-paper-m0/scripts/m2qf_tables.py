"""The M2 QF92 / QF95 rich re-run (queue_m2qf.py, RESULTS.md §11.6) next to the first M2 run.

For every finished results/m2qf_<test>.json it prints a row comparing it with results/m2_<test>.json
(the QF75 steps, d_sub searched per arm), on the same images:
- every arm's AUC (mean over 5 folds × 3 seeds), new and old;
- the paired difference against the reference arm, new and old;
- d_sub: the new run's single value (searched on the reference arm) and the old per-arm values.
A test that hasn't run yet is left out.
  python -I scripts/m2qf_tables.py [--results ../results]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ORDER = ["si92", "gP", "gD", "og75-33", "og95-33", "og75-44", "rs95"]
CODES = ["p0200", "p0500", "p1000", "p1500", "p2000", "p2500", "p3000", "p4000"]


def key(p: Path) -> tuple:
    parts = p.stem.split("_")[1:]          # m2qf_<test>_<fs>[_<code>]
    t, fs = parts[0], parts[1]
    code = parts[2] if len(parts) > 2 else ""
    return (ORDER.index(t) if t in ORDER else 99, -CODES.index(code) if code in CODES else 0, fs)


def dsubs(d: dict) -> str:
    return " / ".join(f"{arm.removeprefix('ens_')} {fits[0]['d_sub']}" for arm, fits in d["ens_fits"].items())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path(__file__).resolve().parent.parent / "results")
    a = ap.parse_args()
    print("| test | payload | features | n | AUC per arm: new (old) | paired vs reference: new (old) | d_sub new / old |")
    print("|---|---|---|---|---|---|---|")
    for p in sorted(a.results.glob("m2qf_*.json"), key=key):
        old_p = a.results / p.name.replace("m2qf_", "m2_", 1)
        new = json.loads(p.read_text())
        old = json.loads(old_p.read_text()) if old_p.exists() else None
        e, eo = new["ens"], (old["ens"] if old else None)
        ref = e["reference"]
        parts = p.stem.split("_")[1:]
        code = parts[2] if len(parts) > 2 else "p2000"
        aucs = []
        for arm in e["arms"]:
            s = f"{arm} {e[arm]['auc']['mean']:.3f}"
            if eo and arm in eo:
                s += f" ({eo[arm]['auc']['mean']:.3f})"
            aucs.append(s)
        diffs = []
        for arm, v in e.get(f"paired_vs_{ref}", {}).items():
            s = f"{arm} − {ref} {v['dauc']['mean']:+.3f} [{v['dauc']['ci95'][0]:+.3f}, {v['dauc']['ci95'][1]:+.3f}]"
            if eo and arm in eo.get(f"paired_vs_{ref}", {}):
                s += f" ({eo[f'paired_vs_{ref}'][arm]['dauc']['mean']:+.3f})"
            diffs.append(s)
        print(f"| {parts[0]} | {int(code[1:]) / 10000:.2f} | {parts[1].upper()} | {new['n_pairs']} | {'; '.join(aucs)} | "
              f"{'; '.join(diffs) or '—'} | {new.get('ens_dsub_ref', '?')} / {dsubs(old) if old else '—'} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
