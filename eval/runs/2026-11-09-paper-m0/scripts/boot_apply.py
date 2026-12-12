"""Write the fixed bootstrap CIs of results/boot_audit.json into the stored results (2026-12-08).

boot_audit.py recomputed every stored feature result from its per-image scores with the old and the
fixed bootstrap AUC (campaign_stats.auc_boot), from the same resamples, and checked that the old mode
reproduces the stored CIs exactly (it does, for all 344 files). This script replaces, in each
audited file, the AUC CI of every arm and the paired dAUC CI with the fixed values, after checking
that the stored value is the audit's old value. Nothing else changes: means, P_E, TPR and their CIs
do not use the bootstrap AUC. Each file keeps its JSON layout byte for byte apart from the numbers.

  python -I scripts/boot_apply.py [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent.parent / "results"


def dump_like(js, text: str) -> str:
    for ind in (1, 2, None):
        for tail in ("\n", ""):
            if json.dumps(json.loads(text), indent=ind) + tail == text:
                return json.dumps(js, indent=ind) + tail
    raise ValueError("unknown layout")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    audit = json.loads((RES / "boot_audit.json").read_text())["results"]
    files = arms = pairs = 0
    for stem, mods in sorted(audit.items()):
        p = RES / f"{stem}.json"
        text = p.read_text()
        js = json.loads(text)
        for model, r in mods.items():
            st = js[model]
            for x, v in r["arms"].items():
                ci = st[x]["auc"]["ci95"]
                if not np.allclose(ci, v["ci_old"], atol=1e-12):
                    print(f"{stem} {model} {x}: stored AUC CI is not the audit's old CI", file=sys.stderr)
                    return 1
                st[x]["auc"]["ci95"] = v["ci_new"]
                arms += 1
            key = "paired_vs_" + st["reference"]
            for x, v in r["paired"].items():
                ci = st[key][x]["dauc"]["ci95"]
                if not np.allclose(ci, v["ci_old"], atol=1e-12):
                    print(f"{stem} {model} {x}: stored dAUC CI is not the audit's old CI", file=sys.stderr)
                    return 1
                st[key][x]["dauc"]["ci95"] = v["ci_new"]
                pairs += 1
        out = dump_like(js, text)
        if not a.dry_run and out != text:
            p.write_text(out)
        files += 1
    print(f"{'checked' if a.dry_run else 'updated'} {files} files: {arms} AUC CIs, {pairs} paired dAUC CIs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
