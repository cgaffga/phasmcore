"""Audit of the bootstrap-AUC fix of 2026-12-08 (campaign_stats.auc_boot) on every stored feature
result: for each results/<name>.json written by detect.py or campaign_stats.py whose per-image scores
are in scores/<name>/, recompute the statistics from the scores twice with the same resamples, once
with the old bootstrap (CAMPAIGN_BOOT_OLD) and once fixed, and record per model and arm:
- whether the old recomputation reproduces the stored CIs (a check of the recomputation);
- the shift of the AUC CI ends and of the paired dAUC CI ends (fixed minus old).
Point estimates, P_E and TPR do not change (only the bootstrap AUC is affected).

  python -I scripts/boot_audit.py [--only <substring>] [--out results/boot_audit.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import campaign_stats as cs  # noqa: E402

RUN = HERE.parent
RES, SCORES = RUN / "results", RUN / "scores"


def models_of(js: dict) -> dict[str, dict]:
    return {k: v for k, v in js.items() if isinstance(v, dict) and "bootstrap" in v and "arms" in v}


def stats(scdir: Path, model: str, arms: list[str], boot: int, fix: bool) -> dict:
    cs.BOOT_FIX = fix
    names, first = cs.load(scdir / f"{model}_{arms[0]}.npz")
    per = {arms[0]: first}
    for a in arms[1:]:
        _, per[a] = cs.load(scdir / f"{model}_{a}.npz", names)
    return cs.summarize(per, cs.RULE[model], boot)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--out", type=Path, default=RES / "boot_audit.json")
    a = ap.parse_args()
    out, skipped = {}, []
    for p in sorted(RES.glob("*.json")):
        if a.only and a.only not in p.stem:
            continue
        try:
            js = json.loads(p.read_text())
        except Exception:
            continue
        if not isinstance(js, dict):
            continue
        mods = models_of(js)
        if not mods:
            continue
        scdir = SCORES / p.stem
        if not scdir.is_dir():
            skipped.append(p.stem)
            continue
        t0 = time.time()
        rec = {}
        for model, stored in mods.items():
            arms = stored["arms"]
            if not all((scdir / f"{model}_{x}.npz").exists() for x in arms):
                skipped.append(f"{p.stem}:{model}")
                continue
            old = stats(scdir, model, arms, stored["bootstrap"], False)
            new = stats(scdir, model, arms, stored["bootstrap"], True)
            r = {"n_images": new["n_images"], "arms": {}, "paired": {}}
            for x in arms:
                so, sn, st = old[x]["auc"]["ci95"], new[x]["auc"]["ci95"], stored[x]["auc"]["ci95"]
                r["arms"][x] = {"auc": new[x]["auc"]["mean"], "ci_old": so, "ci_new": sn,
                                "reproduces_stored": bool(np.allclose(so, st, atol=1e-12)),
                                "shift": [sn[0] - so[0], sn[1] - so[1]]}
            key = "paired_vs_" + arms[0]
            for x, d in new.get(key, {}).items():
                po, pn = old[key][x]["dauc"]["ci95"], d["dauc"]["ci95"]
                r["paired"][x] = {"dauc": d["dauc"]["mean"], "ci_old": po, "ci_new": pn,
                                  "shift": [pn[0] - po[0], pn[1] - po[1]]}
            rec[model] = r
        cs.BOOT_FIX = True
        if rec:
            out[p.stem] = rec
            mx = max(abs(s) for m in rec.values() for v in list(m["arms"].values()) + list(m["paired"].values())
                     for s in v["shift"])
            ok = all(v["reproduces_stored"] for m in rec.values() for v in m["arms"].values())
            print(f"{p.stem}: max |shift| {mx:.4f}, old reproduces stored: {ok} ({time.time() - t0:.0f} s)", flush=True)
    a.out.write_text(json.dumps({"results": out, "skipped": skipped}, indent=1) + "\n")
    print(f"{len(out)} results audited, {len(skipped)} skipped (no scores): {skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
