"""M7 re-pricing on all 10,000 BOSSbase QF75 covers (claims sheet VI-M7-08, status PENDING-RP;
replaces the 1,500-subset ratios of VI-SET-04, VI-CL-05, VI-CL-08, VI-M3-08, VI-M7-03).

The pricing is m7_reprice.py's, unchanged (its `one()` and `boot_ratio()` are imported): every arm's
actual change set (stego - cover luma DCT) priced under both cost definitions (conseal 2025.11
J-UNIWARD, JUNIWARD_FIX_OFF_BY_ONE, direction-specific adjusted costs; unrounded = the release's
definition, rounded and clamped = the published code's). Only the image set and the arm directories
differ: the 10k sets instead of sets/boss75-1500.

Arms (sets/boss75-10k/<arm>/<code>, sets/boss75-10k-m3/sh<k>/p2000):
  phasm, juni-same, juni-dmatch, juni-pub, uerd, juni-ac   at 0.05 / 0.10 / 0.20
  rclamp, round, nomix, nopair                             at 0.20 (the only 10k sets of these arms)
  m3-sh0, m3-sh1, m3-sh3                                    at 0.20 (ratios to m3-sh0/p2000)
Ratios: median of per-image ratios to the release at the same code (m3: to the primary alone), on the
names both arms have, 95 % bootstrap CI over images (m7_reprice.boot_ratio, rng seed 20261208, arms
in sorted order, as m7_reprice.py).

Output: results/m7_reprice_10k.json, the layout of m7_reprice.json (n_names, arms.<arm>/<code>.
{n, D_unr_median, D_rnd_median, changes_median, plus_share, toward_zero_share, from_zero_share,
changes_size_ge2, dc_changes, ratio_to_ref_{unr,rnd}[_ci95], ratio_ref}, layer_split) plus, per arm:
  changes_total    sum of changes over the arm's images
  dc_share         dc_changes / changes_total (pooled share of changes on DC coefficients; the 1,500
                   file stored DC counts without totals, so VI-SET-04 could not be computed from it)
  dc_share_median  median over images of the per-image DC share
Per-image rows: campaign/m7_reprice/per_image_m7_reprice_10k.tsv (m7_reprice.py's columns).

Resumable: rows are appended per cover, and a cover counts as done once its name is in
per_image_m7_reprice_10k.done; a restart re-prices only the rest. Light: --workers 2 at nice 19.
  nohup nice -n 19 <eval venv python> -I scripts/m7_reprice_10k.py --workers 2 \
      > campaign/logs/m7_reprice_10k.log 2>&1 &
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m7_reprice as mr  # noqa: E402

COLS = ["arm", "name", "D_unr", "D_rnd", "changes", "plus", "toward_zero", "changes_nonzero", "from_zero",
        "big", "dc"]
ARMS3 = ("phasm", "juni-same", "juni-dmatch", "juni-pub", "uerd", "juni-ac")
ARMS_P2000 = ("rclamp", "round", "nomix", "nopair")


def arm_dirs() -> dict[str, Path]:
    out = {}
    for arm in ARMS3:
        for code in mr.CODES:
            out[f"{arm}/{code}"] = mr.S10 / arm / code
    for arm in ARMS_P2000:
        out[f"{arm}/p2000"] = mr.S10 / arm / "p2000"
    for k in (0, 1, 3):
        out[f"m3-sh{k}/p2000"] = mr.SM3 / f"sh{k}" / "p2000"
    missing = [k for k, d in out.items() if not d.is_dir()]
    if missing:
        raise SystemExit(f"missing set dirs: {missing}")
    return out


def all_names() -> list[str]:
    return sorted((p.stem for p in mr.COV.glob("*.jpg")), key=lambda x: int(x) if x.isdigit() else x)


def summarize(per: dict[str, dict[str, list]], n_names: int) -> dict:
    """m7_reprice.main's summary, plus changes_total / dc_share / dc_share_median."""
    rng = np.random.default_rng(20261208)
    res = {"n_names": n_names, "set": "boss75-10k (all covers; m3 arms: boss75-10k-m3)", "arms": {},
           "layer_split": {}}
    for key, d in sorted(per.items()):
        v = np.array(list(d.values()), dtype=np.float64)
        D_unr, D_rnd, ch, plus, tow, chnz, fz, big, dc = v.T
        e = {"n": len(v), "D_unr_median": float(np.median(D_unr)), "D_rnd_median": float(np.median(D_rnd)),
             "changes_median": float(np.median(ch)), "plus_share": float(plus.sum() / ch.sum()),
             "toward_zero_share": float(tow.sum() / max(chnz.sum(), 1)), "from_zero_share": float(fz.sum() / ch.sum()),
             "changes_size_ge2": int(big.sum()), "dc_changes": int(dc.sum()),
             "changes_total": int(ch.sum()), "dc_share": float(dc.sum() / ch.sum()),
             "dc_share_median": float(np.median(dc / np.maximum(ch, 1)))}
        code = key.split("/")[1]
        ref = per.get(f"phasm/{code}") if not key.startswith("m3-") else per.get("m3-sh0/p2000")
        if ref and key not in (f"phasm/{code}", "m3-sh0/p2000"):
            common = sorted(set(d) & set(ref))
            x = np.array([d[n] for n in common], dtype=np.float64)
            y = np.array([ref[n] for n in common], dtype=np.float64)
            for i, defn in ((0, "unr"), (1, "rnd")):
                e[f"ratio_to_ref_{defn}"] = float(np.median(x[:, i] / y[:, i]))
                e[f"ratio_to_ref_{defn}_ci95"] = mr.boot_ratio(x[:, i], y[:, i], rng)
            e["ratio_ref"] = "m3-sh0/p2000" if key.startswith("m3-") else f"phasm/{code}"
            e["n_ratio"] = len(common)
        res["arms"][key] = e
        print(key, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in e.items() if not k.endswith("ci95")},
              flush=True)
    for code in ("p0200", "p0500", "p1000", "p2000", "p4000"):
        p = mr.S10 / "phasm" / f"stats_{code}.tsv"
        if p.exists():
            rr = list(csv.DictReader(open(p), delimiter="\t"))
            ch = np.array([int(r["changes"]) for r in rr], dtype=float)
            c2 = np.array([int(r["changes2"]) for r in rr], dtype=float)
            res["layer_split"][code] = {"n": len(rr), "layer2_share": float(c2.sum() / ch.sum()),
                                        "layer2_share_median": float(np.median(c2 / np.maximum(ch, 1)))}
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="first N covers only (smoke test; writes *_smoke files)")
    ap.add_argument("--out", type=Path, default=HERE.parent / "results" / "m7_reprice_10k.json")
    a = ap.parse_args()
    names = all_names()
    if a.limit:
        names = names[: a.limit]
        a.out = Path("/Volumes/EXTDISK/tmp/phasm-marketing/paper-pending") / f"{a.out.stem}_smoke.json"
    dirs = arm_dirs()
    mr.OUT.mkdir(parents=True, exist_ok=True)
    stem = a.out.stem
    tsv, donef = mr.OUT / f"per_image_{stem}.tsv", mr.OUT / f"per_image_{stem}.done"
    done = set(donef.read_text().split()) if donef.exists() else set()
    rows_kept = []
    if tsv.exists() and done:  # keep only complete covers (a crash can leave a partial cover's rows)
        with open(tsv) as f:
            rows_kept = [r for r in csv.reader(f, delimiter="\t") if len(r) == len(COLS) and r[1] in done]
    with open(tsv, "w") as f:
        f.write("\t".join(COLS) + "\n")
        for r in rows_kept:
            f.write("\t".join(r) + "\n")
    todo = [n for n in names if n not in done]
    print(f"{len(names)} covers, {len(done & set(names))} done, {len(todo)} to price, {len(dirs)} arms, "
          f"{a.workers} workers", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex, open(tsv, "a") as ft, open(donef, "a") as fd:
        for i, (name, rows) in enumerate(zip(todo, ex.map(mr.one, [(n, dirs) for n in todo], chunksize=4)), 1):
            ft.write("".join("\t".join(str(x) for x in r) + "\n" for r in rows))
            ft.flush()
            fd.write(name + "\n")
            fd.flush()
            if i % 250 == 0:
                el = time.time() - t0
                print(f"  {i}/{len(todo)} covers, {el / 60:.1f} min, ETA {el / i * (len(todo) - i) / 60:.0f} min",
                      flush=True)
    per: dict[str, dict[str, list]] = {}
    with open(tsv) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            per.setdefault(r["arm"], {})[r["name"]] = [float(r[c]) for c in COLS[2:]]
    n_done = len(set(donef.read_text().split()) & set(names))
    res = summarize(per, n_done)
    res["n_with_rows"] = len({n for d in per.values() for n in d})
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {a.out} ({n_done} covers) in {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
