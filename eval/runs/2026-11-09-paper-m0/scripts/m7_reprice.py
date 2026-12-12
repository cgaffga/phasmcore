"""M7 re-pricing and change structure (plan M7; maintainer form 2026-12-08). On the n = 1500 BOSSbase
QF75 subset (cover1500.txt), for every arm the actual change pattern (stego - cover luma DCT) is
priced under BOTH cost definitions, so arms with different cost definitions become comparable and
the shadow layers get a price (the encoder reports its own primary only):
  unrounded  J-UNIWARD (conseal 2025.11, JUNIWARD_FIX_OFF_BY_ONE) on the unrounded, unclamped
             decompression (dequantise, orthonormal 8x8 IDCT, + 128): the definition the release uses
  rounded    the same on the rounded, clamped 8-bit decompression (jpeglib.read_spatial): the
             published J-UNIWARD code's definition
D = sum over changed coefficients of rho(+1) or rho(-1) (direction-specific, conseal's adjusted costs).
Per image also, keyless: changes, share of +1, share of changes toward zero among non-zero
coefficients, share of changes that make a zero non-zero, changes of size >= 2 (must be 0).
Arms (sets/boss75-1500/<arm>/<code>, 0.05 / 0.10 / 0.20): the release (phasm), rclamp, round, nomix,
nopair, and the simulated juni-same, juni-dmatch, juni-pub, uerd; M3 at 0.20 (sets/boss75-10k-m3/
sh0, sh1, sh3: the same total m in one, two or four layers).
From the encoder's stats (every set, no images): the layer split of the release's changes (layer 2 =
P2 flips, `changes2`; the rest layer 1).

Output: results/m7_reprice.json (per arm and code: medians, and paired per-image ratios to the
release under both definitions, with 95 % bootstrap CIs over images); per-image TSV in
campaign/m7_reprice/.
  python -I scripts/m7_reprice.py [--workers 4]
The AC-only J-UNIWARD arm (2026-12-09; sets/boss75-10k/juni-ac, the same 1500 names) is priced only
when named, into its own files, so the M7 output above stays as it is:
  python -I scripts/m7_reprice.py --arms phasm,juni-same,juni-ac --out results/m7_reprice_juniac.json
  (per-image rows in campaign/m7_reprice/per_image_m7_reprice_juniac.tsv)
"""
from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
C = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign")
COV = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/data/bossbase/jpeg_qf75")
S15, SM3, S10 = C / "sets/boss75-1500", C / "sets/boss75-10k-m3", C / "sets/boss75-10k"
OUT = C / "m7_reprice"
CODES = ("p0500", "p1000", "p2000")
ARMS15 = ("phasm", "rclamp", "round", "nomix", "nopair", "juni-same", "juni-dmatch", "juni-pub", "uerd")


def arms(with_ac: bool = False) -> dict[str, Path]:
    out = {}
    if with_ac:
        for code in CODES:
            d = S10 / "juni-ac" / code
            if d.is_dir():
                out[f"juni-ac/{code}"] = d
    for arm in ARMS15:
        for code in CODES:
            d = S15 / arm / code
            if d.is_dir():
                out[f"{arm}/{code}"] = d
    for k in (0, 1, 3):
        d = SM3 / f"sh{k}" / "p2000"
        if d.is_dir():
            out[f"m3-sh{k}/p2000"] = d
    return out


def unrounded(y: np.ndarray, qt: np.ndarray) -> np.ndarray:
    from scipy.fft import idctn
    b = idctn(y.astype(np.float64) * qt[None, None].astype(np.float64), axes=(2, 3), norm="ortho") + 128.0
    return b.transpose(0, 2, 1, 3).reshape(b.shape[0] * 8, b.shape[1] * 8)


def one(args: tuple[str, dict[str, Path]]) -> list[list]:
    import conseal as cl
    import jpeglib
    name, dirs = args
    c = jpeglib.read_dct(str(COV / f"{name}.jpg"))
    y0, qt = c.Y, c.qt[0]
    costs = {}
    for defn, x0 in (("unr", unrounded(y0, qt)), ("rnd", jpeglib.read_spatial(str(COV / f"{name}.jpg")).spatial[..., 0].astype(np.float64))):
        costs[defn] = cl.juniward.compute_cost_adjusted(x0, y0, qt, implementation=cl.JUNIWARD_FIX_OFF_BY_ONE)
    rows = []
    for key, d in dirs.items():
        f = d / f"{name}.jpg"
        if not f.exists():
            continue
        y1 = jpeglib.read_dct(str(f)).Y
        diff = y1.astype(np.int32) - y0.astype(np.int32)
        p, m = diff == 1, diff == -1
        big = int(np.count_nonzero(np.abs(diff) >= 2))
        D = {defn: float(rp[p].sum() + rm[m].sum()) for defn, (rp, rm) in costs.items()}
        ch = int(p.sum() + m.sum())
        nz = y0 != 0
        toward = int(np.count_nonzero((diff != 0) & nz & (np.sign(diff) == -np.sign(y0))))
        from_zero = int(np.count_nonzero((diff != 0) & ~nz))
        ac = np.ones_like(y0, dtype=bool)
        ac[:, :, 0, 0] = False
        dc_changes = int(np.count_nonzero((diff != 0) & ~ac))
        rows.append([key, name, D["unr"], D["rnd"], ch, int(p.sum()), toward, int(np.count_nonzero((diff != 0) & nz)),
                     from_zero, big, dc_changes])
    return rows


def boot_ratio(a: np.ndarray, b: np.ndarray, rng, n_boot=1000) -> list[float]:
    """CI of the median of per-image ratios a / b."""
    r = a / b
    n = len(r)
    v = [np.median(r[rng.integers(0, n, n)]) for _ in range(n_boot)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=HERE.parent / "results" / "m7_reprice.json")
    ap.add_argument("--arms", default="", help="comma list of arms to price (default: all of the above)")
    a = ap.parse_args()
    names = [ln.strip().removesuffix(".jpg") for ln in (HERE.parent / "cover1500.txt").read_text().splitlines() if ln.strip()]
    names = names[: a.limit or None]
    sel = [x for x in a.arms.split(",") if x]
    dirs = arms("juni-ac" in sel)
    if sel:
        dirs = {k: v for k, v in dirs.items() if k.split("/")[0] in sel}
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(one, [(n, dirs) for n in names], chunksize=4):
            rows += r
    cols = ["arm", "name", "D_unr", "D_rnd", "changes", "plus", "toward_zero", "changes_nonzero", "from_zero",
            "big", "dc"]
    tsv = OUT / ("per_image.tsv" if a.out.name == "m7_reprice.json" else f"per_image_{a.out.stem}.tsv")
    with open(tsv, "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")
    per = {}
    for r in rows:
        per.setdefault(r[0], {})[r[1]] = r[2:]
    rng = np.random.default_rng(20261208)
    res = {"n_names": len(names), "arms": {}, "layer_split": {}}
    for key, d in sorted(per.items()):
        v = np.array(list(d.values()), dtype=np.float64)
        D_unr, D_rnd, ch, plus, tow, chnz, fz, big, dc = v.T
        e = {"n": len(v), "D_unr_median": float(np.median(D_unr)), "D_rnd_median": float(np.median(D_rnd)),
             "changes_median": float(np.median(ch)), "plus_share": float(plus.sum() / ch.sum()),
             "toward_zero_share": float(tow.sum() / max(chnz.sum(), 1)), "from_zero_share": float(fz.sum() / ch.sum()),
             "changes_size_ge2": int(big.sum()), "dc_changes": int(dc.sum())}
        code = key.split("/")[1]
        ref = per.get(f"phasm/{code}") if not key.startswith("m3-") else per.get("m3-sh0/p2000")
        if ref and key not in (f"phasm/{code}", "m3-sh0/p2000"):
            common = sorted(set(d) & set(ref))
            x = np.array([d[n] for n in common], dtype=np.float64)
            y = np.array([ref[n] for n in common], dtype=np.float64)
            for i, defn in ((0, "unr"), (1, "rnd")):
                e[f"ratio_to_ref_{defn}"] = float(np.median(x[:, i] / y[:, i]))
                e[f"ratio_to_ref_{defn}_ci95"] = boot_ratio(x[:, i], y[:, i], rng)
            e["ratio_ref"] = "m3-sh0/p2000" if key.startswith("m3-") else f"phasm/{code}"
        res["arms"][key] = e
        print(key, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in e.items() if not k.endswith("ci95")}, flush=True)
    for code in ("p0200", "p0500", "p1000", "p2000", "p4000"):
        p = S10 / "phasm" / f"stats_{code}.tsv"
        if p.exists():
            rr = list(csv.DictReader(open(p), delimiter="\t"))
            ch = np.array([int(r["changes"]) for r in rr], dtype=float)
            c2 = np.array([int(r["changes2"]) for r in rr], dtype=float)
            res["layer_split"][code] = {"n": len(rr), "layer2_share": float(c2.sum() / ch.sum()),
                                        "layer2_share_median": float(np.median(c2 / np.maximum(ch, 1)))}
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
