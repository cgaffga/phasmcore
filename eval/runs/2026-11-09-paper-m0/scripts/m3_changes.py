"""M3 diagnostic: what do shadow messages change, compared with one message of the same total size?

Maintainer form 2026-11-19 (after the 4e-gray result at 0.20: sh3 AUC 0.600 vs sh0 0.521).
Two parts, per payload code (default p2000):

1. From the generator's per-image stats (sets/boss75-10k-m3/stats_<arm>_<code>.tsv, every image
   of the common M3 set): changes per embedded bit of the primary and of the shadows, total
   changes per image relative to sh0, the primary's distortion per bit. The tsv `distortion`
   is the primary's only; shadows report their change count, not their distortion.
2. From the JPEGs, on a random sample of N images (default 1,000) of the common set: every
   arm's stego against the cover (luminance DCT), per image:
   - change rate per nzAC of the cover; all changes are +-1 (checked);
   - change types: 0 -> +-1 (new non-zeros), +-1 -> 0 (lost non-zeros), |c| >= 1 -> |c| +- 1;
     the net change of the non-zero count;
   - frequency: share of changes in the low band (row + col <= 2 of the 8x8 block, AC only)
     and the quantisation-weighted energy sum(q_k^2) per change (pixel-domain L2 proxy);
   - texture: share of changes in blocks with at most 2 non-zero AC coefficients in the cover
     ("smooth" blocks), and the share of blocks touched.
   Means over images, and paired differences to sh0 with a bootstrap 95 % CI over images.

Usage: m3_changes.py [--code p2000] [--n 1000] [--workers 4] [--out ../results/m3_changes_<code>.json]
Run with nice -n 19 (campaign rule).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

C = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign")
SETS = C / "sets" / "boss75-10k-m3"
COVER = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/data/bossbase/jpeg_qf75")
NAMES = C / "feat" / "boss75-10k-m3" / "lists"
RESULTS = Path(__file__).resolve().parent.parent / "results"
ARMS = {"p2000": ["sh0", "sh1", "sh3"], "p1000": ["sh0", "sh1", "sh3"], "p0500": ["sh0", "sh1"]}

R, K = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
LOW = (R + K <= 2) & ~((R == 0) & (K == 0))
AC = ~((R == 0) & (K == 0))


def read_y(path: Path):
    import jpeglib
    j = jpeglib.read_dct(str(path))
    return j.Y.astype(np.int32), j.qt[0].astype(np.float64)


def one(args) -> dict:
    name, code, arms = args
    cy, qt = read_y(COVER / f"{name}.jpg")
    nz = (cy != 0) & AC
    nzac = int(nz.sum())
    blk_nz = nz.sum(axis=(2, 3))
    smooth = blk_nz <= 2
    out = {"name": name, "nzac": nzac}
    for a in arms:
        sy, _ = read_y(SETS / a / code / f"{name}.jpg")
        d = sy - cy
        assert not d[..., 0, 0].any(), f"{name} {a}: DC changed"
        ch = d != 0
        n = int(ch.sum())
        assert np.abs(d).max() <= 1, f"{name} {a}: change > 1"
        c0 = cy[ch]
        s0 = sy[ch]
        birth = int(((c0 == 0) & (s0 != 0)).sum())
        death = int(((c0 != 0) & (s0 == 0)).sum())
        e = float(np.broadcast_to(qt ** 2, cy.shape)[ch].sum())
        low = int((ch & np.broadcast_to(LOW, cy.shape)).sum())
        in_smooth = int(ch[smooth].sum())
        touched = int(ch.any(axis=(2, 3)).sum())
        out[a] = {"n": n, "rate": n / nzac, "birth": birth / max(n, 1), "death": death / max(n, 1),
                  "net_nz": (birth - death) / nzac, "low": low / max(n, 1), "q2": e / max(n, 1),
                  "smooth": in_smooth / max(n, 1), "touched": touched / blk_nz.size}
    return out


def tsv(arm: str, code: str) -> dict[str, dict]:
    with open(SETS / f"stats_{arm}_{code}.tsv") as f:
        return {r["name"]: r for r in csv.DictReader(f, delimiter="\t")}


def boot_ci(x, rng, b=1000):
    x = np.asarray(x, float)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(b)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", default="p2000")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    code, arms = a.code, ARMS[a.code]
    out_path = a.out or RESULTS / f"m3_changes_{code}.json"
    rng = np.random.default_rng(2026)
    names = (NAMES / f"m3_{code}.txt").read_text().split()

    # Part 1: generator stats, every image of the common set.
    st = {arm: tsv(arm, code) for arm in arms}
    part1 = {"n": len(names)}
    base = np.array([int(st["sh0"][n]["changes"]) for n in names], float)
    for arm in arms:
        rows = [st[arm][n] for n in names]
        m = np.array([int(r["m"]) for r in rows], float)
        mp = np.array([int(r["m_primary"]) for r in rows], float)
        cp = np.array([int(r["changes"]) for r in rows], float)
        cs = np.array([int(r["shadow_changes"] or 0) for r in rows], float)
        dist = np.array([float(r["distortion"]) for r in rows])
        tot = cp + cs
        d = {"m_per_image": float(m.mean()), "primary_share_of_m": float((mp / m).mean()),
             "changes_per_bit_primary": float((cp / mp).mean()),
             "primary_distortion_per_bit": float((dist / mp).mean()),
             "changes_total_per_bit": float((tot / m).mean()),
             "w1_median": float(np.median([int(r["w1"]) for r in rows]))}
        if arm != "sh0":
            d["changes_per_bit_shadows"] = float((cs / (m - mp)).mean())
            ratio = tot / base
            d["total_changes_vs_sh0"] = float(ratio.mean())
            d["total_changes_vs_sh0_ci"] = boot_ci(ratio, rng)
            d["shadow_share_of_changes"] = float((cs / tot).mean())
        part1[arm] = d

    # Part 2: JPEG changes on a sample.
    sample = sorted(rng.choice(names, size=min(a.n, len(names)), replace=False).tolist(), key=lambda s: int(s))
    with Pool(a.workers) as p:
        per = p.map(one, [(n, code, arms) for n in sample], chunksize=8)
    keys = ["rate", "birth", "death", "net_nz", "low", "q2", "smooth", "touched"]
    part2 = {"n": len(per)}
    for arm in arms:
        part2[arm] = {k: float(np.mean([r[arm][k] for r in per])) for k in keys}
        if arm != "sh0":
            part2[arm]["paired_vs_sh0"] = {}
            for k in keys:
                dd = [r[arm][k] - r["sh0"][k] for r in per]
                part2[arm]["paired_vs_sh0"][k] = {"mean": float(np.mean(dd)), "ci95": boot_ci(dd, rng)}
    res = {"code": code, "arms": arms, "generator_stats": part1, "jpeg_changes": part2}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=1) + "\n")

    print(f"## M3 changes at {code}\n\n### Generator stats (n = {part1['n']:,})\n")
    print("| arm | primary share of m | changes/bit primary | changes/bit shadows | total changes/bit | total vs sh0 | shadow share of changes | primary distortion/bit | w (median) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for arm in arms:
        d = part1[arm]
        sh = f"{d['changes_per_bit_shadows']:.4f}" if "changes_per_bit_shadows" in d else ""
        vs = (f"{d['total_changes_vs_sh0']:.4f} [{d['total_changes_vs_sh0_ci'][0]:.4f}, {d['total_changes_vs_sh0_ci'][1]:.4f}]"
              if "total_changes_vs_sh0" in d else "1")
        ss = f"{d['shadow_share_of_changes']:.3f}" if "shadow_share_of_changes" in d else ""
        print(f"| {arm} | {d['primary_share_of_m']:.3f} | {d['changes_per_bit_primary']:.4f} | {sh} | "
              f"{d['changes_total_per_bit']:.4f} | {vs} | {ss} | {d['primary_distortion_per_bit']:.2f} | {d['w1_median']:.0f} |")
    print(f"\n### JPEG changes (sample n = {part2['n']:,})\n")
    print("| arm | " + " | ".join(keys) + " |\n|---|" + "---|" * len(keys))
    for arm in arms:
        print(f"| {arm} | " + " | ".join(f"{part2[arm][k]:.4f}" for k in keys) + " |")
        if arm != "sh0":
            pv = part2[arm]["paired_vs_sh0"]
            print(f"| {arm} - sh0 | " + " | ".join(
                f"{pv[k]['mean']:+.4f} [{pv[k]['ci95'][0]:+.4f}, {pv[k]['ci95'][1]:+.4f}]" for k in keys) + " |")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
