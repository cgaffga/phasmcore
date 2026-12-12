"""Comparison arms at the same embedded bits per image as Phasm (plan P2, M0, §1.5).

For every image of a Phasm set, the simulator embeds alpha_i = m_i / nzAC_i, where m_i is the
frame bit count the Phasm encoder actually embedded (stats_<code>.tsv), so each arm carries
the same bits as Phasm image by image. Covers excluded from the Phasm set are excluded here.

Arms (conseal 2025.11, optimal ternary embedding simulator):
  juni-pub   J-UNIWARD (conseal JUNIWARD_FIX_OFF_BY_ONE) on the rounded, clamped 8-bit
             decompression (jpeglib.read_spatial), like the authors' code and our earlier arm
             (prep/generate_juniward.py)
  juni-same  the same J-UNIWARD on the unrounded, unclamped float decompression (dequantize,
             orthonormal 8x8 IDCT, + 128): the cost definition Phasm uses, so the gap to Phasm
             is coding loss only (the real-vs-simulated comparison)
  uerd       UERD (conseal), which needs no pixels
  juni-ac    juni-same with every DC coefficient wet (2026-12-09, maintainer form): the release
             never changes DC, the conseal arms put 9-13 % of their changes there. Same costs,
             simulator and per-image seed as juni-same (common random numbers), so juni-same vs
             juni-ac is the domain and juni-ac vs the release the coder. JUNI_AC_CHECK=1 leaves
             DC dry: then the output must equal juni-same byte for byte (the check of this path).

Usage: gen_sim_exact.py --arm juni-pub|juni-same|juni-ac|uerd --covers <dir> --phasm-set <root> --out <root>
                        --codes p0500 p1000 ... [--workers 6] [--seed 2026]
Writes <out>/<code>/<stem>.jpg and <out>/alpha_<code>.tsv (name nzac m alpha).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def unrounded_spatial(dct_y: np.ndarray, qt: np.ndarray) -> np.ndarray:
    from scipy.fft import idctn
    blocks = idctn(dct_y.astype(np.float64) * qt[None, None].astype(np.float64), axes=(2, 3), norm="ortho") + 128.0
    h, w = blocks.shape[0] * 8, blocks.shape[1] * 8
    return blocks.transpose(0, 2, 1, 3).reshape(h, w)


def juni_ac(x0, y0, qt, alpha, seed, dc_wet=True):
    """conseal.juniward.simulate_single_channel (2025.11) step by step, with DC made wet."""
    import conseal as cl
    wet = 10**13
    nzac = cl.tools.dct.nzAC(y0)
    rp, rm = cl.juniward.compute_cost_adjusted(x0=x0, y0=y0, qt=qt, dtype=np.float64,
                                               implementation=cl.JUNIWARD_FIX_OFF_BY_ONE, wet_cost=wet)
    if dc_wet:
        rp[:, :, 0, 0] = wet
        rm[:, :, 0, 0] = wet
    d2 = cl.simulate.ternary(rhos=(cl.tools.dct.jpeglib_to_jpegio(rp), cl.tools.dct.jpeglib_to_jpegio(rm)),
                             alpha=alpha, n=nzac, generator=None, seed=seed)
    return y0 + cl.tools.dct.jpegio_to_jpeglib(d2)


def job(args):
    arm, src, dst, alpha, seed = args
    import conseal as cl
    import jpeglib
    if dst.exists():
        return 0
    jpg = jpeglib.read_dct(str(src))
    y0, qt = jpg.Y, jpg.qt[0]
    if arm == "uerd":
        y1 = cl.uerd.simulate_single_channel(y0=y0, qt=qt, alpha=alpha, seed=seed)
    elif arm == "juni-ac":
        y1 = juni_ac(unrounded_spatial(y0, qt), y0, qt, alpha, seed, os.environ.get("JUNI_AC_CHECK") != "1")
    else:
        if arm == "juni-pub":
            x0 = jpeglib.read_spatial(str(src)).spatial[..., 0]
        else:
            x0 = unrounded_spatial(y0, qt)
        y1 = cl.juniward.simulate_single_channel(x0=x0, y0=y0, qt=qt, alpha=alpha,
                                                 implementation=cl.JUNIWARD_FIX_OFF_BY_ONE, seed=seed)
    out = jpeglib.read_dct(str(src))
    out.Y = y1
    tmp = dst.with_suffix(".tmp.jpg")
    out.write_dct(str(tmp))
    tmp.rename(dst)
    return 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["juni-pub", "juni-same", "juni-ac", "uerd"])
    ap.add_argument("--covers", required=True, type=Path)
    ap.add_argument("--phasm-set", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--codes", required=True, nargs="+")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    tasks = []
    for code in a.codes:
        rows = [ln.split("\t") for ln in (a.phasm_set / f"stats_{code}.tsv").read_text().splitlines()[1:]]
        (a.out / code).mkdir(parents=True, exist_ok=True)
        with open(a.out / f"alpha_{code}.tsv", "w") as f:
            f.write("name\tnzac\tm\talpha\n")
            for r in rows:
                name, nz, m = r[0], int(r[1]), int(r[4])
                alpha = m / nz
                f.write(f"{name}\t{nz}\t{m}\t{alpha:.8f}\n")
                sa = "juni-same" if a.arm == "juni-ac" else a.arm  # juni-ac: juni-same's seeds
                seed = int.from_bytes(hashlib.sha256(f"{sa}|{name}|{code}|{a.seed}".encode()).digest()[:4], "big")
                tasks.append((a.arm, a.covers / f"{name}.jpg", a.out / code / f"{name}.jpg", alpha, seed))
    with ProcessPoolExecutor(a.workers) as ex:
        n = sum(ex.map(job, tasks, chunksize=8))
    print(f"{a.arm} -> {a.out}: {n} new, {len(tasks)} total")
    return 0


if __name__ == "__main__":
    sys.exit(main())
