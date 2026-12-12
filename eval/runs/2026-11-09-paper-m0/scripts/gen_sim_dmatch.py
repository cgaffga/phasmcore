"""J-UNIWARD simulated at the release's own distortion, per image (test of the coding-loss
explanation in RESULTS.md section 2).

The release is more detectable than J-UNIWARD simulated at the same m with the same cost input
(`juni-same`), and its encoder spends 17-22 % more distortion than the optimal embedding of the
same m (section 3). Here the simulator gets that extra distortion: per image, with the costs of
`juni-same` (J-UNIWARD, conseal JUNIWARD_FIX_OFF_BY_ONE, on the unrounded decompression), find
the Gibbs parameter lambda whose expected distortion is r_i * D_opt,i, where D_opt,i is the
optimal distortion for m_i bits (conseal's payload-limited lambda) and r_i = distortion / bound
of the release's own encode of that image (stats_<code>.tsv). Then sample the changes from that
distribution (conseal's ternary simulator).

If the gap is the coder's extra distortion, this arm should land near the release; if it stays
near `juni-same`, the difference lies elsewhere (where the changes go, not how many).

Usage: gen_sim_dmatch.py --covers <dir> --phasm-set <root> --out <root> --codes p2000 [--workers 6]
Writes <out>/<code>/<stem>.jpg and <out>/dmatch_<code>.tsv
(name nzac m ratio d_opt d_target d_got alpha_eq: the payload per nzAC the optimal coder would
carry at that distortion).
"""
from __future__ import annotations

import argparse
import hashlib
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_sim_exact import unrounded_spatial  # noqa: E402


def job(args):
    src, dst, m, nz, ratio, seed = args
    import conseal as cl
    import jpeglib
    import numpy as np
    from conseal.simulate._optim import average_distortion, average_payload
    from conseal.simulate._ternary import probability, simulate

    jpg = jpeglib.read_dct(str(src))
    y0, qt = jpg.Y, jpg.qt[0]
    x0 = unrounded_spatial(y0, qt)
    rp, rm = cl.juniward.compute_cost_adjusted(x0=x0, y0=y0, qt=qt, implementation=cl.JUNIWARD_FIX_OFF_BY_ONE,
                                               wet_cost=10**13)
    rhos = (cl.tools.dct.jpeglib_to_jpegio(rp), cl.tools.dct.jpeglib_to_jpegio(rm))
    _, lam0 = probability(rhos=rhos, alpha=m / nz, n=nz)
    _, d_opt = average_distortion(rhos, lbda=lam0)
    target = ratio * d_opt
    lo, hi = math.log(lam0) - 30.0, math.log(lam0)  # D falls with lambda: D(lo) > target > D(hi)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        _, d = average_distortion(rhos, lbda=math.exp(mid))
        if d > target:
            lo = mid
        else:
            hi = mid
    lam = math.exp(0.5 * (lo + hi))
    ps, d_got = average_distortion(rhos, lbda=lam)
    _, h = average_payload(lbda=lam, rhos=rhos)
    if not dst.exists():
        delta = cl.tools.dct.jpegio_to_jpeglib(simulate(ps=ps, seed=seed))
        out = jpeglib.read_dct(str(src))
        out.Y = y0 + delta
        tmp = dst.with_suffix(".tmp.jpg")
        out.write_dct(str(tmp))
        tmp.rename(dst)
    return f"{src.stem}\t{nz}\t{m}\t{ratio:.5f}\t{d_opt:.1f}\t{target:.1f}\t{float(d_got):.1f}\t{float(h) / nz:.6f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--covers", required=True, type=Path)
    ap.add_argument("--phasm-set", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--codes", required=True, nargs="+")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    for code in a.codes:
        hdr, *rows = [ln.split("\t") for ln in (a.phasm_set / f"stats_{code}.tsv").read_text().splitlines()]
        col = {k: i for i, k in enumerate(hdr)}
        (a.out / code).mkdir(parents=True, exist_ok=True)
        tasks = []
        for r in rows:
            name, nz, m = r[col["name"]], int(r[col["nzac"]]), int(r[col["m"]])
            ratio = float(r[col["distortion"]]) / float(r[col["bound"]])
            seed = int.from_bytes(hashlib.sha256(f"juni-dmatch|{name}|{code}|{a.seed}".encode()).digest()[:4], "big")
            tasks.append((a.covers / f"{name}.jpg", a.out / code / f"{name}.jpg", m, nz, ratio, seed))
        with ProcessPoolExecutor(a.workers) as ex:
            lines = list(ex.map(job, tasks, chunksize=8))
        with open(a.out / f"dmatch_{code}.tsv", "w") as f:
            f.write("name\tnzac\tm\tratio\td_opt\td_target\td_got\talpha_eq\n")
            f.write("\n".join(lines) + "\n")
        print(f"juni-dmatch {code} -> {a.out}: {len(lines)} images")
    return 0


if __name__ == "__main__":
    sys.exit(main())
