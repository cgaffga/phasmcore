"""M6: the reverse JPEG compatibility attack on QF 100 covers (maintainer form 2026-12-01: "measure,
state as limitation"). Butora & Fridrich, "Reverse JPEG Compatibility Attack", IEEE TIFS 15 (2020).

At QF 100 every quantisation step is 1, so a cover JPEG decompressed without rounding is close to
the integer image it was compressed from: the rounding errors e = x - round(x) of the decompressed
luminance x (IDCT of the coefficients + 128, no rounding, no clipping) are small. Any change of a
DCT coefficient adds a non-integer pattern to 64 pixels and widens e. The statistic is the variance
of e over the real image area (the attack's simple detector); a higher variance = more suspicious.

Covers: the 109 photos of the secondary set (eval/data/wikimedia-8mp) whose luma table is the
exact IJG QF 100 table (campaign/m6/q100/list.txt; 32 progressive); the release embeds into the
JPEG as it is (arm A, pass-through) at core's comfort band and at max (m6_gen.py --photos ...
--list ... --out sets/m6q100 --codes comfort max). Reported per payload: AUC cover vs stego, the
fraction of photos whose stego variance exceeds its own cover's, P_E (best threshold).
  m6_rjca.py [--sets campaign/sets/m6q100/A] [--json results/m6_rjca.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import jpeglib
import numpy as np
from scipy.stats import rankdata

C = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign")
RES = Path(__file__).resolve().parent.parent / "results"
K = np.arange(8)
DCT = np.sqrt(2 / 8) * np.cos(np.pi * (2 * K[None, :] + 1) * K[:, None] / 16)
DCT[0] /= np.sqrt(2)


def rounding_var(path: Path) -> float:
    d = jpeglib.read_dct(str(path))
    tbl = getattr(d, "quant_tbl_no", None)
    q = d.qt[int(tbl[0]) if tbl is not None else 0].astype(np.float64)
    x = DCT.T @ (d.Y.astype(np.float64) * q) @ DCT + 128.0
    bh, bw = x.shape[:2]
    x = x.transpose(0, 2, 1, 3).reshape(bh * 8, bw * 8)[: int(d.height), : int(d.width)]
    e = x - np.round(x)
    return float(e.var())


def auc(neg, pos) -> float:
    r = rankdata(np.concatenate([neg, pos]))
    return float((r[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos)))


def min_pe(neg, pos) -> float:
    t = np.unique(np.concatenate([neg, pos]))
    pfa = (neg[None, :] >= t[:, None]).mean(1)
    pmd = (pos[None, :] < t[:, None]).mean(1)
    return float(min(0.5, (0.5 * (pfa + pmd)).min()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", type=Path, default=C / "sets/m6q100/A")
    ap.add_argument("--codes", nargs="+", default=["comfort", "max"])
    ap.add_argument("--json", type=Path, default=RES / "m6_rjca.json")
    a = ap.parse_args()
    names = sorted(p.name for p in (a.sets / "cover").glob("*.jpg"))
    cov = {n: rounding_var(a.sets / "cover" / n) for n in names}
    out = {"n": len(names), "cover_var_median": float(np.median(list(cov.values())))}
    print(f"{len(names)} covers, rounding-error variance median {out['cover_var_median']:.5f} (uniform: {1 / 12:.5f})")
    for code in a.codes:
        have = [n for n in names if (a.sets / code / n).exists()]
        st = {n: rounding_var(a.sets / code / n) for n in have}
        neg, pos = np.array([cov[n] for n in have]), np.array([st[n] for n in have])
        r = {"n": len(have), "auc": auc(neg, pos), "p_e": min_pe(neg, pos),
             "stego_above_own_cover": float((pos > neg).mean()), "stego_var_median": float(np.median(pos))}
        out[code] = r
        print(f"{code}: n {r['n']}, AUC {r['auc']:.4f}, P_E {r['p_e']:.4f}, stego > own cover {r['stego_above_own_cover']:.3f}, "
              f"variance median {r['stego_var_median']:.5f}")
    a.json.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
