"""Full JPEG rich features for the paper campaign (plan D3): DCTR (8,000-d), GFR (17,000-d) and
SCA-GFR (17,000-d), ported from the DDE Lab reference MATLAB code, gray / luminance only.

References (copies in campaign scratch ref/, not in git):
- DCTR.m v1.1 (DDE Lab, Holub & Fridrich, "Low-complexity features for JPEG steganalysis using
  undecimated DCT", IEEE TIFS 10(2), 2015), dde.binghamton.edu/download/feature_extractors
- GFR.m (DDE Lab, Song et al., "Steganalysis of adaptive JPEG steganography using 2D Gabor
  filters", IH&MMSec 2015), same page
- SCA_GFR.m (DDE Lab, Denemark, Boroumand & Fridrich, "Steganalysis features for
  content-adaptive JPEG steganography", IEEE TIFS 11(8), 2016), SCA_JPEG.zip, same page

Port notes (each matches the MATLAB semantics):
- The image is decompressed without rounding or clamping: blockwise orthonormal IDCT of the
  dequantized coefficients (MATLAB idct2), no +128 (DCTR subtracts the 128 it adds; GFR's kernels
  have zero sum).
- MATLAB conv2(..., 'valid') flips the kernel. DCT bases and the Gabor kernels are point-
  (anti)symmetric, so the flip changes at most the sign, and |round(x)| with MATLAB's
  round-half-away-from-zero is sign-symmetric: floor(|x|/q + 0.5). DCTR uses correlation
  (separable), GFR true convolution via FFT (float64). Exact .5 ties (systematic for DCTR at the
  grid-aligned phase, where the residual is a dequantized coefficient) round away from zero as
  the exact arithmetic would; float noise decides them arbitrarily otherwise (see qround).
- Histograms over the 64 phases of the 'valid' output relative to the 8x8 grid, merged
  64 -> 25 by the symmetry a <-> 8 - a (0 and 4 alone), normalised per merged class. GFR merges
  rotation i with 32 - i (0 and 16 alone): 2 phases x 4 scales x 17 x 25 x 5 = 17,000.
- SCA-GFR: per pixel u = sum_kl beta_kl |DCT base_kl| Q_kl within each block (kron), the bin
  weight is sqrt(conv2(u, |kernel|, 'valid')), histograms accumulate weights (accumarray).
  beta = total change probability (+1 and -1) of the assumed embedding at the assumed payload,
  computed on the analysed image itself (cover or stego), with conseal's costs and its
  optimal ternary payload-limited sender: --cost juni-unrounded (J-UNIWARD, corrected costs,
  on the unrounded decompression: the release's and juni-same's cost definition; --dc-wet for
  the release, which never changes DC), juni-rounded (on the rounded 8-bit decompression:
  juni-pub), uerd.

Usage:
  rich_jpeg_features.py dctrgfr <jpeg dir> <out dir> [--list names.txt] [--workers N] [--qf Q]
      -> <out>/<stem>.npy float32 [DCTR 8000 | GFR 17000]
  rich_jpeg_features.py scagfr <jpeg dir> <out dir> --cost C --payload P [--dc-wet] [...]
      -> <out>/<stem>.npy float32 [SCA-GFR 17000]
  rich_jpeg_features.py 4e <jpeg dir> <out dir> [...]
      -> <out>/<stem>.npy float32 [3,694-d "4e-gray": SPAM + DCT histograms + LSB statistics,
         eval/detectors/extract_hand_crafted_features.py, unchanged]
  rich_jpeg_features.py selftest <jpeg>
Existing outputs are skipped; writes are atomic (a killed run leaves no truncated file).

Quality factor (--qf, added 2026-11-27): DCTR's quantisation step is 8 (2 - QF/50) (DCTR.m) and
GFR's / SCA-GFR's steps are [2 4 6 8] at QF75 and [0.5 1 1.5 2] at QF95 (GFR.m, SCA_GFR.m; the
reference defines no others). QF92 (the M2 writer covers) uses [0.725 1.45 2.175 2.9], linear in QF
between the two: our choice, maintainer form 2026-11-27, not the reference's. Without --qf the
QF75 parameters are used and nothing is checked: every run before 2026-11-27 did that, including
the M2 QF92 / QF95 sets, so those DCTR / GFR features carry QF75 steps (re-run 2026-12-01,
queue_m2qf.py). With --qf the luma quantisation table of every image must be the IJG table for
that QF (else the job fails), and GFR then needs a QF in GFR_QSTEP (75, 92, 95).
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

T = 4
QF = 75
DCTR_DIM, GFR_DIM = 8000, 17000

# A[sample, freq]: MATLAB's A after the transpose (orthonormal 8-point DCT-II basis)
_k = np.arange(8)
_A = 0.5 * np.cos((2 * _k[None, :] + 1) * _k[:, None] * np.pi / 16)  # [freq, sample]
_A[0, :] /= np.sqrt(2)
A = _A.T.copy()
CLS1 = np.array([0, 1, 2, 3, 4, 3, 2, 1])  # phase a -> merged class (MATLAB i - 1)


def read(path):
    import jpeglib
    j = jpeglib.read_dct(str(path))
    return j.Y.astype(np.float64), j.qt[0].astype(np.float64)


def decompress(y: np.ndarray, qt: np.ndarray) -> np.ndarray:
    """Unrounded, unclamped spatial image without the +128 (MATLAB blockproc idct2)."""
    blocks = np.einsum("mu,abuv,nv->abmn", A, y * qt[None, None], A, optimize=True)
    bh, bw = y.shape[:2]
    return blocks.transpose(0, 2, 1, 3).reshape(bh * 8, bw * 8)


def class_map(h: int, w: int) -> np.ndarray:
    """Merged phase class (0..24) of every position of a 'valid' 8x8 output of size h x w."""
    return (CLS1[np.arange(h) % 8][:, None] * 5 + CLS1[np.arange(w) % 8][None, :]).astype(np.int64)


def qround(r: np.ndarray, q: float) -> np.ndarray:
    """min(|round(r / q)|, T) with MATLAB's round-half-away-from-zero. At DCTR's grid-aligned
    phase r is exactly a dequantized coefficient, so r / q hits .5 ties systematically, and
    which side float noise puts them on differs between implementations (MATLAB's conv2
    included). The 1e-9 snaps a tie to the exact result (away from zero)."""
    return np.minimum(np.floor(np.abs(r) / q + 0.5 + 1e-9), T).astype(np.int64)


# ------------------------------------------------------------------ DCTR

def dctr(x: np.ndarray, qf: int = QF) -> np.ndarray:
    from numpy.lib.stride_tricks import sliding_window_view as swv
    q = max(8 * (2 - qf / 50), 0.2) if qf >= 50 else min(8 * 50 / qf, 100)
    t = swv(x, 8, axis=1) @ A                                   # [i, j, c] = sum_n x[i, j+n] A[n, c]
    r = np.tensordot(swv(t, 8, axis=0), A, axes=([3], [0]))     # [p, j, c, r] = sum_m t[p+m, j, c] A[m, r]
    h, w = r.shape[:2]
    rq = qround(r, q)                                            # [p, q, c, r]
    mode = (np.arange(8)[None, :] * 8 + np.arange(8)[:, None])  # [c, r] -> r*8 + c (MATLAB order)
    idx = ((mode[None, None] * 25 + class_map(h, w)[:, :, None, None]) * 5 + rq)
    f = np.bincount(idx.ravel(), minlength=64 * 125).astype(np.float64).reshape(64, 25, 5)
    return (f / f.sum(axis=2, keepdims=True)).ravel()


# ------------------------------------------------------------------ Gabor bank

SIGMAS = (0.5, 0.75, 1.0, 1.25)
QSTEP = (2.0, 4.0, 6.0, 8.0)          # QF 75
GFR_QSTEP = {75: QSTEP, 95: (0.5, 1.0, 1.5, 2.0),   # GFR.m / SCA_GFR.m define these two only
             92: (0.725, 1.45, 2.175, 2.9)}         # ours: linear in QF between 75 and 95 (maintainer form 2026-11-27)

IJG_LUMA = np.array([[16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55],
                     [14, 13, 16, 24, 40, 57, 69, 56], [14, 17, 22, 29, 51, 87, 80, 62],
                     [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92],
                     [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]])


def ijg_luma_table(qf: int) -> np.ndarray:
    scale = 5000 // qf if qf < 50 else 200 - 2 * qf
    return np.clip((IJG_LUMA * scale + 50) // 100, 1, 255)


def gfr_qstep(qf: int) -> tuple[float, ...]:
    if qf not in GFR_QSTEP:
        raise ValueError(f"GFR quantisation steps are defined for QF {sorted(GFR_QSTEP)} only, not {qf}")
    return GFR_QSTEP[qf]
PHASES = (0.0, np.pi / 2)
NR = 32
ROTS = tuple(np.arange(NR) * np.pi / NR)


def gabor_kernel(sigma: float, theta: float, phi: float, gamma: float = 0.5) -> np.ndarray:
    lam = sigma / 0.56
    s = 1 / (2 * sigma ** 2)
    f = 2 * np.pi / lam
    v = np.array([-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5])
    x, y = np.meshgrid(v, v)
    y = -y
    xp = x * np.cos(theta) + y * np.sin(theta)
    yp = -x * np.sin(theta) + y * np.cos(theta)
    k = np.exp(-s * (xp * xp + gamma ** 2 * (yp * yp))) * np.cos(f * xp + phi)
    return k - k.sum() / np.abs(k).sum() * np.abs(k)


def kernels() -> np.ndarray:
    """[phase, scale, rotation, 8, 8] in MATLAB's feature order."""
    return np.array([[[gabor_kernel(s, r, p) for r in ROTS] for s in SIGMAS] for p in PHASES])


_KF: dict = {}


def _kernel_fft(shape: tuple[int, int], absolute: bool) -> np.ndarray:
    from scipy import fft as sfft
    key = (shape, absolute)
    if key not in _KF:
        k = kernels().reshape(-1, 8, 8)
        _KF[key] = sfft.rfft2(np.abs(k) if absolute else k, s=shape, axes=(1, 2))
    return _KF[key]


def conv_valid_bank(x: np.ndarray, absolute: bool = False, batch: int = 32):
    """Yields (filter index, conv2(x, kernel, 'valid')) for the 256 kernels, via FFT."""
    from scipy import fft as sfft
    h, w = x.shape
    shape = (sfft.next_fast_len(h + 7), sfft.next_fast_len(w + 7))
    xf = sfft.rfft2(x, s=shape)
    kf = _kernel_fft(shape, absolute)
    for b0 in range(0, kf.shape[0], batch):
        full = sfft.irfft2(kf[b0:b0 + batch] * xf[None], s=shape, axes=(1, 2))
        for i in range(full.shape[0]):
            yield b0 + i, full[i, 7:h, 7:w]


def _gfr_from_hist(ff: np.ndarray) -> np.ndarray:
    """ff [256, 25, 5] raw (weighted) counts -> normalised, rotation-merged 17,000-d vector."""
    ff = ff / ff.sum(axis=2, keepdims=True)
    ff = ff.reshape(2, 4, NR, 25, 5)
    out = np.empty((2, 4, NR // 2 + 1, 25, 5))
    out[:, :, 0] = ff[:, :, 0]
    for i in range(1, NR // 2):
        out[:, :, i] = (ff[:, :, i] + ff[:, :, NR - i]) / 2
    out[:, :, NR // 2] = ff[:, :, NR // 2]
    return out.ravel()


def gfr(x: np.ndarray, qf: int = QF) -> np.ndarray:
    h, w = x.shape[0] - 7, x.shape[1] - 7
    cls = class_map(h, w) * 5
    ff = np.zeros((2 * 4 * NR, 25 * 5))
    qs = np.repeat(np.tile(gfr_qstep(qf), 2), NR)  # scale of each filter in [phase, scale, rotation] order
    for i, r in conv_valid_bank(x):
        ff[i] = np.bincount((cls + qround(r, qs[i])).ravel(), minlength=125)
    return _gfr_from_hist(ff.reshape(-1, 25, 5))


def sca_gfr(x: np.ndarray, beta: np.ndarray, qt: np.ndarray, qf: int = QF) -> np.ndarray:
    """beta: [bh, bw, 8, 8] change probabilities (jpeglib layout)."""
    m = np.abs(np.einsum("mk,nl->klmn", A, A)) * qt[:, :, None, None]       # |base_kl| Q_kl
    u = np.einsum("abkl,klmn->abmn", beta, m, optimize=True)
    bh, bw = beta.shape[:2]
    u = u.transpose(0, 2, 1, 3).reshape(bh * 8, bw * 8)
    h, w = x.shape[0] - 7, x.shape[1] - 7
    cls = class_map(h, w) * 5
    qs = np.repeat(np.tile(gfr_qstep(qf), 2), NR)
    ff = np.zeros((2 * 4 * NR, 125))
    for (i, r), (i2, s) in zip(conv_valid_bank(x), conv_valid_bank(u, absolute=True)):
        assert i == i2
        wgt = np.sqrt(np.maximum(s, 0.0))           # FFT round-off can dip a hair below 0
        ff[i] = np.bincount((cls + qround(r, qs[i])).ravel(), weights=wgt.ravel(), minlength=125)
    return _gfr_from_hist(ff.reshape(-1, 25, 5))


# ------------------------------------------------------------------ change probabilities

def change_probability(path, cost: str, payload: float, dc_wet: bool) -> np.ndarray:
    import conseal as cl
    import jpeglib
    j = jpeglib.read_dct(str(path))
    y0, qt = j.Y, j.qt[0]
    wet = 10.0 ** 13
    if cost == "uerd":
        rhos = cl.uerd._costmap.compute_cost_adjusted(y0=y0, qt=qt, wet_cost=wet)
    else:
        if cost == "juni-rounded":
            x0 = jpeglib.read_spatial(str(path)).spatial[..., 0]
        else:
            x0 = decompress(y0.astype(np.float64), qt.astype(np.float64)) + 128.0
        rhos = cl.juniward._costmap.compute_cost_adjusted(
            x0=x0, y0=y0, qt=qt, implementation=cl.JUNIWARD_FIX_OFF_BY_ONE, wet_cost=wet)
    rho_p1, rho_m1 = (np.array(r, dtype=np.float64) for r in rhos)
    if dc_wet:
        rho_p1[..., 0, 0] = wet
        rho_m1[..., 0, 0] = wet
    (p1, m1), _ = cl.simulate._ternary.probability(rhos=(rho_p1, rho_m1), alpha=payload,
                                                   n=cl.tools.dct.nzAC(y0))
    return np.asarray(p1) + np.asarray(m1)


# ------------------------------------------------------------------ CLI

def _save(dst: Path, v: np.ndarray) -> None:
    tmp = dst.with_name(dst.name + ".part")
    with open(tmp, "wb") as f:
        np.save(f, v.astype(np.float32))
    os.replace(tmp, dst)


def _fourE():
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "eval" / "detectors"))
    import extract_hand_crafted_features as e
    return e


def _job(args) -> int:
    kind, src, dst, cost, payload, dc_wet, qf, check = args
    if dst.exists():
        return 0
    if kind == "4e":
        _save(dst, _fourE().extract_features_for_path(src))
        return 1
    y, qt = read(src)
    if check and not np.array_equal(np.asarray(qt), ijg_luma_table(qf)):
        raise ValueError(f"{src}: luma quantisation table is not the IJG table for QF {qf}")
    x = decompress(y, qt)
    if kind == "dctrgfr":
        v = np.concatenate([dctr(x, qf), gfr(x, qf)])
    else:
        v = sca_gfr(x, change_probability(src, cost, payload, dc_wet), qt, qf)
    _save(dst, v)
    return 1


def selftest(path: Path) -> int:
    import time
    import jpeglib
    from scipy.signal import convolve2d
    y, qt = read(path)
    x = decompress(y, qt)
    sp = jpeglib.read_spatial(str(path)).spatial[..., 0].astype(np.float64)
    d = np.abs(np.clip(np.round(x + 128), 0, 255) - sp)
    print(f"decompress vs libjpeg (rounded, clamped): max |diff| {d.max():.0f}, mean {d.mean():.4f}")
    # DCTR at phase 0 must reproduce the dequantized coefficients (up to sign)
    from numpy.lib.stride_tricks import sliding_window_view as swv
    t = swv(x, 8, axis=1) @ A
    r = np.tensordot(swv(t, 8, axis=0), A, axes=([3], [0]))
    aligned = r[::8, ::8]                                   # [bi, bj, c, r]
    deq = (y * qt[None, None]).transpose(0, 1, 3, 2)        # [bi, bj, v, u]
    print(f"undecimated DCT at phase 0 vs dequantized coefficients: max |diff| "
          f"{np.abs(np.abs(aligned) - np.abs(deq[:aligned.shape[0], :aligned.shape[1]])).max():.2e}")
    # GFR via FFT vs direct conv2 for a few kernels
    ks = kernels().reshape(-1, 8, 8)
    bank = dict(conv_valid_bank(x))
    worst = max(np.abs(bank[i] - convolve2d(x, ks[i], mode="valid")).max() for i in (0, 37, 130, 255))
    print(f"GFR FFT conv vs direct conv2: max |diff| {worst:.2e}")
    t0 = time.time(); fd = dctr(x); t1 = time.time(); fg = gfr(x); t2 = time.time()
    print(f"DCTR {fd.shape} {t1 - t0:.2f} s, GFR {fg.shape} {t2 - t1:.2f} s, finite {np.isfinite(fd).all() and np.isfinite(fg).all()}")
    for cost, dcw in (("juni-unrounded", True), ("juni-rounded", False), ("uerd", False)):
        t0 = time.time(); b = change_probability(path, cost, 0.20, dcw); t1 = time.time()
        fs = sca_gfr(x, b, qt); t2 = time.time()
        h = -(b * np.log2(np.maximum(b / 2, 1e-300)) + (1 - b) * np.log2(np.maximum(1 - b, 1e-300)))
        print(f"SCA-GFR {cost}: beta mean {b.mean():.4f}, ternary entropy {np.nansum(h):.0f} bits "
              f"(target {0.20 * int((y[..., 1:, :] != 0).sum() + (y[..., 0, 1:] != 0).sum())}), "
              f"cost {t1 - t0:.2f} s, features {t2 - t1:.2f} s, finite {np.isfinite(fs).all()}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["dctrgfr", "scagfr", "4e", "selftest"])
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path, nargs="?")
    ap.add_argument("--list", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cost", choices=["juni-unrounded", "juni-rounded", "uerd"])
    ap.add_argument("--payload", type=float)
    ap.add_argument("--dc-wet", action="store_true")
    ap.add_argument("--qf", type=int, help="JPEG quality of every image (checked); default: QF75 parameters, unchecked")
    a = ap.parse_args()
    qf, check = (a.qf, True) if a.qf is not None else (QF, False)
    if check and a.kind in ("dctrgfr", "scagfr"):
        gfr_qstep(qf)
    if a.kind == "selftest":
        return selftest(a.src)
    if a.kind == "scagfr" and (a.cost is None or a.payload is None):
        ap.error("scagfr needs --cost and --payload")
    a.out.mkdir(parents=True, exist_ok=True)
    if a.list:
        files = [a.src / (n.strip() if n.strip().endswith(".jpg") else n.strip() + ".jpg")
                 for n in a.list.read_text().splitlines() if n.strip()]
    else:
        files = sorted(a.src.glob("*.jpg"))
    tasks = [(a.kind, f, a.out / (f.stem + ".npy"), a.cost, a.payload, a.dc_wet, qf, check) for f in files]
    tasks = [t for t in tasks if not t[2].exists()]
    with ProcessPoolExecutor(a.workers) as ex:
        n = sum(ex.map(_job, tasks, chunksize=4))
    print(f"{a.out}: {n} new, {len(files)} total")
    return 0


if __name__ == "__main__":
    sys.exit(main())
