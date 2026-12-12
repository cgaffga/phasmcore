"""First-order (|c| histogram) features as one .npy per image, for detect.py.

Same 92-d feature as histattack.py (/Volumes/EXTDISK/tmp/phasm-ghost-v3/scripts/):
AC |c| histogram (global bins 1..12, and bins 1..4 of the 20 lowest zig-zag modes),
normalized by the image's nzAC.

Usage: hist_features.py <jpeg dir> <out dir> [--list names.txt] [--workers 4]
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import jpeglib
import numpy as np

ZZ = [(0, 1), (1, 0), (2, 0), (1, 1), (0, 2), (0, 3), (1, 2), (2, 1), (3, 0), (4, 0), (3, 1), (2, 2), (1, 3),
      (0, 4), (0, 5), (1, 4), (2, 3), (3, 2), (4, 1), (5, 0)]


def feat(path: Path) -> np.ndarray:
    y = np.abs(jpeglib.read_dct(str(path)).Y.astype(np.int32))
    ac = y.copy()
    ac[..., 0, 0] = 0
    nz = max(1, int((ac != 0).sum()))
    g = [(ac == k).sum() / nz for k in range(1, 13)]
    m = [(y[..., i, j] == k).sum() / nz for (i, j) in ZZ for k in range(1, 5)]
    return np.array(g + m, float)


def one(args):
    src, dst = args
    if dst.exists():
        return 0
    tmp = dst.with_name(dst.name + ".part")  # atomic: a killed run leaves no truncated .npy
    with open(tmp, "wb") as f:
        np.save(f, feat(src))
    os.replace(tmp, dst)
    return 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--list", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.list:
        names = [ln.strip() for ln in a.list.read_text().splitlines() if ln.strip()]
        files = [a.src / n for n in names]
    else:
        files = sorted(a.src.glob("*.jpg"))
    tasks = [(f, a.out / (f.stem + ".npy")) for f in files]
    with ProcessPoolExecutor(a.workers) as ex:
        n = sum(ex.map(one, tasks, chunksize=32))
    print(f"{a.out}: {n} new, {len(tasks)} total")
    return 0


if __name__ == "__main__":
    sys.exit(main())
