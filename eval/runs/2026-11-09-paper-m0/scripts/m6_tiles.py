"""M6 training tiles (maintainer form 2026-12-01): 512x512 luminance tiles of the phone photos, cut
losslessly in the DCT domain (64 x 64 blocks of the luma coefficients on the image's own 8x8 grid,
written as a grayscale JPEG with the luma quantisation table: coefficients unchanged).

Per photo 12 tile positions, drawn without replacement from the full tiles of the grid from (0, 0)
(rows = height // 512, columns = width // 512 of the real image size), seeded by sha256(name):
the same positions in the cover and in every stego set, and in both arms.

Sets per arm: cover, max, p1000 (the training payloads). The mix directory links every tile to its
max or p1000 stego by sha256(tile name) parity, fixed per tile (half the training tiles at each
rate); the detector of every fold trains on cover vs mix (split from m6_folds.py).

Layout: campaign/m6/tiles/<arm>/<set>/<photo>__<r>_<c>.jpg, campaign/m6/tiles/<arm>/mix/<same>
(symlinks), campaign/m6/tiles/<arm>/DONE.
  m6_tiles.py --arm A|B [--per-photo 12] [--limit N] [--sets-root ...] [--out ...]
"""
from __future__ import annotations

import argparse
import hashlib
import random
import sys
from pathlib import Path

import jpeglib
import numpy as np

C = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign")
SETS = C / "sets/m6"
OUT = C / "m6/tiles"
T = 64  # blocks per tile side (512 px)


def positions(name: str, rows: int, cols: int, k: int) -> list[tuple[int, int]]:
    grid = [(r, c) for r in range(rows) for c in range(cols)]
    rng = random.Random(hashlib.sha256(f"m6-tiles|{name}".encode()).digest())
    return sorted(rng.sample(grid, min(k, len(grid))))


def luma(path: Path):
    d = jpeglib.read_dct(str(path))
    tbl = getattr(d, "quant_tbl_no", None)
    q = d.qt[int(tbl[0]) if tbl is not None else 0]
    return d.Y, q, int(d.height), int(d.width)


def write_tile(y: np.ndarray, q: np.ndarray, r: int, c: int, dst: Path) -> None:
    blk = np.ascontiguousarray(y[r * T:(r + 1) * T, c * T:(c + 1) * T])
    tmp = dst.with_suffix(".tmp")
    jpeglib.from_dct(Y=blk, qt=q[None].astype(np.uint16)).write_dct(str(tmp))
    tmp.rename(dst)


def mix_rate(tile: str) -> str:
    return "max" if int(hashlib.sha256(f"m6-mix|{tile}".encode()).hexdigest(), 16) % 2 == 0 else "p1000"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["A", "B"], required=True)
    ap.add_argument("--per-photo", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sets-root", type=Path, default=SETS)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    src = a.sets_root / a.arm
    for s in ("max", "p1000"):
        if not (src / s / "DONE").exists():
            print(f"{src / s}: not complete", file=sys.stderr)
            return 2
    out = a.out / a.arm
    for s in ("cover", "max", "p1000", "mix"):
        (out / s).mkdir(parents=True, exist_ok=True)
    photos = sorted(p for p in (src / "cover").glob("*.jpg"))[: a.limit or None]
    n = 0
    for p in photos:
        yc, qc, h, w = luma(p)
        rows, cols = min(h, yc.shape[0] * 8) // 512, min(w, yc.shape[1] * 8) // 512
        pos = positions(p.stem, rows, cols, a.per_photo)
        names = [f"{p.stem}__{r}_{c}.jpg" for r, c in pos]
        if all((out / "mix" / t).is_symlink() for t in names):
            n += len(names)
            continue
        for s, path in (("cover", p), ("max", src / "max" / p.name), ("p1000", src / "p1000" / p.name)):
            y, q, _, _ = (yc, qc, h, w) if s == "cover" else luma(path)
            if s != "cover" and (y.shape != yc.shape or not np.array_equal(q, qc)):
                raise SystemExit(f"{path}: grid or table differs from the cover")
            for (r, c), t in zip(pos, names):
                if not (out / s / t).exists():
                    write_tile(y, q, r, c, out / s / t)
        for t in names:
            link = out / "mix" / t
            if not link.is_symlink():
                link.symlink_to(Path("..") / mix_rate(t) / t)
        n += len(names)
    (out / "DONE").write_text(f"{len(photos)} photos, {n} tiles per set\n")
    print(f"arm {a.arm}: {len(photos)} photos, {n} tiles per set", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
