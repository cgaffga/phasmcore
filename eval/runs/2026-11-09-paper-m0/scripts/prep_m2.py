"""Paper campaign M2 (side-informed embedding): precovers and helper images, in campaign scratch.

Maintainer form 2026-11-20: full M2 after M4. This script writes only inputs; the covers come from
the release's own writer (gen_sets_m2.sh), the stego sets from gen_exact.py.

  data/m2/boss-pgm/<n>.pgm      the 10,000 raw BOSSbase 1.01 PGMs (copied byte for byte from
                                 the Deep Cover run's extraction, BOSSBASE_PGM below)
  data/m2/boss-png/<n>.png      the same pixels as 8-bit gray PNG (the CLI's precover input)
  data/m2/og75-33/{pgm,png}     off-grid decodes (plan M2, decoded JPEGs the guard does not catch):
  data/m2/og95-33/{pgm,png}       BOSSbase QF75 / QF95 JPEG -> PIL decode (libjpeg-turbo) ->
  data/m2/og75-40/{pgm,png}       crop at (3, 3) -> 509 x 509, at (4, 0) -> 508 x 512, or at
  data/m2/og75-44/{pgm,png}       (4, 4) -> 508 x 508
  data/m2/rs95/{pgm,png}        QF95 decode resampled by 0.906 (512 -> 464 px), PIL Lanczos
  data/m2/dec75/<n>.pgm         same-size decodes of the QF75 / QF95 JPEGs, only for the guard's
  data/m2/dec95/<n>.pgm           hit rate (guard_count)
og75-40 turned out to be caught by the guard (9,897 of 10,000: its rows stay on the 8-pixel grid),
so part 3 uses og75-44 instead (maintainer form 2026-11-21); og75-40 stays for the guard count.
og75-33 repeats the v3.1 off-grid run's prep (offgrid_prep.py: .convert("L").crop((3,3,512,512))).
The resampler is PIL's Lanczos, not core's resample_rgb (the apps' resolution chip): my call
2026-11-20, documented in RESULTS; both remove the source's block grid.

Idempotent: existing outputs are kept. Usage: prep_m2.py [--workers 8]. Run at nice 19.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

C = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign")
OUT = C / "data" / "m2"
BOSSBASE_PGM = Path("/Volumes/EXTDISK/tmp/phasm-ghost-v3/deepcover/boss10k/BOSSbase_1.01")
JPEG = {75: Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/data/bossbase/jpeg_qf75"),
        95: Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/data/bossbase/jpeg_qf95")}
VARIANTS = {"og75-33": (75, ("crop", 3, 3)), "og95-33": (95, ("crop", 3, 3)),
            "og75-40": (75, ("crop", 4, 0)), "og75-44": (75, ("crop", 4, 4)),
            "rs95": (95, ("resize", 464))}


def write_pgm(path: Path, a: np.ndarray) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        f.write(f"P5\n{a.shape[1]} {a.shape[0]}\n255\n".encode())
        f.write(np.ascontiguousarray(a, dtype=np.uint8).tobytes())
    tmp.rename(path)


def write_png(path: Path, a: np.ndarray) -> None:
    tmp = path.with_name(path.stem + ".tmp.png")
    Image.fromarray(a, mode="L").save(tmp, optimize=False)
    tmp.rename(path)


def one(name: str) -> None:
    src = BOSSBASE_PGM / f"{name}.pgm"
    pgm, png = OUT / "boss-pgm" / f"{name}.pgm", OUT / "boss-png" / f"{name}.png"
    if not pgm.exists():
        shutil.copyfile(src, pgm.with_suffix(".tmp"))
        pgm.with_suffix(".tmp").rename(pgm)
    if not png.exists():
        write_png(png, np.asarray(Image.open(pgm)))
    dec = {}
    for q in (75, 95):
        d = OUT / f"dec{q}" / f"{name}.pgm"
        if not d.exists():
            dec[q] = np.asarray(Image.open(JPEG[q] / f"{name}.jpg").convert("L"))
            write_pgm(d, dec[q])
    for v, (q, op) in VARIANTS.items():
        vp, vn = OUT / v / "pgm" / f"{name}.pgm", OUT / v / "png" / f"{name}.png"
        if vp.exists() and vn.exists():
            continue
        im = Image.open(JPEG[q] / f"{name}.jpg").convert("L")
        if op[0] == "crop":
            im = im.crop((op[1], op[2], im.width, im.height))
        else:
            im = im.resize((op[1], op[1]), Image.Resampling.LANCZOS)
        a = np.asarray(im)
        write_pgm(vp, a)
        write_png(vn, a)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    names = sorted((p.stem for p in BOSSBASE_PGM.glob("*.pgm")), key=int)
    if len(names) != 10000:
        print(f"expected 10,000 PGMs, found {len(names)}", file=sys.stderr)
        return 2
    for d in ["boss-pgm", "boss-png", "dec75", "dec95", *[f"{v}/{k}" for v in VARIANTS for k in ("pgm", "png")]]:
        (OUT / d).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as ex:
        list(ex.map(one, names, chunksize=50))
    # checks: PNG pixels equal the PGM's, PGM copies equal the source (sample of 200)
    rng = np.random.default_rng(2026)
    for n in rng.choice(names, 200, replace=False):
        assert (OUT / "boss-pgm" / f"{n}.pgm").read_bytes() == (BOSSBASE_PGM / f"{n}.pgm").read_bytes(), n
        assert np.array_equal(np.asarray(Image.open(OUT / "boss-png" / f"{n}.png")),
                              np.asarray(Image.open(OUT / "boss-pgm" / f"{n}.pgm"))), n
        for v in VARIANTS:
            assert np.array_equal(np.asarray(Image.open(OUT / v / "png" / f"{n}.png")),
                                  np.asarray(Image.open(OUT / v / "pgm" / f"{n}.pgm"))), (v, n)
    for d in ["boss-pgm", "boss-png", "dec75", "dec95", *[f"{v}/{k}" for v in VARIANTS for k in ("pgm", "png")]]:
        print(f"{d}: {sum(1 for _ in (OUT / d).iterdir())} files")
    sz = {v: Image.open(OUT / v / "png" / "1.png").size for v in VARIANTS}
    print("sizes:", sz)
    return 0


if __name__ == "__main__":
    sys.exit(main())
