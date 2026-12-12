"""Figure F8 data (plan §4: "capacity on real photos: max / caution / comfort bytes vs image size, at the
release binary"; maintainer form 2026-12-08). The release CLI's own capacity report
(`phasm capacity --json`: ghostComfort / ghostCaution / ghostMax for a JPEG, and the Deep Cover bands
for pixels), on every 5th of the 600 M6 phone photos (data/commons-phones, 120 photos):
  native   the phone's JPEG as it is (pass-through, plain embedding, max nzAC/5)
  <MP>     the photo resized (PIL Lanczos, aspect kept) to 0.5 / 1 / 2 / 4 / 8 / 12 / 24 / 48 MP, where
           that is not larger than the photo, then
             jpeg: written by core's cover writer at QF 92 (deep_cover_writer), plain bands (nzAC/5);
             png:  the pixels themselves, the Deep Cover path (exact side information, nzAC/4).
Per row: photo, kind, size, width, height, nzAC (luma, of the JPEG), and the CLI's bands in bytes.
Output: campaign/f8/capacity.tsv and results/f8_capacity.json (medians per kind and size).
  python -I scripts/f8_capacity.py [--workers 4] [--every 5]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
C = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign")
PHOTOS = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/data/commons-phones")
BIN = C / "p1/target/release/phasm"
WR = C / "tools/writer-target/release/examples/deep_cover_writer"
SIZES = (0.5, 1, 2, 4, 8, 12, 24, 48)
KEYS = ("ghostComfort", "ghostCaution", "ghostMax", "ghostDeepCover", "ghostDeepCoverBands")


def cap(path: Path) -> dict:
    r = subprocess.run([str(BIN), "capacity", str(path), "--mode", "ghost", "--json"], capture_output=True, text=True,
                       env={"PHASM_TMP": "/Volumes/EXTDISK/tmp/phasm", "PATH": "/usr/bin:/bin"})
    if r.returncode != 0:
        raise RuntimeError(f"{path.name}: {r.stderr.strip()[:200]}")
    return json.loads(r.stdout)


def nzac(path: Path) -> int:
    import jpeglib
    return int(np.count_nonzero(jpeglib.read_dct(str(path)).Y.reshape(-1, 64)[:, 1:]))


def one(photo: str) -> list[list]:
    from PIL import Image, ImageOps
    p = Path(photo)
    rows = []
    with Image.open(p) as im:
        w0, h0 = im.size
        c = cap(p)
        rows.append([p.stem, "native", round(w0 * h0 / 1e6, 2), w0, h0, nzac(p), *[c.get(k) for k in KEYS]])
        rgb = ImageOps.exif_transpose(im).convert("RGB")
    with tempfile.TemporaryDirectory(dir="/Volumes/EXTDISK/tmp") as td:
        for mp in SIZES:
            if mp * 1e6 > rgb.width * rgb.height * 1.02:
                continue
            s = (mp * 1e6 / (rgb.width * rgb.height)) ** 0.5
            w, h = max(16, round(rgb.width * s)), max(16, round(rgb.height * s))
            px = rgb.resize((w, h), Image.LANCZOS)
            png, ppm = Path(td) / f"{p.stem}_{mp}.png", Path(td) / f"{p.stem}_{mp}.ppm"
            px.save(png)
            px.save(ppm)
            subprocess.run([str(WR), "92", td, str(ppm)], check=True, capture_output=True)
            jpg = Path(td) / f"{p.stem}_{mp}.jpg"
            cj, cp = cap(jpg), cap(png)
            rows.append([p.stem, "jpeg", mp, w, h, nzac(jpg), *[cj.get(k) for k in KEYS]])
            rows.append([p.stem, "png", mp, w, h, nzac(jpg), *[cp.get(k) for k in KEYS]])
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=HERE.parent / "results" / "f8_capacity.json")
    a = ap.parse_args()
    photos = sorted(PHOTOS.glob("*.jpg"))[:: a.every][: a.limit or None]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(one, map(str, photos)):
            rows += r
            print(r[0][0], len(r), flush=True)
    (C / "f8").mkdir(parents=True, exist_ok=True)
    cols = ["photo", "kind", "mp", "width", "height", "nzac", *KEYS]
    with open(C / "f8" / "capacity.tsv", "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")
    g = defaultdict(list)
    for r in rows:
        g[(r[1], r[2] if r[1] != "native" else "native")].append(r)
    summ = {}
    for (kind, mp), rr in sorted(g.items(), key=lambda x: (x[0][0], str(x[0][1]))):
        summ[f"{kind}/{mp}"] = {"n": len(rr), "mp_median": float(np.median([r[2] for r in rr])),
                                "nzac_median": float(np.median([r[5] for r in rr])),
                                **{k: float(np.median([r[6 + i] for r in rr if isinstance(r[6 + i], (int, float))] or [np.nan]))
                                   for i, k in enumerate(KEYS[:4])}}
        print(kind, mp, summ[f"{kind}/{mp}"], flush=True)
    a.out.write_text(json.dumps({"photos": len(photos), "rows": len(rows), "summary": summ}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
