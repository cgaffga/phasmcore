"""M6 square-root-law check (plan M6; covers decided 2026-11-27: crops of the 1,000 secondary photos,
rewritten by core): does detectability stay flat when the payload grows with sqrt(nzAC)?

Per photo of eval/data/wikimedia-8mp: gray (PIL "L"), four nested square crops (256, 512, 1024,
2048 px) around one centre drawn with sha256(name) so that the 2048 crop fits; each crop goes to
core's Deep Cover writer at QF 92 (deep_cover_writer, the release's own; the campaign's WR) and is
embedded with plain Ghost (the release CLI on that cover JPEG) at:
  s3   m = 3 x 10.68 x sqrt(nzAC) frame bits (10.68 = 2240 / sqrt(44,000), core's comfort constant)
  s6   m = 6 x 10.68 x sqrt(nzAC)
  c05  m = 0.05 x nzAC (constant rate: the contrast, which the square-root law says gets more
       detectable as the crop grows)
Frame-exact (gen_exact.py's message sizing and assertion). Layout: sets/m6sqrt/<size>/<set>/<name>.jpg
with set in cover, s3, s6, c05; stats_<size>_<set>.tsv; <size>/<set>/DONE. Photos with a target
below the smallest frame (408 bits) at any size leave every size and set (excluded.tsv, files under
excluded/; 2026-12-01: flat 256 crops at the constant rate).
  m6_sqrt_gen.py [--sizes 256 512 1024 2048] [--workers 4] [--limit N]
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import random
import runpy
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

C = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign")
PHOTOS = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/data/wikimedia-8mp")
BIN = C / "m6/target/release/phasm"
WR = C / "tools/writer-target/release/examples/deep_cover_writer"
FRAME_SIZE = C / "tools/frame_size/target/release/frame_size"
OUT = C / "sets/m6sqrt"
SIZES = [256, 512, 1024, 2048]
K_COMFORT = 2240.0 / math.sqrt(44_000.0)
SETS = {"s3": lambda nz: 3 * K_COMFORT * math.sqrt(nz), "s6": lambda nz: 6 * K_COMFORT * math.sqrt(nz),
        "c05": lambda nz: 0.05 * nz}
GE = runpy.run_path(str(Path(__file__).resolve().parent / "gen_exact.py"), run_name="gen_exact")


def tbits(law, nz: int) -> int:
    """The frame-bit target of a law at this nzAC (whole bytes)."""
    return 8 * int(round(law(nz) / 8))


def centre(name: str, w: int, h: int, big: int) -> tuple[int, int]:
    rng = random.Random(hashlib.sha256(f"m6-sqrt|{name}".encode()).digest())
    return rng.randint(big // 2, w - big // 2), rng.randint(big // 2, h - big // 2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", type=int, default=SIZES)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    photos = sorted(PHOTOS.glob("*.jpg"))[: a.limit or None]
    big = max(SIZES)

    # 1. covers: crops -> PGM -> the writer at QF 92 (one writer call per size, many files)
    for s in a.sizes:
        cdir = a.out / str(s) / "cover"
        if (cdir / "DONE").exists():
            continue
        cdir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir="/Volumes/EXTDISK/tmp") as td:
            pgms = []
            for p in photos:
                if (cdir / f"{p.stem}.jpg").exists():
                    continue
                with Image.open(p) as im:
                    g = im.convert("L")
                    cx, cy = centre(p.stem, g.width, g.height, big)
                    g.crop((cx - s // 2, cy - s // 2, cx + s // 2, cy + s // 2)).save(Path(td) / f"{p.stem}.pgm")
                pgms.append(str(Path(td) / f"{p.stem}.pgm"))
            for i in range(0, len(pgms), 200):
                r = subprocess.run([str(WR), "92", str(cdir), *pgms[i:i + 200]], capture_output=True, text=True)
                if r.returncode != 0:
                    print(f"writer failed at size {s}: {r.stderr[:300]}", file=sys.stderr)
                    return 1
        missing = [p.stem for p in photos if not (cdir / f"{p.stem}.jpg").exists()]
        if missing:
            print(f"size {s}: writer left out {missing[:5]}", file=sys.stderr)
            return 1
        (cdir / "DONE").write_text(f"{len(photos)} covers\n")
        print(f"size {s}: {len(photos)} covers", flush=True)

    # 1b. a photo whose target at some size and law is below the smallest frame (fs.bits(""), 408
    # bits: flat 256 crops at the constant rate; first run 2026-12-01 stopped on 65 of them) leaves
    # the check at every size and in every set, so all sizes and laws keep one photo set. Its files
    # move to <out>/excluded/<size>/<set>/, its rows leave the stats files; excluded.tsv lists them.
    fs = GE["FrameSize"](str(FRAME_SIZE))
    excl_path = a.out / "excluded.tsv"
    if not excl_path.exists():
        min_bits = fs.bits("")
        lines = ["name\twhy"]
        for p in photos:
            nzs = {s: GE["nzac_of"](a.out / str(s) / "cover" / f"{p.stem}.jpg") for s in a.sizes}
            low = [f"{s}/{n}:{tbits(law, nzs[s])}<{min_bits}" for s in a.sizes for n, law in SETS.items()
                   if tbits(law, nzs[s]) < min_bits]
            if low:
                lines.append(f"{p.stem}\t{' '.join(low)}")
        excl_path.write_text("\n".join(lines) + "\n")
    excluded = {ln.split("\t")[0] for ln in excl_path.read_text().splitlines()[1:] if ln.strip()}
    for s in a.sizes:
        for d in sorted(x for x in (a.out / str(s)).iterdir() if x.is_dir()):
            for n in excluded:
                f = d / f"{n}.jpg"
                if f.exists():
                    dst = a.out / "excluded" / str(s) / d.name / f.name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(f, dst)
        for st in a.out.glob(f"stats_{s}_*.tsv"):
            rows = st.read_text().splitlines()
            keep = [rows[0]] + [r for r in rows[1:] if r.split("\t")[0] not in excluded]
            if len(keep) != len(rows):
                st.write_text("\n".join(keep) + "\n")
    photos = [p for p in photos if p.stem not in excluded]
    print(f"{len(excluded)} photos excluded (target below the smallest frame), {len(photos)} kept", flush=True)

    # 2. stego, frame-exact
    env = dict(os.environ, PHASM_DETERMINISTIC_SEED="2026", PHASM_GHOST_V3_STATS="1",
               PHASM_TMP="/Volumes/EXTDISK/tmp/phasm", RAYON_NUM_THREADS="1")
    for s in a.sizes:
        covers = [a.out / str(s) / "cover" / f"{p.stem}.jpg" for p in photos]
        nz = {c: GE["nzac_of"](c) for c in covers}
        for name, law in SETS.items():
            d = a.out / str(s) / name
            if (d / "DONE").exists():
                continue
            d.mkdir(parents=True, exist_ok=True)

            def job(c: Path):
                tb = tbits(law, nz[c])
                msg = GE["message_for"](fs, f"{c.stem}|{s}|{name}", tb / nz[c], 2026, tb)
                dst = d / c.name
                if dst.exists():
                    dst.unlink()
                r = subprocess.run([str(BIN), "encode", str(c), "--mode", "ghost", "-o", str(dst), "-m", msg,
                                    "-p", GE["PASSPHRASE"], "--quiet"], capture_output=True, text=True, env=env)
                if r.returncode != 0:
                    return c.stem, None, f"FAIL {r.stderr.strip()[:200]}"
                m = int(GE["parse_stats"](r.stderr).get("m", -1))
                row = [c.stem, nz[c], f"{tb / nz[c]:.5f}", tb, m, len(msg)]
                return c.stem, row, None if abs(m - tb) <= 8 else f"MISS m={m} want {tb}"

            bad, rows = [], []
            with ThreadPoolExecutor(a.workers) as ex:
                for n, row, err in ex.map(job, covers):
                    if err:
                        bad.append((n, err))
                    if row:
                        rows.append(row)
            with open(a.out / f"stats_{s}_{name}.tsv", "w") as f:
                f.write("name\tnzac\tp\ttarget_m\tm\tmsg_len\n")
                for row in sorted(rows):
                    f.write("\t".join(str(x) for x in row) + "\n")
            if bad:
                print(f"{s}/{name}: {len(bad)} failed, e.g. {bad[:3]}", flush=True)
                return 1
            (d / "DONE").write_text(f"{len(rows)} images\n")
            med = sorted(float(r[2]) for r in rows)[len(rows) // 2]
            print(f"{s}/{name}: {len(rows)} images, median rate {med:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
