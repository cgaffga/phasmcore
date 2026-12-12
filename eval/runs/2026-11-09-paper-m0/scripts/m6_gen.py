"""M6 stego sets on the large phone photos (maintainer form 2026-12-01; RESULTS.md §14 when written).

Two cover arms, both from the 600 phone JPEGs of eval/data/commons-phones:
  A  the phone JPEG as it is: the gallery-JPEG path (pass-through, plain Ghost, max nzAC / 5);
  B  the cover core writes from the photo's pixels with the quality chip at 92: build_cover
     realigns the decoded JPEG (4 px off the top and left, resampled back) and writes it, and the
     embed gets exact side information (max nzAC / 4). The proxy for the HEIC / camera path.
Covers and bands come from the knob build of the current CLI (PHASM_EVAL_DUMP_COVER: the cover the
encode would use, plus <cover>.bands.json); the stego from the release CLI (core 0.10.0, which
gave byte-identical stego to the campaign's 0.6.0 on BOSSbase and phone photos, 2026-12-01).

Payloads per photo, as frame bits (frame-exact, gen_exact.py's message sizing and assertion):
  comfort, caution  core's bands: band_frame_bits(nzAC, div) (max = nzAC / div, comfort =
                    min(max / 4, sqrt cap), caution = min(max / 2, 2 comfort)); div 5 (A) / 4 (B)
  p0250 p0500 p1000 rate x nzAC of the cover (0.025 / 0.05 / 0.10)
  max               nzAC / div (0.20 for A, 0.25 for B)
Layout: sets/m6/<arm>/cover/<name>.jpg (A: a symlink to the original), sets/m6/<arm>/<code>/<name>.jpg,
stats_<code>.tsv (gen_exact.py's columns), bands.tsv, <code>/DONE when the code is complete.

  m6_gen.py --arm A|B [--codes max p1000 ...] [--workers 6] [--limit N] [--photos DIR --list names.txt]
(--photos / --list: the QF 100 photos of the secondary set for the reverse JPEG compatibility
attack, m6_rjca.py, with --out sets/m6q100.)
Run at nice 19 (campaign rule).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import runpy
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

C = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign")
PHOTOS = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/data/commons-phones")
BIN = C / "m6/target/release/phasm"             # release CLI, core 0.10.0
KNOB = C / "m6/target-knob/release/phasm"       # the same + PHASM_EVAL_DUMP_COVER (scratch build)
FRAME_SIZE = C / "tools/frame_size/target/release/frame_size"
OUT = C / "sets/m6"
CODES = ["max", "p1000", "comfort", "caution", "p0500", "p0250"]   # training payloads first
RATES = {"p0250": 0.025, "p0500": 0.05, "p1000": 0.10}
COMFORT_SQRT_BITS, COMFORT_SQRT_NZAC, MAX_RATE_DIV = 2240.0, 44_000.0, 5   # core capacity.rs
# A plaintext over 65,535 bytes takes the extended frame (core frame.rs, longer header), so no
# message gives frames of 524,688 to 524,712 bits (measured 2026-12-01 with all three alphabets of
# gen_exact.py). A target there gets the closest frame (at most 24 bits off); arm B's
# samsung_150049283 at max: 524,720 for 524,704.
FRAME_GAP_BITS = 32

GE = runpy.run_path(str(Path(__file__).resolve().parent / "gen_exact.py"), run_name="gen_exact")


def band_frame_bits(nzac: int, div: int) -> tuple[int, int, int]:
    """core::stego::ghost::capacity::band_frame_bits: (max, comfort, caution) frame bits."""
    mx = nzac // div
    sqrt_bits = COMFORT_SQRT_BITS * MAX_RATE_DIV / div
    cap = int(sqrt_bits * math.sqrt(nzac / COMFORT_SQRT_NZAC))
    comfort = min(mx // 4, cap)
    caution = max(min(mx // 2, comfort * 2), comfort)
    return mx, comfort, caution


def target_bits(code: str, nzac: int, div: int) -> int:
    mx, comfort, caution = band_frame_bits(nzac, div)
    bits = {"max": mx, "comfort": comfort, "caution": caution}.get(code)
    return bits if bits is not None else int(RATES[code] * nzac)


def env() -> dict:
    e = dict(os.environ, PHASM_DETERMINISTIC_SEED="2026", PHASM_GHOST_V3_STATS="1",
             PHASM_TMP="/Volumes/EXTDISK/tmp/phasm", RAYON_NUM_THREADS="1")
    e.pop("PHASM_EVAL_DUMP_COVER", None)
    return e


def make_cover(arm: str, src: Path, root: Path) -> tuple[Path, dict]:
    """The cover the encode embeds into, and the knob's bands JSON (cached)."""
    cov = root / "cover" / src.name
    bj = root / "cover" / (src.name + ".bands.json")
    if not bj.exists():
        tmp = root / "cover" / (src.stem + ".tmp.jpg")
        cmd = [str(KNOB), "encode", str(src), "--mode", "ghost", "-o", str(root / "cover" / "unused.jpg"),
               "-m", "x", "-p", GE["PASSPHRASE"], "--quiet"] + (["--qf", "92"] if arm == "B" else [])
        r = subprocess.run(cmd, capture_output=True, text=True, env=dict(env(), PHASM_EVAL_DUMP_COVER=str(tmp)))
        if r.returncode != 0 or not tmp.exists():
            raise RuntimeError(f"{src.name}: cover dump failed: {r.stderr.strip()[:300]}")
        if arm == "A":
            if tmp.read_bytes() != src.read_bytes():
                raise RuntimeError(f"{src.name}: arm A cover is not the original bytes (no pass-through?)")
            tmp.unlink()
            if not cov.exists():
                cov.symlink_to(src)
        else:
            os.replace(tmp, cov)
        os.replace(Path(str(tmp) + ".bands.json"), bj)
    return cov, json.loads(bj.read_text())


def divisor(arm: str, b: dict) -> int:
    if arm == "A":
        return 5
    r = b["si_max"] / max(b["plain_max"], 1)
    if abs(r - 5 / 4) < 0.02:
        return 4
    raise RuntimeError(f"arm B cover without exact side information (si_max / plain_max = {r:.3f})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["A", "B"], required=True)
    ap.add_argument("--codes", nargs="+", default=CODES, choices=CODES)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--photos", type=Path, default=PHOTOS, help="cover photos (default: the 600 phone photos)")
    ap.add_argument("--list", type=Path, help="only these file names (one per line), e.g. the QF 100 photos")
    a = ap.parse_args()
    root = a.out / a.arm
    (root / "cover").mkdir(parents=True, exist_ok=True)
    if a.list:
        photos = sorted(a.photos / ln.strip() for ln in a.list.read_text().splitlines() if ln.strip())
    else:
        photos = sorted(a.photos.glob("*.jpg"))
    photos = photos[: a.limit or None]

    # covers (parallel: each is a CLI process), then nzAC sequentially (jpeglib is not thread-safe)
    with ThreadPoolExecutor(a.workers) as ex:
        made = list(ex.map(lambda s: make_cover(a.arm, s, root), photos))
    rows = []
    for src, (cov, b) in zip(photos, made):
        nz = GE["nzac_of"](cov)
        rows.append((src, cov, nz, divisor(a.arm, b), b))
    with open(root / "bands.tsv", "w") as f:
        f.write("name\twidth\theight\tnzac\tdiv\tmax_bits\tcomfort_bits\tcaution_bits\tmax_bytes\tcomfort_bytes\tcaution_bytes\n")
        for src, _, nz, div, b in rows:
            mx, co, ca = band_frame_bits(nz, div)
            k = "si" if a.arm == "B" else "plain"
            f.write(f"{src.stem}\t{b['width']}\t{b['height']}\t{nz}\t{div}\t{mx}\t{co}\t{ca}\t"
                    f"{b[k + '_max']}\t{b[k + '_comfort']}\t{b[k + '_caution']}\n")
    print(f"arm {a.arm}: {len(rows)} covers, median nzAC {sorted(r[2] for r in rows)[len(rows) // 2]}", flush=True)

    fs = GE["FrameSize"](str(FRAME_SIZE))
    e = env()

    for code in a.codes:
        d = root / code
        if (d / "DONE").exists():
            print(f"{code}: done before", flush=True)
            continue
        d.mkdir(parents=True, exist_ok=True)

        def job(row):
            src, cov, nz, div, _ = row
            tb = 8 * int(round(target_bits(code, nz, div) / 8))
            dst = d / src.name
            msg = GE["message_for"](fs, src.stem, tb / nz, 2026, tb)
            if dst.exists():
                dst.unlink()
            cmd = [str(BIN), "encode", str(src), "--mode", "ghost", "-o", str(dst), "-m", msg,
                   "-p", GE["PASSPHRASE"], "--quiet"] + (["--qf", "92"] if a.arm == "B" else [])
            r = subprocess.run(cmd, capture_output=True, text=True, env=e)
            if r.returncode != 0:
                return src.stem, None, f"FAIL {r.stderr.strip()[:200]}"
            st = GE["parse_stats"](r.stderr)
            m = int(st.get("m", -1))
            row = [src.stem, nz, f"{tb / nz:.5f}", tb, m, len(msg), st.get("changes"), st.get("changes2"),
                   st.get("distortion"), st.get("bound"), st.get("w1"), st.get("w2"), st.get("lanes")]
            # within 8 bits, or the target sits in the frame-format gap (fs agrees with the encoder:
            # the frame is the closest one any message gives)
            ok = abs(m - tb) <= 8 or (abs(m - tb) <= FRAME_GAP_BITS and fs.bits(msg) == m)
            return src.stem, row, None if ok else f"MISS m={m} want {tb}"

        bad, out = [], []
        with ThreadPoolExecutor(a.workers) as ex:
            for name, row, err in ex.map(job, rows):
                if err:
                    bad.append((name, err))
                if row:
                    out.append(row)
        with open(root / f"stats_{code}.tsv", "w") as f:
            f.write("name\tnzac\tp\ttarget_m\tm\tmsg_len\tchanges\tchanges2\tdistortion\tbound\tw1\tw2\tlanes\n")
            for row in sorted(out):
                f.write("\t".join(str(x) for x in row) + "\n")
        if bad:
            print(f"{code}: {len(bad)} failed, e.g. {bad[:3]}", flush=True)
            return 1
        (d / "DONE").write_text(f"{len(out)} images\n")
        print(f"{code}: {len(out)} images", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
