"""M9 statistics (structure and padding side channels; maintainer form 2026-12-08). Sets: run_m9.sh.

M9a, dummy blocks (the MCU padding of a 4:2:0 image with an odd luma block count; libjpeg writes them
with all AC zero, so any non-zero AC there is a deterministic tell with no false alarm on libjpeg
covers):
  - the M9 sets (sets/m9/dummy/<arm>_<code>.tsv from core's parser, dummy_count): per arm, payload and
    cover family (photo crop at a random position "r", the photo's smoothest window "s", synthetic
    smooth gradient "grad", synthetic posterized gradient "post"): images, images with any non-zero
    dummy AC (= the tell's detection rate), non-zero dummy AC in all;
  - the M6 phone sets (sets/m6/<A|B>/<code>, the release at every band): dummy coefficients changed
    against each image's own cover (dummy_count --diff; a phone encoder may put content there).
M9b, partial edge blocks (Benes, Harmann & Boehme, WIFS 2026: libjpeg fills the part of an edge block
outside the image by replicating the last row before the DCT, and an embedding change breaks that).
A simple statistic of our own, not their detector: for the bottom block row of the M9 covers (740 =
92 x 8 + 4: 4 real rows, 4 padded), decode every block without rounding (dequantize, orthonormal
IDCT, + 128) and take the mean over the row of the squared deviation of the 4 padded rows from the
last real row. Cover vs stego per image: AUC (stego above cover), 95 % bootstrap CI over images
(campaign_stats.auc_boot), and the share of images whose stego is above its own cover. Arms: the
release plain and Deep Cover, and J-UNIWARD simulated with the release's cost definition (juni-same)
at the release's plain payloads.
M9c, file structure (Zorek, Pevny & Boehme, EuroS&P 2026): the stego file's segment sequence against its
cover's (every marker segment before and after the scans, with its bytes; the entropy-coded data is
what embedding changes): M6 arm A (cover = the phone's own JPEG), arm B (cover = core's writer), the
M9 plain and Deep Cover sets (cover = core's writer, byte-identical to cjpeg). Per set: images whose
segments are identical, and which segment kinds differ otherwise.

  python -I scripts/m9_stats.py [--json results/m9_stats.json] [--boot 1000]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import campaign_stats as cs  # noqa: E402

C = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign")
S = C / "sets/m9"
M6 = C / "sets/m6"
DC = C / "abl3/target/release/examples/dummy_count"
RES = HERE.parent / "results"
M6_CODES = ["comfort", "caution", "p0250", "p0500", "p1000", "max"]


def family(name: str, kinds: dict[str, str]) -> str:
    return kinds.get(name, "?")


def read_tsv(p: Path) -> list[dict]:
    return list(csv.DictReader(open(p), delimiter="\t"))


# ------------------------------------------------------------------ M9a

def m9a_sets(kinds: dict[str, str]) -> dict:
    out = {}
    for p in sorted((S / "dummy").glob("*.tsv")):
        tag = p.stem
        rows = read_tsv(p)
        fam = defaultdict(lambda: [0, 0, 0])
        for r in rows:
            f = "cover" if tag == "cover" else family(r["name"], kinds)
            v = fam[f]
            v[0] += 1
            v[1] += int(r["dummy_blocks_nz"]) > 0
            v[2] += int(r["dummy_ac_nz"])
        out[tag] = {f: {"images": v[0], "with_tell": v[1], "nonzero_dummy_ac": v[2]} for f, v in sorted(fam.items())}
    return out


def m9a_m6() -> dict:
    out = {}
    for arm in ("A", "B"):
        for code in M6_CODES:
            d = M6 / arm / code
            files = sorted(str(f) for f in d.glob("*.jpg"))
            if not files:
                continue
            rows = []
            for i in range(0, len(files), 200):
                r = subprocess.run([str(DC), "--diff", str(M6 / arm / "cover"), *files[i:i + 200]],
                                   capture_output=True, text=True, check=True)
                rows += [ln.split("\t") for ln in r.stdout.splitlines()[1:]]
            with_d = [r for r in rows if int(r[1]) > 0]
            out[f"{arm}_{code}"] = {"images": len(rows), "with_dummy_blocks": len(with_d),
                                    "cover_dummy_ac_nonzero_images": sum(int(r[4]) > 0 for r in with_d),
                                    "dummy_coeffs_changed": sum(int(r[2]) for r in rows),
                                    "images_changed": sum(int(r[2]) > 0 for r in rows)}
    return out


# ------------------------------------------------------------------ M9b

def pad_stat(path: str) -> float:
    import jpeglib
    from scipy.fft import idctn
    j = jpeglib.read_dct(path)
    q = j.qt[0].astype(np.float64)
    blk = j.Y[-1].astype(np.float64) * q[None]          # bottom block row: (125, 8, 8), [row, col]
    x = idctn(blk, axes=(1, 2), norm="ortho") + 128.0
    real = 740 - 8 * (j.Y.shape[0] - 1)                   # real rows in the last block row (4)
    dev = x[:, real:, :] - x[:, real - 1:real, :]
    return float(np.mean(dev * dev))


def m9b(boot: int) -> dict:
    arms = {f"mask-plain_{c}": S / "mask-plain" / c for c in ("p0500", "p1000", "p2000")}
    arms |= {f"juni-same_{c}": S / "juni-same" / c for c in ("p0500", "p1000", "p2000")}
    arms |= {f"mask-si_{c}": S / "mask-si" / c for c in ("p1000", "p2000", "p2500")}
    covers = sorted((S / "cover").glob("*.jpg"))
    with ProcessPoolExecutor(4) as ex:
        cov = dict(zip([c.stem for c in covers], ex.map(pad_stat, map(str, covers), chunksize=32)))
        out = {"cover_median": float(np.median(list(cov.values())))}
        rng = np.random.default_rng(20261208)
        for tag, d in arms.items():
            files = sorted(d.glob("*.jpg"))
            if not files:
                continue
            st = dict(zip([f.stem for f in files], ex.map(pad_stat, map(str, files), chunksize=32)))
            names = sorted(set(st) & set(cov))
            neg = np.array([cov[n] for n in names])
            pos = np.array([st[n] for n in names])
            bs = [cs.auc_boot(neg, pos, rng.integers(0, len(names), len(names))) for _ in range(boot)]
            out[tag] = {"n": len(names), "auc": cs.auc(neg, pos),
                        "auc_ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                        "stego_above_own_cover": float(np.mean(pos > neg)),
                        "stego_median": float(np.median(pos))}
    return out


# ------------------------------------------------------------------ M9c

def segments(path: str) -> list[tuple[str, str]]:
    """(marker, sha256 of the segment bytes) for every segment outside the entropy-coded data."""
    b = Path(path).read_bytes()
    out, i, n = [], 2, len(b)
    assert b[:2] == b"\xff\xd8", path
    out.append(("SOI", ""))
    while i < n:
        if b[i] != 0xFF:
            raise ValueError(f"{path}: no marker at {i}")
        m = b[i + 1]
        if m == 0xD9:
            out.append(("EOI", ""))
            break
        if m == 0xFF:
            i += 1
            continue
        ln = int.from_bytes(b[i + 2:i + 4], "big")
        seg = b[i:i + 2 + ln]
        name = {0xC0: "SOF0", 0xC1: "SOF1", 0xC2: "SOF2", 0xC4: "DHT", 0xDB: "DQT", 0xDD: "DRI", 0xDA: "SOS",
                0xFE: "COM"}.get(m, f"APP{m - 0xE0}" if 0xE0 <= m <= 0xEF else f"M{m:02X}")
        out.append((name, hashlib.sha256(seg).hexdigest()[:16]))
        i += 2 + ln
        if m == 0xDA:  # skip the entropy-coded data up to the next real marker (not 0xFF00 or RSTn)
            while True:
                j = b.find(b"\xff", i)
                if j < 0 or j >= n - 1:
                    i = n
                    break
                if b[j + 1] == 0x00 or 0xD0 <= b[j + 1] <= 0xD7 or b[j + 1] == 0xFF:
                    i = j + 1 if b[j + 1] == 0xFF else j + 2
                    continue
                i = j
                break
    trailer = len(b) - (i + 2)
    if trailer > 0:
        out.append(("TRAILER", hashlib.sha256(b[i + 2:]).hexdigest()[:16]))
    return out


def diff_pair(args: tuple[str, str]) -> tuple[bool, list[str]]:
    c, s = segments(args[0]), segments(args[1])
    if c == s:
        return True, []
    kinds = sorted({k for k, _ in c} | {k for k, _ in s})
    differ = [k for k in kinds if [h for kk, h in c if kk == k] != [h for kk, h in s if kk == k]]
    if [k for k, _ in c] != [k for k, _ in s]:
        differ.append("ORDER")
    return False, differ


def m9c() -> dict:
    sets = {f"m6-{arm}_{code}": (M6 / arm / "cover", M6 / arm / code) for arm in ("A", "B") for code in ("comfort", "max")}
    sets |= {"m9-plain_p2000": (S / "cover", S / "mask-plain" / "p2000"),
             "m9-si_p2000": (S / "cover", S / "mask-si" / "p2000"),
             "m9-sh3_p2000": (S / "cover", S / "mask-sh" / "sh3" / "p2000")}
    out = {}
    with ProcessPoolExecutor(4) as ex:
        for tag, (cd, sd) in sets.items():
            files = sorted(sd.glob("*.jpg"))
            if not files:
                continue
            pairs = [(str((cd / f.name).resolve()), str(f)) for f in files]
            res = list(ex.map(diff_pair, pairs, chunksize=16))
            cnt = Counter(k for ok, ks in res for k in ks)
            out[tag] = {"images": len(res), "identical_segments": sum(ok for ok, _ in res),
                        "differing_kinds": dict(cnt)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=RES / "m9_stats.json")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--parts", default="a,b,c")
    a = ap.parse_args()
    kinds = {r["name"]: r["kind"] for r in read_tsv(S / "covers.tsv")} if (S / "covers.tsv").exists() else {}
    res = json.loads(a.json.read_text()) if a.json.exists() else {}
    if "a" in a.parts.split(","):
        res["m9a_sets"] = m9a_sets(kinds)
        res["m9a_m6"] = m9a_m6()
    if "b" in a.parts.split(","):
        res["m9b"] = m9b(a.boot)
    if "c" in a.parts.split(","):
        res["m9c"] = m9c()
    a.json.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
