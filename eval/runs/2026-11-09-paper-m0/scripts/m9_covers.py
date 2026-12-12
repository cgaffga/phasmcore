"""M9 covers (plan M9a/M9b; maintainer form 2026-12-08): colour 4:2:0 JPEGs, 1000 x 740, whose luma
grid has both kinds of padding Phasm must not betray:
- dummy blocks: 1000 px = 125 luma blocks and 740 px = 93 (both odd), which the 4:2:0 MCU (16 px)
  pads to 126 x 94: a dummy column and a dummy row, 219 blocks, that libjpeg writes with all AC = 0
  (M9a);
- a partial bottom block row: 740 = 92 x 8 + 4, so libjpeg fills the 4 rows below the image by
  replicating the last row before the DCT (M9b).

Two kinds of covers, every one through core's cover writer at QF 92 (deep_cover_writer, the release's
own, byte-identical to cjpeg):
- photo crops, two per photo of eval/data/wikimedia-8mp (the secondary set, as the M6 square-root
  check): "<stem>-r" at a position drawn from sha256(name), and "<stem>-s", the smoothest window of
  the photo (lowest mean absolute gray gradient over a 125 px grid of positions);
- a synthetic stress subset, "syn<NNN>-<kind><sigma>" (--synthetic, default 200): the dummy-block tell
  needs noise-free, graphics-like content. Tests 2026-12-08: without the mask, the release coder
  wrote non-zero dummy AC on core's regression cover (v31.rs dummy_blocks_untouched_at_max_payload)
  and on every hard-edged gradient tried, on some smooth gradients, and on no cover with sensor-like
  noise and no photo crop. Each channel is a linear ramp in a random direction (slopes up to 0.25
  per pixel, offset 20-120) plus the regression cover's faint ripple 2 sin(x / 37); kind "grad"
  clips it to 0..255, kind "post" wraps it mod 256 (hard edges, like posterized graphics), then
  Gaussian noise of sigma 0 / 0.5 / 1 / 2. The 8 families have equal shares.

Checks per cover (jpeglib): 4:2:0 sampling, luma 125 x 93 real blocks, chroma 63 x 47. libjpeg drops
the dummy blocks on read; core's parser counts them (dummy_count, run_m9.sh).
Output: <out>/cover/<name>.jpg; <out>/png/<name>.png (the pixels themselves: the precover of the Deep
Cover arm, encoded from them at QF 92 with exact side information); <out>/covers.tsv (name, kind, x,
y, gradient or noise sigma); DONE.

  python -I scripts/m9_covers.py [--limit N (0 all, -1 none)] [--synthetic 200] [--out campaign/sets/m9]
"""
from __future__ import annotations

import argparse
import hashlib
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

C = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign")
PHOTOS = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/data/wikimedia-8mp")
WR = C / "tools/writer-target/release/examples/deep_cover_writer"
W, H, STEP = 1000, 740, 125
KINDS, SIGMAS = ("grad", "post"), (0.0, 0.5, 1.0, 2.0)


def smoothest(g: np.ndarray) -> tuple[int, int, float]:
    """(x, y, mean absolute gradient) of the smoothest W x H window on a STEP grid."""
    h, w = g.shape
    grad = np.zeros((h, w))
    grad[:-1, :-1] = np.abs(np.diff(g, axis=1))[:-1, :] + np.abs(np.diff(g, axis=0))[:, :-1]
    ii = np.pad(grad.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    best = None
    for y in range(0, h - H + 1, STEP):
        for x in range(0, w - W + 1, STEP):
            s = (ii[y + H, x + W] - ii[y, x + W] - ii[y + H, x] + ii[y, x]) / (W * H)
            if best is None or s < best[2]:
                best = (x, y, float(s))
    return best


def mean_gradient(g: np.ndarray) -> float:
    return float(np.mean(np.abs(np.diff(g, axis=1))) + np.mean(np.abs(np.diff(g, axis=0))))


def synthetic(k: int) -> tuple[str, str, float, np.ndarray]:
    kind, sig = KINDS[k % 2], SIGMAS[(k // 2) % len(SIGMAS)]
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"m9-syn|{k}".encode()).digest()[:8], "big"))
    y, x = np.mgrid[0:H, 0:W].astype(np.float64)
    ch = []
    for _ in range(3):
        v = rng.uniform(20, 120) + rng.uniform(-0.25, 0.25) * x + rng.uniform(-0.25, 0.25) * y + 2.0 * np.sin(x / 37.0)
        v = np.floor(v) % 256 if kind == "post" else np.clip(np.floor(v), 0, 255)
        ch.append(v + (rng.normal(0, sig, size=v.shape) if sig > 0 else 0))
    px = np.clip(np.rint(np.dstack(ch)), 0, 255).astype(np.uint8)
    return f"syn{k:03d}-{kind}{sig:g}", kind, sig, px


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="first N photos (0: all; -1: none, synthetic only)")
    ap.add_argument("--synthetic", type=int, default=200)
    ap.add_argument("--out", type=Path, default=C / "sets/m9")
    a = ap.parse_args()
    cdir, pdir = a.out / "cover", a.out / "png"
    if (cdir / "DONE").exists():
        print("covers done")
        return 0
    cdir.mkdir(parents=True, exist_ok=True)
    pdir.mkdir(parents=True, exist_ok=True)
    photos = [] if a.limit < 0 else sorted(PHOTOS.glob("*.jpg"))[: a.limit or None]
    rows: list[str] = []
    todo: list[tuple[str, np.ndarray]] = []

    def add(name: str, kind: str, x: int, y: int, val: float, px: np.ndarray) -> None:
        rows.append(f"{name}\t{kind}\t{x}\t{y}\t{val:.3f}")
        if not (cdir / f"{name}.jpg").exists():
            todo.append((name, px))

    with tempfile.TemporaryDirectory(dir="/Volumes/EXTDISK/tmp") as td:
        def flush() -> int:
            ppms = []
            for name, px in todo:
                Image.fromarray(px).save(pdir / f"{name}.png")
                Image.fromarray(px).save(Path(td) / f"{name}.ppm")
                ppms.append(str(Path(td) / f"{name}.ppm"))
            todo.clear()
            if ppms:
                r = subprocess.run([str(WR), "92", str(cdir), *ppms], capture_output=True, text=True)
                for q in ppms:
                    Path(q).unlink()
                if r.returncode != 0:
                    print(f"writer failed: {r.stderr[:300]}", file=sys.stderr)
                    return 1
            return 0

        for p in photos:
            with Image.open(p) as im:
                rgb = np.asarray(im.convert("RGB"))
            hh, ww = rgb.shape[:2]
            if ww < W or hh < H:
                print(f"skip {p.stem}: {ww}x{hh}", file=sys.stderr)
                continue
            g = rgb.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
            rng = random.Random(hashlib.sha256(f"m9|{p.stem}".encode()).digest())
            rx, ry = rng.randint(0, ww - W), rng.randint(0, hh - H)
            sx, sy, sg = smoothest(g)
            add(f"{p.stem}-r", "r", rx, ry, mean_gradient(g[ry:ry + H, rx:rx + W]), rgb[ry:ry + H, rx:rx + W])
            add(f"{p.stem}-s", "s", sx, sy, sg, rgb[sy:sy + H, sx:sx + W])
            if len(todo) >= 100 and flush():
                return 1
        for k in range(a.synthetic):
            name, kind, sig, px = synthetic(k)
            add(name, kind, 0, 0, sig, px)
            if len(todo) >= 100 and flush():
                return 1
        if flush():
            return 1

    import jpeglib
    bad = []
    for ln in rows:
        name = ln.split("\t")[0]
        j = jpeglib.read_dct(str(cdir / f"{name}.jpg"))
        if not (j.Y.shape[:2] == (93, 125) and j.Cb.shape[:2] == (47, 63)
                and [list(r) for r in j.samp_factor] == [[2, 2], [1, 1], [1, 1]]):
            bad.append(name)
    if bad:
        print(f"check failed on {len(bad)} covers: {bad[:5]}", file=sys.stderr)
        return 1
    (a.out / "covers.tsv").write_text("name\tkind\tx\ty\tvalue\n" + "\n".join(rows) + "\n")
    (cdir / "DONE").write_text(f"{len(rows)} covers\n")
    print(f"{len(rows)} covers ({len(photos)} photos x 2 + {a.synthetic} synthetic), all 4:2:0, 125x93 real luma blocks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
