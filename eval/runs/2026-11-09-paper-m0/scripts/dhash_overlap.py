"""Near-duplicate check by 64-bit dHash on a 1/8-scale draft decode (read-only).
Usage: python -I dhash_overlap.py <new_dir> <old_dir> <out_tsv>"""
import sys
from pathlib import Path

from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None


def dhash(p: Path) -> int:
    with Image.open(p) as im:
        im.draft("L", (im.width // 8, im.height // 8))
        g = ImageOps.exif_transpose(im.convert("L")).resize((9, 8), Image.Resampling.BILINEAR)
    px = list(g.getdata())
    return sum(1 << i for i in range(64) if px[(i // 8) * 9 + i % 8] > px[(i // 8) * 9 + i % 8 + 1])


new = {p.name: dhash(p) for p in sorted(Path(sys.argv[1]).glob("*.jpg"))}
old = {p.name: dhash(p) for p in sorted(Path(sys.argv[2]).glob("*.jpg"))}
with open(sys.argv[3], "w") as fo:
    fo.write("a\tb\thamming\tkind\n")
    nn = list(new.items())
    for i, (a, ha) in enumerate(nn):
        for b, hb in nn[i + 1:]:
            d = bin(ha ^ hb).count("1")
            if d <= 6:
                fo.write(f"{a}\t{b}\t{d}\twithin-new\n")
        for b, hb in old.items():
            d = bin(ha ^ hb).count("1")
            if d <= 6:
                fo.write(f"{a}\t{b}\t{d}\tnew-vs-old\n")
print(f"hashed {len(new)} new, {len(old)} old")
