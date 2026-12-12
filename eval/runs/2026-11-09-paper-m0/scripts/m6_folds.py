"""M6 folds by photo (maintainer form 2026-12-01: 3 folds, every photo tested once).

Photos are grouped by make (the file name's prefix: apple, samsung, google, xiaomi, others), ordered
within a make by sha256("m6-fold|name") and dealt round robin to folds 0, 1, 2, so every fold has
the same make mix. For fold k the detector trains on the photos of the other two folds (about 400),
of which 50 (the first by sha256("m6-val|name"), dealt the same way across makes) are its
validation photos; the photos of fold k are its test photos, scored whole by m6_score.py.

Writes campaign/m6/splits/folds.tsv (name, make, fold) and f<k>.json with the tile names of
train / val (from the arm's tile directory; both arms have the same tile names). The trainer also
wants a "test" list: it gets the val tiles (its own test numbers are not used; M6 tests whole photos).
  m6_folds.py [--tiles campaign/m6/tiles/A] [--out campaign/m6/splits]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

C = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign")
PHOTOS = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/data/commons-phones")
K, NVAL = 3, 50


def h(tag: str, name: str) -> int:
    return int(hashlib.sha256(f"{tag}|{name}".encode()).hexdigest(), 16)


def folds(names: list[str]) -> dict[str, int]:
    by = defaultdict(list)
    for n in names:
        by[n.split("_")[0]].append(n)
    out, i = {}, 0
    for make in sorted(by):
        for n in sorted(by[make], key=lambda x: h("m6-fold", x)):
            out[n] = i % K
            i += 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", type=Path, default=C / "m6/tiles/A")
    ap.add_argument("--out", type=Path, default=C / "m6/splits")
    ap.add_argument("--photos", type=Path, default=PHOTOS)
    a = ap.parse_args()
    names = sorted(p.stem for p in a.photos.glob("*.jpg"))
    f = folds(names)
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "folds.tsv", "w") as fh:
        fh.write("name\tmake\tfold\n")
        for n in names:
            fh.write(f"{n}\t{n.split('_')[0]}\t{f[n]}\n")
    tiles = defaultdict(list)
    for t in sorted(p.name for p in (a.tiles / "cover").glob("*.jpg")):
        tiles[t.split("__")[0]].append(t)
    for k in range(K):
        train_photos = [n for n in names if f[n] != k]
        by = defaultdict(list)
        for n in train_photos:
            by[n.split("_")[0]].append(n)
        order = [n for make in sorted(by) for n in sorted(by[make], key=lambda x: h("m6-val", x))]
        # every make contributes in proportion: take every (len / NVAL)-th of the make-sorted list
        step = len(order) / NVAL
        val_photos = {order[int(i * step)] for i in range(NVAL)}
        split = {"train": [t for n in train_photos if n not in val_photos for t in tiles[n]],
                 "val": [t for n in sorted(val_photos) for t in tiles[n]]}
        split["test"] = split["val"]
        split["photos"] = {"train": sorted(set(train_photos) - val_photos), "val": sorted(val_photos),
                           "test": sorted(n for n in names if f[n] == k)}
        (a.out / f"f{k}.json").write_text(json.dumps(split, indent=0))
        print(f"fold {k}: test photos {len(split['photos']['test'])}, train photos {len(split['photos']['train'])} "
              f"({len(split['train'])} tiles), val photos {len(val_photos)} ({len(split['val'])} tiles)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
