"""Fixed SRNet split for the paper campaign (protocol P6: 4000 train / 1000 val / 4800 test).

Rule (identical to every earlier SRNet run in eval/models/srnet): all BOSSbase 1.01 names except
5906.jpg, sorted by sha256(name); the first 4000 train, the next 1000 validate, the next 4800 test,
the last 199 are spare. Every arm and payload uses these lists intersected with the covers its
set contains (covers below the smallest frame are excluded per payload, protocol P2), so all
arms at one payload share their test images and paired differences need no re-alignment.

Usage: make_split.py <cover_dir> <out.json> [--check <earlier test_scores.json>]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cover_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--check", type=Path, help="earlier test_scores.json whose names must equal the test list")
    a = ap.parse_args()
    names = sorted(p.name for p in a.cover_dir.glob("*.jpg") if p.name != "5906.jpg")
    if len(names) != 9999:
        raise SystemExit(f"expected 9999 covers, found {len(names)}")
    keyed = sorted(names, key=lambda n: hashlib.sha256(n.encode()).hexdigest())
    split = {
        "rule": "all BOSSbase names except 5906.jpg, sorted by sha256(name); 4000 train, 1000 val, 4800 test, rest spare",
        "train": keyed[:4000],
        "val": keyed[4000:5000],
        "test": keyed[5000:9800],
        "spare": keyed[9800:],
    }
    if a.check:
        old = {r[0] for r in json.loads(a.check.read_text())}
        if old != set(split["test"]):
            raise SystemExit(f"test list differs from {a.check}")
        print(f"test list identical to {a.check}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(split, indent=0) + "\n")
    print({k: len(v) for k, v in split.items() if isinstance(v, list)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
