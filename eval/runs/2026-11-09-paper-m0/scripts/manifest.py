"""Checksum manifests for the paper campaign (reproducibility, REPRODUCE.md).

Writes into ../manifests/:
- inputs.tsv: per input directory (BOSSbase QF75 / QF95 JPEGs, the raw PGMs and the M2 precovers):
  file count, total bytes, content digest.
- inputs_files_<name>.sha256: per-file sha256 of the three cover sources (jpeg_qf75, jpeg_qf95,
  boss-pgm), in `shasum -a 256` format, to find which file differs.
- sets.tsv: per stego / cover set directory in campaign scratch (every directory holding .jpg
  files): file count, total bytes, content digest.
- srnet_runs.tsv: per SRNet run: sha256 of checkpoints/best.pt, test_scores.json, test_logits.json.
- tools.tsv: sha256 of the campaign binaries and of the third-party reference code used for ports.
- photos.tsv, photos_files_<set>.sha256, photos_<set>.json (added 2026-11-28): the M6 photo sets
  (eval/data/commons-phones, wikimedia-8mp). Digest over the .jpg files only (the fetch's own
  bookkeeping files change on every resume); the .json is the set's manifest.json (source page,
  URL, sha1, licence, author, EXIF summary), kept for attribution and re-download.

Content digest of a directory = sha256 over the lines "<file name>  <sha256 of the file>\\n" of
its regular files (not recursing), sorted by name. A regenerated set is byte-identical exactly
when its digest matches. DONE marks and logs are skipped; .txt / .tsv files in a set directory
(excluded lists, encoder stats) are included, since they are generator output too.

Usage: nice -n 19 python manifest.py [--only inputs,sets,srnet,tools,photos]
Read-only on the data; takes about an hour for the full campaign (I/O bound).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parent.parent
OUT = RUN / "manifests"
EVAL = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval")
C = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign")
SKIP = {"DONE", ".DS_Store"}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dir_digest(d: Path, per_file: Path | None = None) -> tuple[int, int, str]:
    files = sorted((e for e in os.scandir(d) if e.is_file() and e.name not in SKIP and not e.name.endswith(".log")),
                   key=lambda e: e.name)
    lines, total = [], 0
    for e in files:
        lines.append(f"{e.name}  {sha(Path(e.path))}\n")
        total += e.stat().st_size
    if per_file is not None:
        per_file.write_text("".join(f"{l.split('  ')[1].strip()}  {l.split('  ')[0]}\n" for l in lines))
    return len(files), total, hashlib.sha256("".join(lines).encode()).hexdigest()


def inputs() -> None:
    m2 = C / "data" / "m2"
    dirs = {"jpeg_qf75": EVAL / "data/bossbase/jpeg_qf75", "jpeg_qf95": EVAL / "data/bossbase/jpeg_qf95"}
    if m2.is_dir():
        for p in sorted(m2.rglob("*")):
            if p.is_dir() and any(f.is_file() for f in p.iterdir()):
                dirs["m2/" + str(p.relative_to(m2))] = p
    rows = ["name\tpath\tfiles\tbytes\tdigest\n"]
    for name, d in dirs.items():
        pf = OUT / f"inputs_files_{name.replace('/', '_')}.sha256" if name in ("jpeg_qf75", "jpeg_qf95", "m2/boss-pgm") else None
        n, b, dg = dir_digest(d, pf)
        rows.append(f"{name}\t{d}\t{n}\t{b}\t{dg}\n")
        print(f"inputs {name}: {n} files {dg[:12]}", flush=True)
    (OUT / "inputs.tsv").write_text("".join(rows))


def sets() -> None:
    rows = ["set\tfiles\tbytes\tdigest\n"]
    root = C / "sets"
    for d in sorted(p for p in root.rglob("*") if p.is_dir()):
        try:
            has_jpg = any(e.name.endswith(".jpg") for e in os.scandir(d))
        except OSError:
            continue
        if not has_jpg:
            continue
        n, b, dg = dir_digest(d)
        rows.append(f"{d.relative_to(root)}\t{n}\t{b}\t{dg}\n")
        print(f"set {d.relative_to(root)}: {n} files {dg[:12]}", flush=True)
        (OUT / "sets.tsv.partial").write_text("".join(rows))
    (OUT / "sets.tsv").write_text("".join(rows))
    (OUT / "sets.tsv.partial").unlink(missing_ok=True)


def srnet() -> None:
    rows = ["run\tbest.pt\ttest_scores.json\ttest_logits.json\n"]
    for r in sorted((C / "srnet" / "runs").iterdir()):
        if not (r / "results.json").exists():
            continue
        cells = [sha(r / f) if (r / f).exists() else "-" for f in ("checkpoints/best.pt", "test_scores.json", "test_logits.json")]
        rows.append(f"{r.name}\t" + "\t".join(cells) + "\n")
    (OUT / "srnet_runs.tsv").write_text("".join(rows))
    print(f"srnet: {len(rows) - 1} runs", flush=True)


def tools() -> None:
    cands = [C / "p1/target/release/phasm", C / "abl/target/release/phasm", C / "abl2/target/release/phasm",
             C / "abl2/target/release/examples/guard_count", C / "tools/frame_size/target/release/frame_size"]
    cands += sorted((C / "tools/writer-target").rglob("deep_cover_writer")) if (C / "tools/writer-target").is_dir() else []
    cands += sorted(p for p in (C / "ref/dde").rglob("*") if p.is_file()) if (C / "ref/dde").is_dir() else []
    # Added 2026-12-12 (paper table of builds): the mask switch build, the constraint-height (h sweep)
    # build, the later build of the camera-JPEG sets and its cover dump, and the JIN-SRNet weights.
    cands += [C / "abl3/target/release/phasm", C / "abl5/target/release/phasm", C / "m6/target/release/phasm",
              C / "m6/target-knob/release/phasm", C / "ref/jin/JIN_SRNet/epoch=56_val_wAUC=0.8921.pt"]
    rows = ["path\tsha256\n"] + [f"{p}\t{sha(p)}\n" for p in cands if p.is_file() and os.access(p, os.R_OK)]
    (OUT / "tools.tsv").write_text("".join(rows))
    print(f"tools: {len(rows) - 1} files", flush=True)


def photos() -> None:
    rows = ["name\tpath\tfiles\tbytes\tdigest\n"]
    for name in ("commons-phones", "wikimedia-8mp"):
        d = EVAL / "data" / name
        files = sorted(d.glob("*.jpg"))
        lines = [f"{f.name}  {sha(f)}\n" for f in files]
        (OUT / f"photos_files_{name}.sha256").write_text("".join(f"{l.split('  ')[1].strip()}  {l.split('  ')[0]}\n"
                                                                 for l in lines))
        dg = hashlib.sha256("".join(lines).encode()).hexdigest()
        rows.append(f"{name}\t{d}\t{len(files)}\t{sum(f.stat().st_size for f in files)}\t{dg}\n")
        if (d / "manifest.json").is_file():
            shutil.copyfile(d / "manifest.json", OUT / f"photos_{name}.json")
        print(f"photos {name}: {len(files)} files {dg[:12]}", flush=True)
    (OUT / "photos.tsv").write_text("".join(rows))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="tools,srnet,inputs,sets,photos")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    for part in a.only.split(","):
        {"inputs": inputs, "sets": sets, "srnet": srnet, "tools": tools, "photos": photos}[part]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
