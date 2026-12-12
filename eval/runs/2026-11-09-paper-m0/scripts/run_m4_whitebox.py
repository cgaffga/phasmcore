"""Paper campaign M4, informed white-box coercer: run `coercer_view` over the M4 sets.

The coercer holds one stego JPEG and the surrendered PRIMARY passphrase (gen_exact.PASSPHRASE,
the passphrase gen_shadow_exact.py gives every primary, in every arm). Nothing here passes a
shadow passphrase; covers are passed only with --oracle (columns or_*, diagnostics, never part of
an attack statistic). Design: DESIGN.md next to this file.

Arms per image: sh0 = the release set p1000 (the primary alone, the same frame bits as every M4
arm), sh<K>_<size> = the M4 set sh<K>/p1000-<size> (K shadows of one size). Per-image rows go to
<out>/per_image/<arm>.tsv (sh0.tsv, sh1_s1000.tsv, ...); a run is resumable (rows already there
are skipped). The analysis (AUCs, bootstrap CIs, oracle checks) is analyze_m4_whitebox.py, run
at the end unless --no-analyze.

Usage (nice 19 is applied to every coercer_view process; at most 3 workers by campaign rule):
  run_m4_whitebox.py --out runs/smoke --sample 50 --sizes s1000,b64 --arms sh0,sh1,sh2 \
      --workers 3 [--oracle] [--names names.txt] [--chunk 25]
  full run (every image of every set, ~115k image-arms):
  run_m4_whitebox.py --out runs/full --workers 3 --oracle --chunk 100
"""
from __future__ import annotations

import argparse
import os
import random
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0/scripts")
sys.path.insert(0, str(SCRIPTS))
from gen_exact import PASSPHRASE  # noqa: E402  (the primary's passphrase of every arm)

C = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign")
SETS = C / "sets"
SH0 = SETS / "boss75-10k/phasm/p1000"
M4 = SETS / "boss75-10k-m4"
COVERS = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/data/bossbase/jpeg_qf75")
BIN = C / "abl4/target/release/examples/coercer_view"
SIZES = ("b64", "s0250", "s0500", "s1000")
MAX_WORKERS = 3


def name_key(s: str):
    return (len(s), s)


def arm_dir(arm: str) -> Path:
    """sh0 -> the release set; sh<K>_<size> -> M4 set."""
    if arm == "sh0":
        return SH0
    k, size = arm.split("_")
    return M4 / k / f"p1000-{size}"


def arm_labels(arms: list[str], sizes: list[str]) -> list[str]:
    out = []
    if "sh0" in arms:
        out.append("sh0")
    for size in sizes:
        for a in arms:
            if a != "sh0" and arm_dir(f"{a}_{size}").is_dir():
                out.append(f"{a}_{size}")
    return out


def read_done(f: Path) -> set[str]:
    if not f.exists():
        return set()
    lines = f.read_text().splitlines()
    return {ln.split("\t", 1)[0] for ln in lines[1:] if ln}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bin", type=Path, default=BIN)
    ap.add_argument("--sizes", default=",".join(SIZES))
    ap.add_argument("--arms", default="sh0,sh1,sh2,sh3")
    ap.add_argument("--names", type=Path, help="file with image names (one per line, no .jpg)")
    ap.add_argument("--sample", type=int, default=0, help="random sample of N names (seeded)")
    ap.add_argument("--sample-seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=25, help="images per coercer_view process")
    ap.add_argument("--oracle", action="store_true", help="also pass the covers (or_* columns)")
    ap.add_argument("--no-analyze", action="store_true")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    if a.workers > MAX_WORKERS:
        ap.error(f"at most {MAX_WORKERS} workers (campaign rule for this experiment)")
    sizes = [s for s in a.sizes.split(",") if s]
    arms = [x for x in a.arms.split(",") if x]
    for s in sizes:
        if s not in SIZES:
            ap.error(f"unknown size {s}")
    labels = arm_labels(arms, sizes)

    # names: --names, else a seeded sample of the images present in EVERY requested arm (--sample),
    # else every image. Each arm then runs the names its set holds (a set excludes the covers its
    # payload rules reject), so every size keeps its own image set, as the trained M4 detectors do;
    # the analysis pairs arms on the images both hold.
    have = {lab: {p.stem for p in arm_dir(lab).glob("*.jpg")} for lab in labels}
    if a.names:
        names = [ln.strip().removesuffix(".jpg") for ln in a.names.read_text().splitlines() if ln.strip()]
    elif a.sample:
        common = sorted(set.intersection(*have.values()), key=name_key)
        rng = random.Random(f"m4-whitebox|{a.sample_seed}")
        names = sorted(rng.sample(common, min(a.sample, len(common))), key=name_key)
    else:
        names = sorted(set.union(*have.values()), key=name_key)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "per_image").mkdir(exist_ok=True)
    (a.out / "names.txt").write_text("".join(f"{n}\n" for n in names))
    print(f"{len(names)} names x {len(labels)} arms: {', '.join(labels)}", flush=True)

    jobs: list[tuple[str, list[str]]] = []
    for lab in labels:
        done = read_done(a.out / "per_image" / f"{lab}.tsv")
        todo = [n for n in names if n in have[lab] and n not in done]
        for i in range(0, len(todo), a.chunk):
            jobs.append((lab, todo[i : i + a.chunk]))
    total_imgs = sum(len(j[1]) for j in jobs)
    print(f"{total_imgs} image-arms to run in {len(jobs)} chunks, {a.workers} workers", flush=True)

    env = dict(os.environ)
    env.setdefault("PHASM_TMP", "/Volumes/EXTDISK/tmp/phasm")
    env["RAYON_NUM_THREADS"] = "1"
    env.pop("PHASM_DETERMINISTIC_SEED", None)  # a decoder; nothing random anyway
    lock = threading.Lock()
    t0 = time.time()
    done_n = [0]

    def run(job):
        lab, chunk = job
        d = arm_dir(lab)
        lines = []
        for n in chunk:
            cov = str(COVERS / f"{n}.jpg") if a.oracle else "-"
            lines.append(f"{n}\t{d / (n + '.jpg')}\t{PASSPHRASE}\t{cov}\n")
        r = subprocess.run(["nice", "-n", "19", str(a.bin)], input="".join(lines), capture_output=True,
                           text=True, env=env)
        if r.returncode != 0:
            return lab, chunk, None, r.stderr[-2000:]
        return lab, chunk, r.stdout, r.stderr

    with ThreadPoolExecutor(a.workers) as ex:
        for lab, chunk, out, err in ex.map(run, jobs):
            if out is None:
                print(f"FAILED chunk {lab} {chunk[0]}..: {err}", file=sys.stderr, flush=True)
                continue
            if err.strip():
                print(err.strip(), file=sys.stderr, flush=True)
            rows = out.splitlines()
            f = a.out / "per_image" / f"{lab}.tsv"
            with lock:
                new = not f.exists()
                with open(f, "a") as fh:
                    if new:
                        fh.write(rows[0] + "\n")
                    for r_ in rows[1:]:
                        fh.write(r_ + "\n")
                done_n[0] += len(chunk)
                el = time.time() - t0
                print(f"{done_n[0]}/{total_imgs} image-arms, {el:.0f} s wall, "
                      f"{el * a.workers / max(done_n[0], 1):.2f} s per image-arm per worker", flush=True)

    if not a.no_analyze:
        cmd = [sys.executable, "-I", str(HERE / "analyze_m4_whitebox.py"), str(a.out), "--boot", str(a.boot)]
        return subprocess.call(["nice", "-n", "19"] + cmd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
