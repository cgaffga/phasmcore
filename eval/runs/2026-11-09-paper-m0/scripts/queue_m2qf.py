"""Queue 2026-12-01: the M2 rich-feature re-run with the right quantisation steps (RESULTS.md §11.5;
maintainer forms 2026-11-27 "re-run all of them", 2026-12-01 "no trimming", "start M2 now").

Every M2 DCTR / GFR feature of a QF92 or QF95 set was extracted with the QF75 steps (§11.3
caveat). This queue extracts those sets again with rich_jpeg_features.py --qf (the table of every
image checked; DCTR step 8 (2 - QF/50); GFR [0.5 1 1.5 2] at QF95, [0.725 1.45 2.175 2.9] at QF92,
our interpolation) and re-runs their DCTR and GFR detectors. hist and 4e-gray do not depend on the
QF and stay as they are; the QF75 sets were right and stay too.

Sets (44): QF95 g-P/p0500..p2000 (+ the jpeg_qf95 cover, whose M5 features are reused: identical
to a fresh --qf 95 run); QF92 cover/q92 + q92-{N,X} at 8 payloads, cover/g92 + g-{Dg,D} at 3,
cover/<v> + <v>-N/p2000, <v>-X/p2000, <v>-X/p2500 for v = og75-33, og95-33, og75-44, rs95.
(cover/og75-40 exists but no test uses it since 2026-11-21; left out.)
Features go to feat/boss-m2/rich-qf/<set> (the QF75-step features in rich/ stay untouched).

Tests (detect.py, names lists of the first M2 run, so the images are the same):
  m2qf_si92_<fs>_<code>, m2qf_gP_<fs>_<code>, m2qf_gD_<fs>_<code>, m2qf_<v>_<fs>; fs = dctr, gfr.
detect.py's default d_sub rule since 2026-12-01 applies (search on the reference arm, reuse for
all arms; RESULTS.md §13), so these differ from the first M2 run in the steps AND the d_sub rule.

Order: QF92 grid at 0.20 / 0.25, the guard block, the off-grid covers, QF92 at 0.10 / 0.05, the rest
of the grid. One extraction lane (workers read from campaign/m2qf-workers at each job start,
default 4: lower it when M6 needs the CPU) and one detector lane (one ensemble at a time, 4
threads while extraction runs, 6 after).

Resumable: marks in queue-marks-m2qf/, per-image feature files. A detector cannot resume; a job
killed mid-run is simply run again. Log: logs/queue_m2qf.log, per job logs/qm2qf_<job>.log.
  nohup nice -n 19 <eval venv python> scripts/queue_m2qf.py > $C/logs/queue_m2qf.out 2>&1 &
"""
from __future__ import annotations

import datetime as dt
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

C = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign")
RUN = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0")
SC = RUN / "scripts"
PY = "/Volumes/EXTDISK/phasm-stego/phasm/eval/.venv/bin/python"
S = C / "sets/boss-m2"
F = C / "feat/boss-m2"
FQ = F / "rich-qf"
J95 = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/data/bossbase/jpeg_qf95")
F95_COVER = C / "feat/boss95-10k/rich/cover"      # M5, --qf 95, identical to a fresh run
MARK = C / "queue-marks-m2qf"
LOG = C / "logs"
RESULTS = RUN / "results"
SCORES = RUN / "scores"
WORKERS_FILE = C / "m2qf-workers"
BASE_ENV = dict(os.environ, PHASM_TMP="/Volumes/EXTDISK/tmp/phasm")

GRID_FIRST = ["p2000", "p2500"]
GRID_MID = ["p1000", "p0500"]
GRID_REST = ["p0200", "p1500", "p3000", "p4000"]
GUARD = ["p2000", "p1000", "p0500"]
OG = ["og75-33", "og95-33", "og75-44", "rs95"]

lock = threading.Lock()
extract_finished = threading.Event()


def log(msg: str) -> None:
    with lock:
        with open(LOG / "queue_m2qf.log", "a") as f:
            f.write(f"{dt.datetime.now():%m-%d %H:%M:%S} {msg}\n")


def workers() -> str:
    try:
        n = int(WORKERS_FILE.read_text().strip())
        return str(max(1, min(n, 8)))
    except (OSError, ValueError):
        return "4"


def threads(n: int) -> dict:
    t = str(n)
    return dict(OMP_NUM_THREADS=t, OPENBLAS_NUM_THREADS=t, MKL_NUM_THREADS=t, VECLIB_MAXIMUM_THREADS=t)


def qf_of(key: str) -> int:
    return 95 if key == "cover/qf95" or key.startswith("g-P/") else 92


def feat(key: str) -> Path:
    return F95_COVER if key == "cover/qf95" else FQ / key


def done(name: str) -> bool:
    return (MARK / f"{name}.done").exists()


def fdone(key: str) -> bool:
    return key == "cover/qf95" or done(f"x_{key.replace('/', '_')}")


@dataclass
class Job:
    name: str
    ready: Callable[[], bool]
    cmd: Callable[[], list[str]]
    kind: str = "extract"


def run_job(j: Job) -> bool:
    cmd = j.cmd()
    env = {**BASE_ENV, **threads((6 if extract_finished.is_set() else 4) if j.kind == "detect" else 1)}
    log(f"START {j.name}" + (f" ({cmd[cmd.index('--workers') + 1]} workers)" if "--workers" in cmd else ""))
    t0 = time.time()
    with open(LOG / f"qm2qf_{j.name}.log", "a") as out:
        rc = subprocess.call(["nice", "-n", "19", *cmd], stdout=out, stderr=subprocess.STDOUT, env=env)
    mins = (time.time() - t0) / 60
    if rc == 0:
        (MARK / f"{j.name}.done").write_text(f"{dt.datetime.now()} {mins:.1f} min\n")
        log(f"DONE {j.name} in {mins:.1f} min")
        return True
    log(f"FAIL {j.name} rc={rc} after {mins:.1f} min")
    return False


# ------------------------------------------------------------------ sets, in priority order

def si92(codes: list[str]) -> list[str]:
    return [f"q92-{a}/{c}" for c in codes for a in ("N", "X")]


SETS = (["cover/q92"] + si92(GRID_FIRST)
        + ["cover/g92"] + [f"g-{a}/{c}" for c in GUARD for a in ("P", "Dg", "D")]
        + [k for v in OG for k in (f"cover/{v}", f"{v}-N/p2000", f"{v}-X/p2000", f"{v}-X/p2500")]
        + si92(GRID_MID) + si92(GRID_REST))


def xjob(key: str) -> Job:
    def cmd() -> list[str]:
        return [PY, "-I", str(SC / "rich_jpeg_features.py"), "dctrgfr", str(S / key), str(FQ / key),
                "--workers", workers(), "--qf", str(qf_of(key))]
    return Job(name=f"x_{key.replace('/', '_')}", ready=lambda: (S / key / "DONE").exists(), cmd=cmd)


EXTRACT = [xjob(k) for k in SETS]

# ------------------------------------------------------------------ detection

COLS = {"dctr": "0:8000", "gfr": "8000:25000"}
FSS = ("dctr", "gfr")


def djob(name: str, fs: str, cover: str, arms: list[tuple[str, str]], list_name: str) -> Job:
    keys = [cover, *[k for _, k in arms]]
    names = F / "lists" / f"{list_name}.txt"

    def cmd() -> list[str]:
        c = [PY, "-I", str(SC / "detect.py"), "--out", str(RESULTS / f"{name}.json"), "--scores", str(SCORES / name),
             "--cover", str(feat(cover)), "--models", "ens", "--names", str(names), "--cols", COLS[fs]]
        for lab, k in arms:
            c += ["--arm", f"{lab}={feat(k)}"]
        return c

    return Job(name=f"det_{name}", ready=lambda: all(fdone(k) for k in keys), cmd=cmd, kind="detect")


def si_jobs(codes: list[str]) -> list[Job]:
    return [djob(f"m2qf_si92_{fs}_{c}", fs, "cover/q92", [("N", f"q92-N/{c}"), ("X", f"q92-X/{c}")], f"si92_{c}")
            for c in codes for fs in FSS]


DETECT = (si_jobs(GRID_FIRST)
          + [j for c in GUARD for fs in FSS for j in (
              djob(f"m2qf_gP_{fs}_{c}", fs, "cover/qf95", [("P", f"g-P/{c}")], f"gP_{c}"),
              djob(f"m2qf_gD_{fs}_{c}", fs, "cover/g92", [("Dg", f"g-Dg/{c}"), ("D", f"g-D/{c}")], f"gD_{c}"))]
          + [djob(f"m2qf_{v}_{fs}", fs, f"cover/{v}", [("N20", f"{v}-N/p2000"), ("X20", f"{v}-X/p2000"),
                                                      ("X25", f"{v}-X/p2500")], v)
             for v in OG for fs in FSS]
          + si_jobs(GRID_MID) + si_jobs(GRID_REST))


def lane(label: str, pending: list[Job], finished: threading.Event | None = None) -> None:
    log(f"{label} lane starts: {len(pending)} jobs")
    failed = 0
    while pending:
        job = next((j for j in pending if j.ready()), None)
        if job is None:
            if label == "detect" and extract_finished.is_set():
                for j in pending:
                    log(f"SKIP {j.name}: its features did not complete")
                break
            time.sleep(60)
            continue
        pending.remove(job)
        failed += not run_job(job)
    if finished is not None:
        finished.set()
    log(f"{label} lane finished, {failed} failed")


def main() -> None:
    for d in (MARK, LOG, RESULTS, SCORES, FQ):
        d.mkdir(parents=True, exist_ok=True)
    missing = [j.name for j in DETECT if not (F / "lists" / f"{j.cmd()[j.cmd().index('--names') + 1].split('/')[-1]}").exists()]
    if missing:
        log(f"names lists missing for {missing}; stop")
        raise SystemExit(1)
    ext = [j for j in EXTRACT if not done(j.name)]
    det = [j for j in DETECT if not done(j.name)]
    log(f"queue start: {len(ext)} of {len(EXTRACT)} extraction and {len(det)} of {len(DETECT)} detector jobs to do; "
        f"extraction workers from {WORKERS_FILE.name} (now {workers()}), one detector at a time")
    ts = [threading.Thread(target=lane, args=("extract", ext, extract_finished)),
          threading.Thread(target=lane, args=("detect", det))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    log("QUEUE M2QF FINISHED")


if __name__ == "__main__":
    main()
