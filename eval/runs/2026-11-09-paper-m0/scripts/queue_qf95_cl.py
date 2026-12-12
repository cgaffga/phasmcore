"""Queue 2026-11-29: the coding-loss split at QF95 (plan M5b, maintainer form 2026-11-29), on the sets
of gen_sets_qf95_cl.sh as they complete.

Arms: the release (phasm, from M5), J-UNIWARD with the release's cost input (juni-same) and
J-UNIWARD at the release's own distortion (juni-dmatch), at 0.20 and 0.10, on the 10k BOSSbase QF95
covers. As RESULTS.md §8.4 at QF75: gap = release - juni-same, rest = release - juni-dmatch.
juni-pub (published code) is in M5's results (results/qf95_*.json) with the same names and folds.

Features: DCTR / GFR (rich_jpeg_features.py dctrgfr --qf 95, the reference QF95 steps), detectors
DCTR, GFR and DCTR+GFR with Kodovsky's FLD ensemble. The cover and release features come from M5
(feat/boss95-10k/rich/{cover,phasm/<code>}, marks in queue-marks-qf95/).

Lanes as queue_qf95.py: one extraction lane with 2 workers, one detector lane (4 threads, 6 once
the extraction is done). Resumable: per-job marks in queue-marks-qf95cl/, per-image feature files.
Log: logs/queue_qf95cl.log, per job logs/qqf95cl_<job>.log. Results: results/qf95cl_<fs>_<code>.json,
scores under scores/ (not in git).
"""
from __future__ import annotations

import datetime as dt
import os
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

C = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign")
RUN = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0")
SC = RUN / "scripts"
PY = "/Volumes/EXTDISK/phasm-stego/phasm/eval/.venv/bin/python"
COV95 = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/data/bossbase/jpeg_qf95")
S95 = C / "sets/boss95-10k"
F95 = C / "feat/boss95-10k"
MARK = C / "queue-marks-qf95cl"
MARK95 = C / "queue-marks-qf95"
LOG = C / "logs"
RESULTS = RUN / "results"
SCORES = RUN / "scores"
BASE_ENV = dict(os.environ, PHASM_TMP="/Volumes/EXTDISK/tmp/phasm")
XWORKERS = "2"
QF = "95"

CODES = ["p2000", "p1000"]
NEW = ["juni-same", "juni-dmatch"]
ARMS = ["phasm", *NEW]

lock = threading.Lock()
extract_finished = threading.Event()
RUNNING = [0]


def log(msg: str) -> None:
    with lock:
        with open(LOG / "queue_qf95cl.log", "a") as f:
            f.write(f"{dt.datetime.now():%m-%d %H:%M:%S} {msg}\n")


def threads(n: int) -> dict:
    t = str(n)
    return dict(OMP_NUM_THREADS=t, OPENBLAS_NUM_THREADS=t, MKL_NUM_THREADS=t, VECLIB_MAXIMUM_THREADS=t, XGB_JOBS=t)


def gen_running() -> bool:
    return subprocess.run(["pgrep", "-f", "gen_sets_qf95_cl.sh"], capture_output=True).returncode == 0


def set_done(arm: str, code: str) -> bool:
    return (S95 / arm / code / "DONE").exists()


def feat(arm: str, code: str) -> Path:
    return F95 / "rich" / "cover" if arm == "cover" else F95 / "rich" / arm / code


def done(name: str) -> bool:
    """A job of this queue, or an M5 job (cover / release features)."""
    return (MARK / f"{name}.done").exists() or (MARK95 / f"{name}.done").exists()


@dataclass
class Job:
    name: str
    ready: Callable[[], bool]
    never: Callable[[], bool]
    cmd: Callable[[], list[str]]
    kind: str = "extract"
    env: dict = field(default_factory=dict)


def run_job(j: Job) -> None:
    cmd = j.cmd()
    env = {**BASE_ENV, **j.env}
    env.update(threads((6 if extract_finished.is_set() else 4) if j.kind == "detect" else 1))
    log(f"START {j.name}")
    t0 = time.time()
    with open(LOG / f"qqf95cl_{j.name}.log", "a") as out:
        rc = subprocess.call(["nice", "-n", "19", *cmd], stdout=out, stderr=subprocess.STDOUT, env=env)
    mins = (time.time() - t0) / 60
    if rc == 0:
        (MARK / f"{j.name}.done").write_text(f"{dt.datetime.now()} {mins:.1f} min\n")
        log(f"DONE {j.name} in {mins:.1f} min")
    else:
        log(f"FAIL {j.name} rc={rc} after {mins:.1f} min")


def lane(label: str, pending: list[Job], finished: threading.Event | None = None) -> None:
    log(f"{label} lane starts")
    while True:
        with lock:
            if not pending:
                break
            job = next((j for j in pending if j.ready()), None)
            if job is not None:
                pending.remove(job)
                RUNNING[0] += 1
                gone = []
            else:
                gone = [j for j in pending if j.never()]
                for j in gone:
                    pending.remove(j)
        if job is None:
            for j in gone:
                log(f"SKIP {j.name}: inputs will not come")
            if not gone:
                time.sleep(60)
            continue
        try:
            run_job(job)
        finally:
            with lock:
                RUNNING[0] -= 1
    if finished is not None:
        finished.set()
    log(f"{label} lane finished")


# ------------------------------------------------------------------ extraction

def xjob(arm: str, code: str) -> Job:
    def cmd() -> list[str]:
        return [PY, str(SC / "rich_jpeg_features.py"), "dctrgfr", str(S95 / arm / code), str(feat(arm, code)),
                "--workers", XWORKERS, "--qf", QF]

    return Job(name=f"rich_{arm}_{code}", ready=lambda: set_done(arm, code),
               never=lambda: not set_done(arm, code) and not gen_running(), cmd=cmd)


EXTRACT = [xjob(a, c) for c in CODES for a in NEW]


# ------------------------------------------------------------------ detection

def names_file(code: str) -> Path:
    """Images present in the cover set and in every arm at this payload."""
    p = F95 / "lists" / f"qf95cl_{code}.txt"
    if not all(set_done(a, code) for a in ARMS):
        raise RuntimeError(f"names_file({code}) before every set at {code} is DONE")
    if not p.exists():
        s = {f.stem for f in COV95.glob("*.jpg")}
        for a in ARMS:
            s &= {f.stem for f in (S95 / a / code).glob("*.jpg")}
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(sorted(s, key=lambda x: int(x) if x.isdigit() else x)) + "\n")
        log(f"names {code}: {len(s)} images common to the covers and {', '.join(ARMS)}")
    return p


COLS = {"dctr": "0:8000", "gfr": "8000:25000", "dctrgfr": None}


def djob(fs: str, code: str) -> Job:
    name = f"qf95cl_{fs}_{code}"
    needs = ["rich_cover"] + [f"rich_{a}_{code}" for a in ARMS]

    def cmd() -> list[str]:
        c = [PY, str(SC / "detect.py"), "--out", str(RESULTS / f"{name}.json"), "--scores", str(SCORES / name),
             "--cover", str(feat("cover", "")), "--models", "ens", "--names", str(names_file(code))]
        for a in ARMS:
            c += ["--arm", f"{a}={feat(a, code)}"]
        if COLS.get(fs):
            c += ["--cols", COLS[fs]]
        return c

    return Job(name=f"det_{name}", ready=lambda: all(done(n) for n in needs),
               never=lambda: extract_finished.is_set() and RUNNING[0] == 0 and not all(done(n) for n in needs),
               cmd=cmd, kind="detect")


DETECT = [djob(fs, c) for c in CODES for fs in ("dctrgfr", "gfr", "dctr")]


def main() -> None:
    for d in (MARK, LOG, RESULTS, SCORES, F95):
        d.mkdir(parents=True, exist_ok=True)
    ext = [j for j in EXTRACT if not done(j.name)]
    det = [j for j in DETECT if not done(j.name)]
    log(f"queue start: {len(ext)} extraction and {len(det)} detector jobs to do; "
        f"{XWORKERS} extraction workers, one detector lane")
    ts = [threading.Thread(target=lane, args=("extract", ext, extract_finished)),
          threading.Thread(target=lane, args=("detect", det))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    log("QUEUE QF95 CL FINISHED")


if __name__ == "__main__":
    main()
