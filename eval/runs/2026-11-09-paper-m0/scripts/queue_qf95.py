"""Queue 2026-11-27: feature detectors for plan M5 (BOSSbase QF95) on the 10k QF95 sets
(gen_sets_qf95.sh), as their sets complete. Maintainer form 2026-11-27: the CPU block after the M2
features.

Arms: the release (phasm) and J-UNIWARD (published code, juni-pub) at 0.02 ... 0.40 and the empty
message, every arm at a payload on the same covers, the release first, so detect.py's paired
differences are juni-pub - release.

Features, same extractors as the QF75 blocks: hist (92-d, XGB), 4e-gray (3,694-d, XGB), DCTR
(8,000-d) and GFR (17,000-d) with Kodovsky's FLD ensemble; DCTR+GFR at 0.05 / 0.10 / 0.20. DCTR and
GFR run with --qf 95: DCTR's step 8 (2 - 95/50) = 0.8 and GFR's [0.5 1 1.5 2] (the reference code's
QF95 values), and every image's luma table is checked to be IJG QF95. The cover features are
extracted here from eval/data/bossbase/jpeg_qf95 (feat/boss95-10k/<kind>/cover).

Lanes, as queue_m2.py since 2026-11-23: one extraction lane with 2 workers (the Mac stays usable),
one detector lane (4 threads, 6 once the extraction is done). Resumable: per-job marks in
queue-marks-qf95/, per-image feature files (atomic writes, existing files skipped). Log:
logs/queue_qf95.log, per job logs/qqf95_<job>.log. Results: results/qf95_<fs>_<code>.json, scores
under scores/ (not in git).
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
MARK = C / "queue-marks-qf95"
LOG = C / "logs"
RESULTS = RUN / "results"
SCORES = RUN / "scores"
BASE_ENV = dict(os.environ, PHASM_TMP="/Volumes/EXTDISK/tmp/phasm")
XWORKERS = "2"
QF = "95"

CODES = ["p2000", "p0500", "p1000", "p4000", "p3000", "p1500", "p0200", "empty"]
ARMS = ["phasm", "juni-pub"]
KINDS = ("hist", "4e", "rich")

lock = threading.Lock()
extract_finished = threading.Event()
RUNNING = [0]


def log(msg: str) -> None:
    with lock:
        with open(LOG / "queue_qf95.log", "a") as f:
            f.write(f"{dt.datetime.now():%m-%d %H:%M:%S} {msg}\n")


def threads(n: int) -> dict:
    t = str(n)
    return dict(OMP_NUM_THREADS=t, OPENBLAS_NUM_THREADS=t, MKL_NUM_THREADS=t, VECLIB_MAXIMUM_THREADS=t, XGB_JOBS=t)


def gen_running() -> bool:
    return subprocess.run(["pgrep", "-f", "gen_sets_qf95.sh"], capture_output=True).returncode == 0


def set_done(arm: str, code: str) -> bool:
    return arm == "cover" or (S95 / arm / code / "DONE").exists()


def set_dir(arm: str, code: str) -> Path:
    return COV95 if arm == "cover" else S95 / arm / code


def feat(kind: str, arm: str, code: str) -> Path:
    return F95 / kind / "cover" if arm == "cover" else F95 / kind / arm / code


def done(name: str) -> bool:
    return (MARK / f"{name}.done").exists()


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
    with open(LOG / f"qqf95_{j.name}.log", "a") as out:
        rc = subprocess.call(["nice", "-n", "19", *cmd], stdout=out, stderr=subprocess.STDOUT, env=env)
    mins = (time.time() - t0) / 60
    if rc == 0:
        (MARK / f"{j.name}.done").write_text(f"{dt.datetime.now()} {mins:.1f} min\n")
        log(f"DONE {j.name} in {mins:.1f} min")
    else:
        log(f"FAIL {j.name} rc={rc} after {mins:.1f} min")


def lane(label: str, pending: list[Job], finished: threading.Event | None = None,
         start_after: threading.Event | None = None) -> None:
    if start_after is not None:
        start_after.wait()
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

def xjob(arm: str, code: str, kind: str) -> Job:
    def cmd() -> list[str]:
        src, out = set_dir(arm, code), feat(kind, arm, code)
        if kind == "hist":
            return [PY, str(SC / "hist_features.py"), str(src), str(out), "--workers", XWORKERS]
        if kind == "4e":
            return [PY, str(SC / "rich_jpeg_features.py"), "4e", str(src), str(out), "--workers", XWORKERS]
        return [PY, str(SC / "rich_jpeg_features.py"), "dctrgfr", str(src), str(out), "--workers", XWORKERS, "--qf", QF]

    tag = "cover" if arm == "cover" else f"{arm}_{code}"
    return Job(name=f"{kind}_{tag}", ready=lambda: set_done(arm, code),
               never=lambda: not set_done(arm, code) and not gen_running(), cmd=cmd)


EXTRACT = ([xjob("cover", "", k) for k in KINDS]
           + [xjob(a, c, k) for c in CODES for k in KINDS for a in ARMS])


# ------------------------------------------------------------------ detection

def names_file(code: str) -> Path:
    """Images present in the cover set and in every arm at this payload."""
    p = F95 / "lists" / f"qf95_{code}.txt"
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
MODEL = {"hist": "xgb", "4e": "xgb", "dctr": "ens", "gfr": "ens", "dctrgfr": "ens"}
FKIND = {"hist": "hist", "4e": "4e", "dctr": "rich", "gfr": "rich", "dctrgfr": "rich"}


def djob(fs: str, code: str) -> Job:
    kind, name = FKIND[fs], f"qf95_{fs}_{code}"
    needs = [f"{kind}_cover"] + [f"{kind}_{a}_{code}" for a in ARMS]

    def cmd() -> list[str]:
        c = [PY, str(SC / "detect.py"), "--out", str(RESULTS / f"{name}.json"), "--scores", str(SCORES / name),
             "--cover", str(feat(kind, "cover", "")), "--models", MODEL[fs], "--names", str(names_file(code))]
        for a in ARMS:
            c += ["--arm", f"{a}={feat(kind, a, code)}"]
        if COLS.get(fs):
            c += ["--cols", COLS[fs]]
        return c

    return Job(name=f"det_{name}", ready=lambda: all(done(n) for n in needs),
               never=lambda: extract_finished.is_set() and RUNNING[0] == 0 and not all(done(n) for n in needs),
               cmd=cmd, kind="detect")


DETECT = ([djob(fs, c) for c in CODES for fs in ("hist", "4e", "dctr", "gfr")]
          + [djob("dctrgfr", c) for c in ("p2000", "p0500", "p1000")])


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
    log("QUEUE QF95 FINISHED")


if __name__ == "__main__":
    main()
