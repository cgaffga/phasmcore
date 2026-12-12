"""Queue 2026-11-20: feature detectors for plan M2 (side-informed embedding) on the sets of
gen_sets_m2.sh, as they complete. Maintainer form 2026-11-20: full M2 after M4.

Chained after M4 so the CPU never runs two queues' worth of jobs: the extraction lane starts once
queue_m4's extraction lane has finished, the detector lanes once queue_m4 itself has finished.

Tests (detect.py: cover vs each arm on the same names and folds, the first arm the reference of
the paired differences), each with hist (XGB), 4e-gray (XGB), DCTR and GFR (Kodovsky ensemble):
  m2_si<q>_<fs>_<code>   part 1: cover/q<q> vs N (plain), X (exact SI); q = 75, 92; 8 payloads
  m2_gP_<fs>_<code>      part 2: the original QF95 JPEG vs g-P (plain on it); 0.05 0.10 0.20
  m2_gD_<fs>_<code>      part 2: cover/g92 (same-size re-encode) vs g-Dg (guard), g-D (no guard)
  m2_<v>_<fs>            part 3: cover/<v> vs N at 0.20, X at 0.20, X at 0.25; v = og75-33,
                         og95-33, og75-44, rs95 (og75-44 replaced og75-40, which the guard catches:
                         maintainer form 2026-11-21)
Order: part 2, part 1 at 0.20 / 0.25, then 0.10 / 0.05, part 3, the rest of part 1.

Memory (maintainer form 2026-11-21, the Mac was swapping): extraction with 4 workers, at most one
ensemble detector (DCTR / GFR) at a time across both detector lanes. Slimmer from 2026-11-23
(maintainer form: the Mac is needed by day, SRNet keeps running): 2 extraction workers and one
detector lane, so one detector at a time of any kind.

Restartable: a detector cannot resume, so a queue stopped while one runs leaves it running as an
orphan. Write queue-marks-m2/<job>.running ("<pid> <start epoch>") before starting the next queue:
it adopts the job (no second copy, the detector lane waits for it) and marks it done when it exits
with its results JSON. Extraction jobs can simply be stopped (per-image files).

Resumable: per-job marks in queue-marks-m2/, per-image feature files. Log: logs/queue_m2.log, per
job logs/qm2_<job>.log. Results: results/m2_*.json, scores under scores/ (not in git). Run at nice 19:
  nohup nice -n 19 <eval venv python> queue_m2.py > $C/logs/queue_m2.out 2>&1 &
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
S = C / "sets/boss-m2"
F = C / "feat/boss-m2"
J95 = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/data/bossbase/jpeg_qf95")
MARK = C / "queue-marks-m2"
LOG = C / "logs"
RESULTS = RUN / "results"
SCORES = RUN / "scores"
BASE_ENV = dict(os.environ, PHASM_TMP="/Volumes/EXTDISK/tmp/phasm")
KINDS = ("hist", "4e", "rich")

GRID_FIRST = ["p2000", "p2500", "p1000", "p0500"]
GRID_REST = ["p0200", "p1500", "p3000", "p4000"]
GUARD = ["p2000", "p1000", "p0500"]
OG = ["og75-33", "og95-33", "og75-44", "rs95"]
XWORKERS = "2"  # extraction workers (memory 2026-11-21: 4; the Mac needed by day 2026-11-23: 2)
MAX_HEAVY = 1   # ensemble detectors running at once (memory, 2026-11-21)
DETECT_LANES = 1  # 2026-11-23: one detector at a time (was 2: a second lane after the extraction)

lock = threading.Lock()
extract_finished = threading.Event()
RUNNING = [0]
HEAVY = [0]


def log(msg: str) -> None:
    with lock:
        with open(LOG / "queue_m2.log", "a") as f:
            f.write(f"{dt.datetime.now():%m-%d %H:%M:%S} {msg}\n")


def threads(n: int) -> dict:
    t = str(n)
    return dict(OMP_NUM_THREADS=t, OPENBLAS_NUM_THREADS=t, MKL_NUM_THREADS=t, VECLIB_MAXIMUM_THREADS=t, XGB_JOBS=t)


def running(pattern: str) -> bool:
    return subprocess.run(["pgrep", "-f", pattern], capture_output=True).returncode == 0


def gen_running() -> bool:
    return running("gen_sets_m2.sh")


def m4_log_has(text: str) -> bool:
    p = LOG / "queue_m4.log"
    return p.exists() and text in p.read_text()


def m4_extract_over() -> bool:
    return m4_log_has("extract lane finished") or not running(r"queue_m4\.py$")


def m4_over() -> bool:
    return m4_log_has("QUEUE M4 FINISHED") or not running(r"queue_m4\.py$")


# A "set" is (key, source dir); key is the feature sub-path.
def set_src(key: str) -> Path:
    return J95 if key == "cover/qf95" else S / key


def set_done(key: str) -> bool:
    return key == "cover/qf95" or (S / key / "DONE").exists()


def feat(kind: str, key: str) -> Path:
    return F / kind / key


def done(name: str) -> bool:
    return (MARK / f"{name}.done").exists()


def fdone(kind: str, key: str) -> bool:
    return done(f"{kind}_{key.replace('/', '_')}")


@dataclass
class Job:
    name: str
    ready: Callable[[], bool]
    never: Callable[[], bool]
    cmd: Callable[[], list[str]]
    kind: str = "extract"
    env: dict = field(default_factory=dict)
    heavy: bool = False


def run_job(j: Job) -> None:
    cmd = j.cmd()
    env = {**BASE_ENV, **j.env}
    env.update(threads((6 if extract_finished.is_set() else 4) if j.kind == "detect" else 1))
    log(f"START {j.name}")
    t0 = time.time()
    with open(LOG / f"qm2_{j.name}.log", "a") as out:
        rc = subprocess.call(["nice", "-n", "19", *cmd], stdout=out, stderr=subprocess.STDOUT, env=env)
    mins = (time.time() - t0) / 60
    if rc == 0:
        (MARK / f"{j.name}.done").write_text(f"{dt.datetime.now()} {mins:.1f} min\n")
        log(f"DONE {j.name} in {mins:.1f} min")
    else:
        log(f"FAIL {j.name} rc={rc} after {mins:.1f} min")


def lane(label: str, pending: list[Job], finished: threading.Event | None = None,
         start_when: Callable[[], bool] | None = None, start_after: threading.Event | None = None) -> None:
    if start_when is not None:
        while not start_when():
            time.sleep(300)
    if start_after is not None:
        start_after.wait()
    log(f"{label} lane starts")
    while True:
        with lock:
            if not pending:
                break
            job = next((j for j in pending if j.ready() and not (j.heavy and HEAVY[0] >= MAX_HEAVY)), None)
            if job is not None:
                pending.remove(job)
                RUNNING[0] += 1
                HEAVY[0] += job.heavy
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
                HEAVY[0] -= job.heavy
    if finished is not None:
        finished.set()
    log(f"{label} lane finished")


# ------------------------------------------------------------------ sets, in priority order

def si_sets(q: int, codes: list[str]) -> list[str]:
    return [f"q{q}-{a}/{c}" for c in codes for a in ("N", "X")]


SETS = (["cover/qf95", "cover/g92"]
        + [f"g-{a}/{c}" for c in GUARD for a in ("P", "Dg", "D")]
        + ["cover/q75", "cover/q92"] + si_sets(75, GRID_FIRST[:2]) + si_sets(92, GRID_FIRST[:2])
        + si_sets(75, GRID_FIRST[2:]) + si_sets(92, GRID_FIRST[2:])
        + [k for v in OG for k in (f"cover/{v}", f"{v}-N/p2000", f"{v}-X/p2000", f"{v}-X/p2500")]
        + si_sets(75, GRID_REST) + si_sets(92, GRID_REST))


def xjob(key: str, kind: str) -> Job:
    feat_kind = {"rich": "dctrgfr", "4e": "4e"}.get(kind)

    def cmd() -> list[str]:
        src, out = set_src(key), feat(kind, key)
        if kind == "hist":
            return [PY, str(SC / "hist_features.py"), str(src), str(out), "--workers", XWORKERS]
        return [PY, str(SC / "rich_jpeg_features.py"), feat_kind, str(src), str(out), "--workers", XWORKERS]

    return Job(name=f"{kind}_{key.replace('/', '_')}", ready=lambda: set_done(key),
               never=lambda: not set_done(key) and not gen_running(), cmd=cmd)


EXTRACT = [xjob(k, kind) for k in SETS for kind in KINDS]


# ------------------------------------------------------------------ detection

COLS = {"dctr": "0:8000", "gfr": "8000:25000"}
MODEL = {"hist": "xgb", "4e": "xgb", "dctr": "ens", "gfr": "ens"}
FKIND = {"hist": "hist", "4e": "4e", "dctr": "rich", "gfr": "rich"}
FSS = ("hist", "4e", "dctr", "gfr")


def names_file(name: str, keys: list[str]) -> Path:
    p = F / "lists" / f"{name}.txt"
    if not p.exists():
        s = None
        for k in keys:
            n = {f.stem for f in set_src(k).glob("*.jpg")}
            s = n if s is None else s & n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(sorted(s, key=lambda x: int(x) if x.isdigit() else x)) + "\n")
        log(f"names {name}: {len(s)} images common to {', '.join(keys)}")
    return p


def djob(name: str, fs: str, cover: str, arms: list[tuple[str, str]], list_name: str) -> Job:
    kind = FKIND[fs]
    keys = [cover, *[k for _, k in arms]]

    def cmd() -> list[str]:
        c = [PY, str(SC / "detect.py"), "--out", str(RESULTS / f"{name}.json"), "--scores", str(SCORES / name),
             "--cover", str(feat(kind, cover)), "--models", MODEL[fs], "--names", str(names_file(list_name, keys))]
        for lab, k in arms:
            c += ["--arm", f"{lab}={feat(kind, k)}"]
        if COLS.get(fs):
            c += ["--cols", COLS[fs]]
        return c

    return Job(name=f"det_{name}", ready=lambda: all(fdone(kind, k) for k in keys),
               never=lambda: extract_finished.is_set() and RUNNING[0] == 0 and not all(fdone(kind, k) for k in keys),
               cmd=cmd, kind="detect", heavy=MODEL[fs] == "ens")


def si_jobs(codes: list[str]) -> list[Job]:
    return [djob(f"m2_si{q}_{fs}_{c}", fs, f"cover/q{q}", [("N", f"q{q}-N/{c}"), ("X", f"q{q}-X/{c}")], f"si{q}_{c}")
            for c in codes for q in (75, 92) for fs in FSS]


DETECT = ([j for c in GUARD for fs in FSS for j in (
              djob(f"m2_gP_{fs}_{c}", fs, "cover/qf95", [("P", f"g-P/{c}")], f"gP_{c}"),
              djob(f"m2_gD_{fs}_{c}", fs, "cover/g92", [("Dg", f"g-Dg/{c}"), ("D", f"g-D/{c}")], f"gD_{c}"))]
          + si_jobs(GRID_FIRST)
          + [djob(f"m2_{v}_{fs}", fs, f"cover/{v}", [("N20", f"{v}-N/p2000"), ("X20", f"{v}-X/p2000"),
                                                    ("X25", f"{v}-X/p2500")], v)
             for v in OG for fs in FSS]
          + si_jobs(GRID_REST))


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def adopt(j: Job, pid: int, t0: float) -> None:
    """Wait for a detector an earlier queue instance started (it runs on as an orphan), then mark it."""
    log(f"ADOPT {j.name} (pid {pid}, running {(time.time() - t0) / 60:.0f} min)")
    while alive(pid):
        time.sleep(30)
    mins = (time.time() - t0) / 60
    with lock:
        RUNNING[0] -= 1
        HEAVY[0] -= j.heavy
    out = RESULTS / f"{j.name.removeprefix('det_')}.json"
    if out.exists() and out.stat().st_size > 0 and out.stat().st_mtime >= t0:
        (MARK / f"{j.name}.done").write_text(f"{dt.datetime.now()} {mins:.1f} min (adopted)\n")
        log(f"DONE {j.name} in {mins:.1f} min (adopted)")
    else:
        log(f"FAIL {j.name}: adopted pid {pid} exited without a new {out.name} (rerun on the next start)")
    (MARK / f"{j.name}.running").unlink(missing_ok=True)


def main() -> None:
    for d in (MARK, LOG, RESULTS, SCORES, F):
        d.mkdir(parents=True, exist_ok=True)
    adopted = {}
    for f in MARK.glob("det_*.running"):
        pid, t0 = f.read_text().split()[:2]
        adopted[f.stem] = (int(pid), float(t0))
    ext = [j for j in EXTRACT if not done(j.name)]
    det = [j for j in DETECT if not done(j.name) and j.name not in adopted]
    log(f"queue start: {len(ext)} extraction and {len(det)} detector jobs to do, {len(adopted)} adopted; "
        f"{XWORKERS} extraction workers, {DETECT_LANES} detector lane(s), at most {MAX_HEAVY} ensemble; "
        f"waiting for M4")
    watch = []
    for j in DETECT:
        if j.name in adopted and not done(j.name):
            with lock:
                RUNNING[0] += 1
                HEAVY[0] += j.heavy
            t = threading.Thread(target=adopt, args=(j, *adopted[j.name]))
            t.start()
            watch.append(t)

    def detect_lane(label: str, after: threading.Event | None = None) -> None:
        for t in watch:  # one detector at a time: wait for the adopted ones first
            t.join()
        lane(label, det, None, m4_over, after)

    ts = [threading.Thread(target=lane, args=("extract", ext, extract_finished, m4_extract_over)),
          threading.Thread(target=detect_lane, args=("detect",))]
    if DETECT_LANES > 1:
        ts.append(threading.Thread(target=detect_lane, args=("detect-2", extract_finished)))
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    log("QUEUE M2 FINISHED")


if __name__ == "__main__":
    main()
