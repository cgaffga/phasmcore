"""Night queue 2026-11-10 -> 11: histogram and GFR-lite features, then the paired detectors, on
the 10k BOSSbase QF75 sets (gen_sets_10k.sh), as their sets complete.

Run window: started with a cutoff of 2026-11-11 08:00; at 00:15 the queue was set to run to the
end, so the default cutoff is now far away (env
CUTOFF=YYYY-MM-DDTHH:MM sets one; whatever runs then is killed). No CNN. Everything resumes when
the queue is started again:
- each job writes queue-marks-10k/<job>.done;
- feature extraction is per image (files that exist are skipped), so a killed extraction
  loses only the images in flight; truncated .npy files from a kill are deleted (by size)
  before any job starts;
- a detector job (all or nothing) starts only if its estimate ends before CUTOFF.

Reuse: the n = 1500 subset is reproduced image for image in the 10k sets. Its GFR-lite
features (feat/boss75-1500) are linked into the 10k feature dirs only for images whose
JPEG is byte-identical in both sets (checked here per file), the cover features only for
covers byte-identical to the 10k cover JPEGs.

Lanes: extraction, detection, and a second detection lane that starts when the extraction is
done (detectors then get 6 threads each instead of 4). Each lane runs, in priority order, the
first job whose inputs are ready, so a lane never idles on a set that is still being generated.
Results: results/{hist,gfr}10k_<tag>_<code>[_<model>].json, scores under scores/ (not in git).
"""
from __future__ import annotations

import datetime as dt
import filecmp
import os
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

CUTOFF = dt.datetime.fromisoformat(os.environ.get("CUTOFF", "2026-12-31T00:00"))
C = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign")
RUN = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0")
SC = RUN / "scripts"
PY = "/Volumes/EXTDISK/phasm-stego/phasm/eval/.venv/bin/python"
EXTRACT = "/Volumes/EXTDISK/phasm-stego/phasm/eval/detectors/extract_handcrafted_cover_stego.py"
COVJPEG = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/data/bossbase/jpeg_qf75")
COV1500 = Path("/Volumes/EXTDISK/tmp/phasm-ghostcost/common/cover1500")
GFR_COVER1500 = Path("/Volumes/EXTDISK/tmp/phasm-ghostcost/common/gfr_cover")
S10 = C / "sets/boss75-10k"
S15 = C / "sets/boss75-1500"
F15 = C / "feat/boss75-1500"
F10 = C / "feat/boss75-10k"
MARK = C / "queue-marks-10k"
LOG = C / "logs"
GENLOG = LOG / "gen_10k.log"
RESULTS = RUN / "results"
SCORES = RUN / "scores"

GFR_SIZE = (GFR_COVER1500 / "1.npy").stat().st_size  # 2,124 float32 + header
HIST_SIZE = (F15 / "hist/cover/1.npy").stat().st_size  # 92 float64 + header

BASE_ENV = dict(os.environ, PHASM_TMP="/Volumes/EXTDISK/tmp/phasm")

lock = threading.Lock()
extract_finished = threading.Event()


def log(msg: str) -> None:
    with lock:
        with open(LOG / "queue_10k.log", "a") as f:
            f.write(f"{dt.datetime.now():%m-%d %H:%M:%S} {msg}\n")


def gen_running() -> bool:
    if GENLOG.exists() and "GEN 10K ALL DONE" in GENLOG.read_text(errors="replace"):
        return False
    return subprocess.run(["pgrep", "-f", "gen_sets_10k.sh"], capture_output=True).returncode == 0


def extract_workers() -> int:
    return 6 if gen_running() else 10  # the generator uses 6 while it runs


def sweep(d: Path, size: int) -> None:
    """Delete feature files a kill left truncated (real files only; links point at good files)."""
    if not d.exists():
        return
    bad = [p for p in d.glob("*.npy") if not p.is_symlink() and p.stat().st_size != size]
    for p in bad:
        p.unlink()
    if bad:
        log(f"sweep {d}: removed {len(bad)} truncated files")


@dataclass
class Job:
    name: str
    est_min: float
    ready: Callable[[], bool]
    never: Callable[[], bool]          # inputs will never come
    cmd: Callable[[], list[str]]       # built at start (worker counts depend on load)
    prep: Callable[[], None] = lambda: None
    resumable: bool = False            # True: may start whatever the estimate, killed at cutoff
    env: dict = field(default_factory=dict)


def run_job(j: Job) -> str:
    """Returns 'done', 'fail', 'skip' or 'cutoff'."""
    now = dt.datetime.now()
    if now >= CUTOFF:
        return "cutoff"
    if not j.resumable and now + dt.timedelta(minutes=j.est_min) > CUTOFF:
        log(f"SKIP {j.name}: est {j.est_min:.0f} min would end after {CUTOFF:%H:%M}")
        return "skip"
    j.prep()
    cmd = j.cmd()
    env = {**BASE_ENV, **j.env}
    if j.name.startswith("det_"):  # 1 detector lane on 4 threads during extraction, then 2 on 6
        t = "6" if extract_finished.is_set() else "4"
        env.update(OMP_NUM_THREADS=t, XGB_JOBS=t, OPENBLAS_NUM_THREADS=t, MKL_NUM_THREADS=t)
    log(f"START {j.name} (est {j.est_min:.0f} min): {' '.join(cmd[2:6])} ...")
    t0 = time.time()
    with open(LOG / f"q10k_{j.name}.log", "a") as out:
        p = subprocess.Popen(["nice", "-n", "10", *cmd], stdout=out, stderr=subprocess.STDOUT,
                             env=env, start_new_session=True)
        try:
            rc = p.wait(timeout=max(1.0, (CUTOFF - dt.datetime.now()).total_seconds()))
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGTERM)
            time.sleep(10)
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            log(f"KILLED {j.name} at cutoff after {(time.time() - t0) / 60:.1f} min")
            return "cutoff"
    mins = (time.time() - t0) / 60
    if rc == 0:
        (MARK / f"{j.name}.done").write_text(f"{dt.datetime.now()} {mins:.1f} min\n")
        log(f"DONE {j.name} in {mins:.1f} min")
        return "done"
    log(f"FAIL {j.name} rc={rc} after {mins:.1f} min")
    return "fail"


def lane(label: str, pending: list[Job], finished: threading.Event | None = None,
         start_after: threading.Event | None = None) -> None:
    """Runs jobs from `pending` (shared between lanes of the same kind, guarded by `lock`)."""
    if start_after is not None:
        start_after.wait()
        log(f"{label} lane starts")
    while True:
        if dt.datetime.now() >= CUTOFF:
            with lock:
                left = " ".join(j.name for j in pending)
            log(f"{label}: cutoff, jobs left: {left}")
            break
        with lock:
            if not pending:
                break
            job = next((j for j in pending if j.ready()), None)
            if job is not None:
                pending.remove(job)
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
        if run_job(job) == "cutoff":
            break
    if finished is not None:
        finished.set()
    log(f"{label} lane finished")


# ---------------------------------------------------------------- extraction jobs

def set_done(arm: str, code: str) -> bool:
    return (S10 / arm / code / "DONE").exists()


def set_never(arm: str, code: str) -> Callable[[], bool]:
    return lambda: not set_done(arm, code) and not gen_running()


def link_cover_1500() -> None:
    d = F10 / "gfr/cover"
    d.mkdir(parents=True, exist_ok=True)
    if (MARK / "cover_links.done").exists():
        return
    n = 0
    for f in sorted(COV1500.glob("*.jpg")):
        dst = d / (f.stem + ".npy")
        src = GFR_COVER1500 / (f.stem + ".npy")
        if not dst.exists() and src.exists() and filecmp.cmp(f, COVJPEG / f.name, shallow=False):
            dst.symlink_to(src)
            n += 1
    (MARK / "cover_links.done").write_text(f"{n}\n")
    log(f"linked {n} cover features from the 1500 set")


def link_stego_1500(arm: str, code: str) -> None:
    src_dir = F15 / "gfr" / arm / code / "stego"
    dst_dir = F10 / "gfr" / arm / code / "stego"
    dst_dir.mkdir(parents=True, exist_ok=True)
    cov = F10 / "gfr" / arm / code / "cover"
    if not cov.exists():
        cov.symlink_to(F10 / "gfr/cover")
    if not src_dir.exists():
        return
    n = same = 0
    for src in sorted(src_dir.glob("*.npy")):
        dst = dst_dir / src.name
        if dst.exists():
            continue
        n += 1
        j15 = S15 / arm / code / (src.stem + ".jpg")
        j10 = S10 / arm / code / (src.stem + ".jpg")
        if j15.exists() and j10.exists() and filecmp.cmp(j15, j10, shallow=False):
            dst.symlink_to(src)
            same += 1
    if n:
        log(f"gfr {arm} {code}: linked {same} of {n} features from the 1500 set (identical JPEGs)")


def gfr_job(arm: str, code: str) -> Job:
    out = F10 / "gfr" / arm / code

    def prep() -> None:
        link_cover_1500()
        link_stego_1500(arm, code)
        sweep(F10 / "gfr/cover", GFR_SIZE)
        sweep(out / "stego", GFR_SIZE)

    return Job(
        name=f"gfr_{arm}_{code}", est_min=60, resumable=True,
        ready=lambda: set_done(arm, code), never=set_never(arm, code), prep=prep,
        cmd=lambda: [PY, EXTRACT, "--cover-dir", str(COVJPEG), "--stego-dir", str(S10 / arm / code),
                     "--out-dir", str(out), "--workers", str(extract_workers())],
        env=dict(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"))


def hist_job(arm: str, code: str) -> Job:
    out = F10 / "hist" / arm / code
    return Job(
        name=f"hist_{arm}_{code}", est_min=3, resumable=True,
        ready=lambda: set_done(arm, code), never=set_never(arm, code),
        prep=lambda: sweep(out, HIST_SIZE),
        cmd=lambda: [PY, str(SC / "hist_features.py"), str(S10 / arm / code), str(out), "--workers", "4"])


def hist_cover_job() -> Job:
    out = F10 / "hist/cover"
    return Job(
        name="hist_cover", est_min=4, resumable=True, ready=lambda: True, never=lambda: False,
        prep=lambda: sweep(out, HIST_SIZE),
        cmd=lambda: [PY, str(SC / "hist_features.py"), str(COVJPEG), str(out), "--workers", "4"])


GRID = ["empty", "p0200", "p0500", "p1000", "p1500", "p2000", "p3000", "p4000"]
SIM_ARMS = ["juni-same", "juni-pub", "uerd"]
P2000_ARMS = ["phasm", "juni-same", "juni-dmatch", "rclamp", "round", "juni-pub", "uerd"]


def all_sets() -> list[tuple[str, str]]:
    sets = [("phasm", c) for c in GRID] + [("rclamp", "p2000"), ("round", "p2000"), ("juni-dmatch", "p2000")]
    sets += [(a, c) for a in ("juni-same",) for c in ("p0500", "p1000", "p2000")]
    sets += [(a, c) for a in ("juni-pub", "uerd") for c in GRID]
    return sets


EXTRACT_JOBS: list[Job] = [hist_cover_job()]
EXTRACT_JOBS += [hist_job(a, "p2000") for a in P2000_ARMS]
# the remaining histogram sets are cheap (< 1 min each); first, so the detector lane has work
# while the GFR extraction runs (a set still being generated is skipped until it is ready)
EXTRACT_JOBS += [hist_job(a, c) for a, c in all_sets() if c != "p2000"]
EXTRACT_JOBS += [gfr_job(a, "p2000") for a in P2000_ARMS]          # real-vs-simulated block, D13 re-test, anchors
EXTRACT_JOBS += [gfr_job(a, c) for c in ("p0500", "p1000") for a in ["phasm", *SIM_ARMS]]
EXTRACT_JOBS += [gfr_job("phasm", c) for c in ("empty", "p0200", "p1500", "p3000", "p4000")]


# ---------------------------------------------------------------- detection jobs

def marks(names: list[str]) -> Callable[[], bool]:
    return lambda: all((MARK / f"{n}.done").exists() for n in names)


def det_job(feat: str, tag: str, code: str, arms: list[str], model: str, est_per_arm: float) -> Job:
    out = f"{feat}10k_{tag}_{code}" + ("" if feat == "hist" else f"_{model}")
    need = [f"{feat}_{a}_{code}" for a in arms] + (["hist_cover"] if feat == "hist" else [])
    cover = F10 / ("hist/cover" if feat == "hist" else "gfr/cover")
    stego = (lambda a: F10 / "hist" / a / code) if feat == "hist" else (lambda a: F10 / "gfr" / a / code / "stego")
    size = HIST_SIZE if feat == "hist" else GFR_SIZE

    def prep() -> None:
        sweep(cover, size)
        for a in arms:
            sweep(stego(a), size)

    return Job(
        name=f"det_{out}", est_min=est_per_arm * len(arms) + 5, ready=marks(need),
        never=lambda: extract_finished.is_set() and not marks(need)(), prep=prep,
        cmd=lambda: [PY, str(SC / "detect.py"), "--out", str(RESULTS / f"{out}.json"),
                     "--scores", str(SCORES / out), "--cover", str(cover),
                     *[x for a in arms for x in ("--arm", f"{a}={stego(a)}")], "--models", model],
        env=dict(OMP_NUM_THREADS="4", XGB_JOBS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4"))


DMATCH = ["phasm", "juni-same", "juni-dmatch"]
D13 = ["phasm", "rclamp", "round"]
SIM = ["phasm", "juni-pub", "uerd"]

DETECT_JOBS: list[Job] = [
    det_job("hist", "d13", "p2000", D13, "xgb", 10),
    det_job("hist", "sim", "p2000", ["phasm", "juni-same", "juni-dmatch", "juni-pub", "uerd"], "xgb", 10),
    det_job("gfr", "dmatch", "p2000", DMATCH, "fld", 35),
    det_job("gfr", "d13", "p2000", D13, "fld", 35),
    det_job("gfr", "sim", "p2000", SIM, "fld", 35),
    det_job("gfr", "dmatch", "p2000", DMATCH, "xgb", 55),
    det_job("gfr", "d13", "p2000", D13, "xgb", 55),
    det_job("gfr", "sim", "p2000", SIM, "xgb", 55),
    *[det_job("hist", "sim", c, ["phasm", *SIM_ARMS], "xgb", 10) for c in ("p0500", "p1000")],
    *[det_job("hist", "m1", c, ["phasm"], "xgb", 10) for c in GRID if c != "p2000"],
    *[det_job("hist", "simgrid", c, ["phasm", "juni-pub", "uerd"], "xgb", 10)
      for c in ("empty", "p0200", "p1500", "p3000", "p4000")],
    *[det_job("gfr", "sim", c, ["phasm", *SIM_ARMS], "fld", 35) for c in ("p0500", "p1000")],
    *[det_job("gfr", "m1", c, ["phasm"], "fld", 35) for c in ("empty", "p0200", "p1500", "p3000", "p4000")],
]


def main() -> None:
    for d in (MARK, LOG, RESULTS, SCORES, F10):
        d.mkdir(parents=True, exist_ok=True)
    ext = [j for j in EXTRACT_JOBS if not (MARK / f"{j.name}.done").exists()]
    det = [j for j in DETECT_JOBS if not (MARK / f"{j.name}.done").exists()]
    log(f"queue start, cutoff {CUTOFF}, {len(ext)} extraction and {len(det)} detector jobs to do")
    ts = [threading.Thread(target=lane, args=("extract", ext, extract_finished)),
          threading.Thread(target=lane, args=("detect", det)),
          # second detector lane once the extraction has freed its cores
          threading.Thread(target=lane, args=("detect-2", det, None, extract_finished))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    log("QUEUE 10K FINISHED")


if __name__ == "__main__":
    main()
