"""Queue 2026-11-11: the full-size feature detectors of plan D3 on the 10k sets.

Features (rich_jpeg_features.py, all 10,000 BOSSbase QF75 covers and the 10k stego sets):
- "rich" = DCTR (8,000-d) | GFR (17,000-d) in one file; detectors on DCTR (cols 0:8000),
  GFR (8000:25000) and, at 0.20, both;
- SCA-GFR (17,000-d) at 0.05 / 0.10 / 0.20, each arm against covers analysed with its own
  costs: release = J-UNIWARD (unrounded, DC wet), juni-same = J-UNIWARD (unrounded),
  juni-pub = J-UNIWARD (rounded), uerd = UERD. Per-arm detector runs on a common name list,
  paired afterwards with campaign_stats.py;
- "4e-gray" (3,694-d) on every set, XGB.
Detector for rich and SCA: Kodovsky's FLD ensemble ("ens", kodovsky_ensemble.py).

Order: a literature check first (DCTR on J-UNIWARD published code at 0.40), then the 0.20
block, 4e, SCA at 0.20, then 0.05 / 0.10, then the rest of the grid.
Added 2026-11-15 (maintainer, form): juni-dmatch at 0.05 / 0.10 (sets from gen_sim_dmatch.py),
DCTR, GFR and DCTR+GFR on release / juni-same / juni-dmatch at both rates. Their extraction
waits until the set is complete (as many images as the release set at that rate).
Resumable: per-job marks in queue-marks-rich/, per-image feature files (atomic writes). No
cutoff by default (env CUTOFF=YYYY-MM-DDTHH:MM sets one). Log: logs/queue_rich.log.
"""
from __future__ import annotations

import datetime as dt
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
FEAT = SC / "rich_jpeg_features.py"
COVJPEG = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/data/bossbase/jpeg_qf75")
S10 = C / "sets/boss75-10k"
F = C / "feat/boss75-10k"
MARK = C / "queue-marks-rich"
LOG = C / "logs"
RESULTS = RUN / "results"
SCORES = RUN / "scores"
BASE_ENV = dict(os.environ, PHASM_TMP="/Volumes/EXTDISK/tmp/phasm")

lock = threading.Lock()
extract_finished = threading.Event()
RUNNING = [0]  # jobs running in any lane (a waiting detector may depend on one, e.g. the SCA pairing)


def log(msg: str) -> None:
    with lock:
        with open(LOG / "queue_rich.log", "a") as f:
            f.write(f"{dt.datetime.now():%m-%d %H:%M:%S} {msg}\n")


def threads(n: int) -> dict:
    t = str(n)
    return dict(OMP_NUM_THREADS=t, OPENBLAS_NUM_THREADS=t, MKL_NUM_THREADS=t, VECLIB_MAXIMUM_THREADS=t, XGB_JOBS=t)


@dataclass
class Job:
    name: str
    est_min: float
    ready: Callable[[], bool]
    cmd: Callable[[], list[str]]
    prep: Callable[[], None] = lambda: None
    resumable: bool = False
    kind: str = "extract"
    env: dict = field(default_factory=dict)


def done(name: str) -> bool:
    return (MARK / f"{name}.done").exists()


def run_job(j: Job) -> str:
    now = dt.datetime.now()
    if now >= CUTOFF:
        return "cutoff"
    if not j.resumable and now + dt.timedelta(minutes=j.est_min) > CUTOFF:
        log(f"SKIP {j.name}: est {j.est_min:.0f} min would end after {CUTOFF:%H:%M}")
        return "skip"
    j.prep()
    cmd = j.cmd()
    env = {**BASE_ENV, **j.env}
    if j.kind == "detect":
        env.update(threads(6 if extract_finished.is_set() else 4))
    else:
        env.update(threads(1))
    log(f"START {j.name} (est {j.est_min:.0f} min)")
    t0 = time.time()
    with open(LOG / f"qrich_{j.name}.log", "a") as out:
        p = subprocess.Popen(["nice", "-n", "10", *cmd], stdout=out, stderr=subprocess.STDOUT, env=env,
                             start_new_session=True)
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
    if start_after is not None:
        start_after.wait()
        log(f"{label} lane starts")
    while True:
        if dt.datetime.now() >= CUTOFF:
            log(f"{label}: cutoff")
            break
        with lock:
            if not pending:
                break
            job = next((j for j in pending if j.ready()), None)
            if job is not None:
                pending.remove(job)
                RUNNING[0] += 1
            stuck = job is None and extract_finished.is_set() and RUNNING[0] == 0
            gone = list(pending) if stuck else []
            if stuck:
                pending.clear()
        if job is None:
            for j in gone:
                log(f"SKIP {j.name}: inputs will not come")
            if not gone:
                time.sleep(60)
            continue
        try:
            status = run_job(job)
        finally:
            with lock:
                RUNNING[0] -= 1
        if status == "cutoff":
            break
    if finished is not None:
        finished.set()
    log(f"{label} lane finished")


# ------------------------------------------------------------------ extraction

def names_of(arm: str, code: str) -> list[str]:
    return sorted(p.stem for p in (S10 / arm / code).glob("*.jpg"))


def list_file(tag: str, names: list[str]) -> Path:
    p = F / "lists" / f"{tag}.txt"
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        p.write_text("\n".join(names) + "\n")
    return p


def xjob(name: str, kind: str, src: Path, out: Path, extra: list[str] = (), lst: Callable[[], Path] | None = None,
         workers: int = int(os.environ.get("XWORKERS", "10"))) -> Job:
    # XWORKERS: fewer extraction workers while SRNet trains (2026-11-15: SRNet holds ~16 GB, an SCA
    # worker ~1.7 GB; 10 workers + SRNet pushed the 48 GB machine into swap and stalled both).
    def cmd() -> list[str]:
        c = [PY, str(FEAT), kind, str(src), str(out), "--workers", str(workers), *extra]
        if lst is not None:
            c += ["--list", str(lst())]
        return c
    return Job(name=name, est_min=60, ready=lambda: True, cmd=cmd, resumable=True)


def rich(arm: str, code: str) -> Job:
    return xjob(f"rich_{arm}_{code}", "dctrgfr", S10 / arm / code, F / "rich" / arm / code)


def fourE(arm: str, code: str) -> Job:
    return xjob(f"4e_{arm}_{code}", "4e", S10 / arm / code, F / "4e" / arm / code)


SCA_COST = {"phasm": ("juni-unrounded", True), "juni-same": ("juni-unrounded", False),
            "juni-pub": ("juni-rounded", False), "uerd": ("uerd", False)}
P_OF = {"p0500": 0.05, "p1000": 0.10, "p2000": 0.20}


def sca_tag(arm: str) -> str:
    cost, dcw = SCA_COST[arm]
    return cost + ("-dcwet" if dcw else "")


def sca_common(code: str) -> list[str]:
    s = None
    for a in SCA_COST:
        n = set(names_of(a, code))
        s = n if s is None else s & n
    return sorted(s)


def sca_jobs(code: str) -> list[Job]:
    jobs = []
    for arm in SCA_COST:
        cost, dcw = SCA_COST[arm]
        extra = ["--cost", cost, "--payload", str(P_OF[code])] + (["--dc-wet"] if dcw else [])
        base = F / "sca" / sca_tag(arm) / code
        lst = (lambda c=code: list_file(f"sca_{c}", sca_common(c)))
        jobs.append(xjob(f"sca_{sca_tag(arm)}_{code}_cover", "scagfr", COVJPEG, base / "cover", extra, lst))
        jobs.append(xjob(f"sca_{sca_tag(arm)}_{code}_{arm}", "scagfr", S10 / arm / code, base / arm, extra, lst))
    return jobs


DMATCH_LOW = ("p1000", "p0500")


def set_complete(arm: str, code: str) -> bool:
    """A set still being generated is complete once it holds as many images as the release set."""
    d = S10 / arm / code
    return d.is_dir() and sum(1 for _ in d.glob("*.jpg")) >= sum(1 for _ in (S10 / "phasm" / code).glob("*.jpg"))


def rich_when_complete(arm: str, code: str) -> Job:
    j = rich(arm, code)
    j.ready = lambda: set_complete(arm, code)
    j.wait_for_set = True
    return j


ARMS5 = ["phasm", "juni-same", "juni-dmatch", "juni-pub", "uerd"]
ARMS4 = ["phasm", "juni-same", "juni-pub", "uerd"]
ARMS3 = ["phasm", "juni-pub", "uerd"]
GRID_REST = ["empty", "p0200", "p1500", "p3000", "p4000"]

EXTRACT: list[Job] = [
    xjob("rich_cover", "dctrgfr", COVJPEG, F / "rich" / "cover"),
    rich("juni-pub", "p4000"),
    *[rich(a, "p2000") for a in ARMS5],
    xjob("4e_cover", "4e", COVJPEG, F / "4e" / "cover"),
    *[fourE(a, "p2000") for a in ARMS5],
    *[fourE(a, c) for c in ("p0500", "p1000") for a in ARMS4],
    *[fourE(a, c) for c in GRID_REST for a in ARMS3],
    *sca_jobs("p2000"),
    *[rich(a, c) for c in ("p0500", "p1000") for a in ARMS4],
    *sca_jobs("p1000"),
    *sca_jobs("p0500"),
    *[rich(a, "p0200") for a in ARMS3],
    rich("phasm", "p4000"), rich("uerd", "p4000"),
    *[rich_when_complete("juni-dmatch", c) for c in DMATCH_LOW],
]


# ------------------------------------------------------------------ detection

def djob(name: str, cover: Path, arms: list[tuple[str, Path]], model: str, est: float, needs: list[str],
         cols: str | None = None, names: Callable[[], Path] | None = None, scores: str | None = None) -> Job:
    def cmd() -> list[str]:
        c = [PY, str(SC / "detect.py"), "--out", str(RESULTS / f"{name}.json"),
             "--scores", str(SCORES / (scores or name)), "--cover", str(cover), "--models", model]
        for lab, d in arms:
            c += ["--arm", f"{lab}={d}"]
        if cols:
            c += ["--cols", cols]
        if names is not None:
            c += ["--names", str(names())]
        return c
    return Job(name=f"det_{name}", est_min=est, ready=lambda: all(done(n) for n in needs), cmd=cmd, kind="detect")


COLS = {"dctr": "0:8000", "gfr": "8000:25000", "dctrgfr": None}


def rich_det(fs: str, tag: str, code: str, arms: list[str], est_per_arm: float) -> Job:
    return djob(f"{fs}10k_{tag}_{code}", F / "rich" / "cover", [(a, F / "rich" / a / code) for a in arms], "ens",
                est_per_arm * len(arms), ["rich_cover"] + [f"rich_{a}_{code}" for a in arms], cols=COLS[fs])


def fourE_det(tag: str, code: str, arms: list[str]) -> Job:
    return djob(f"4e10k_{tag}_{code}", F / "4e" / "cover", [(a, F / "4e" / a / code) for a in arms], "xgb",
                12 * len(arms), ["4e_cover"] + [f"4e_{a}_{code}" for a in arms])


def sca_det(code: str, arm: str) -> Job:
    base = F / "sca" / sca_tag(arm) / code
    return djob(f"sca10k_{code}_{arm}", base / "cover", [(arm, base / arm)], "ens", 60,
                [f"sca_{sca_tag(arm)}_{code}_cover", f"sca_{sca_tag(arm)}_{code}_{arm}"],
                names=lambda c=code: list_file(f"sca_{c}", sca_common(c)), scores=f"sca10k_{code}")


def sca_pair(code: str) -> Job:
    return Job(name=f"pair_sca10k_{code}", est_min=5,
               ready=lambda: all(done(f"det_sca10k_{code}_{a}") for a in ARMS4), kind="detect",
               cmd=lambda: [PY, str(SC / "campaign_stats.py"), str(SCORES / f"sca10k_{code}"),
                            str(RESULTS / f"sca10k_{code}.json"), "--arms", ",".join(ARMS4), "--models", "ens"])


DETECT: list[Job] = [
    rich_det("dctr", "val", "p4000", ["juni-pub"], 40),
    rich_det("dctr", "sim", "p2000", ARMS5, 40),
    rich_det("gfr", "sim", "p2000", ARMS5, 60),
    fourE_det("sim", "p2000", ARMS5),
    *[sca_det("p2000", a) for a in ARMS4], sca_pair("p2000"),
    *[rich_det(fs, "sim", c, ARMS4, 40 if fs == "dctr" else 60) for c in ("p1000", "p0500") for fs in ("dctr", "gfr")],
    *[fourE_det("sim", c, ARMS4) for c in ("p0500", "p1000")],
    *[fourE_det("simgrid", c, ARMS3) for c in GRID_REST],
    *[sca_det(c, a) for c in ("p1000", "p0500") for a in ARMS4], sca_pair("p1000"), sca_pair("p0500"),
    *[rich_det(fs, "sim", "p0200", ARMS3, 40 if fs == "dctr" else 60) for fs in ("dctr", "gfr")],
    *[rich_det(fs, "sim", "p4000", ["phasm", "juni-pub", "uerd"], 40 if fs == "dctr" else 60) for fs in ("dctr", "gfr")],
    rich_det("dctrgfr", "sim", "p2000", ARMS5, 80),
    *[rich_det(fs, "dmatch", c, ["phasm", "juni-same", "juni-dmatch"], {"dctr": 40, "gfr": 60, "dctrgfr": 80}[fs])
      for c in DMATCH_LOW for fs in ("dctr", "gfr", "dctrgfr")],
]


def main() -> None:
    for d in (MARK, LOG, RESULTS, SCORES, F):
        d.mkdir(parents=True, exist_ok=True)
    ext = [j for j in EXTRACT if not done(j.name)]
    det = [j for j in DETECT if not done(j.name)]
    for j in ext:  # extraction jobs are ready once their (finished) set exists
        if not getattr(j, "wait_for_set", False):
            j.ready = lambda: True
    log(f"queue start, cutoff {CUTOFF}, {len(ext)} extraction and {len(det)} detector jobs to do")
    ts = [threading.Thread(target=lane, args=("extract", ext, extract_finished)),
          threading.Thread(target=lane, args=("detect", det)),
          threading.Thread(target=lane, args=("detect-2", det, None, extract_finished))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    log("QUEUE RICH FINISHED")


if __name__ == "__main__":
    main()
