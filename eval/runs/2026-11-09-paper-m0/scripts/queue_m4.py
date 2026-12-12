"""Queue 2026-11-20: feature detectors for plan M4 (shadow messages, the coercer's count test) on
the 10k M4 sets (gen_sets_m4.sh), as their sets complete. Maintainer form 2026-11-20: after M3 the
CPU runs M4, then M2, while SRNet seeds 43/44 train on the GPU.

Question: the coercer holds the surrendered (primary) passphrase and its message. Can they tell
whether the image carries more layers? Every arm has the same primary (the release's at 0.10, same
frame bits); sh<K> adds K shadows of one size: 64 B, 0.025, 0.05 or 0.10 bpnzAC (codes p1000-b64,
p1000-s0250, p1000-s0500, p1000-s1000; sh3 not at 0.10). sh0 is the M1 release set at p1000.

Three tests per shadow size and feature set; the "cover" side of detect.py is the arm with fewer
layers, all on the names common to every arm involved, the same folds:
  ref0: sh0 vs sh1 / sh2 / sh3  (primary only against primary + K shadows; detect.py's paired
        differences are sh2 - sh1 and sh3 - sh1)
  ref1: sh1 vs sh2              (the plan's "n1 vs n2", the naming of the October decoy runs)
  ref2: sh2 vs sh3              ("n2 vs n3"; not at 0.10)
Features: hist (92-d, XGB), 4e-gray (3,694-d, XGB), DCTR (8,000-d) and GFR (17,000-d) with
Kodovsky's FLD ensemble, the extractors of the D3 and M3 blocks. sh0's features are the release's
(feat/boss75-10k/<kind>/phasm/p1000), used in place.

Memory (maintainer form 2026-11-21, the Mac was swapping): rich extraction with 4 workers, and at
most one ensemble detector (DCTR / GFR) at a time across both detector lanes. The queue was
restarted with these limits on 2026-11-21; jobs an earlier instance left running are adopted
from queue-marks-m4/<job>.running ("<pid> <start epoch>"): not started again, marked done when
their pid exits and their output is complete.

Resumable: per-job marks in queue-marks-m4/, per-image feature files (atomic writes, existing
files skipped). Log: logs/queue_m4.log, per job logs/qm4_<job>.log. Results:
results/m4_<fs>_<code>_ref<k>.json, scores under scores/ (not in git). Run at nice 19:
  nohup nice -n 19 <eval venv python> queue_m4.py > $C/logs/queue_m4.out 2>&1 &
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
S10 = C / "sets/boss75-10k"
SM4 = C / "sets/boss75-10k-m4"
F10 = C / "feat/boss75-10k"
FM4 = C / "feat/boss75-10k-m4"
MARK = C / "queue-marks-m4"
LOG = C / "logs"
RESULTS = RUN / "results"
SCORES = RUN / "scores"
BASE_ENV = dict(os.environ, PHASM_TMP="/Volumes/EXTDISK/tmp/phasm")

CODES = {"p1000-b64": ["sh1", "sh2", "sh3"], "p1000-s0250": ["sh1", "sh2", "sh3"],
         "p1000-s0500": ["sh1", "sh2", "sh3"], "p1000-s1000": ["sh1", "sh2"]}
KINDS = ("hist", "4e", "rich")

XWORKERS = "4"  # rich / 4e / hist extraction workers (memory, 2026-11-21)
MAX_HEAVY = 1   # ensemble detectors running at once (memory, 2026-11-21)

lock = threading.Lock()
extract_finished = threading.Event()
RUNNING = [0]
HEAVY = [0]


def log(msg: str) -> None:
    with lock:
        with open(LOG / "queue_m4.log", "a") as f:
            f.write(f"{dt.datetime.now():%m-%d %H:%M:%S} {msg}\n")


def threads(n: int) -> dict:
    t = str(n)
    return dict(OMP_NUM_THREADS=t, OPENBLAS_NUM_THREADS=t, MKL_NUM_THREADS=t, VECLIB_MAXIMUM_THREADS=t, XGB_JOBS=t)


def gen_running() -> bool:
    return subprocess.run(["pgrep", "-f", "gen_sets_m4.sh"], capture_output=True).returncode == 0


def set_dir(arm: str, code: str) -> Path:
    return S10 / "phasm" / "p1000" if arm == "sh0" else SM4 / arm / code


def feat_dir(kind: str, arm: str, code: str) -> Path:
    return F10 / kind / "phasm" / "p1000" if arm == "sh0" else FM4 / kind / arm / code


def set_done(arm: str, code: str) -> bool:
    return arm == "sh0" or (SM4 / arm / code / "DONE").exists()


def done(name: str) -> bool:
    return (MARK / f"{name}.done").exists()


def feat_done(kind: str, arm: str, code: str) -> bool:
    return arm == "sh0" or done(f"{kind}_{arm}_{code}")


@dataclass
class Job:
    name: str
    ready: Callable[[], bool]
    never: Callable[[], bool]
    cmd: Callable[[], list[str]]
    kind: str = "extract"
    env: dict = field(default_factory=dict)
    heavy: bool = False
    done_check: Callable[[], bool] = lambda: True  # output complete (adopted jobs)


def run_job(j: Job) -> None:
    cmd = j.cmd()
    env = {**BASE_ENV, **j.env}
    env.update(threads((6 if extract_finished.is_set() else 4) if j.kind == "detect" else 1))
    log(f"START {j.name}")
    t0 = time.time()
    with open(LOG / f"qm4_{j.name}.log", "a") as out:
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


# ------------------------------------------------------------------ extraction

def xjob(arm: str, code: str, kind: str) -> Job:
    feat_kind = {"rich": "dctrgfr", "4e": "4e"}.get(kind)

    def cmd() -> list[str]:
        src, out = set_dir(arm, code), feat_dir(kind, arm, code)
        if kind == "hist":
            return [PY, str(SC / "hist_features.py"), str(src), str(out), "--workers", XWORKERS]
        return [PY, str(SC / "rich_jpeg_features.py"), feat_kind, str(src), str(out), "--workers", XWORKERS]

    def complete() -> bool:
        out = feat_dir(kind, arm, code)
        return out.is_dir() and sum(1 for _ in out.iterdir()) >= sum(1 for _ in set_dir(arm, code).glob("*.jpg"))

    return Job(name=f"{kind}_{arm}_{code}", ready=lambda: set_done(arm, code),
               never=lambda: not set_done(arm, code) and not gen_running(), cmd=cmd, done_check=complete)


EXTRACT = [xjob(a, c, k) for c in CODES for k in KINDS for a in CODES[c]]


# ------------------------------------------------------------------ detection

def names_file(code: str, arms: list[str]) -> Path:
    """Images present in every given arm (sh0 = the release set at p1000)."""
    p = FM4 / "lists" / f"m4_{code}_{'-'.join(arms)}.txt"
    if not all(set_done(a, code) for a in arms):
        raise RuntimeError(f"names_file({code}, {arms}) before every set is DONE")
    if not p.exists():
        s = None
        for a in arms:
            n = {f.stem for f in set_dir(a, code).glob("*.jpg")}
            s = n if s is None else s & n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(sorted(s, key=lambda x: int(x) if x.isdigit() else x)) + "\n")
        log(f"names {code} {'-'.join(arms)}: {len(s)} images common to {', '.join(arms)}")
    return p


COLS = {"dctr": "0:8000", "gfr": "8000:25000"}
MODEL = {"hist": "xgb", "4e": "xgb", "dctr": "ens", "gfr": "ens"}
FKIND = {"hist": "hist", "4e": "4e", "dctr": "rich", "gfr": "rich"}


def tests(code: str) -> list[tuple[int, list[str]]]:
    """(k of the reference arm, positive arms) per test at this code."""
    arms = CODES[code]
    t = [(0, arms), (1, ["sh2"])]
    if "sh3" in arms:
        t.append((2, ["sh3"]))
    return t


def djob(fs: str, code: str, k: int, pos: list[str]) -> Job:
    kind, name = FKIND[fs], f"m4_{fs}_{code}_ref{k}"
    ref = f"sh{k}"
    needs = [(kind, a, code) for a in [ref, *pos]]

    def cmd() -> list[str]:
        c = [PY, str(SC / "detect.py"), "--out", str(RESULTS / f"{name}.json"), "--scores", str(SCORES / name),
             "--cover", str(feat_dir(kind, ref, code)), "--models", MODEL[fs],
             "--names", str(names_file(code, [ref, *pos]))]
        for a in pos:
            c += ["--arm", f"{a}={feat_dir(kind, a, code)}"]
        if COLS.get(fs):
            c += ["--cols", COLS[fs]]
        return c

    return Job(name=f"det_{name}", ready=lambda: all(feat_done(*n) for n in needs),
               never=lambda: extract_finished.is_set() and RUNNING[0] == 0 and not all(feat_done(*n) for n in needs),
               cmd=cmd, kind="detect", heavy=MODEL[fs] == "ens",
               done_check=lambda: (RESULTS / f"{name}.json").exists())


# Order: per shadow size (smallest first), the cheap XGB detectors of every test first, then the
# rich ensembles; ref1 (the plan's n1 vs n2) before ref0 and ref2.
DETECT = []
for _c in CODES:
    _t = sorted(tests(_c), key=lambda t: {1: 0, 0: 1, 2: 2}[t[0]])
    for _fss in (("hist", "4e"), ("dctr", "gfr")):
        for _k, _pos in _t:
            for _fs in _fss:
                DETECT.append(djob(_fs, _c, _k, _pos))


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def adopt(j: Job, pid: int, t0: float) -> None:
    """Wait for a job an earlier queue instance started (it runs on as an orphan), then mark it."""
    log(f"ADOPT {j.name} (pid {pid}, running {(time.time() - t0) / 60:.0f} min)")
    while alive(pid):
        time.sleep(30)
    mins = (time.time() - t0) / 60
    with lock:
        RUNNING[0] -= 1
        HEAVY[0] -= j.heavy
    if j.done_check():
        (MARK / f"{j.name}.done").write_text(f"{dt.datetime.now()} {mins:.1f} min (adopted)\n")
        log(f"DONE {j.name} in {mins:.1f} min (adopted)")
    else:
        log(f"FAIL {j.name}: adopted pid {pid} exited, output incomplete")
    (MARK / f"{j.name}.running").unlink(missing_ok=True)


def main() -> None:
    for d in (MARK, LOG, RESULTS, SCORES, FM4):
        d.mkdir(parents=True, exist_ok=True)
    adopted = {}
    for f in MARK.glob("*.running"):
        pid, t0 = f.read_text().split()[:2]
        adopted[f.stem] = (int(pid), float(t0))
    ext = [j for j in EXTRACT if not done(j.name) and j.name not in adopted]
    det = [j for j in DETECT if not done(j.name) and j.name not in adopted]
    log(f"queue start: {len(ext)} extraction and {len(det)} detector jobs to do, {len(adopted)} adopted; "
        f"{XWORKERS} extraction workers, at most {MAX_HEAVY} ensemble detector")
    ts, ext_watch = [], []
    for j in EXTRACT + DETECT:
        if j.name in adopted and not done(j.name):
            with lock:
                RUNNING[0] += 1
                HEAVY[0] += j.heavy
            t = threading.Thread(target=adopt, args=(j, *adopted[j.name]))
            (ext_watch if j.kind == "extract" else ts).append(t)
            t.start()

    def extract_lane() -> None:
        for t in ext_watch:  # one extraction at a time: wait for an adopted one first
            t.join()
        lane("extract", ext, extract_finished)

    ts += [threading.Thread(target=extract_lane),
           threading.Thread(target=lane, args=("detect", det)),
           threading.Thread(target=lane, args=("detect-2", det, None, extract_finished))]
    for t in ts:
        if not t.is_alive() and t.ident is None:
            t.start()
    for t in ts:
        t.join()
    log("QUEUE M4 FINISHED")


if __name__ == "__main__":
    main()
