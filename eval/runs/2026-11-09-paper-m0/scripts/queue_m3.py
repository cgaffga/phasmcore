"""Queue 2026-11-19: feature detectors for plan M3 (shadow messages, outsider test) on the 10k
M3 sets (gen_sets_m3.sh), as their sets complete. Maintainer form 2026-11-19: build the M3 sets
and their features on the CPU while SRNet seeds 43/44 train on the GPU.

Question: does an image with a primary + K shadows look different from one carrying the same
total payload in a single message? Arms sh0 / sh1 / sh3 at 0.20 and 0.10, sh0 / sh1 at 0.05
(sh1's covers). Every detector is cover vs arm, all arms on the same names and folds, sh0 first,
so detect.py's paired differences are sh1 - sh0 and sh3 - sh0.

Features (same extractors and cover features as the D3 block, feat/boss75-10k/<kind>/cover):
hist (92-d, XGB), 4e-gray (3,694-d, XGB), DCTR (8,000-d) and GFR (17,000-d) with Kodovsky's
FLD ensemble, DCTR+GFR at 0.20. sh0 is byte-identical to the release set at that payload
(gen_shadow_exact.py), so its feature files are linked from feat/boss75-10k/<kind>/phasm/<code>
for every image whose JPEG compares equal (cmp); the extraction then fills whatever is missing.
The link counts are logged: anything below the set size means sh0 differs from the release.

Resumable: per-job marks in queue-marks-m3/, per-image feature files (atomic writes, existing
files skipped). Log: logs/queue_m3.log, per job logs/qm3_<job>.log. Results:
results/m3_<fs>_<code>.json, scores under scores/ (not in git).
"""
from __future__ import annotations

import datetime as dt
import filecmp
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
SM3 = C / "sets/boss75-10k-m3"
F10 = C / "feat/boss75-10k"
FM3 = C / "feat/boss75-10k-m3"
MARK = C / "queue-marks-m3"
LOG = C / "logs"
RESULTS = RUN / "results"
SCORES = RUN / "scores"
BASE_ENV = dict(os.environ, PHASM_TMP="/Volumes/EXTDISK/tmp/phasm")

ARMS = {"p2000": ["sh0", "sh1", "sh3"], "p1000": ["sh0", "sh1", "sh3"], "p0500": ["sh0", "sh1"]}
KINDS = ("hist", "4e", "rich")

lock = threading.Lock()
extract_finished = threading.Event()
RUNNING = [0]


def log(msg: str) -> None:
    with lock:
        with open(LOG / "queue_m3.log", "a") as f:
            f.write(f"{dt.datetime.now():%m-%d %H:%M:%S} {msg}\n")


def threads(n: int) -> dict:
    t = str(n)
    return dict(OMP_NUM_THREADS=t, OPENBLAS_NUM_THREADS=t, MKL_NUM_THREADS=t, VECLIB_MAXIMUM_THREADS=t, XGB_JOBS=t)


def gen_running() -> bool:
    return subprocess.run(["pgrep", "-f", "gen_sets_m3.sh"], capture_output=True).returncode == 0


def set_done(arm: str, code: str) -> bool:
    return (SM3 / arm / code / "DONE").exists()


def done(name: str) -> bool:
    return (MARK / f"{name}.done").exists()


@dataclass
class Job:
    name: str
    ready: Callable[[], bool]
    never: Callable[[], bool]
    cmd: Callable[[], list[str]]
    prep: Callable[[], None] = lambda: None
    kind: str = "extract"
    env: dict = field(default_factory=dict)


def run_job(j: Job) -> None:
    j.prep()
    cmd = j.cmd()
    env = {**BASE_ENV, **j.env}
    env.update(threads((6 if extract_finished.is_set() else 4) if j.kind == "detect" else 1))
    log(f"START {j.name}")
    t0 = time.time()
    with open(LOG / f"qm3_{j.name}.log", "a") as out:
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

def link_sh0(kind: str, code: str) -> None:
    """Link the release set's feature files for sh0 images that are byte-identical to it."""
    out = FM3 / kind / "sh0" / code
    out.mkdir(parents=True, exist_ok=True)
    jpgs = sorted((SM3 / "sh0" / code).glob("*.jpg"))
    same = linked = 0
    for f in jpgs:
        ref, src, dst = S10 / "phasm" / code / f.name, F10 / kind / "phasm" / code / (f.stem + ".npy"), out / (f.stem + ".npy")
        if ref.exists() and filecmp.cmp(f, ref, shallow=False):
            same += 1
            if src.exists() and not dst.exists():
                dst.symlink_to(src)
                linked += 1
    log(f"sh0 {code} {kind}: {same} of {len(jpgs)} JPEGs identical to the release set, {linked} features linked")


def xjob(arm: str, code: str, kind: str) -> Job:
    feat_kind = {"rich": "dctrgfr", "4e": "4e"}.get(kind)
    gen_workers = lambda: "4" if gen_running() else "8"  # noqa: E731

    def cmd() -> list[str]:
        src, out = SM3 / arm / code, FM3 / kind / arm / code
        if kind == "hist":
            return [PY, str(SC / "hist_features.py"), str(src), str(out), "--workers", gen_workers()]
        return [PY, str(SC / "rich_jpeg_features.py"), feat_kind, str(src), str(out), "--workers", gen_workers()]

    return Job(name=f"{kind}_{arm}_{code}", ready=lambda: set_done(arm, code),
               never=lambda: not set_done(arm, code) and not gen_running(), cmd=cmd,
               prep=(lambda: link_sh0(kind, code)) if arm == "sh0" else (lambda: None))


EXTRACT = [xjob(a, c, k) for c in ARMS for k in KINDS for a in ARMS[c]]


# ------------------------------------------------------------------ detection

def names_file(code: str) -> Path:
    """Images present in every arm at this payload (by construction the same cover set)."""
    p = FM3 / "lists" / f"m3_{code}.txt"
    if not all(set_done(a, code) for a in ARMS[code]):
        raise RuntimeError(f"names_file({code}) before every set at {code} is DONE")
    if not p.exists():
        s = None
        for a in ARMS[code]:
            n = {f.stem for f in (SM3 / a / code).glob("*.jpg")}
            s = n if s is None else s & n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(sorted(s, key=lambda x: int(x) if x.isdigit() else x)) + "\n")
        log(f"names {code}: {len(s)} images common to {', '.join(ARMS[code])}")
    return p


COLS = {"dctr": "0:8000", "gfr": "8000:25000", "dctrgfr": None}
MODEL = {"hist": "xgb", "4e": "xgb", "dctr": "ens", "gfr": "ens", "dctrgfr": "ens"}
FKIND = {"hist": "hist", "4e": "4e", "dctr": "rich", "gfr": "rich", "dctrgfr": "rich"}


def djob(fs: str, code: str) -> Job:
    kind, name = FKIND[fs], f"m3_{fs}_{code}"
    needs = [f"{kind}_{a}_{code}" for a in ARMS[code]]

    def cmd() -> list[str]:
        c = [PY, str(SC / "detect.py"), "--out", str(RESULTS / f"{name}.json"), "--scores", str(SCORES / name),
             "--cover", str(F10 / kind / "cover"), "--models", MODEL[fs], "--names", str(names_file(code))]
        for a in ARMS[code]:
            c += ["--arm", f"{a}={FM3 / kind / a / code}"]
        if COLS.get(fs):
            c += ["--cols", COLS[fs]]
        return c

    return Job(name=f"det_{name}", ready=lambda: all(done(n) for n in needs),
               never=lambda: extract_finished.is_set() and RUNNING[0] == 0 and not all(done(n) for n in needs),
               cmd=cmd, kind="detect")


DETECT = ([djob(fs, c) for c in ARMS for fs in ("hist", "4e")]
          + [djob(fs, c) for c in ARMS for fs in ("dctr", "gfr")]
          + [djob("dctrgfr", "p2000")])


def main() -> None:
    for d in (MARK, LOG, RESULTS, SCORES, FM3):
        d.mkdir(parents=True, exist_ok=True)
    ext = [j for j in EXTRACT if not done(j.name)]
    det = [j for j in DETECT if not done(j.name)]
    log(f"queue start: {len(ext)} extraction and {len(det)} detector jobs to do")
    ts = [threading.Thread(target=lane, args=("extract", ext, extract_finished)),
          threading.Thread(target=lane, args=("detect", det)),
          threading.Thread(target=lane, args=("detect-2", det, None, extract_finished))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    log("QUEUE M3 FINISHED")


if __name__ == "__main__":
    main()
