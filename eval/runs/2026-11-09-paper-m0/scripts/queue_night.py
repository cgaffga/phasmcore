"""Overnight queue 2026-11-09 -> 10: features and detectors for the n = 1500 sets, in two
lanes (extraction, detection) that follow gen_sets_1500.sh as its sets complete.

Run window: the data disk may be unplugged on 2026-11-10 at 10:00. A job starts
only if its estimate ends before CUTOFF (09:30), and anything still running at CUTOFF is
killed. Every job writes a .done marker, so the queue can be restarted.
"""
from __future__ import annotations

import datetime as dt
import os
import signal
import subprocess
import threading
import time
from pathlib import Path

CUTOFF = dt.datetime(2026, 11, 10, 9, 30)
C = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign")
RUN = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0")
SC = RUN / "scripts"
PY = "/Volumes/EXTDISK/phasm-stego/phasm/eval/.venv/bin/python"
EXTRACT = "/Volumes/EXTDISK/phasm-stego/phasm/eval/detectors/extract_handcrafted_cover_stego.py"
COVJPEG = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/data/bossbase/jpeg_qf75")
COV1500 = Path("/Volumes/EXTDISK/tmp/phasm-ghostcost/common/cover1500")
GFR_COVER = Path("/Volumes/EXTDISK/tmp/phasm-ghostcost/common/gfr_cover")
SETS = C / "sets/boss75-1500"
FEAT = C / "feat/boss75-1500"
MARK = C / "queue-marks"
LOG = C / "logs"
GENLOG = LOG / "gen_1500.log"
RESULTS = RUN / "results"
SCORES = RUN / "scores"

ENV = dict(os.environ, OMP_NUM_THREADS="4", XGB_JOBS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4",
           PHASM_TMP="/Volumes/EXTDISK/tmp/phasm")

lock = threading.Lock()
extract_finished = threading.Event()


def log(msg: str) -> None:
    with lock:
        with open(LOG / "queue_night.log", "a") as f:
            f.write(f"{dt.datetime.now():%H:%M:%S} {msg}\n")


def gen_finished() -> bool:
    return GENLOG.exists() and "GEN ALL DONE" in GENLOG.read_text()


def run(name: str, est_min: float, needs: list[Path], cmd: list[str], giveup=None) -> bool:
    """Wait for `needs`, then run `cmd` if it can end before CUTOFF. `giveup()` true means
    the inputs will never come (default: the generator has finished)."""
    giveup = giveup or gen_finished
    mark = MARK / f"{name}.done"
    if mark.exists():
        return True
    while not all(p.exists() for p in needs):
        if dt.datetime.now() >= CUTOFF:
            log(f"SKIP {name}: cutoff while waiting")
            return False
        if giveup() and not all(p.exists() for p in needs):
            log(f"SKIP {name}: inputs never appeared {[str(p) for p in needs if not p.exists()]}")
            return False
        time.sleep(60)
    now = dt.datetime.now()
    if now + dt.timedelta(minutes=est_min) > CUTOFF:
        log(f"SKIP {name}: est {est_min:.0f} min would end after {CUTOFF:%H:%M}")
        return False
    log(f"START {name} (est {est_min:.0f} min)")
    t0 = time.time()
    with open(LOG / f"{name}.log", "w") as out:
        p = subprocess.Popen(["nice", "-n", "10", *cmd], stdout=out, stderr=subprocess.STDOUT, env=ENV,
                             start_new_session=True)
        try:
            rc = p.wait(timeout=(CUTOFF - dt.datetime.now()).total_seconds())
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGTERM)
            time.sleep(10)
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            log(f"KILLED {name} at cutoff")
            return False
    mins = (time.time() - t0) / 60
    if rc == 0:
        mark.write_text(f"{dt.datetime.now()}\n")
        log(f"DONE {name} in {mins:.1f} min")
        return True
    log(f"FAIL {name} rc={rc} after {mins:.1f} min")
    return False


def setdone(arm: str, code: str) -> Path:
    return SETS / arm / code / "DONE"


def gfr_dir(arm: str, code: str) -> Path:
    return FEAT / "gfr" / arm / code


def hist_dir(arm: str, code: str) -> Path:
    return FEAT / "hist" / arm / code


def extract_jobs(arm: str, code: str) -> None:
    d = gfr_dir(arm, code)
    d.mkdir(parents=True, exist_ok=True)
    if not (d / "cover").exists():
        (d / "cover").symlink_to(GFR_COVER)  # cover features precomputed (cached by the extractor)
    run(f"gfr_{arm}_{code}", 40, [setdone(arm, code)],
        [PY, EXTRACT, "--cover-dir", str(COVJPEG), "--stego-dir", str(SETS / arm / code), "--out-dir", str(d),
         "--workers", "6"])
    run(f"hist_{arm}_{code}", 6, [setdone(arm, code)],
        [PY, str(SC / "hist_features.py"), str(SETS / arm / code), str(hist_dir(arm, code)), "--workers", "4"])


def detect_jobs(tag: str, code: str, arms: list[str]) -> None:
    gneeds = [MARK / f"gfr_{a}_{code}.done" for a in arms]
    hneeds = [MARK / f"hist_{a}_{code}.done" for a in arms] + [MARK / "hist_cover.done"]
    run(f"det_gfr_{tag}_{code}", 16 * len(arms) + 4, gneeds,
        [PY, str(SC / "detect.py"), "--out", str(RESULTS / f"gfr_{tag}_{code}.json"),
         "--scores", str(SCORES / f"gfr_{tag}_{code}"), "--cover", str(GFR_COVER),
         *[x for a in arms for x in ("--arm", f"{a}={gfr_dir(a, code) / 'stego'}")], "--models", "fld,xgb"],
        giveup=extract_finished.is_set)
    run(f"det_hist_{tag}_{code}", 3 * len(arms) + 2, hneeds,
        [PY, str(SC / "detect.py"), "--out", str(RESULTS / f"hist_{tag}_{code}.json"),
         "--scores", str(SCORES / f"hist_{tag}_{code}"), "--cover", str(FEAT / "hist/cover"),
         *[x for a in arms for x in ("--arm", f"{a}={hist_dir(a, code)}")], "--models", "xgb"],
        giveup=extract_finished.is_set)


EXTRACT_ORDER = [("phasm", "p0500"), ("phasm", "p1000"), ("phasm", "p2000"),
                 ("rclamp", "p0500"), ("rclamp", "p1000"), ("rclamp", "p2000"),
                 ("nomix", "p2000"), ("nopair", "p2000"),
                 ("phasm", "empty"), ("phasm", "p0200"), ("phasm", "p1500"), ("phasm", "p3000"), ("phasm", "p4000"),
                 ("nomix", "p0500"), ("nomix", "p1000"), ("nopair", "p0500"), ("nopair", "p1000"),
                 ("round", "p0500"), ("round", "p1000"), ("round", "p2000")]

DETECT_ORDER = [("d13", "p2000", ["phasm", "rclamp"]), ("d13", "p1000", ["phasm", "rclamp"]),
                ("d13", "p0500", ["phasm", "rclamp"]),
                ("design", "p2000", ["phasm", "nomix", "nopair"]),
                *[("m1", c, ["phasm"]) for c in ("empty", "p0200", "p1500", "p3000", "p4000")],
                ("design", "p1000", ["phasm", "nomix", "nopair"]), ("design", "p0500", ["phasm", "nomix", "nopair"]),
                *[("round", c, ["phasm", "round", "rclamp"]) for c in ("p2000", "p1000", "p0500")]]


def lane_extract() -> None:
    run("hist_cover", 8, [], [PY, str(SC / "hist_features.py"), str(COV1500), str(FEAT / "hist/cover"),
                              "--workers", "4"])
    for arm, code in EXTRACT_ORDER:
        extract_jobs(arm, code)
    extract_finished.set()
    log("extract lane finished")


def lane_detect() -> None:
    for tag, code, arms in DETECT_ORDER:
        detect_jobs(tag, code, arms)
    log("detect lane finished")


def main() -> None:
    for d in (MARK, LOG, RESULTS, SCORES, FEAT):
        d.mkdir(parents=True, exist_ok=True)
    log(f"queue start, cutoff {CUTOFF}")
    ts = [threading.Thread(target=lane_extract), threading.Thread(target=lane_detect)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    log("QUEUE ALL DONE")


if __name__ == "__main__":
    main()
