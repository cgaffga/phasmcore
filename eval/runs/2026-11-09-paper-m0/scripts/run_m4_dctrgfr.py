"""M4 DCTR+GFR count tests (claims VI-M4-18, PENDING-COUNT; maintainer rule VI-SET-07: attack AUCs, each
test its OWN d_sub search, i.e. detect.py --ens-dsub-rule arm).

The commands are queue_m4.py's ensemble detector jobs (same names lists, same cover and arm feature
dirs: the rich features campaign/feat/boss75-10k{,-m4}/rich, sh0 = the release at p1000), with every
DCTR+GFR column (25,000-d, no --cols slice) and --ens-dsub-rule arm, for
  ref0: sh0 vs sh1 / sh2 / sh3 (sh3 not at 0.10)   -> results/m4_dctrgfr_<code>_ref0.json
  ref1: sh1 vs sh2                                   -> results/m4_dctrgfr_<code>_ref1.json
at the four shadow sizes p1000-{b64,s0250,s0500,s1000}; scores under scores/m4_dctrgfr_<code>_ref<k>/.
The paper reads ens.sh1.auc.mean (ref0) and ens.sh2.auc.mean (ref1).
Order: ref0 (the main test, none vs one) before ref1, smallest shadow first. One job at a time, nice 19,
THREADS (default 12) BLAS threads. Resumable: a job whose output JSON exists is skipped.
Heavy: start it only when the one-d_sub re-run is done (wait_dsub_then_paper.sh does that).
  nohup nice -n 19 <eval venv python> -I scripts/run_m4_dctrgfr.py >> campaign/logs/m4_dctrgfr.log 2>&1 &
  run_m4_dctrgfr.py --list   (print the commands, run nothing)
"""
from __future__ import annotations

import datetime as dt
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import queue_m4 as q4  # noqa: E402

THREADS = os.environ.get("M4DG_THREADS", "12")
JLOG = q4.C / "logs" / "m4_dctrgfr"
SIZES = ("p1000-b64", "p1000-s0250", "p1000-s0500", "p1000-s1000")


def jobs() -> list[tuple[str, list[str]]]:
    out = []
    for k in (0, 1):
        for code in SIZES:
            pos = next(p for kk, p in q4.tests(code) if kk == k)
            ref, name = f"sh{k}", f"m4_dctrgfr_{code}_ref{k}"
            c = [q4.PY, str(q4.SC / "detect.py"), "--out", str(q4.RESULTS / f"{name}.json"),
                 "--scores", str(q4.SCORES / name), "--cover", str(q4.feat_dir("rich", ref, code)),
                 "--models", "ens", "--names", str(q4.names_file(code, [ref, *pos])), "--ens-dsub-rule", "arm"]
            for a in pos:
                c += ["--arm", f"{a}={q4.feat_dir('rich', a, code)}"]
            out.append((name, c))
    return out


def log(msg: str) -> None:
    print(f"{dt.datetime.now():%Y-%m-%dT%H:%M:%S} {msg}", flush=True)


def main() -> int:
    js = jobs()
    if "--list" in sys.argv:
        for name, c in js:
            print(name, " ".join(c))
        return 0
    JLOG.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PHASM_TMP="/Volumes/EXTDISK/tmp/phasm")
    env.update(OMP_NUM_THREADS=THREADS, OPENBLAS_NUM_THREADS=THREADS, MKL_NUM_THREADS=THREADS,
               VECLIB_MAXIMUM_THREADS=THREADS)
    log(f"start: {len(js)} jobs, {THREADS} threads")
    fails = 0
    for name, c in js:
        out = q4.RESULTS / f"{name}.json"
        if out.exists() and out.stat().st_size > 0:
            log(f"skip {name} (done)")
            continue
        t0 = time.time()
        log(f"START {name}")
        with open(JLOG / f"{name}.log", "a") as f:
            rc = subprocess.call(["nice", "-n", "19", *c], stdout=f, stderr=subprocess.STDOUT, env=env)
        ok = rc == 0 and out.exists()
        fails += not ok
        log(f"{'DONE' if ok else 'FAIL'} {name} in {(time.time() - t0) / 60:.1f} min (rc {rc})")
    log(f"M4 DCTR+GFR {'DONE' if not fails else f'FINISHED WITH {fails} FAILURES'}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
