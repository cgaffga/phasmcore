"""M6 GPU queue (maintainer form 2026-12-01): JIN-SRNet tile detectors for the large phone photos,
then the whole-photo tile scores. Six jobs, arm A (the phone JPEG as is: the headline) first:
A-f0, A-f1, A-f2, B-f0, B-f1, B-f2.

Per job: train_jin_campaign.py (the JIN protocol of ../2026-11-27-paper-jin: the authors' JIN-SRNet
weights, 100 epochs, OneCycle, no pair constraint, seed 42) on cover tiles vs mix tiles (each
training tile at max or 0.10, m6_tiles.py) with the fold's split (m6_folds.py: about 350 training
and 50 validation photos, 12 tiles each), then m6_score.py: every tile of the fold's 200 test
photos in the cover and all six stego sets.

--init-from: the weights every job starts from (default: the authors' JIN weights). Maintainer form
2026-12-04: A-f0 from the JIN weights sat at chance (val P_E 0.5000 from epoch 8); if it is still
there at epoch 30 (val P_E >= 0.48 in every epoch 25-30), all six jobs restart from the trained QF95
release detector (campaign/jin-qf95/runs/phasm-p2000-s42/checkpoints/best.pt), m6_chain_watch.sh.
It did (restart 22:40), and A-f0 from the QF95 model stayed at chance too (best epoch 0): both
learn a little in epoch 0 and collapse at the OneCycle peak 1e-3. Maintainer form 2026-12-05:
--lr 1e-4 (the OneCycle maximum, 10x lower; shape unchanged), QF95 init, all six jobs again.

Waits for --after-pid (the QF95 JIN queue) and for the arm's tiles (tiles/<arm>/DONE) and splits.
Resumable: the trainer resumes per epoch, the scorer per set; marks in queue-marks-m6/. Pause
after the current epoch: touch campaign/jin/PAUSE (the JIN queues' file: one GPU).
Log: logs/queue_m6.log, per job logs/m6_<job>.log.
  nohup nice -n 19 <eval venv python> queue_m6_jin.py --after-pid <pid> > $C/logs/queue_m6.out 2>&1 &
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

C = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign")
RUN = Path(__file__).resolve().parent.parent
PY = "/Volumes/EXTDISK/phasm-stego/phasm/eval/.venv/bin/python"
TRAIN = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-27-paper-jin/scripts/train_jin_campaign.py")
SCORE = RUN / "scripts" / "m6_score.py"
TILES, SPLITS, RUNS = C / "m6/tiles", C / "m6/splits", C / "m6/jin/runs"
MARK, LOG, PAUSE = C / "queue-marks-m6", C / "logs", C / "jin" / "PAUSE"
JOBS = [(arm, k) for arm in ("A", "B") for k in range(3)]


def log(msg: str) -> None:
    line = f"{datetime.now():%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with (LOG / "queue_m6.log").open("a") as f:
        f.write(line + "\n")


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def call(cmd: list[str], name: str) -> int:
    env = dict(os.environ, OMP_NUM_THREADS="4", PYTHONUNBUFFERED="1", PHASM_TMP="/Volumes/EXTDISK/tmp/phasm")
    with (LOG / f"m6_{name}.log").open("a") as f:
        return subprocess.call(["nice", "-n", "19", *cmd], stdout=f, stderr=subprocess.STDOUT, env=env)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--after-pid", type=int)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--init-from", type=Path, help="default: the trainer's JIN weights")
    ap.add_argument("--lr", type=float, help="OneCycle maximum LR (default: the trainer's 1e-3)")
    a = ap.parse_args()
    for d in (MARK, LOG, RUNS):
        d.mkdir(parents=True, exist_ok=True)
    if a.after_pid and alive(a.after_pid):
        log(f"waiting for pid {a.after_pid} to exit")
        while alive(a.after_pid):
            time.sleep(60)
    log(f"queue start: {sum(not (MARK / f'{arm}-f{k}.done').exists() for arm, k in JOBS)} of {len(JOBS)} jobs to do")
    failed = []
    for arm, k in JOBS:
        name = f"{arm}-f{k}"
        if (MARK / f"{name}.done").exists():
            continue
        while not ((TILES / arm / "DONE").exists() and (SPLITS / f"f{k}.json").exists()):
            time.sleep(300)
        while PAUSE.exists():
            time.sleep(60)
        log(f"START {name} (train {a.epochs} ep from {a.init_from or 'JIN'}, max LR {a.lr or 1e-3:g}, then score)")
        t0 = time.time()
        fails = 0
        while fails < 3:
            rc = call([PY, str(TRAIN), "--arch", "jin-srnet", "--run-dir", str(RUNS / name),
                       "--cover-dir", str(TILES / arm / "cover"), "--stego-dir", str(TILES / arm / "mix"),
                       "--split", str(SPLITS / f"f{k}.json"), "--epochs", str(a.epochs), "--seed", "42",
                       "--pause-file", str(PAUSE),
                       *(["--init-from", str(a.init_from)] if a.init_from else []),
                       *(["--lr", str(a.lr)] if a.lr else [])], name)
            if rc == 3:  # paused after an epoch: wait, then resume (not a failure)
                log(f"PAUSED {name}")
                while PAUSE.exists():
                    time.sleep(60)
                continue
            if rc == 0 and (RUNS / name / "results.json").exists():
                break
            fails += 1
            log(f"{name}: trainer exit {rc} (failure {fails}), resuming")
            time.sleep(30)
        if fails >= 3:
            failed.append(name)
            log(f"FAIL {name} (training)")
            continue
        rc = call([PY, "-I", str(SCORE), "--arm", arm, "--fold", str(k)], name)
        if rc != 0:
            failed.append(name)
            log(f"FAIL {name} (scoring, exit {rc})")
            continue
        (MARK / f"{name}.done").write_text(datetime.now().isoformat() + "\n")
        log(f"DONE {name} in {(time.time() - t0) / 3600:.1f} h")
    log(f"queue end: {len(failed)} failed {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
