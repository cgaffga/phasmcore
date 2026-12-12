"""JIN queue for the paper campaign (plan M1, decision D3): the JIN-pretrained detector fine-tuned
matched on the release (phasm) and J-UNIWARD (juni-pub, published code) sets at 0.20 / 0.10 / 0.05,
seed 42. Six jobs, 0.20 first. Every job starts from the JIN weights themselves (the authors'
protocol, [B21] §3.4: JIN -> target payload directly, no payload curriculum), so the two arms at a
payload differ only in the stego set and the jobs do not depend on each other.

--arch picks the detector (train_jin_campaign.py):
- jin-srnet: the authors' released JIN-SRNet weights. Runs in campaign/jin/runs/<arm>-<code>-s42,
  marks in campaign/queue-marks-jin, logs campaign/logs/jin_<job>.log.
- jin-b0: our June 2026 JIN-style EfficientNet-B0 (not the authors' weights). Runs in
  campaign/jin-b0/runs/, marks campaign/queue-marks-jin-b0, logs campaign/logs/jin-b0_<job>.log.
Run names are <arm>-<code>-s<seed> as in the SRNet block, so srnet_stats.py works on a runs
directory unchanged once its RUNS constant points there.

Jobs run one at a time, at nice 19, on the GPU (the trainer picks MPS). --after-pid <pid> waits
until that process has exited before the first job starts (the SRNet queue owns the GPU until
then). A job whose stego set is incomplete is passed over and retried later.

Resumable: the trainer saves every epoch; marks show finished jobs. Pause after the current epoch:
touch campaign/jin/PAUSE (remove it to continue). Stop now: pkill -f queue_jin.py; pkill -f
train_jin_campaign.py (then restart; the trainer resumes at the next epoch).
Log: campaign/logs/queue_jin.log (queue_jin-b0.log for jin-b0).

Usage: queue_jin.py --arch jin-srnet [--after-pid PID] [--epochs 100] [--dry-run]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

C = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign")
SETS = C / "sets" / "boss75-10k"
COVERS = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/data/bossbase/jpeg_qf75")
RUN = Path(__file__).resolve().parent.parent
SPLIT = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-15-paper-srnet/split/boss10k_srnet_split.json")
TRAIN = RUN / "scripts" / "train_jin_campaign.py"
PY = "/Volumes/EXTDISK/phasm-stego/phasm/eval/.venv/bin/python"
PAUSE = C / "jin" / "PAUSE"
SEED = 42
CODES = ["p2000", "p1000", "p0500"]   # 0.20 / 0.10 / 0.05 bpnzAC (frame)
ARMS = ["phasm", "juni-pub"]
# Where each arch keeps its runs, marks and logs (jin-srnet: the names of the campaign brief).
LAYOUT = {
    "jin-srnet": {"runs": C / "jin" / "runs", "marks": C / "queue-marks-jin", "log": "jin"},
    "jin-b0": {"runs": C / "jin-b0" / "runs", "marks": C / "queue-marks-jin-b0", "log": "jin-b0"},
}


@dataclass
class Job:
    name: str
    arm: str
    code: str


JOBS = [Job(f"{arm}-{code}-s{SEED}", arm, code) for code in CODES for arm in ARMS]


class Queue:
    def __init__(self, arch: str, epochs: int):
        lay = LAYOUT[arch]
        self.arch, self.epochs = arch, epochs
        self.runs, self.marks = lay["runs"], lay["marks"]
        self.log_prefix = lay["log"]
        self.qlog = C / "logs" / f"queue_{lay['log']}.log"

    def log(self, msg: str) -> None:
        line = f"{datetime.now():%m-%d %H:%M:%S} {msg}"
        print(line, flush=True)
        with self.qlog.open("a") as f:
            f.write(line + "\n")

    def done(self, name: str) -> bool:
        return (self.marks / f"{name}.done").exists()

    def run_job(self, job: Job) -> int:
        args = [PY, str(TRAIN), "--arch", self.arch, "--run-dir", str(self.runs / job.name),
                "--cover-dir", str(COVERS), "--stego-dir", str(SETS / job.arm / job.code),
                "--split", str(SPLIT), "--epochs", str(self.epochs), "--seed", str(SEED),
                "--pause-file", str(PAUSE)]
        env = dict(os.environ, OMP_NUM_THREADS="4", PYTHONUNBUFFERED="1")
        with (C / "logs" / f"{self.log_prefix}_{job.name}.log").open("a") as f:
            return subprocess.call(["nice", "-n", "19", *args], stdout=f, stderr=subprocess.STDOUT, env=env)


def set_ready(job: Job) -> bool:
    """Complete when it holds as many images as the release set at that rate (every arm embeds
    the same covers; covers below the smallest frame are excluded per rate)."""
    d, ref = SETS / job.arm / job.code, SETS / "phasm" / job.code
    if not d.is_dir():
        return False
    return sum(1 for _ in d.glob("*.jpg")) >= sum(1 for _ in ref.glob("*.jpg"))


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=sorted(LAYOUT), required=True)
    ap.add_argument("--after-pid", type=int, help="wait until this process has exited before starting")
    ap.add_argument("--epochs", type=int, default=100, help="per job ([B21] §3.4: 100)")
    ap.add_argument("--dry-run", action="store_true", help="list the jobs and their state, run nothing")
    a = ap.parse_args()
    q = Queue(a.arch, a.epochs)

    if a.dry_run:
        for j in JOBS:
            state = "done" if q.done(j.name) else ("ready" if set_ready(j) else "set incomplete")
            print(f"{j.name:24s} {state:15s} -> {q.runs / j.name}")
        print(f"after-pid {a.after_pid}: {'running' if a.after_pid and alive(a.after_pid) else 'not running'}"
              if a.after_pid else "no --after-pid")
        return 0

    q.marks.mkdir(parents=True, exist_ok=True)
    q.runs.mkdir(parents=True, exist_ok=True)
    PAUSE.parent.mkdir(parents=True, exist_ok=True)
    if a.after_pid:
        if alive(a.after_pid):
            q.log(f"waiting for pid {a.after_pid} to exit")
            while alive(a.after_pid):
                time.sleep(60)
        q.log(f"pid {a.after_pid} has exited")
    failed: set[str] = set()
    q.log(f"queue start ({a.arch}, {a.epochs} ep): {sum(not q.done(j.name) for j in JOBS)} of {len(JOBS)} jobs to do")
    while True:
        if PAUSE.exists():
            time.sleep(60)
            continue
        todo = [j for j in JOBS if not q.done(j.name) and j.name not in failed]
        if not todo:
            break
        ready = [j for j in todo if set_ready(j)]
        if not ready:
            time.sleep(300)
            continue
        job = ready[0]
        q.log(f"START {job.name} ({a.epochs} ep, init JIN)")
        t0 = time.time()
        for attempt in range(1, 4):
            rc = q.run_job(job)
            if rc == 3:
                q.log(f"PAUSED {job.name}")
                break
            if rc == 0 and (q.runs / job.name / "results.json").exists():
                (q.marks / f"{job.name}.done").write_text(datetime.now().isoformat() + "\n")
                q.log(f"DONE {job.name} in {(time.time() - t0) / 3600:.1f} h")
                break
            q.log(f"{job.name}: exit {rc} (attempt {attempt}), resuming")
            time.sleep(30)
        else:
            failed.add(job.name)
            q.log(f"FAIL {job.name}")
    q.log(f"queue end: {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
