"""SRNet queue for the paper campaign (plan M1, seed 42 first, then seeds 43 and 44).

Curriculum per arm, as in the plan: 0.40 from scratch (80 epochs), then a fine-tune chain
0.40 -> 0.30 -> 0.20 -> 0.15 -> 0.10 -> 0.05 -> 0.02 (30 epochs each, lr halved), every step
initialised from the previous step's best checkpoint. Arms:
- phasm: the release (P1), full chain;
- juni-pub: J-UNIWARD, published code (rounded pixels), full chain;
- juni-same (J-UNIWARD with Phasm's cost definition) and juni-dmatch (J-UNIWARD at the release's
  distortion) at 0.20 / 0.10 / 0.05, each initialised from the same juni-pub checkpoint as
  juni-pub's own step at that rate, so the J-UNIWARD arms differ only in the stego set.
- M3 (shadow messages, matched SRNet; maintainer form 2026-11-26): sh0 / sh1 / sh3 at 0.20 and
  0.10, sh0 / sh1 at 0.05, seed 42, on the M3 sets (campaign/sets/boss75-10k-m3, every arm at a
  payload with the same total message and the same covers). Every arm at a payload starts from
  the release's seed-42 checkpoint of the previous chain step (0.30 for 0.20, 0.15 for 0.10,
  0.10 for 0.05), so the arms differ only in the stego set. sh0 is trained here too, on the M3
  covers, rather than reusing the M1 release run, whose training set is up to 11 % larger.
- M2 (side information; maintainer form 2026-11-27): plain (N) vs exact side information (X) on
  the M2 sets (campaign/sets/boss-m2), whose covers the release's own writer made from the raw
  BOSSbase PGMs at QF75 and QF92 (sets/boss-m2/cover/q75, q92; not the jpeg_qf75 covers of M1).
  QF75: N and X at 0.20 / 0.10 / 0.05, X at 0.25 / 0.30 / 0.40; QF92: N and X at 0.20, X at 0.25.
  Seed 42, 30 epochs, each from the M1 release seed-42 checkpoint one payload step up (0.40 for
  0.30 and 0.40, 0.30 for 0.25 and 0.20, 0.15 for 0.10, 0.10 for 0.05); QF92 too, from the QF75
  0.30 checkpoint (no QF92 model exists; the training curve is checked). Priority order: the
  0.20 / 0.25 comparisons on both QFs first, then QF75 0.10 / 0.05, then QF75 X 0.30 / 0.40.
Jobs run one at a time on the GPU in list order; a job whose input set is incomplete (still
generating) or whose parent is not done is passed over and retried later.

Resumable: the trainer saves every epoch; marks in campaign/queue-marks-srnet. Pause after the
current epoch: touch campaign/srnet/PAUSE (remove it to continue). Stop now:
pkill -f queue_srnet.py; pkill -f train_srnet_campaign.py
Log: campaign/logs/queue_srnet.log, per job campaign/logs/srnet_<job>.log.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

C = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign")
SETS = C / "sets" / "boss75-10k"
SETS_M3 = C / "sets" / "boss75-10k-m3"
SETS_M2 = C / "sets" / "boss-m2"
SETS_M4 = C / "sets" / "boss75-10k-m4"
COVERS = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/data/bossbase/jpeg_qf75")
RUN = Path(__file__).resolve().parent.parent
SPLIT = RUN / "split" / "boss10k_srnet_split.json"
TRAIN = RUN / "scripts" / "train_srnet_campaign.py"
PY = "/Volumes/EXTDISK/phasm-stego/phasm/eval/.venv/bin/python"
RUNS = C / "srnet" / "runs"
MARKS = C / "queue-marks-srnet"
PAUSE = C / "srnet" / "PAUSE"
LOG = C / "logs" / "queue_srnet.log"
SCRATCH_EPOCHS, FT_EPOCHS = 80, 30


@dataclass
class Job:
    name: str
    arm: str
    code: str
    seed: int
    parent: str | None
    epochs: int
    stego: Path | None = None  # stego set outside SETS/<arm>/<code> (M3, M2); ready when <set>/DONE exists
    cover: Path | None = None  # cover set other than COVERS (M2)


FULL = ["p4000", "p3000", "p2000", "p1500", "p1000", "p0500", "p0200"]


def chain(seed: int, stop: str = "p0200", extra_at: tuple[str, ...] = ("p2000", "p1000", "p0500")) -> list[Job]:
    s = f"s{seed}"
    full = FULL[: FULL.index(stop) + 1]
    jobs: list[Job] = []
    for i, code in enumerate(full):
        for arm in ("phasm", "juni-pub"):
            parent = None if i == 0 else f"{arm}-{full[i - 1]}-{s}"
            jobs.append(Job(f"{arm}-{code}-{s}", arm, code, seed, parent, SCRATCH_EPOCHS if i == 0 else FT_EPOCHS))
        if code in extra_at:
            for arm in ("juni-same", "juni-dmatch"):
                jobs.append(Job(f"{arm}-{code}-{s}", arm, code, seed, f"juni-pub-{full[i - 1]}-{s}", FT_EPOCHS))
    return jobs


# Seed 42: the full grid (done 2026-11-19). Seeds 43 and 44 (plan D4; maintainer form 2026-11-19:
# from scratch, with the extra arms): each repeats the curriculum from scratch and stops at 0.05,
# with juni-same and juni-dmatch at the headline points 0.20 and 0.05. Seed 43 runs first.
JOBS = (chain(42)
        + chain(43, stop="p0500", extra_at=("p2000", "p0500"))
        + chain(44, stop="p0500", extra_at=("p2000", "p0500"))
        + [Job(f"m3-sh{k}-{code}-s42", f"m3-sh{k}", code, 42, parent, FT_EPOCHS, SETS_M3 / f"sh{k}" / code)
           for code, parent, ks in (("p2000", "phasm-p3000-s42", (0, 1, 3)),
                                    ("p1000", "phasm-p1500-s42", (0, 1, 3)),
                                    ("p0500", "phasm-p1000-s42", (0, 1)))
           for k in ks]
        + [Job(f"m2-q{q}-{a}-{code}-s42", f"m2-q{q}-{a}", code, 42, parent, FT_EPOCHS,
               SETS_M2 / f"q{q}-{a}" / code, SETS_M2 / "cover" / f"q{q}")
           for q, a, code, parent in (
               (75, "N", "p2000", "phasm-p3000-s42"), (75, "X", "p2000", "phasm-p3000-s42"),
               (92, "N", "p2000", "phasm-p3000-s42"), (92, "X", "p2000", "phasm-p3000-s42"),
               (92, "X", "p2500", "phasm-p3000-s42"), (75, "X", "p2500", "phasm-p3000-s42"),
               (75, "N", "p1000", "phasm-p1500-s42"), (75, "X", "p1000", "phasm-p1500-s42"),
               (75, "N", "p0500", "phasm-p1000-s42"), (75, "X", "p0500", "phasm-p1000-s42"),
               (75, "X", "p3000", "phasm-p4000-s42"), (75, "X", "p4000", "phasm-p4000-s42"))]
        # M7 (design ablations; maintainer form 2026-12-08): one matched SRNet per ablation arm at
        # 0.20, seed 42, from the release's 0.30 checkpoint like the release's own 0.20 step
        # (phasm-p2000-s42), so each arm differs from the release only in the stego set. Arms:
        # rclamp / round (costs on rounded-and-clamped / rounded pixels, D13), nomix (one code
        # width per layer), nopair (unkeyed bit-plane pairs); sets by gen_sets_10k.sh and
        # ../2026-11-09-paper-m0/scripts/run_m7_cpu.sh.
        + [Job(f"m7-{a}-p2000-s42", a, "p2000", 42, "phasm-p3000-s42", FT_EPOCHS, SETS / a / "p2000")
           for a in ("rclamp", "round", "nomix", "nopair")]
        # M4 (the coercer's count test; maintainer form 2026-12-08): a matched SRNet that tells one
        # shadow from two, both on the same primary (the release at 0.10): "cover" = the sh1 set,
        # "stego" = the sh2 set of ../2026-11-09-paper-m0 (gen_sets_m4.sh), shadow sizes 0.10 / 0.05
        # / 64 B, seed 42, from the release's 0.10 checkpoint.
        + [Job(f"m4-sh1v2-{s}-s42", "m4-sh1v2", f"p1000-{s}", 42, "phasm-p1000-s42", FT_EPOCHS,
               SETS_M4 / "sh2" / f"p1000-{s}", SETS_M4 / "sh1" / f"p1000-{s}")
           for s in ("s1000", "s0500", "b64")]
        # M3 seeds 43 / 44 for sh0 / sh1 at 0.20 (maintainer form 2026-12-08, the optional seeds of
        # m0 RESULTS.md §9.6): each from that seed's release 0.30 checkpoint, as seed 42.
        + [Job(f"m3-sh{k}-p2000-s{sd}", f"m3-sh{k}", "p2000", sd, f"phasm-p3000-s{sd}", FT_EPOCHS,
               SETS_M3 / f"sh{k}" / "p2000")
           for sd in (43, 44) for k in (0, 1)])


def log(msg: str) -> None:
    line = f"{datetime.now():%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def done(name: str) -> bool:
    return (MARKS / f"{name}.done").exists()


def set_ready(job: Job) -> bool:
    """The stego set is complete when it holds as many images as the release set at that rate
    (every arm embeds the same covers; covers below the smallest frame are excluded per rate).
    An M3 set is complete when its generator wrote <set>/DONE."""
    if job.stego is not None:
        return (job.stego / "DONE").exists()
    d = SETS / job.arm / job.code
    ref = SETS / "phasm" / job.code
    if not d.is_dir():
        return False
    return sum(1 for _ in d.glob("*.jpg")) >= sum(1 for _ in ref.glob("*.jpg"))


def run_job(job: Job) -> int:
    args = [PY, str(TRAIN), "--run-dir", str(RUNS / job.name), "--cover-dir", str(job.cover or COVERS),
            "--stego-dir", str(job.stego or SETS / job.arm / job.code), "--split", str(SPLIT),
            "--epochs", str(job.epochs), "--seed", str(job.seed), "--pause-file", str(PAUSE)]
    if job.parent:
        args += ["--init-from", str(RUNS / job.parent / "checkpoints" / "best.pt")]
    env = dict(os.environ, OMP_NUM_THREADS="4", PYTHONUNBUFFERED="1")
    with (C / "logs" / f"srnet_{job.name}.log").open("a") as f:
        return subprocess.call(["nice", "-n", "19", *args], stdout=f, stderr=subprocess.STDOUT, env=env)


def main() -> int:
    MARKS.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    failed: set[str] = set()
    log(f"queue start: {sum(not done(j.name) for j in JOBS)} of {len(JOBS)} jobs to do")
    while True:
        if PAUSE.exists():
            time.sleep(60)
            continue
        todo = [j for j in JOBS if not done(j.name) and j.name not in failed]
        if not todo:
            break
        ready = [j for j in todo
                 if (j.parent is None or done(j.parent)) and j.parent not in failed and set_ready(j)]
        blocked_by_failure = [j for j in todo if j.parent in failed]
        for j in blocked_by_failure:
            failed.add(j.name)
            log(f"SKIP {j.name}: parent {j.parent} failed")
        if not ready:
            time.sleep(300)
            continue
        job = ready[0]
        log(f"START {job.name} ({job.epochs} ep, init {job.parent or 'scratch'})")
        t0 = time.time()
        for attempt in range(1, 4):
            rc = run_job(job)
            if rc == 3:
                log(f"PAUSED {job.name}")
                break
            if rc == 0 and (RUNS / job.name / "results.json").exists():
                (MARKS / f"{job.name}.done").write_text(datetime.now().isoformat() + "\n")
                log(f"DONE {job.name} in {(time.time() - t0) / 3600:.1f} h")
                break
            log(f"{job.name}: exit {rc} (attempt {attempt}), resuming")
            time.sleep(30)
        else:
            failed.add(job.name)
            log(f"FAIL {job.name}")
    log(f"queue end: {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
