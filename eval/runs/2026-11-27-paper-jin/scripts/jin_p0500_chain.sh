#!/bin/bash
# JIN-SRNet QF75 at 0.05: J-UNIWARD (juni-pub) sat at chance from JIN init in seed 42 (31 epochs) and
# again in seed 43 (flat loss 0.694, val P_E 0.50 by epoch 8). Maintainer form 2026-12-02: if seed 43
# is still at chance at epoch 15 (every val_pe of epochs 11-15 >= 0.48), stop it and train BOTH 0.05
# arms again from their own trained 0.10 model (the 0.20 -> 0.10 -> 0.05 chain of the SRNet block),
# 100 epochs, the same recipe otherwise (seed 42, split, OneCycle, D4); J-UNIWARD first.
# Mechanics: touch campaign/jin/PAUSE-s43 (the s43 trainer stops after the epoch; jin_run6_watch.sh,
# pid 68929, then waits for PAUSE-s43 to go) -> stop that watcher by pid, leave s43 paused
# (superseded) -> the two chain runs (pause them: touch campaign/jin/PAUSE-chain) -> stop queue_jin.py
# (pid 68707, sleeping on campaign/jin/PAUSE) and remove PAUSE, so the QF95 queue takes the GPU.
# If s43 left chance by epoch 15, nothing changes (the watcher keeps it running).
#   nohup nice -n 19 bash jin_p0500_chain.sh >> campaign/logs/jin_p0500_chain.log 2>&1 &
set -u
C=/Volumes/EXTDISK/tmp/phasm-marketing/campaign
E=/Volumes/EXTDISK/phasm-stego/phasm/eval
PY=$E/.venv/bin/python
TRAIN=$E/runs/2026-11-27-paper-jin/scripts/train_jin_campaign.py
SPLIT=$E/runs/2026-11-15-paper-srnet/split/boss10k_srnet_split.json
COVERS=$E/data/bossbase/jpeg_qf75
L43=$C/logs/jin_juni-pub-p0500-s43.log
QLOG=$C/logs/queue_jin.log
PAUSE=$C/jin/PAUSE
PAUSE43=$C/jin/PAUSE-s43
PAUSEC=$C/jin/PAUSE-chain
WATCH=68929
QUEUE=68707
ts() { date '+%m-%d %H:%M:%S'; }
qlog() { echo "$(ts) $*" >> $QLOG; echo "$(ts) $*"; }
is_cmd() { ps -o command= -p $1 2>/dev/null | grep -q "$2"; }

is_cmd $WATCH jin_run6_watch.sh || { echo "$(ts) pid $WATCH is not jin_run6_watch.sh"; exit 1; }
is_cmd $QUEUE queue_jin.py || { echo "$(ts) pid $QUEUE is not queue_jin.py"; exit 1; }
echo "$(ts) watching $L43 for epoch 15"
until grep -q '^  ep 15:' $L43; do
  kill -0 $WATCH 2>/dev/null || { echo "$(ts) jin_run6_watch.sh exited before s43 epoch 15"; exit 1; }
  sleep 60
done
low=$(awk '/^  ep 1[1-5]:/ { split($4, a, "="); if (a[2] + 0 < 0.48) n++ } END { print n + 0 }' $L43)
if [ "$low" -gt 0 ]; then
  qlog "juni-pub-p0500-s43 left chance by epoch 15 ($low of epochs 11-15 below val P_E 0.48): keeps running"
  exit 0
fi
qlog "juni-pub-p0500-s43 at chance through epoch 15 (val P_E >= 0.48 in epochs 11-15): pausing it; both 0.05 arms from their 0.10 model (maintainer form 2026-12-02)"
touch $PAUSE43
while pgrep -f '[t]rain_jin_campaign.py.*juni-pub-p0500-s43' > /dev/null; do sleep 20; done
sleep 10
is_cmd $WATCH jin_run6_watch.sh && kill $WATCH
sleep 3
is_cmd $QUEUE queue_jin.py || { qlog "queue_jin.py (pid $QUEUE) gone: the QF95 queue may own the GPU, chain not started"; exit 1; }
if pgrep -f '[t]rain_jin_campaign' > /dev/null; then
  qlog "another JIN trainer is running: chain not started"; exit 1
fi
qlog "jin_run6_watch.sh stopped (s43 left paused, superseded)"

run_chain() {  # arm: trains <arm>-p0500-from-p1000-s42 from <arm>-p1000-s42's best.pt
  local arm=$1 name=$1-p0500-from-p1000-s42
  local init=$C/jin/runs/$arm-p1000-s42/checkpoints/best.pt rdir=$C/jin/runs/$1-p0500-from-p1000-s42
  local log=$C/logs/jin_$name.log t0 rc fails=0
  [ -f $C/queue-marks-jin/$name.done ] && { qlog "$name already done"; return 0; }
  [ -s $init ] || { qlog "FAIL $name: no $init"; return 1; }
  qlog "START $name (100 ep, init $arm-p1000-s42 best.pt; pause: touch $PAUSEC)"
  t0=$(date +%s)
  while :; do
    OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 nice -n 19 $PY $TRAIN --arch jin-srnet --run-dir $rdir \
      --cover-dir $COVERS --stego-dir $C/sets/boss75-10k/$arm/p0500 --split $SPLIT \
      --init-from $init --epochs 100 --seed 42 --pause-file $PAUSEC >> $log 2>&1
    rc=$?
    if [ $rc = 0 ] && [ -f $rdir/results.json ]; then
      date '+%Y-%m-%dT%H:%M:%S' > $C/queue-marks-jin/$name.done
      qlog "DONE $name in $(awk -v s=$(( $(date +%s) - t0 )) 'BEGIN { printf "%.1f", s / 3600 }') h"
      return 0
    fi
    if [ $rc = 3 ]; then
      qlog "PAUSED $name (remove $PAUSEC to continue)"
      while [ -e $PAUSEC ]; do sleep 60; done
      qlog "resume $name"
      continue
    fi
    fails=$((fails + 1))
    qlog "$name: exit $rc (attempt $fails), resuming"
    [ $fails -ge 3 ] && { qlog "FAIL $name"; return 1; }
    sleep 30
  done
}
run_chain juni-pub
run_chain phasm

# hand the GPU to the QF95 queue (it waits for queue_jin.py to exit and honours the same PAUSE)
is_cmd $QUEUE queue_jin.py && kill $QUEUE
sleep 3
rm -f $PAUSE
qlog "queue_jin.py stopped (0.05 chain runs finished); PAUSE removed: the QF95 queue takes the GPU"
