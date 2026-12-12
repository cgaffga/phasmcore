#!/bin/bash
# JIN-SRNet QF75 run 6 (juni-pub-p0500-s42) sat at chance from epoch 2 (loss 0.693, val P_E 0.5000).
# Maintainer form 2026-12-02: wait until epoch 30; if still at chance, restart the same protocol
# (JIN init, 100 epochs, same split and sets) with seed 43.
# Rule: restart when every val_pe of epochs 25-30 is >= 0.48 (the release's 0.05 run was at 0.45 by
# epoch 15).
# Restart: touch campaign/jin/PAUSE (the trainer stops after the epoch with exit 3; queue_jin.py
# sleeps while PAUSE exists, so queue_jin_qf95.py, waiting for queue_jin.py to exit, keeps waiting),
# run seed 43 here (pause it with campaign/jin/PAUSE-s43), then stop queue_jin.py (pid 68707, by pid)
# and remove PAUSE so the QF95 queue takes the GPU. s42 stays paused at its last epoch (superseded).
#   nohup nice -n 19 bash jin_run6_watch.sh >> campaign/logs/jin_run6_watch.log 2>&1 &
set -u
C=/Volumes/EXTDISK/tmp/phasm-marketing/campaign
E=/Volumes/EXTDISK/phasm-stego/phasm/eval
PY=$E/.venv/bin/python
TRAIN=$E/runs/2026-11-27-paper-jin/scripts/train_jin_campaign.py
L42=$C/logs/jin_juni-pub-p0500-s42.log
L43=$C/logs/jin_juni-pub-p0500-s43.log
R43=$C/jin/runs/juni-pub-p0500-s43
QLOG=$C/logs/queue_jin.log
PAUSE=$C/jin/PAUSE
PAUSE43=$C/jin/PAUSE-s43
TRAINER=9095
QUEUE=68707
ts() { date '+%m-%d %H:%M:%S'; }
qlog() { echo "$(ts) $*" >> $QLOG; echo "$(ts) $*"; }
is_cmd() { ps -o command= -p $1 2>/dev/null | grep -q "$2"; }

is_cmd $TRAINER train_jin_campaign.py || { echo "$(ts) pid $TRAINER is not the trainer"; exit 1; }
is_cmd $QUEUE queue_jin.py || { echo "$(ts) pid $QUEUE is not queue_jin.py"; exit 1; }
echo "$(ts) watching $L42 for epoch 30"
until grep -q '^  ep 30:' $L42; do
  kill -0 $TRAINER 2>/dev/null || { echo "$(ts) trainer exited before epoch 30"; exit 1; }
  sleep 60
done
low=$(awk '/^  ep (2[5-9]|30):/ { split($4, a, "="); if (a[2] + 0 < 0.48) n++ } END { print n + 0 }' $L42)
if [ "$low" -gt 0 ]; then
  qlog "juni-pub-p0500-s42 left chance by epoch 30 ($low of epochs 25-30 below val P_E 0.48): keeps running"
  exit 0
fi
qlog "juni-pub-p0500-s42 at chance through epoch 30 (val P_E >= 0.48 in epochs 25-30): pausing it, restart with seed 43 (maintainer form 2026-12-02)"
touch $PAUSE
while kill -0 $TRAINER 2>/dev/null; do sleep 20; done
sleep 5
is_cmd $QUEUE queue_jin.py || { qlog "queue_jin.py (pid $QUEUE) gone: the QF95 queue may own the GPU, s43 not started"; exit 1; }
if pgrep -f '[t]rain_jin_campaign' > /dev/null; then
  qlog "another JIN trainer is running: s43 not started"; exit 1
fi

qlog "START juni-pub-p0500-s43 (100 ep, init JIN; seed 43 after the s42 collapse; pause: touch $PAUSE43)"
t0=$(date +%s)
fails=0
ok=0
while :; do
  OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 nice -n 19 $PY $TRAIN --arch jin-srnet --run-dir $R43 \
    --cover-dir $E/data/bossbase/jpeg_qf75 --stego-dir $C/sets/boss75-10k/juni-pub/p0500 \
    --split $E/runs/2026-11-15-paper-srnet/split/boss10k_srnet_split.json \
    --epochs 100 --seed 43 --pause-file $PAUSE43 >> $L43 2>&1
  rc=$?
  if [ $rc = 0 ] && [ -f $R43/results.json ]; then ok=1; break; fi
  if [ $rc = 3 ]; then
    qlog "PAUSED juni-pub-p0500-s43 (remove $PAUSE43 to continue)"
    while [ -e $PAUSE43 ]; do sleep 60; done
    qlog "resume juni-pub-p0500-s43"
    continue
  fi
  fails=$((fails + 1))
  qlog "juni-pub-p0500-s43: exit $rc (attempt $fails), resuming"
  [ $fails -ge 3 ] && break
  sleep 30
done
if [ $ok = 1 ]; then
  date '+%Y-%m-%dT%H:%M:%S' > $C/queue-marks-jin/juni-pub-p0500-s43.done
  qlog "DONE juni-pub-p0500-s43 in $(awk -v s=$(( $(date +%s) - t0 )) 'BEGIN { printf "%.1f", s / 3600 }') h"
else
  qlog "FAIL juni-pub-p0500-s43"
fi

# hand the GPU to the QF95 queue (it waits for queue_jin.py to exit and honours the same PAUSE)
is_cmd $QUEUE queue_jin.py && kill $QUEUE
sleep 3
rm -f $PAUSE
qlog "queue_jin.py stopped (s42 superseded by s43, left paused); PAUSE removed: the QF95 queue takes the GPU"
