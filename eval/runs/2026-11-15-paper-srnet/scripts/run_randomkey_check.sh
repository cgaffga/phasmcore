#!/bin/bash
# Random-key SRNet check (maintainer decision 2026-12-10): one SRNet on the random-key release set at
# 0.20 (gen_randomkey_set.sh), with exactly the recipe of the fixed-key run phasm-p2000-s42 (its
# config.json: init phasm-p3000-s42 best.pt, 30 epochs, seed 42, batch 8, lr 2e-4 -> 1e-4 effective,
# weight decay 1e-5, 4 loader workers, the SRNet split; environment as queue_srnet.py), then logits,
# the cross scores and the statistics (results/srnet_randomkey_check.json).
# Waits for the checked set ($S/CHECKED) and for the GPU: training starts only once
# logs/jin_m4_count.log says "JIN M4 COUNT DONE" (checked every 60 s). Everything at nice 19.
# Honours the campaign SRNet pause file (campaign/srnet/PAUSE): the trainer stops after the epoch
# (exit 3) and this script resumes once the file is gone. Resumable: re-running it continues the run.
#   nohup bash run_randomkey_check.sh >> $C/logs/randomkey_check.log 2>&1 &
set -u
C=/Volumes/EXTDISK/tmp/phasm-marketing/campaign
E=/Volumes/EXTDISK/phasm-stego/phasm/eval
PY=$E/.venv/bin/python
SR=$E/runs/2026-11-15-paper-srnet/scripts
S=$C/sets/boss75-10k/phasm-rk
NAME=phasm-rk-p2000-s42
RUN=$C/srnet/runs/$NAME
ts() { date '+%Y-%m-%dT%H:%M:%S'; }

echo "$(ts) wait for the checked set ($S/CHECKED)"
until [ -f $S/CHECKED ]; do
  if ! pgrep -f "bash gen_randomkey_set.sh" > /dev/null; then
    sleep 5
    [ -f $S/CHECKED ] && break
    echo "$(ts) STOP: the set is not checked and its generator is not running (logs/gen_phasm_rk.log)"; exit 1
  fi
  sleep 60
done
echo "$(ts) set checked; wait for the JIN chain (JIN M4 COUNT DONE)"
until grep -q "JIN M4 COUNT DONE" $C/logs/jin_m4_count.log; do sleep 60; done
echo "$(ts) JIN chain done"

fails=0
until [ -f $RUN/results.json ]; do
  while [ -f $C/srnet/PAUSE ]; do sleep 60; done
  echo "$(ts) START $NAME (30 ep, init phasm-p3000-s42)"
  OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 nice -n 19 $PY $SR/train_srnet_campaign.py --run-dir $RUN \
    --cover-dir $E/data/bossbase/jpeg_qf75 --stego-dir $S/p2000 \
    --split $E/runs/2026-11-15-paper-srnet/split/boss10k_srnet_split.json \
    --init-from $C/srnet/runs/phasm-p3000-s42/checkpoints/best.pt --epochs 30 --seed 42 \
    --pause-file $C/srnet/PAUSE >> $C/logs/srnet_$NAME.log 2>&1
  rc=$?
  if [ $rc -eq 3 ]; then echo "$(ts) PAUSED (campaign/srnet/PAUSE)"; continue; fi
  if [ $rc -ne 0 ] || [ ! -f $RUN/results.json ]; then
    fails=$((fails + 1)); echo "$(ts) $NAME exit $rc (failure $fails)"
    [ $fails -ge 3 ] && { echo "$(ts) FAIL $NAME"; exit 1; }
    sleep 30
  fi
done
echo "$(ts) DONE $NAME"

[ -f $RUN/test_logits.json ] || nice -n 19 $PY $SR/rescore_logits.py $NAME || { echo "$(ts) rescore FAILED"; exit 1; }
[ -f $RUN/cross_logits.json ] || nice -n 19 $PY $SR/randomkey_cross.py || { echo "$(ts) cross FAILED"; exit 1; }
nice -n 19 $PY $SR/randomkey_stats.py > $C/logs/randomkey_stats.out 2>&1 || { echo "$(ts) stats FAILED"; exit 1; }
cat $C/logs/randomkey_stats.out
echo "$(ts) RANDOMKEY CHECK DONE"
