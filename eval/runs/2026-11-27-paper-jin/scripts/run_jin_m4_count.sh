#!/bin/bash
# JIN-SRNet on the shadow count (maintainer form 2026-12-10, "run them now", after the expert review
# of the paper's claims sheet: the count numbers came from weaker detectors than the outsider ones).
# Test "none vs one shadow" (M4 ref0: sh0 = the release at 0.10 primary-only, sh1 = primary + one
# shadow) at the largest shadow the apps allow (0.10, p1000-s1000) and at 64 B (p1000-b64).
# As the SRNet count runs (m4-sh1v2-*): start from the detector already trained on the release at
# 0.10 (jin/runs/phasm-p1000-s42 best.pt), 30 epochs, otherwise the JIN recipe of queue_jin.py
# (OneCycle 1e-3, peak at epoch 3, batch 16, seed 42, the SRNet split). One run at a time, nice 19.
#   nohup nice -n 19 bash run_jin_m4_count.sh >> $C/logs/jin_m4_count.log 2>&1 &
set -u
C=/Volumes/EXTDISK/tmp/phasm-marketing/campaign
E=/Volumes/EXTDISK/phasm-stego/phasm/eval
PY=$E/.venv/bin/python
TRAIN=$E/runs/2026-11-27-paper-jin/scripts/train_jin_campaign.py
SPLIT=$E/runs/2026-11-15-paper-srnet/split/boss10k_srnet_split.json
INIT=$C/jin/runs/phasm-p1000-s42/checkpoints/best.pt
ts() { date '+%Y-%m-%dT%H:%M:%S'; }
for code in p1000-s1000 p1000-b64; do
  name=m4-sh0v1-$code-s42
  if [ -f $C/jin/runs/$name/results.json ]; then echo "$(ts) skip $name (done)"; continue; fi
  echo "$(ts) START $name"
  nice -n 19 $PY -I $TRAIN --arch jin-srnet --run-dir $C/jin/runs/$name \
    --cover-dir $C/sets/boss75-10k/phasm/p1000 --stego-dir $C/sets/boss75-10k-m4/sh1/$code \
    --split $SPLIT --init-from $INIT --epochs 30 --seed 42 --pause-file $C/jin/PAUSE-m4 \
    >> $C/logs/jin_$name.log 2>&1 && echo "$(ts) DONE $name" || echo "$(ts) FAILED $name"
done
echo "$(ts) JIN M4 COUNT DONE"
