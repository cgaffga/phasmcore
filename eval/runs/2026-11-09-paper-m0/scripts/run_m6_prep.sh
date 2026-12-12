#!/bin/bash
# M6 CPU prep (maintainer form 2026-12-01): as soon as an arm's training payloads (max, p1000) are
# complete (sets/m6/<arm>/<code>/DONE), cut its training tiles (m6_tiles.py); after arm A, write
# the folds (m6_folds.py; both arms share the tile names). nice 19. queue_m6_jin.py waits for
# tiles/<arm>/DONE and splits/f<k>.json.
#   nohup nice -n 19 bash scripts/run_m6_prep.sh >> $C/logs/m6_prep.log 2>&1 &
set -u
C=/Volumes/EXTDISK/tmp/phasm-marketing/campaign
RUN=/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0
PY=/Volumes/EXTDISK/phasm-stego/phasm/eval/.venv/bin/python
ts() { date +%Y-%m-%dT%H:%M:%S; }
for arm in A B; do
  until [ -f $C/sets/m6/$arm/max/DONE ] && [ -f $C/sets/m6/$arm/p1000/DONE ]; do sleep 300; done
  echo "$(ts) tiles arm $arm"
  nice -n 19 $PY -I $RUN/scripts/m6_tiles.py --arm $arm || { echo "$(ts) FAILED tiles arm $arm"; exit 1; }
  if [ $arm = A ]; then
    nice -n 19 $PY -I $RUN/scripts/m6_folds.py || { echo "$(ts) FAILED folds"; exit 1; }
  fi
done
echo "$(ts) M6 PREP DONE"
