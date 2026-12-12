#!/bin/bash
# M6 stego sets (maintainer form 2026-12-01): arm A (the phone JPEG as is), then arm B (the
# core-written exact-SI cover), each with the training payloads (max, p1000) first, then comfort,
# caution, p0500, p0250 (m6_gen.py). 6 workers, nice 19. Resumable: a code with DONE is skipped.
# Prints "M6 SETS ALL DONE" only when both arms completed (run_m6_q100.sh waits for it), else
# "M6 SETS INCOMPLETE" (until 2026-12-01 it printed ALL DONE after a failed arm too).
#   nohup nice -n 19 bash scripts/run_m6_sets.sh >> $C/logs/m6_sets.log 2>&1 &
set -u
RUN=/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0
PY=/Volumes/EXTDISK/phasm-stego/phasm/eval/.venv/bin/python
ts() { date +%Y-%m-%dT%H:%M:%S; }
failed=0
for arm in A B; do
  echo "$(ts) START arm $arm"
  if nice -n 19 $PY -I $RUN/scripts/m6_gen.py --arm $arm --workers 6; then
    echo "$(ts) DONE arm $arm"
  else
    echo "$(ts) FAILED arm $arm"
    failed=1
  fi
done
if [ $failed = 0 ]; then echo "$(ts) M6 SETS ALL DONE"; else echo "$(ts) M6 SETS INCOMPLETE"; fi
