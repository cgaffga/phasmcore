#!/bin/bash
# Waiter (2026-12-10): re-runs the JIN statistics (../../2026-11-27-paper-jin/scripts/jin_stats.py ->
# its results/jin_stats.json, runs.m4-sh0v1-p1000-{s1000,b64}-s42; claims VI-M4-16 / -17) each time a
# JIN count run of run_jin_m4_count.sh finishes (results.json + test_logits.json present), and exits
# once both are in the file, or once the driver logged "JIN M4 COUNT DONE" (a failed run stays listed
# under "pending" in the JSON). Polls every 60 s; light (JSON reads, 1,000 bootstrap draws), nice 19.
#   nohup bash wait_jin_count_stats.sh >> $C/logs/wait_jin_count_stats.log 2>&1 &
set -u
C=/Volumes/EXTDISK/tmp/phasm-marketing/campaign
E=/Volumes/EXTDISK/phasm-stego/phasm/eval
PY=$E/.venv/bin/python
STATS=$E/runs/2026-11-27-paper-jin/scripts/jin_stats.py
OUT=$E/runs/2026-11-27-paper-jin/results/jin_stats.json
RUNS="m4-sh0v1-p1000-s1000-s42 m4-sh0v1-p1000-b64-s42"
ts() { date '+%Y-%m-%dT%H:%M:%S'; }
seen=""
echo "$(ts) waiter start (pid $$): $RUNS"
while true; do
  new=0; all=1
  for r in $RUNS; do
    if [ -f $C/jin/runs/$r/results.json ] && [ -f $C/jin/runs/$r/test_logits.json ]; then
      case " $seen " in *" $r "*) ;; *) seen="$seen $r"; new=1 ;; esac
    else
      all=0
    fi
  done
  driver_done=0
  grep -q "JIN M4 COUNT DONE" $C/logs/jin_m4_count.log 2>/dev/null && driver_done=1
  if [ $new = 1 ]; then
    sleep 30  # let the trainer finish its last writes
    echo "$(ts) run(s) finished:$seen -> jin_stats.py"
    nice -n 19 $PY -I $STATS --out $OUT | tail -8
    echo "$(ts) wrote $OUT"
  fi
  if [ $all = 1 ]; then echo "$(ts) both count runs in $OUT; WAITER DONE"; exit 0; fi
  if [ $driver_done = 1 ] && [ $new = 0 ]; then
    nice -n 19 $PY -I $STATS --out $OUT | tail -8
    echo "$(ts) driver finished but a count run has no results; stats written with it pending; WAITER DONE"
    exit 0
  fi
  sleep 60
done
