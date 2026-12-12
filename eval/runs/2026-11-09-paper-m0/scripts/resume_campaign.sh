#!/bin/bash
# Resume the paper campaign after a pause (HANDOFF-2026-11-21.md). Start order matters:
#  1. gen_sets_m2.sh before queue_m2: queue_m2 drops the extraction job of every set that is
#     missing while no generator runs ("SKIP ...: inputs will not come"), for the life of the queue.
#  2. queue_m4 before queue_m2: queue_m2 reads a missing queue_m4 as "M4 finished" and would start
#     its detectors next to M4's (twice the detector load the memory limits allow).
#  3. SRNet is independent (GPU, one run at a time): remove the PAUSE file, start its queue.
# Every queue skips finished jobs (marks) and resumes partial work: the SRNet trainer at the epoch
# after last.pt, feature extraction per image; a partial stego set is redone from scratch.
#
# Usage (EXTDISK mounted):  bash resume_campaign.sh [srnet] [cpu]
#   no argument = both; srnet = the SRNet queue only; cpu = gen_sets_m2 + queue_m4 + queue_m2.
# All jobs at nice 19 (campaign rule). Starting a part that already runs is a no-op.
set -u
C=/Volumes/EXTDISK/tmp/phasm-marketing/campaign
PY=/Volumes/EXTDISK/phasm-stego/phasm/eval/.venv/bin/python
M0=/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0/scripts
SR=/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-15-paper-srnet/scripts
ts() { date +%Y-%m-%dT%H:%M:%S; }
up() { pgrep -f "$1" > /dev/null; }
[ -d "$C/logs" ] && [ -x "$PY" ] || { echo "EXTDISK not mounted (no $C/logs or $PY)"; exit 1; }
parts=${*:-srnet cpu}

for part in $parts; do
  case $part in
  srnet)
    if up 'queue_srnet\.py'; then echo "SRNet queue already running"; else
      rm -f "$C/srnet/PAUSE"
      (cd "$SR" && nohup nice -n 19 "$PY" queue_srnet.py >> "$C/logs/queue_srnet.out" 2>&1 &)
      echo "$(ts) SRNet queue started"
    fi ;;
  cpu)
    if up 'bash gen_sets_m2\.sh' || grep -q "GEN M2 ALL DONE" "$C/logs/gen_m2.log"; then
      echo "gen_sets_m2: running or all done"
    else
      echo "$(ts) resumed by resume_campaign.sh" >> "$C/logs/gen_m2.log"
      (cd "$M0" && nohup nice -n 19 bash gen_sets_m2.sh >> "$C/logs/gen_m2.log" 2>&1 &)
      echo "$(ts) gen_sets_m2.sh started"
    fi
    if up 'queue_m4\.py$' || grep -q "QUEUE M4 FINISHED" "$C/logs/queue_m4.log"; then
      echo "queue_m4: running or finished"
    else
      (cd "$M0" && nohup nice -n 19 "$PY" queue_m4.py >> "$C/logs/queue_m4.out" 2>&1 &)
      echo "$(ts) queue_m4 started"
    fi
    sleep 15
    if ! { up 'queue_m4\.py$' || grep -q "QUEUE M4 FINISHED" "$C/logs/queue_m4.log"; }; then
      echo "queue_m4 is not up: NOT starting queue_m2 (see $C/logs/queue_m4.out)"; exit 1
    fi
    if ! { up 'bash gen_sets_m2\.sh' || grep -q "GEN M2 ALL DONE" "$C/logs/gen_m2.log"; }; then
      echo "gen_sets_m2.sh is not up: NOT starting queue_m2 (see $C/logs/gen_m2.log)"; exit 1
    fi
    if up 'queue_m2\.py$'; then echo "queue_m2 already running"; else
      (cd "$M0" && nohup nice -n 19 "$PY" queue_m2.py >> "$C/logs/queue_m2.out" 2>&1 &)
      echo "$(ts) queue_m2 started"
    fi ;;
  *) echo "unknown part '$part' (srnet | cpu)"; exit 2 ;;
  esac
done

sleep 45
echo "--- check"
for p in 'queue_srnet\.py' train_srnet_campaign 'bash gen_sets_m2\.sh' gen_exact.py 'queue_m4\.py$' 'queue_m2\.py$' rich_jpeg_features detect.py; do
  printf "%-24s %s\n" "$p" "$(pgrep -f "$p" | tr '\n' ' ')"
done
tail -2 "$C/logs/queue_srnet.log"
r=$(ls -t "$C"/logs/srnet_*.log | head -1); echo "$(basename "$r"): $(grep -E 'resumed|ep [0-9]+:' "$r" | tail -1)"
tail -2 "$C/logs/gen_m2.log"; tail -3 "$C/logs/queue_m4.log"; tail -2 "$C/logs/queue_m2.log"
