#!/bin/bash
# M6 QF 100 limitation (maintainer form 2026-12-01): after the M6 sets, the release on the 109
# exact-IJG-QF100 photos of the secondary set (arm A, comfort and max; m6_gen.py), then the reverse
# JPEG compatibility attack (m6_rjca.py -> results/m6_rjca.json). 4 workers, nice 19.
#   nohup nice -n 19 bash scripts/run_m6_q100.sh >> $C/logs/m6_q100.log 2>&1 &
set -u
C=/Volumes/EXTDISK/tmp/phasm-marketing/campaign
RUN=/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0
PY=/Volumes/EXTDISK/phasm-stego/phasm/eval/.venv/bin/python
ts() { date +%Y-%m-%dT%H:%M:%S; }
until grep -q "M6 SETS ALL DONE" $C/logs/m6_sets.log 2>/dev/null; do sleep 300; done
echo "$(ts) START QF100 sets"
nice -n 19 $PY -I $RUN/scripts/m6_gen.py --arm A --photos /Volumes/EXTDISK/phasm-stego/phasm/eval/data/wikimedia-8mp \
  --list $C/m6/q100/list.txt --codes comfort max --out $C/sets/m6q100 --workers 4 || { echo "$(ts) FAILED sets"; exit 1; }
nice -n 19 $PY -I $RUN/scripts/m6_rjca.py || { echo "$(ts) FAILED attack"; exit 1; }
echo "$(ts) M6 QF100 DONE"
