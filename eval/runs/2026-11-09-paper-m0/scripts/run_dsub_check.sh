#!/bin/bash
# d_sub sensitivity check (RESULTS.md §12.4, maintainer form 2026-11-30 "run it now").
# The FLD ensemble (detect.py --models ens) searches d_sub once per arm; the searches landed
# between 400 and 2200, and the detector-to-detector moves of ~0.01 AUC in §8.4 / §12.4 come with
# differing d_sub. Here every arm of a comparison gets the same d_sub (detect.py --ens-dsub):
# 1000 and 2000, GFR and DCTR+GFR, payload 0.20, at QF75 (the §8.3 / §8.4 sets, the same 9,992
# names as dctrgfr10k_sim_p2000) and QF95 (M5 / M5b, the 10,000 names of qf95cl_p2000).
# Arms: phasm (reference), juni-pub, juni-same, juni-dmatch. Features, folds, seeds as before.
# Order: DCTR+GFR at both QFs first, then GFR. One job at a time, 6 threads, nice 19.
# Resumable: a job is skipped when its mark exists. Results results/dsub_q<qf>_<fs>_p2000_d<N>.json,
# scores scores/dsub_* (not in git). Log: $C/logs/dsub_check.log, per job $C/logs/dsub_<job>.log.
set -u
C=/Volumes/EXTDISK/tmp/phasm-marketing/campaign
RUN=/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0
PY=/Volumes/EXTDISK/phasm-stego/phasm/eval/.venv/bin/python
MARK=$C/queue-marks-dsub
mkdir -p $MARK $C/logs
export PHASM_TMP=/Volumes/EXTDISK/tmp/phasm OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 VECLIB_MAXIMUM_THREADS=6

ts() { date +%Y-%m-%dT%H:%M:%S; }

job() {  # job <qf 75|95> <fs dctrgfr|gfr> <dsub>
  local qf=$1 fs=$2 n=$3
  local name=dsub_q${qf}_${fs}_p2000_d${n}
  [ -f "$MARK/$name.done" ] && return
  local F names cols=()
  if [ "$qf" = 75 ]; then F=$C/feat/boss75-10k; names=$F/lists/dsub_p2000.txt
  else F=$C/feat/boss95-10k; names=$F/lists/qf95cl_p2000.txt; fi
  [ "$fs" = gfr ] && cols=(--cols 8000:25000)
  echo "$(ts) START $name"
  local t0=$(date +%s)
  if nice -n 19 $PY -I $RUN/scripts/detect.py --out $RUN/results/$name.json --scores $RUN/scores/$name \
      --cover $F/rich/cover --models ens --names $names --ens-dsub $n ${cols[@]+"${cols[@]}"} \
      --arm phasm=$F/rich/phasm/p2000 --arm juni-pub=$F/rich/juni-pub/p2000 \
      --arm juni-same=$F/rich/juni-same/p2000 --arm juni-dmatch=$F/rich/juni-dmatch/p2000 \
      > $C/logs/$name.log 2>&1; then
    local m=$(( ($(date +%s) - t0) / 60 ))
    echo "$(date) $m min" > "$MARK/$name.done"; echo "$(ts) DONE $name in $m min"
  else
    echo "$(ts) FAILED $name"
  fi
}

for fs in dctrgfr gfr; do
  for qf in 75 95; do
    for n in 1000 2000; do
      job $qf $fs $n
    done
  done
done
echo "$(ts) DSUB CHECK ALL DONE"
