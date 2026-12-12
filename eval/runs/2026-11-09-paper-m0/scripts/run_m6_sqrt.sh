#!/bin/bash
# M6 square-root-law check: after the M6 QF 100 run, the crop sets (m6_sqrt_gen.py), their DCTR+GFR
# features at QF 92 (rich_jpeg_features.py --qf 92; workers from $C/m6sqrt-workers at each set, default
# 2: a 2048 crop takes about 85 s of CPU and 4.8 GB per worker), then per crop size one detector
# (detect.py, Kodovsky ensemble on DCTR+GFR, cover vs s3 / s6 / c05; d_sub searched on s3, the
# reference arm, and reused: the rule since 2026-12-01). Results results/m6sqrt_<size>.json.
# Resumable: sets by DONE, features per image, a detector is skipped when its result exists.
#   nohup nice -n 19 bash scripts/run_m6_sqrt.sh >> $C/logs/m6_sqrt.log 2>&1 &
set -u
C=/Volumes/EXTDISK/tmp/phasm-marketing/campaign
RUN=/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0
PY=/Volumes/EXTDISK/phasm-stego/phasm/eval/.venv/bin/python
S=$C/sets/m6sqrt
F=$C/feat/m6sqrt
export PHASM_TMP=/Volumes/EXTDISK/tmp/phasm
ts() { date +%Y-%m-%dT%H:%M:%S; }
until grep -q "M6 QF100 DONE" $C/logs/m6_q100.log 2>/dev/null; do sleep 300; done
echo "$(ts) START sqrt sets"
nice -n 19 $PY -I $RUN/scripts/m6_sqrt_gen.py --workers 4 || { echo "$(ts) FAILED sets"; exit 1; }
for size in 256 512 1024 2048; do
  for set in cover s3 s6 c05; do
    echo "$(ts) features $size/$set"
    W=$(cat $C/m6sqrt-workers 2>/dev/null || echo 2)
    OMP_NUM_THREADS=1 nice -n 19 $PY -I $RUN/scripts/rich_jpeg_features.py dctrgfr $S/$size/$set $F/$size/$set \
      --qf 92 --workers $W || { echo "$(ts) FAILED features $size/$set"; exit 1; }
  done
done
for size in 256 512 1024 2048; do
  out=$RUN/results/m6sqrt_$size.json
  [ -s $out ] && continue
  echo "$(ts) detector $size"
  OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 VECLIB_MAXIMUM_THREADS=6 nice -n 19 $PY -I $RUN/scripts/detect.py \
    --out $out --scores $RUN/scores/m6sqrt_$size --cover $F/$size/cover --models ens \
    --arm s3=$F/$size/s3 --arm s6=$F/$size/s6 --arm c05=$F/$size/c05 > $C/logs/m6sqrt_det_$size.log 2>&1 \
    || { echo "$(ts) FAILED detector $size"; exit 1; }
done
echo "$(ts) M6 SQRT DONE"
