#!/bin/bash
# Paper campaign M5 remainder (other covers and mismatch; maintainer form 2026-12-08), CPU lane.
# Starts when the M7 CPU lane has finished (run_m7_cpu.sh prints "M7 CPU DONE"): one heavy CPU job at
# a time. Covers: the paper's ALASKA-2 slice, data/alaska2/jpeg_qf75 (484 covers, gray, QF75; the
# Kaggle "Cover" originals at mixed QF re-encoded once, eval/prep/prepare_alaska_qf75.py). Steps:
#   1. frame-exact sets at 0.20 / 0.10 / 0.05: the release (P1) and J-UNIWARD, published code
#      (juni-pub, simulated at the release's m per image), sets/alaska75/<arm>/<code>;
#   2. DCTR+GFR features (cover + 6 sets), feat/alaska75/rich;
#   3. matched detector on ALASKA (detect.py, ens, 5 folds x 3 seeds): results/dctrgfr_alaska75_<code>.json;
#   4. cross-source both directions (cross_detect.py): trained on all BOSSbase QF75 10k pairs, applied
#      to ALASKA (results/xsrc_boss2alaska_<code>.json), and trained on all ALASKA pairs, applied to the
#      BOSSbase 10k (results/xsrc_alaska2boss_<code>.json).
# The CNN part (BOSSbase-trained SRNet / JIN applied to ALASKA, and QF75 -> QF95) is GPU work after
# the M7 SRNet queue (m5_cnn_score.py).
# Resumable: sets by DONE, features per image, a result is skipped when its JSON exists.
#   nohup nice -n 19 bash scripts/run_m5.sh >> $C/logs/m5.log 2>&1 &
set -u
C=/Volumes/EXTDISK/tmp/phasm-marketing/campaign
RUN=/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0
PY=/Volumes/EXTDISK/phasm-stego/phasm/eval/.venv/bin/python
SC=$RUN/scripts
FS=$C/tools/frame_size/target/release/frame_size
P1=$C/p1/target/release/phasm
COV=/Volumes/EXTDISK/phasm-stego/phasm/eval/data/alaska2/jpeg_qf75
S=$C/sets/alaska75
F=$C/feat/alaska75/rich
FB=$C/feat/boss75-10k/rich
W=${W:-6}
export PHASM_TMP=/Volumes/EXTDISK/tmp/phasm
ts() { date +%Y-%m-%dT%H:%M:%S; }
fail() { echo "$(ts) FAILED $*"; exit 1; }
CODES="p2000 p1000 p0500"

until grep -q "M7 CPU DONE" $C/logs/m7_cpu.log 2>/dev/null; do sleep 300; done
echo "$(ts) START M5 (CPU)"

if [ ! -f $S/phasm/DONE ]; then
  OMP_NUM_THREADS=2 nice -n 19 $PY -I $SC/gen_exact.py --bin $P1 --frame-size $FS --covers $COV --out $S/phasm \
    --workers $W --payloads 0.20 0.10 0.05 || fail "sets phasm"
  date > $S/phasm/DONE
fi
if [ ! -f $S/juni-pub/DONE ]; then
  nice -n 19 $PY -I $SC/gen_sim_exact.py --arm juni-pub --covers $COV --phasm-set $S/phasm --out $S/juni-pub \
    --codes $CODES --workers $W || fail "sets juni-pub"
  date > $S/juni-pub/DONE
fi

OMP_NUM_THREADS=1 nice -n 19 $PY -I $SC/rich_jpeg_features.py dctrgfr $COV $F/cover --workers $W || fail "features cover"
for arm in phasm juni-pub; do
  for code in $CODES; do
    OMP_NUM_THREADS=1 nice -n 19 $PY -I $SC/rich_jpeg_features.py dctrgfr $S/$arm/$code $F/$arm/$code --workers $W \
      || fail "features $arm $code"
  done
done
echo "$(ts) features done"

for code in $CODES; do
  out=$RUN/results/dctrgfr_alaska75_$code.json
  [ -s $out ] && continue
  echo "$(ts) matched $code"
  OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 VECLIB_MAXIMUM_THREADS=6 nice -n 19 $PY -I $SC/detect.py --out $out \
    --scores $RUN/scores/dctrgfr_alaska75_$code --cover $F/cover --models ens \
    --arm phasm=$F/phasm/$code --arm juni-pub=$F/juni-pub/$code || fail "matched $code"
done

for code in $CODES; do
  for dir in boss2alaska alaska2boss; do
    out=$RUN/results/xsrc_${dir}_$code.json
    [ -s $out ] && continue
    if [ $dir = boss2alaska ]; then sc=$FB; tc=$F; else sc=$F; tc=$FB; fi
    echo "$(ts) cross $dir $code"
    OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 VECLIB_MAXIMUM_THREADS=6 nice -n 19 $PY -I $SC/cross_detect.py --out $out \
      --src-cover $sc/cover --tgt-cover $tc/cover \
      --arm phasm=$sc/phasm/$code:$tc/phasm/$code --arm juni-pub=$sc/juni-pub/$code:$tc/juni-pub/$code \
      || fail "cross $dir $code"
  done
done
echo "$(ts) M5 CPU DONE"
