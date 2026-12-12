#!/bin/bash
# GPU lane, the tail of the last data block (maintainer form 2026-12-08), after the second SRNet
# queue run (M4 count SRNet, M3 seeds; campaign/gpu_after_m5.sh -> campaign/gpu_after_q2.sh):
#   M4 MLP, the May hand-crafted-feature attacker (detect.py --models mlp, MLP_DEVICE=mps) on the 4e-gray
#   features of the M4 sets, the same names and folds as the trained count tests of RESULTS.md §10:
#   ref1 (one shadow vs two) at every shadow size first, then ref0 with sh1 (none vs one).
# Resumable: a test is skipped when its JSON exists.
#   bash scripts/run_gpu_tail.sh   (started by campaign/gpu_after_q2.sh)
set -u
C=/Volumes/EXTDISK/tmp/phasm-marketing/campaign
RUN=/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0
PY=/Volumes/EXTDISK/phasm-stego/phasm/eval/.venv/bin/python
F10=$C/feat/boss75-10k/4e
FM4=$C/feat/boss75-10k-m4/4e
L=$C/feat/boss75-10k-m4/lists
ts() { date +%Y-%m-%dT%H:%M:%S; }
export MLP_DEVICE=mps OMP_NUM_THREADS=4 PYTORCH_ENABLE_MPS_FALLBACK=1

mlp() {  # mlp <name> <cover dir> <names file> <arm=dir>
  local out=$RUN/results/$1.json
  [ -s $out ] && return 0
  echo "$(ts) START $1"
  nice -n 19 $PY -I $RUN/scripts/detect.py --out $out --scores $RUN/scores/$1 --cover $2 --models mlp \
    --names $3 --arm $4 >> $C/logs/gpu_tail_$1.log 2>&1 && echo "$(ts) DONE $1" || echo "$(ts) FAILED $1"
}

echo "$(ts) START GPU tail"
for code in p1000-s1000 p1000-s0500 p1000-s0250 p1000-b64; do
  mlp m4_4emlp_${code}_ref1 $FM4/sh1/$code $L/m4_${code}_sh1-sh2.txt sh2=$FM4/sh2/$code
done
for code in p1000-s1000 p1000-s0500 p1000-s0250 p1000-b64; do
  all=$L/m4_${code}_sh0-sh1-sh2-sh3.txt
  [ -f $all ] || all=$L/m4_${code}_sh0-sh1-sh2.txt
  mlp m4_4emlp_${code}_ref0 $F10/phasm/p1000 $all sh1=$FM4/sh1/$code
done

# Fix-ups (2026-12-09, from the write-up of the last data block):
# 1. M5 CNN: the JIN 0.05 rows of results/m5_cnn.json scored the plain p0500 runs (the J-UNIWARD one
#    never left chance); drop them and score the paper's *-p0500-from-p1000-s42 models instead
#    (m5_cnn_score.py resumes: it scores only the keys missing from the JSON).
# 2. Logits for TPR: rescore_logits.py on every finished SRNet run without test_logits.json (the M7
#    arms, the M4 count runs, the M3 seeds), then the M7 SRNet statistics again (they use the logits).
SR=/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-15-paper-srnet
echo "$(ts) START m5_cnn jin p0500 fix"
cp $RUN/results/m5_cnn.json $C/logs/m5_cnn_before_jin_fix.json
$PY -I -c "import json,sys; p=sys.argv[1]; d=json.load(open(p)); bad=[k for k in d if k.startswith('jin/') and '-p0500-s42/' in k]; [d.pop(k) for k in bad]; open(p,'w').write(json.dumps(d, indent=1)+'\n'); print('dropped', bad)" $RUN/results/m5_cnn.json >> $C/logs/gpu_tail_m5_cnn_fix.log 2>&1
nice -n 19 $PY -I $RUN/scripts/m5_cnn_score.py >> $C/logs/gpu_tail_m5_cnn_fix.log 2>&1 && echo "$(ts) DONE m5_cnn fix" || echo "$(ts) FAILED m5_cnn fix"
echo "$(ts) START rescore_logits"
(cd $SR && nice -n 19 $PY -I scripts/rescore_logits.py >> $C/logs/gpu_tail_rescore.log 2>&1) && echo "$(ts) DONE rescore_logits" || echo "$(ts) FAILED rescore_logits"
(cd $SR && nice -n 19 $PY -I scripts/m7_srnet_stats.py >> $C/logs/gpu_tail_m7_srnet_stats.log 2>&1) && echo "$(ts) DONE m7_srnet_stats" || echo "$(ts) FAILED m7_srnet_stats"
echo "$(ts) GPU TAIL DONE"
