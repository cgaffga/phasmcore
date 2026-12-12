#!/bin/bash
# M4, the informed white-box coercer, full run (maintainer forms 2026-12-08: bounded attack, designed and
# built alongside; design M4-WHITEBOX-DESIGN.md, tool knobs/knobs-m4-coercer.patch -> campaign/abl4,
# examples/coercer_view). Every image of every M4 set, with the cover oracle columns; then the
# analysis (AUCs, campaign_stats.auc_boot CIs) and the fusion with the trained M4 detectors.
# Called by run_cpu_tail.sh. Output in campaign/m4_whitebox/full, copied to results/m4_whitebox_*.
set -u
C=/Volumes/EXTDISK/tmp/phasm-marketing/campaign
RUN=/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0
PY=/Volumes/EXTDISK/phasm-stego/phasm/eval/.venv/bin/python
O=$C/m4_whitebox/full
mkdir -p $O
nice -n 19 $PY -I $RUN/scripts/run_m4_whitebox.py --out $O --workers 3 --oracle --chunk 100 || exit 1
nice -n 19 $PY -I $RUN/scripts/fuse_trained.py $O || exit 1
cp $O/auc.json $RUN/results/m4_whitebox_auc.json
cp $O/summary.txt $RUN/results/m4_whitebox_summary.txt
[ -f $O/fusion.json ] && cp $O/fusion.json $RUN/results/m4_whitebox_fusion.json
echo "m4_whitebox done"
