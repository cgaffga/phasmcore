#!/bin/bash
# §8.4 under the one-d_sub rule (maintainer form 2026-12-10, "Run it now"): DCTR+GFR at 0.05 / 0.10
# with the release, juni-pub, juni-same and juni-dmatch in one detect.py run, d_sub searched on the
# release (the first arm, --ens-dsub-rule ref, the default since 2026-12-01) and reused for all arms.
# §8.4's rows at 0.05 / 0.10 used the per-arm search; §8.4.1 found the 0.05 gap at +0.012 under the
# rule against +0.019. Features exist (D3). Resumable: a code is skipped when its JSON exists.
#   nohup nice -n 19 bash scripts/run_dsub_rule.sh >> $C/logs/dsub_rule.log 2>&1 &
set -u
C=/Volumes/EXTDISK/tmp/phasm-marketing/campaign
RUN=/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0
PY=/Volumes/EXTDISK/phasm-stego/phasm/eval/.venv/bin/python
SC=$RUN/scripts
F=$C/feat/boss75-10k/rich
ts() { date +%Y-%m-%dT%H:%M:%S; }

echo "$(ts) START dsub rule"
for code in p0500 p1000; do
  out=$RUN/results/dctrgfr10k_rule_$code.json
  [ -s $out ] && continue
  echo "$(ts) detector dctrgfr10k_rule_$code"
  OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 VECLIB_MAXIMUM_THREADS=6 nice -n 19 $PY -I $SC/detect.py \
    --out $out --scores $RUN/scores/dctrgfr10k_rule_$code --cover $F/cover --models ens \
    --arm phasm=$F/phasm/$code --arm juni-pub=$F/juni-pub/$code --arm juni-same=$F/juni-same/$code \
    --arm juni-dmatch=$F/juni-dmatch/$code || { echo "$(ts) FAILED detector $code"; exit 1; }
done
echo "$(ts) DSUB RULE DONE"
