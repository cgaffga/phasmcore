#!/bin/bash
# CPU lane, the tail of the last data block (maintainer form 2026-12-08: M4 coercer, cheap gaps,
# DCTR+GFR at 0.02 / 0.40, optional extras), after the M5 CPU lane (campaign/cpu_after_m5.sh). One
# heavy CPU job at a time, in this order:
#   1. M9 statistics (m9_stats.py: dummy blocks, the padding statistic, file structure), once the M9 sets
#      are done;
#   2. the payload-estimating coercer (m4_quant.py);
#   3. the M7 re-pricing under both cost definitions (m7_reprice.py);
#   4. the F8 capacity sweep (f8_capacity.py);
#   5. aletheia's EfficientNets off the shelf (aletheia_offshelf.py);
#   6. the white-box coercer's full run (scripts/m4_whitebox_run.sh, about 6 CPU-h at 3 workers);
#   7. DCTR+GFR at 0.02 and 0.40 (detect.py, ens; phasm, juni-pub, uerd) -> results/dctrgfr10k_sim_p0200/p4000.json.
# Resumable: a step is skipped when its result JSON exists.
#   bash scripts/run_cpu_tail.sh   (started by campaign/cpu_after_m5.sh)
set -u
C=/Volumes/EXTDISK/tmp/phasm-marketing/campaign
RUN=/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0
PY=/Volumes/EXTDISK/phasm-stego/phasm/eval/.venv/bin/python
F=$C/feat/boss75-10k/rich
R=$RUN/results
ts() { date +%Y-%m-%dT%H:%M:%S; }
export PHASM_TMP=/Volumes/EXTDISK/tmp/phasm
step() {  # step <result json> <log name> <command...>
  local out=$1 lg=$2; shift 2
  if [ -s $out ]; then echo "$(ts) skip $lg (done)"; return 0; fi
  echo "$(ts) START $lg"
  if nice -n 19 "$@" >> $C/logs/tail_$lg.log 2>&1; then echo "$(ts) DONE $lg"; return 0; fi
  echo "$(ts) FAILED $lg (see logs/tail_$lg.log)"
  return 1
}

echo "$(ts) START CPU tail"
until grep -q "M9 SETS DONE" $C/logs/m9.log 2>/dev/null || ! pgrep -f "[r]un_m9.sh" > /dev/null; do sleep 300; done
grep -q "M9 SETS DONE" $C/logs/m9.log && \
  step $C/m9_stats.done m9_stats env OMP_NUM_THREADS=4 $PY -I $RUN/scripts/m9_stats.py && date > $C/m9_stats.done
step $R/m4_quant.json m4_quant env OMP_NUM_THREADS=6 VECLIB_MAXIMUM_THREADS=6 $PY -I $RUN/scripts/m4_quant.py --workers 4
step $R/m7_reprice.json m7_reprice env OMP_NUM_THREADS=1 $PY -I $RUN/scripts/m7_reprice.py --workers 4
step $R/f8_capacity.json f8_capacity env OMP_NUM_THREADS=1 $PY -I $RUN/scripts/f8_capacity.py --workers 4
step $R/aletheia_offshelf.json aletheia env OMP_NUM_THREADS=6 $PY -I $RUN/scripts/aletheia_offshelf.py
if [ ! -s $R/m4_whitebox_auc.json ] && [ -f $RUN/scripts/m4_whitebox_run.sh ]; then
  echo "$(ts) START m4_whitebox"
  nice -n 19 bash $RUN/scripts/m4_whitebox_run.sh >> $C/logs/tail_m4_whitebox.log 2>&1 \
    && echo "$(ts) DONE m4_whitebox" || echo "$(ts) FAILED m4_whitebox"
else
  echo "$(ts) no m4_whitebox_run.sh yet: the white-box coercer runs separately"
fi
for code in p0200 p4000; do
  step $R/dctrgfr10k_sim_$code.json dctrgfr_$code env OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 VECLIB_MAXIMUM_THREADS=6 \
    $PY -I $RUN/scripts/detect.py --out $R/dctrgfr10k_sim_$code.json --scores $RUN/scores/dctrgfr10k_sim_$code \
    --cover $F/cover --models ens --arm phasm=$F/phasm/$code --arm juni-pub=$F/juni-pub/$code --arm uerd=$F/uerd/$code
done
echo "$(ts) CPU TAIL DONE"
