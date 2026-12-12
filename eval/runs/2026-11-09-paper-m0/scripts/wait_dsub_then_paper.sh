#!/bin/bash
# Waiter (2026-12-10) on the one-d_sub re-run (queue_dsub_rerun.py, log campaign/logs/dsub_rerun.log).
#  - Light, as soon as their inputs are final (file present and untouched for 2 min): paper_ci.py
#    writes results/cl_share_ci.json (needs dr/dctrgfr10k_sim_p2000), results/sca_did.json (dr/sca10k_*,
#    dr/gfr10k_sim_*) and results/holm_primary.json (dr/dctrgfr10k_sim_p2000, dr/m2_si75_*, dr/m3_*), one
#    thread, nice 19.
#  - Heavy, only after "DSUB RERUN DONE": run_m4_dctrgfr.py (the eight DCTR+GFR count tests, one at a
#    time, 12 threads, nice 19; log campaign/logs/m4_dctrgfr.log).
# Polls every 60 s.
#   nohup bash wait_dsub_then_paper.sh >> $C/logs/wait_dsub_then_paper.log 2>&1 &
set -u
C=/Volumes/EXTDISK/tmp/phasm-marketing/campaign
RUN=/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0
PY=/Volumes/EXTDISK/phasm-stego/phasm/eval/.venv/bin/python
DR=$RUN/results/dsub_rule
DLOG=$C/logs/dsub_rerun.log
ts() { date '+%Y-%m-%dT%H:%M:%S'; }
final() {  # all given dr/ result names exist and were not modified in the last 120 s
  local now; now=$(date +%s)
  for n in "$@"; do
    [ -s $DR/$n.json ] || return 1
    [ $((now - $(stat -f %m $DR/$n.json))) -ge 120 ] || return 1
  done
  return 0
}
NEED_share="dctrgfr10k_sim_p2000"
NEED_sca="sca10k_p0500 sca10k_p1000 sca10k_p2000 gfr10k_sim_p0500 gfr10k_sim_p1000 gfr10k_sim_p2000"
NEED_holm="dctrgfr10k_sim_p2000 m2_si75_dctr_p0500 m2_si75_dctr_p1000 m2_si75_dctr_p2000 m2_si75_gfr_p0500 m2_si75_gfr_p1000 m2_si75_gfr_p2000 m3_dctr_p0500 m3_dctr_p1000 m3_gfr_p0500 m3_gfr_p1000 m3_dctrgfr_p2000"
done_share=0; done_sca=0; done_holm=0
run_ci() {  # $1 = share | sca | holm
  echo "$(ts) inputs final for $1 -> paper_ci.py --only $1"
  OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    nice -n 19 $PY -I $RUN/scripts/paper_ci.py --only $1
}
echo "$(ts) waiter start (pid $$)"
last_beat=$(date +%s)
while true; do
  # 0 = waiting, 1 = written, 2 = failed once (retried only after DSUB RERUN DONE)
  if [ $done_share = 0 ] && final $NEED_share; then run_ci share && done_share=1 || done_share=2; fi
  if [ $done_sca = 0 ] && final $NEED_sca; then run_ci sca && done_sca=1 || done_sca=2; fi
  if [ $done_holm = 0 ] && final $NEED_holm; then run_ci holm && done_holm=1 || done_holm=2; fi
  if grep -q "DSUB RERUN DONE" $DLOG 2>/dev/null; then
    echo "$(ts) DSUB RERUN DONE seen"
    sleep 120
    for x in share sca holm; do
      eval d=\$done_$x
      if [ $d != 1 ]; then
        if run_ci $x; then eval done_$x=1; else echo "$(ts) $x NOT written (inputs missing or failed)"; fi
      fi
    done
    echo "$(ts) starting the M4 DCTR+GFR count tests (12 threads, nice 19)"
    M4DG_THREADS=12 nice -n 19 $PY -I $RUN/scripts/run_m4_dctrgfr.py >> $C/logs/m4_dctrgfr.log 2>&1
    echo "$(ts) run_m4_dctrgfr.py exited rc $?; WAITER DONE"
    exit 0
  fi
  if [ $(( $(date +%s) - last_beat )) -ge 3600 ]; then
    echo "$(ts) waiting; dsub log: $(tail -1 $DLOG)"; last_beat=$(date +%s)
  fi
  sleep 60
done
