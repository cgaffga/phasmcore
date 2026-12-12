#!/bin/bash
# Random-key release set at 0.20 (maintainer decision 2026-12-10): every campaign stego set used one
# passphrase, so all covers share the keyed order, the pairs and the STC matrices; a CNN might learn
# that. This set gives every image its own passphrase (gen_exact.py --passphrase-seed 20261210:
# sha256("phasm-paper-campaign/random-key|20261210|<stem>")[:32 hex]); binary P1, messages,
# PHASM_DETERMINISTIC_SEED=2026 and everything else as the fixed-key set boss75-10k/phasm/p2000.
# Light: 2 encoder workers at nice 19 (other queues run). Writes <set>/p2000/DONE, then the full check.
#   nohup bash gen_randomkey_set.sh >> $C/logs/gen_phasm_rk.log 2>&1 &
set -u
C=/Volumes/EXTDISK/tmp/phasm-marketing/campaign
E=/Volumes/EXTDISK/phasm-stego/phasm/eval
PY=$E/.venv/bin/python
M0=$E/runs/2026-11-09-paper-m0/scripts
SR=$E/runs/2026-11-15-paper-srnet/scripts
S=$C/sets/boss75-10k/phasm-rk
export PHASM_TMP=/Volumes/EXTDISK/tmp/phasm OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
ts() { date '+%Y-%m-%dT%H:%M:%S'; }
if [ ! -f $S/p2000/DONE ]; then
  echo "$(ts) start phasm-rk p2000"
  if nice -n 19 $PY -I $M0/gen_exact.py --bin $C/p1/target/release/phasm \
      --frame-size $C/tools/frame_size/target/release/frame_size \
      --covers $E/data/bossbase/jpeg_qf75 --out $S --workers 2 --payloads 0.20 --passphrase-seed 20261210; then
    date > $S/p2000/DONE; echo "$(ts) done phasm-rk p2000"
  else
    echo "$(ts) FAILED phasm-rk p2000"; exit 1
  fi
fi
echo "$(ts) full check"
if nice -n 19 $PY -I $SR/randomkey_set_check.py --full > $S/check_full.log 2>&1; then
  date > $S/CHECKED; echo "$(ts) RK SET CHECKED"
else
  echo "$(ts) RK SET CHECK FAILED (see $S/check_full.log)"; exit 1
fi
