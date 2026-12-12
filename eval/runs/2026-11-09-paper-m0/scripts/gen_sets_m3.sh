#!/bin/bash
# Paper campaign M3 (shadow messages, outsider test): frame-exact sets on all 10,000 BOSSbase QF75
# covers, every arm at a payload carrying the same total m (gen_shadow_exact.py --total).
# Design (maintainer form 2026-11-15): sh0 / sh1 / sh3 at 0.20 and 0.10 (covers paired over all
# three arms, --pair-kmax 3); at 0.05 sh0 vs sh1 only, on sh1's covers (--pair-kmax 1), because
# sh3 would lose 3,905 of 10,000 covers there.
# Same binary (P1 = release v0.6.0), frame_size helper and seed as gen_sets_10k.sh, so sh0 is
# byte-identical to the M1 release set at that payload, minus the excluded covers.
# Started 2026-11-19 (maintainer form: build the M3 sets on the CPU while SRNet seeds 43/44 train).
# Each set writes <set>/DONE when its generator exited 0. Re-running skips finished sets.
# Sets live in campaign scratch, never in git or the backup.
set -u
C=/Volumes/EXTDISK/tmp/phasm-marketing/campaign
PY=/Volumes/EXTDISK/phasm-stego/phasm/eval/.venv/bin/python
SC=/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0/scripts
FS=$C/tools/frame_size/target/release/frame_size
P1=$C/p1/target/release/phasm
COV=/Volumes/EXTDISK/phasm-stego/phasm/eval/data/bossbase/jpeg_qf75
S=$C/sets/boss75-10k-m3
W=${W:-8}
export PHASM_TMP=/Volumes/EXTDISK/tmp/phasm OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p $S

ts() { date +%Y-%m-%dT%H:%M:%S; }

gen() {  # gen <K shadows> <total p> <code> <pair-kmax>
  local k=$1 p=$2 code=$3 kmax=$4
  local d=$S/sh$k/$code
  [ -f "$d/DONE" ] && return
  echo "$(ts) start sh$k $code (kmax $kmax)"
  if nice -n 10 $PY -I $SC/gen_shadow_exact.py --bin $P1 --frame-size $FS --covers $COV --out $S \
       --shadows $k --total $p --pair-kmax $kmax --workers $W; then
    mkdir -p "$d"; date > "$d/DONE"; echo "$(ts) done sh$k $code"
  else
    echo "$(ts) FAILED sh$k $code"
  fi
}

for k in 0 1 3; do gen $k 0.20 p2000 3; done
for k in 0 1 3; do gen $k 0.10 p1000 3; done
for k in 0 1;   do gen $k 0.05 p0500 1; done
echo "$(ts) GEN M3 ALL DONE"
