#!/bin/bash
# Paper campaign M4 (shadow messages, the coercer's count test): frame-exact sets on all 10,000
# BOSSbase QF75 covers (gen_shadow_exact.py --primary 0.10 --shadow-size s).
# The primary is the release's at 0.10 in every arm (same message, passphrase, salt and nonce), so
# sh0 IS the M1 release set at p1000 (sets/boss75-10k/phasm/p1000) and is not generated here.
# Shadow sizes (plan M4): 64 B, 0.025, 0.05, 0.10 bpnzAC (0.10 = nzAC/10, the single-shadow maximum).
# Arms sh1 / sh2 / sh3 at every size, except sh3 at 0.10 (total 0.40, twice the apps' maximum for
# every cover; my call 2026-11-20, to spend the CPU on the sizes the apps allow). sh2 at 0.10 (0.30)
# is over the apps' maximum too; it is kept for the end point of the n1-vs-n2 curve and flagged per
# image (app_max_ok). Order: sh1 and sh2 at every size first (the plan's main n1-vs-n2 design), then
# sh3.
# Started 2026-11-20 (maintainer form: the CPU runs M4, then M2, while SRNet seeds 43/44 train).
# Each set writes <set>/DONE when its generator exited 0. Re-running skips finished sets.
# Sets live in campaign scratch, never in git or the backup. Run at nice 19 (campaign rule):
#   nohup nice -n 19 bash gen_sets_m4.sh > $C/logs/gen_m4.log 2>&1 &
set -u
C=/Volumes/EXTDISK/tmp/phasm-marketing/campaign
PY=/Volumes/EXTDISK/phasm-stego/phasm/eval/.venv/bin/python
SC=/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0/scripts
FS=$C/tools/frame_size/target/release/frame_size
P1=$C/p1/target/release/phasm
COV=/Volumes/EXTDISK/phasm-stego/phasm/eval/data/bossbase/jpeg_qf75
S=$C/sets/boss75-10k-m4
W=${W:-8}
export PHASM_TMP=/Volumes/EXTDISK/tmp/phasm OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p $S

ts() { date +%Y-%m-%dT%H:%M:%S; }

gen() {  # gen <K shadows> <shadow size> <code>
  local k=$1 s=$2 code=$3
  local d=$S/sh$k/$code
  [ -f "$d/DONE" ] && return
  echo "$(ts) start sh$k $code"
  if nice -n 19 $PY -I $SC/gen_shadow_exact.py --bin $P1 --frame-size $FS --covers $COV --out $S \
       --shadows $k --primary 0.10 --shadow-size $s --workers $W; then
    mkdir -p "$d"; date > "$d/DONE"; echo "$(ts) done sh$k $code"
  else
    echo "$(ts) FAILED sh$k $code"
  fi
}

for spec in "64B p1000-b64" "0.025 p1000-s0250" "0.05 p1000-s0500" "0.10 p1000-s1000"; do
  set -- $spec
  gen 1 $1 $2
  gen 2 $1 $2
done
for spec in "64B p1000-b64" "0.025 p1000-s0250" "0.05 p1000-s0500"; do
  set -- $spec
  gen 3 $1 $2
done
echo "$(ts) GEN M4 ALL DONE"
