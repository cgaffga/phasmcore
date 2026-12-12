#!/bin/bash
# Paper campaign M5b (maintainer form 2026-11-29): the coding-loss split of RESULTS.md §8.4 at QF95.
# On the 10k BOSSbase QF95 covers, at 0.20 and 0.10: J-UNIWARD with the release's cost input
# (juni-same: conseal on the unrounded decompression, the release's per-image message length) and
# J-UNIWARD at the release's own distortion (juni-dmatch, gen_sim_dmatch.py: per image the
# distortion / bound ratio of the release's encode, from the M5 release sets' stats_<code>.tsv).
# Same generators and seeds as the QF75 arms (gen_sets_10k.sh, gen_sim_dmatch.py); only the covers
# differ. Smoke test 2026-11-29 (20 images x 2 payloads): luma tables unchanged, juni-same changes
# as many coefficients as juni-pub, juni-dmatch hits its target distortion exactly.
# Order: 0.20 first (juni-same, juni-dmatch), then 0.10. Workers: 2 (the Mac stays usable). Each set
# writes <set>/DONE when its generator exited 0; re-running skips finished sets. Sets live in
# campaign scratch, never in git.
set -u
C=/Volumes/EXTDISK/tmp/phasm-marketing/campaign
PY=/Volumes/EXTDISK/phasm-stego/phasm/eval/.venv/bin/python
SC=/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0/scripts
COV=/Volumes/EXTDISK/phasm-stego/phasm/eval/data/bossbase/jpeg_qf95
S=$C/sets/boss95-10k
SW=${SW:-2}
export PHASM_TMP=/Volumes/EXTDISK/tmp/phasm OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

ts() { date +%Y-%m-%dT%H:%M:%S; }

same() {  # same <code>
  local code=$1
  [ -f "$S/juni-same/$code/DONE" ] && return
  echo "$(ts) start juni-same $code"
  if nice -n 19 $PY -I $SC/gen_sim_exact.py --arm juni-same --covers $COV --phasm-set $S/phasm --out $S/juni-same --codes $code --workers $SW; then
    date > "$S/juni-same/$code/DONE"; echo "$(ts) done juni-same $code"
  else
    echo "$(ts) FAILED juni-same $code"
  fi
}

dmatch() {  # dmatch <code>
  local code=$1
  [ -f "$S/juni-dmatch/$code/DONE" ] && return
  echo "$(ts) start juni-dmatch $code"
  if nice -n 19 $PY -I $SC/gen_sim_dmatch.py --covers $COV --phasm-set $S/phasm --out $S/juni-dmatch --codes $code --workers $SW; then
    date > "$S/juni-dmatch/$code/DONE"; echo "$(ts) done juni-dmatch $code"
  else
    echo "$(ts) FAILED juni-dmatch $code"
  fi
}

for code in p2000 p1000; do
  same $code
  dmatch $code
done
echo "$(ts) GEN QF95 CL ALL DONE"
