#!/bin/bash
# Paper campaign M5 (maintainer form 2026-11-27): frame-exact stego sets on all 10,000 BOSSbase QF95
# covers, for the QF95 feature grid and the QF95 SRNet (D3). Same generators, binaries and seeds as
# the QF75 10k sets (gen_sets_10k.sh); only the covers differ (eval/data/bossbase/jpeg_qf95, the
# same 10,000 names). Arms: the release (P1) and J-UNIWARD (published code, conseal on the rounded
# decompression) at the release's per-image message length.
# Order = priority: 0.20 first (the QF95 SRNet point), then 0.05, 0.10, 0.40, 0.30, 0.15, 0.02 and
# the empty message; at each payload the release first, then J-UNIWARD (it needs the release's set).
# Workers: 2 by default (the Mac stays usable; maintainer 2026-11-23). Each set writes <set>/DONE when
# its generator exited 0. Re-running skips finished sets. Sets live in campaign scratch, never in git.
set -u
C=/Volumes/EXTDISK/tmp/phasm-marketing/campaign
PY=/Volumes/EXTDISK/phasm-stego/phasm/eval/.venv/bin/python
SC=/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0/scripts
FS=$C/tools/frame_size/target/release/frame_size
P1=$C/p1/target/release/phasm          # release v0.6.0 (P1)
COV=/Volumes/EXTDISK/phasm-stego/phasm/eval/data/bossbase/jpeg_qf95
S=$C/sets/boss95-10k
W=${W:-2}
SW=${SW:-2}
export PHASM_TMP=/Volumes/EXTDISK/tmp/phasm OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p $S

ts() { date +%Y-%m-%dT%H:%M:%S; }
code_of() { if [ "$1" = 0 ]; then echo empty; else printf "p%04d" "$(echo "$1*10000/1" | bc)"; fi; }

gen() {  # gen <payload>: the release
  local p=$1 code; code=$(code_of "$1")
  [ -f "$S/phasm/$code/DONE" ] && return
  echo "$(ts) start phasm $code"
  if nice -n 19 $PY -I $SC/gen_exact.py --bin $P1 --frame-size $FS --covers $COV --out $S/phasm --workers $W --payloads $p; then
    date > "$S/phasm/$code/DONE"; echo "$(ts) done phasm $code"
  else
    echo "$(ts) FAILED phasm $code"
  fi
}

sim() {  # sim <code>: J-UNIWARD (published code) at the release's message lengths
  local code=$1
  [ -f "$S/juni-pub/$code/DONE" ] && return
  if [ ! -f "$S/phasm/$code/DONE" ]; then echo "$(ts) SKIP juni-pub $code: no release set"; return; fi
  echo "$(ts) start juni-pub $code"
  if nice -n 19 $PY $SC/gen_sim_exact.py --arm juni-pub --covers $COV --phasm-set $S/phasm --out $S/juni-pub --codes $code --workers $SW; then
    mkdir -p "$S/juni-pub/$code"; date > "$S/juni-pub/$code/DONE"; echo "$(ts) done juni-pub $code"
  else
    echo "$(ts) FAILED juni-pub $code"
  fi
}

for p in 0.20 0.05 0.10 0.40 0.30 0.15 0.02 0; do
  gen $p
  sim "$(code_of $p)"
done
echo "$(ts) GEN QF95 ALL DONE"
