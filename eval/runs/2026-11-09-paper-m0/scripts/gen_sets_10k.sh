#!/bin/bash
# Paper campaign M0: frame-exact stego sets on all 10,000 BOSSbase QF75 covers (SRNet sets, plan M1),
# same generators, binaries and seeds as the n = 1500 sets (gen_sets_1500.sh, queue_sim.py,
# queue_dmatch.py), so the 1500 subset is reproduced image for image.
# Order = priority:
#   1. release at 0.20 and 0.05 (the SRNet headline points, D4), then the rest of the grid;
#   2. the D13 side arms at 0.20 (rclamp, round: re-test of the histogram lead, decided 2026-11-10);
#   3. J-UNIWARD with the release's costs, at the optimal and at the release's distortion, and
#      J-UNIWARD (published code), at 0.20 (the real-vs-simulated re-test);
#   4. both J-UNIWARD arms and UERD at 0.05 / 0.10, UERD at 0.20;
#   5. J-UNIWARD (published code) and UERD over the rest of the grid.
# Each set writes <set>/DONE when its generator exited 0 (every image asserted / written).
# Re-running skips finished sets. Sets live in campaign scratch, never in git or the backup.
set -u
C=/Volumes/EXTDISK/tmp/phasm-marketing/campaign
PY=/Volumes/EXTDISK/phasm-stego/phasm/eval/.venv/bin/python
SC=/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0/scripts
FS=$C/tools/frame_size/target/release/frame_size
P1=$C/p1/target/release/phasm          # release v0.6.0 (P1)
AB=$C/abl/target/release/phasm         # v0.6.0 + ablation knobs (knob-free output == P1)
COV=/Volumes/EXTDISK/phasm-stego/phasm/eval/data/bossbase/jpeg_qf75
S=$C/sets/boss75-10k
W=${W:-8}
SW=${SW:-6}
export PHASM_TMP=/Volumes/EXTDISK/tmp/phasm OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p $S

ts() { date +%Y-%m-%dT%H:%M:%S; }
code_of() { if [ "$1" = 0 ]; then echo empty; else printf "p%04d" "$(echo "$1*10000/1" | bc)"; fi; }

gen() {  # gen <arm> <bin> <env or -> <payloads...>
  local arm=$1 bin=$2 envs=$3; shift 3
  for p in "$@"; do
    local code; code=$(code_of "$p")
    [ -f "$S/$arm/$code/DONE" ] && continue
    echo "$(ts) start $arm $code"
    if [ "$envs" = - ]; then
      nice -n 10 $PY -I $SC/gen_exact.py --bin $bin --frame-size $FS --covers $COV --out $S/$arm --workers $W --payloads $p
    else
      env $envs nice -n 10 $PY -I $SC/gen_exact.py --bin $bin --frame-size $FS --covers $COV --out $S/$arm --workers $W --payloads $p
    fi
    if [ $? -eq 0 ]; then date > "$S/$arm/$code/DONE"; echo "$(ts) done $arm $code"; else echo "$(ts) FAILED $arm $code"; fi
  done
}

sim() {  # sim <arm> <codes...>   (needs the release's set at that code)
  local arm=$1; shift
  for code in "$@"; do
    [ -f "$S/$arm/$code/DONE" ] && continue
    if [ ! -f "$S/phasm/$code/DONE" ]; then echo "$(ts) SKIP $arm $code: no release set"; continue; fi
    echo "$(ts) start $arm $code"
    if [ "$arm" = juni-dmatch ]; then
      nice -n 10 $PY $SC/gen_sim_dmatch.py --covers $COV --phasm-set $S/phasm --out $S/$arm --codes $code --workers $SW
    else
      nice -n 10 $PY $SC/gen_sim_exact.py --arm $arm --covers $COV --phasm-set $S/phasm --out $S/$arm --codes $code --workers $SW
    fi
    if [ $? -eq 0 ]; then mkdir -p "$S/$arm/$code"; date > "$S/$arm/$code/DONE"; echo "$(ts) done $arm $code"; else echo "$(ts) FAILED $arm $code"; fi
  done
}

gen phasm  $P1 - 0.20 0.05 0.10 0 0.02 0.15 0.30 0.40
gen rclamp $AB PHASM_V31_ROUNDED=clamp 0.20
gen round  $AB PHASM_V31_ROUNDED=1 0.20
sim juni-same p2000
sim juni-dmatch p2000
sim juni-pub p2000
sim juni-same p0500 p1000
sim juni-pub p0500 p1000
sim uerd p0500 p1000 p2000
sim juni-pub empty p0200 p1500 p3000 p4000
sim uerd empty p0200 p1500 p3000 p4000
echo "$(ts) GEN 10K ALL DONE"
