#!/bin/bash
# Paper campaign, phase B/C: frame-exact stego sets on the n = 1500 BOSSbase QF75 subset.
# Order = priority: the D13 ablation (release vs rounded costs) first, then the other
# design ablations, then the rest of the M1 payload grid, then the unclamped rounded arm.
# Each set writes <set>/DONE when its generator exited 0 (every image asserted).
set -u
C=/Volumes/EXTDISK/tmp/phasm-marketing/campaign
PY=/Volumes/EXTDISK/phasm-stego/phasm/eval/.venv/bin/python
G=/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0/scripts/gen_exact.py
FS=$C/tools/frame_size/target/release/frame_size
P1=$C/p1/target/release/phasm          # release v0.6.0 (P1)
AB=$C/abl/target/release/phasm         # v0.6.0 + ablation knobs (knob-free output == P1)
COV=/Volumes/EXTDISK/tmp/phasm-ghostcost/common/cover1500
S=$C/sets/boss75-1500
W=${W:-8}
mkdir -p $S

gen() {  # gen <arm> <bin> <env or -> <payloads...>
  local arm=$1 bin=$2 envs=$3; shift 3
  for p in "$@"; do
    local code; code=$(printf "p%04d" "$(echo "$p*10000/1" | bc)")
    [ "$p" = 0 ] && code=empty
    if [ -f "$S/$arm/$code/DONE" ]; then continue; fi
    echo "$(date +%H:%M:%S) start $arm $code"
    if [ "$envs" = - ]; then
      nice -n 10 $PY -I $G --bin $bin --frame-size $FS --covers $COV --out $S/$arm --workers $W --payloads $p
    else
      env $envs nice -n 10 $PY -I $G --bin $bin --frame-size $FS --covers $COV --out $S/$arm --workers $W --payloads $p
    fi
    if [ $? -eq 0 ]; then date > "$S/$arm/$code/DONE"; echo "$(date +%H:%M:%S) done $arm $code"; else echo "$(date +%H:%M:%S) FAILED $arm $code"; fi
  done
}

gen phasm  $P1 - 0.05 0.10 0.20
gen rclamp $AB PHASM_V31_ROUNDED=clamp 0.05 0.10 0.20
gen nomix  $AB PHASM_V31_NOMIX=1 0.20
gen nopair $AB PHASM_V31_NOPAIR=1 0.20
gen phasm  $P1 - 0 0.02 0.15 0.30 0.40
gen nomix  $AB PHASM_V31_NOMIX=1 0.05 0.10
gen nopair $AB PHASM_V31_NOPAIR=1 0.05 0.10
gen round  $AB PHASM_V31_ROUNDED=1 0.05 0.10 0.20
echo "$(date +%H:%M:%S) GEN ALL DONE"
