#!/bin/bash
# Paper campaign M7 (design ablations), CPU lane (maintainer form 2026-12-08: M7, M5, M9 and the CI
# check, at most one heavy CPU job and one GPU job at a time). Runs strictly one step after another:
#   1. the 10k sets of the two design ablations at 0.20: nomix (one code width per layer) and
#      nopair (unkeyed bit-plane pairs), same binary, generator and seeds as the 1500 sets
#      (gen_sets_1500.sh) and the 10k rounded arms (gen_sets_10k.sh);
#   2. DCTR+GFR features (rich_jpeg_features.py dctrgfr) of rclamp, round, nomix, nopair at 0.20
#      (cover and the release are already extracted by queue_rich.py);
#   3. one DCTR+GFR Kodovsky ensemble, cover vs release (reference, first arm) and the four
#      ablations, paired (detect.py, d_sub rule ref) -> results/dctrgfr10k_m7_p2000.json.
# The GPU lane (queue_srnet.py, jobs m7-*) trains a matched SRNet per arm at 0.20 meanwhile.
# Resumable: sets by DONE, features per image, the detector is skipped when its JSON exists.
#   nohup nice -n 19 bash scripts/run_m7_cpu.sh >> $C/logs/m7_cpu.log 2>&1 &
set -u
C=/Volumes/EXTDISK/tmp/phasm-marketing/campaign
RUN=/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0
PY=/Volumes/EXTDISK/phasm-stego/phasm/eval/.venv/bin/python
SC=$RUN/scripts
FS=$C/tools/frame_size/target/release/frame_size
AB=$C/abl/target/release/phasm         # v0.6.0 + ablation knobs (knob-free output == P1)
COV=/Volumes/EXTDISK/phasm-stego/phasm/eval/data/bossbase/jpeg_qf75
S=$C/sets/boss75-10k
F=$C/feat/boss75-10k/rich
W=${W:-6}                              # set workers (SRNet trains on the GPU meanwhile)
XW=${XW:-4}                            # feature workers (2026-11-15: SRNet holds ~16 GB)
export PHASM_TMP=/Volumes/EXTDISK/tmp/phasm
ts() { date +%Y-%m-%dT%H:%M:%S; }

echo "$(ts) START M7 CPU lane"
for spec in nomix:PHASM_V31_NOMIX=1 nopair:PHASM_V31_NOPAIR=1; do
  arm=${spec%%:*}; envs=${spec#*:}
  [ -f "$S/$arm/p2000/DONE" ] && continue
  echo "$(ts) set $arm p2000"
  env $envs OMP_NUM_THREADS=2 nice -n 19 $PY -I $SC/gen_exact.py --bin $AB --frame-size $FS --covers $COV \
    --out $S/$arm --workers $W --payloads 0.20 || { echo "$(ts) FAILED set $arm"; exit 1; }
  date > "$S/$arm/p2000/DONE"
done

for arm in rclamp round nomix nopair; do
  echo "$(ts) features $arm p2000"
  OMP_NUM_THREADS=1 nice -n 19 $PY -I $SC/rich_jpeg_features.py dctrgfr $S/$arm/p2000 $F/$arm/p2000 \
    --workers $XW || { echo "$(ts) FAILED features $arm"; exit 1; }
done

out=$RUN/results/dctrgfr10k_m7_p2000.json
if [ ! -s $out ]; then
  echo "$(ts) detector dctrgfr10k_m7_p2000"
  OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 VECLIB_MAXIMUM_THREADS=6 nice -n 19 $PY -I $SC/detect.py \
    --out $out --scores $RUN/scores/dctrgfr10k_m7_p2000 --cover $F/cover --models ens \
    --arm phasm=$F/phasm/p2000 --arm rclamp=$F/rclamp/p2000 --arm round=$F/round/p2000 \
    --arm nomix=$F/nomix/p2000 --arm nopair=$F/nopair/p2000 || { echo "$(ts) FAILED detector"; exit 1; }
fi
echo "$(ts) M7 CPU DONE"
