#!/bin/bash
# The AC-only J-UNIWARD arm (maintainer form 2026-12-09, "run at 0.05 / 0.10 / 0.20"), CPU lane.
# Why: the conseal comparison arms put 9-13 % of their changes into DC coefficients, the release
# never does, so the coding-loss share of §8.4 (release vs J-UNIWARD at the release's distortion)
# mixes the coder with this domain difference. juni-ac is juni-same with every DC coefficient wet
# (gen_sim_exact.py --arm juni-ac; same costs, simulator and per-image seeds as juni-same, checked:
# with DC dry it reproduces juni-same byte for byte). Then juni-ac - juni-same = the domain,
# release - juni-ac = the coder at equal domain, costs and payload.
#   1. the 10k sets at p0500 / p1000 / p2000 (alpha per image from the release's stats, as juni-same);
#   2. DCTR+GFR features (cover, release and juni-same are already extracted);
#   3. the distortion of the three arms under both cost definitions on the 1500 names
#      (m7_reprice.py --arms ... -> results/m7_reprice_juniac.json);
#   4. per payload one DCTR+GFR ensemble, cover vs release (reference: d_sub searched on it) and
#      juni-same, juni-ac -> results/dctrgfr10k_ac_<code>.json; and the same scores with juni-same
#      as the reference (campaign_stats.py) -> results/dctrgfr10k_ac-vs-same_<code>.json.
# Resumable: sets by DONE, features per image, a detector is skipped when its JSON exists.
#   nohup nice -n 19 bash scripts/run_juni_ac.sh >> $C/logs/juni_ac.log 2>&1 &
set -u
C=/Volumes/EXTDISK/tmp/phasm-marketing/campaign
RUN=/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0
PY=/Volumes/EXTDISK/phasm-stego/phasm/eval/.venv/bin/python
SC=$RUN/scripts
COV=/Volumes/EXTDISK/phasm-stego/phasm/eval/data/bossbase/jpeg_qf75
S=$C/sets/boss75-10k
F=$C/feat/boss75-10k/rich
W=${W:-6}                              # set workers
XW=${XW:-4}                            # feature workers (SRNet holds ~16 GB on the GPU lane)
CODES="p0500 p1000 p2000"
export PHASM_TMP=/Volumes/EXTDISK/tmp/phasm
ts() { date +%Y-%m-%dT%H:%M:%S; }

echo "$(ts) START juni-ac"
for code in $CODES; do
  [ -f "$S/juni-ac/$code/DONE" ] && continue
  echo "$(ts) set juni-ac $code"
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 19 $PY -I $SC/gen_sim_exact.py --arm juni-ac \
    --covers $COV --phasm-set $S/phasm --out $S/juni-ac --codes $code --workers $W \
    || { echo "$(ts) FAILED set $code"; exit 1; }
  date > "$S/juni-ac/$code/DONE"
done

for code in $CODES; do
  echo "$(ts) features juni-ac $code"
  OMP_NUM_THREADS=1 nice -n 19 $PY -I $SC/rich_jpeg_features.py dctrgfr $S/juni-ac/$code $F/juni-ac/$code \
    --workers $XW || { echo "$(ts) FAILED features $code"; exit 1; }
done

if [ ! -s $RUN/results/m7_reprice_juniac.json ]; then
  echo "$(ts) re-pricing"
  nice -n 19 $PY -I $SC/m7_reprice.py --arms phasm,juni-same,juni-ac --out $RUN/results/m7_reprice_juniac.json \
    --workers 4 || echo "$(ts) FAILED re-pricing (continuing)"
fi

for code in $CODES; do
  out=$RUN/results/dctrgfr10k_ac_$code.json
  if [ ! -s $out ]; then
    echo "$(ts) detector dctrgfr10k_ac_$code"
    OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 VECLIB_MAXIMUM_THREADS=6 nice -n 19 $PY -I $SC/detect.py \
      --out $out --scores $RUN/scores/dctrgfr10k_ac_$code --cover $F/cover --models ens \
      --arm phasm=$F/phasm/$code --arm juni-same=$F/juni-same/$code --arm juni-ac=$F/juni-ac/$code \
      || { echo "$(ts) FAILED detector $code"; exit 1; }
  fi
  out2=$RUN/results/dctrgfr10k_ac-vs-same_$code.json
  [ -s $out2 ] || nice -n 19 $PY -I $SC/campaign_stats.py $RUN/scores/dctrgfr10k_ac_$code $out2 \
    --arms juni-same,juni-ac,phasm --models ens || echo "$(ts) FAILED reference swap $code (continuing)"
done
echo "$(ts) JUNI-AC DONE"
