#!/bin/bash
# Paper campaign M9 (structure and padding side channels; maintainer form 2026-12-08), sets:
#   1. covers (m9_covers.py): 1000x740 colour 4:2:0 at QF 92 from core's writer, 2 crops of each of
#      the 1,000 secondary photos + 200 synthetic smooth / posterized covers; sets/m9/{cover,png};
#   2. the covers' dummy blocks (core's parser, dummy_count): every AC must be 0 (libjpeg's rule);
#   3. stego, each with the mask (the release, P1) and without it (abl3 + PHASM_EVAL_NO_DUMMY_WET=1,
#      knobs/knobs-m9-nodummywet.patch: the encoder before fix list 2.10):
#      plain at 0.05 / 0.10 / 0.20 (gen_exact.py), Deep Cover from the PNGs at 0.10 / 0.20 / 0.25
#      (exact SI, --si-qf 92), 3 shadows at a total of 0.20 (gen_shadow_exact.py);
#   4. J-UNIWARD simulated on the release's cost definition (juni-same) at the plain payloads, the
#      M9b comparison arm (jpeglib: libjpeg writes the dummy blocks itself, so this arm cannot have
#      the M9a tell);
#   5. dummy_count on every stego set -> sets/m9/dummy/<arm>_<code>.tsv.
# The M9b padding statistic and the M9c structure diff are m9_stats.py's.
# dummy_count prints a header per call; xargs may split the call, so repeated headers are dropped.
# Resumable (generators skip what exists). Workers: 3 (the M7 lanes run meanwhile).
#   nohup nice -n 19 bash scripts/run_m9.sh >> $C/logs/m9.log 2>&1 &
set -u
C=/Volumes/EXTDISK/tmp/phasm-marketing/campaign
RUN=/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0
PY=/Volumes/EXTDISK/phasm-stego/phasm/eval/.venv/bin/python
SC=$RUN/scripts
FS=$C/tools/frame_size/target/release/frame_size
P1=$C/p1/target/release/phasm
A3=$C/abl3/target/release/phasm
DC=$C/abl3/target/release/examples/dummy_count
S=$C/sets/m9
W=${W:-3}
export PHASM_TMP=/Volumes/EXTDISK/tmp/phasm OMP_NUM_THREADS=1
ts() { date +%Y-%m-%dT%H:%M:%S; }
fail() { echo "$(ts) FAILED $*"; exit 1; }

echo "$(ts) START M9"
nice -n 19 $PY -I $SC/m9_covers.py --out $S || fail covers
mkdir -p $S/dummy
find $S/cover -name '*.jpg' -print0 | xargs -0 $DC | awk 'NR == 1 || $1 != "name"' > $S/dummy/cover.tsv || fail "dummy_count covers"
bad=$(awk -F'\t' 'NR > 1 && ($6 != 219 || $8 != 0)' $S/dummy/cover.tsv | wc -l)
[ "$bad" -eq 0 ] || fail "$bad covers with non-zero dummy AC or an unexpected grid"
echo "$(ts) covers: $(($(wc -l < $S/dummy/cover.tsv) - 1)), every dummy block all-zero AC"

for arm in mask nomask; do
  if [ $arm = mask ]; then B=$P1; E="PHASM_M9_ARM=mask"; else B=$A3; E="PHASM_EVAL_NO_DUMMY_WET=1"; fi
  echo "$(ts) plain $arm"
  env $E nice -n 19 $PY -I $SC/gen_exact.py --bin $B --frame-size $FS --covers $S/cover --out $S/$arm-plain \
    --workers $W --payloads 0.20 0.10 0.05 || fail "plain $arm"
done
for arm in mask nomask; do
  if [ $arm = mask ]; then B=$P1; E="PHASM_M9_ARM=mask"; else B=$A3; E="PHASM_EVAL_NO_DUMMY_WET=1"; fi
  echo "$(ts) deep cover $arm"
  env $E nice -n 19 $PY -I $SC/gen_exact.py --bin $B --frame-size $FS --covers $S/png --si-qf 92 --si-ref $S/cover \
    --out $S/$arm-si --workers $W --payloads 0.20 0.25 0.10 || fail "si $arm"
  echo "$(ts) shadows $arm"
  env $E nice -n 19 $PY -I $SC/gen_shadow_exact.py --bin $B --frame-size $FS --covers $S/cover --out $S/$arm-sh \
    --shadows 3 --total 0.20 --workers $W || fail "shadows $arm"
done

echo "$(ts) juni-same"
nice -n 19 $PY -I $SC/gen_sim_exact.py --arm juni-same --covers $S/cover --phasm-set $S/mask-plain --out $S/juni-same \
  --codes p2000 p1000 p0500 --workers $W || fail juni-same

for d in $S/mask-plain/p* $S/nomask-plain/p* $S/mask-si/p* $S/nomask-si/p* $S/mask-sh/sh3/p* $S/nomask-sh/sh3/p* $S/juni-same/p*; do
  [ -d "$d" ] || continue
  tag=$(echo "${d#$S/}" | tr '/' '_')
  find $d -name '*.jpg' -print0 | xargs -0 $DC | awk 'NR == 1 || $1 != "name"' > $S/dummy/$tag.tsv || fail "dummy_count $tag"
  awk -F'\t' -v t=$tag 'NR > 1 { n++; if ($7 > 0) k++; s += $8 } END { printf "%s: %d images, %d with non-zero dummy AC, %d non-zero dummy AC\n", t, n, k, s }' $S/dummy/$tag.tsv
done
echo "$(ts) M9 SETS DONE"
