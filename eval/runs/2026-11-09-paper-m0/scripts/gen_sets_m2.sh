#!/bin/bash
# Paper campaign M2 (side-informed embedding, "Deep Cover"): covers, guard counts and frame-exact
# stego sets (gen_exact.py) on all 10,000 BOSSbase images. Maintainer form 2026-11-20: full M2 as
# planned, after M4, guard and payloads 0.20 / 0.25 / 0.10 / 0.05 first. Inputs: prep_m2.py.
#
# Binaries: P1 = the release (v0.6.0); A2 = P1 + the M2 eval knobs (knobs/knobs-m2-guard.patch:
# PHASM_EVAL_NOGUARD=1 turns the decoded-JPEG guard off, PHASM_EVAL_DUMP_COVER=<path> writes the
# cover an encode would use and exits; without the env vars A2's output is byte-identical to P1,
# checked 2026-11-20 on Deep Cover, plain and guard encodes); WR = the release's own
# deep_cover_writer example (P1 source tree). The CLI's cover for a PNG precover with --qf q equals
# WR's output from the PGM (checked at QF75 and QF92).
#
# Parts (sets under sets/boss-m2/<label>/<code>, covers under sets/boss-m2/cover/<name>):
#  1. Exact side information vs plain at matched frame rates. Covers: WR at QF75 / QF92 from the raw
#     PGMs. X = the CLI on the PNG precover with --qf q (exact SI); N = plain Ghost on the cover JPEG.
#     Payload = frame bits per nzAC of the cover. Grid 0.02 0.05 0.10 0.15 0.20 0.25 0.30 0.40
#     (0.25 = the exact-SI maximum nzAC/4; N above 0.20 and X above 0.25 are over the apps' maximum).
#  2. Decoded-JPEG guard: source = BOSSbase QF95 JPEG, payload = frame bits per nzAC of that file,
#     so all three arms carry the same message. g-P = plain on the original; g-Dg = the release on
#     the same-size re-encode at QF92 (`--qf 92`: the guard fires, no side information); g-D = the
#     same re-encode with the guard off (A2, PHASM_EVAL_NOGUARD=1: exact SI from decoded pixels).
#     Cover of g-Dg / g-D: cover/g92 = the CLI's own cover (A2 dump). 0.05 0.10 0.20.
#  3. Decoded JPEGs the guard does not catch (off-grid / resampled precovers, prep_m2.py), cover WR
#     at QF92: X at 0.20 and 0.25, N at 0.20, for og75-33 (the v3.1 run's), og95-33, og75-44, rs95.
#     og75-44 (crop at (4, 4)) replaced og75-40 (crop at (4, 0)) on 2026-11-21: the guard fired on
#     9,897 of 10,000 og75-40 precovers (rows on the grid), so its X arm would be a plain encode.
#     Maintainer form 2026-11-21. og75-40 keeps its guard count and cover; no stego sets.
#  Guard counts first: guard_count on the raw PGMs (false positives), the off-grid precovers, and
#  same-size decodes of the QF75 / QF95 JPEGs (hit rate). logs/guard_count_<set>.txt.
#
# Runs after gen_sets_m4.sh (one generator at a time). Each set writes <set>/DONE when its generator
# exited 0; re-running skips finished sets (gen_exact.py redoes a partial set from scratch).
# Sets live in campaign scratch, never in git or the backup. Start at nice 19 (campaign rule):
#   nohup nice -n 19 bash gen_sets_m2.sh > $C/logs/gen_m2.log 2>&1 &
set -u
C=/Volumes/EXTDISK/tmp/phasm-marketing/campaign
PY=/Volumes/EXTDISK/phasm-stego/phasm/eval/.venv/bin/python
SC=/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0/scripts
FS=$C/tools/frame_size/target/release/frame_size
P1=$C/p1/target/release/phasm
A2=$C/abl2/target/release/phasm
GC=$C/abl2/target/release/examples/guard_count
WR=$C/tools/writer-target/release/examples/deep_cover_writer
D=$C/data/m2
J95=/Volumes/EXTDISK/phasm-stego/phasm/eval/data/bossbase/jpeg_qf95
S=$C/sets/boss-m2
NW=${NW:-8}
export PHASM_TMP=/Volumes/EXTDISK/tmp/phasm OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p $S/cover $S/lists

ts() { date +%Y-%m-%dT%H:%M:%S; }
code_of() { awk -v p="$1" 'BEGIN { printf "p%04d", p * 10000 + 0.5 }'; }

while pgrep -f "gen_sets_m4.sh" > /dev/null || pgrep -f "prep_m2.py" > /dev/null; do sleep 300; done
echo "$(ts) M2 start (M4 sets and prep_m2 done)"

# ---------------------------------------------------------------- guard counts
for g in boss-pgm og75-33/pgm og95-33/pgm og75-40/pgm og75-44/pgm rs95/pgm dec75 dec95; do
  out=$C/logs/guard_count_$(echo $g | tr '/' '_').txt
  [ -s "$out" ] && grep -q "^fired .* of " "$out" && continue
  nice -n 19 $GC $D/$g > "$out" 2>&1 || echo "$(ts) FAILED guard_count $g"
  echo "$(ts) guard $g: $(tail -1 "$out")"
done

# ---------------------------------------------------------------- covers
wcover() {  # wcover <quality> <pgm dir> <cover name>
  local q=$1 src=$2 dst=$S/cover/$3
  [ -f "$dst/DONE" ] && return
  mkdir -p "$dst"
  find "$src" -name '*.pgm' -print0 | xargs -0 -n 400 -P "$NW" nice -n 19 $WR "$q" "$dst" > /dev/null
  local n; n=$(find "$dst" -name '*.jpg' | wc -l | tr -d ' ')
  if [ "$n" = 10000 ]; then date > "$dst/DONE"; echo "$(ts) cover $3: $n"; else echo "$(ts) FAILED cover $3: $n of 10000"; fi
}
gcover() {  # the CLI's own cover for a QF95 JPEG re-encoded at QF92 (the cover of g-Dg and g-D)
  local dst=$S/cover/g92
  [ -f "$dst/DONE" ] && return
  mkdir -p "$dst"
  find "$J95" -name '*.jpg' -print0 | xargs -0 -P "$NW" -I{} sh -c \
    'f="$1"; PHASM_EVAL_DUMP_COVER="$2/$(basename "$f")" nice -n 19 "$3" encode "$f" --mode ghost --qf 92 -o /dev/null -m x -p x --quiet > /dev/null' \
    _ {} "$dst" "$A2"
  local n; n=$(find "$dst" -name '*.jpg' | wc -l | tr -d ' ')
  if [ "$n" = 10000 ]; then date > "$dst/DONE"; echo "$(ts) cover g92: $n"; else echo "$(ts) FAILED cover g92: $n of 10000"; fi
}
wcover 75 $D/boss-pgm q75
wcover 92 $D/boss-pgm q92
for v in og75-33 og95-33 og75-44 rs95; do wcover 92 $D/$v/pgm $v; done
gcover
[ -s $S/lists/g_names.txt ] || (cd $J95 && ls | grep '\.jpg$' | sort -n > $S/lists/g_names.txt)

# ---------------------------------------------------------------- stego sets
gen() {  # gen <label> <bin> <noguard 0|1> <p> <gen_exact args...>
  local lab=$1 bin=$2 ng=$3 p=$4; shift 4
  local code; code=$(code_of "$p")
  local d=$S/$lab/$code
  [ -f "$d/DONE" ] && return
  echo "$(ts) start $lab $code"
  local envx=(env)
  [ "$ng" = 1 ] && envx=(env PHASM_EVAL_NOGUARD=1)
  if nice -n 19 "${envx[@]}" $PY -I $SC/gen_exact.py --bin "$bin" --frame-size $FS --out $S/$lab \
       --payloads "$p" --workers "$NW" "$@"; then
    mkdir -p "$d"; date > "$d/DONE"; echo "$(ts) done $lab $code"
  else
    echo "$(ts) FAILED $lab $code"
  fi
}
si() {  # si <q> <p>: part 1, both arms
  gen q$1-X $P1 0 $2 --covers $D/boss-png --si-qf $1 --si-ref $S/cover/q$1
  gen q$1-N $P1 0 $2 --covers $S/cover/q$1
}
guard() {  # guard <p>: part 2, three arms
  gen g-P $P1 0 $1 --covers $J95
  gen g-Dg $P1 0 $1 --covers $J95 --list $S/lists/g_names.txt --si-qf 92 --si-ref $J95
  gen g-D $A2 1 $1 --covers $J95 --list $S/lists/g_names.txt --si-qf 92 --si-ref $J95
}
og() {  # og <variant>: part 3
  gen $1-X $P1 0 0.20 --covers $D/$1/png --si-qf 92 --si-ref $S/cover/$1
  gen $1-X $P1 0 0.25 --covers $D/$1/png --si-qf 92 --si-ref $S/cover/$1
  gen $1-N $P1 0 0.20 --covers $S/cover/$1
}

for p in 0.20 0.10 0.05; do guard $p; done
for p in 0.20 0.25 0.10 0.05; do si 75 $p; si 92 $p; done
for v in og75-33 og95-33 og75-44 rs95; do og $v; done
for p in 0.02 0.15 0.30 0.40; do si 75 $p; si 92 $p; done
echo "$(ts) GEN M2 ALL DONE"
