"""Checks of the random-key release set (maintainer decision 2026-12-10, the per-image key check).

The set: ../../2026-11-09-paper-m0/scripts/gen_exact.py --passphrase-seed 20261210 at 0.20
(campaign/sets/boss75-10k/phasm-rk/p2000), P1, same messages and PHASM_DETERMINISTIC_SEED=2026 as
the fixed-key release set (campaign/sets/boss75-10k/phasm/p2000). Checks:
  --pre  <check dir>  : the 5-image pre-check (before generation): <dir>/off/p2000 (flag off) must
                        equal the release set byte for byte; <dir>/on/p2000 (flag on) must decode
                        with its own passphrase to the regenerated message, not with the fixed
                        passphrase, and differ from the release image.
  --full              : the generated set against the release set: the same names (and the same
                        excluded list), per image the same target_m / m / msg_len in the stats,
                        every image different from the release image; the 5 pre-check images
                        reproduced byte for byte; those 5 decoded as in --pre.
Exit 0 only when every check passes.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "2026-11-09-paper-m0" / "scripts"))
from gen_exact import PASSPHRASE, FrameSize, message_for, nzac_of, passphrase_for  # noqa: E402

C = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign")
REL = C / "sets/boss75-10k/phasm"
RK = C / "sets/boss75-10k/phasm-rk"
PRE = C / "sets/boss75-10k/phasm-rk-check"
BIN = C / "p1/target/release/phasm"
FS = C / "tools/frame_size/target/release/frame_size"
COV = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/data/bossbase/jpeg_qf75")
P, SEED, PW_SEED, CODE = 0.20, 2026, 20261210, "p2000"


def dec(img: Path, pw: str) -> tuple[int, str]:
    r = subprocess.run([str(BIN), "decode", str(img), "-p", pw, "--quiet"], capture_output=True, text=True)
    return r.returncode, r.stdout.rstrip("\n")


def decode_checks(names: list[str], on_dir: Path, fs: FrameSize) -> bool:
    ok = True
    for n in names:
        stem = n[:-4]
        nz = nzac_of(COV / n)
        msg = message_for(fs, stem, P, SEED, 8 * int(round(P * nz / 8)))
        on, rel = on_dir / n, REL / CODE / n
        rc_own, out_own = dec(on, passphrase_for(stem, PW_SEED))
        rc_fix, out_fix = dec(on, PASSPHRASE)
        good_own = rc_own == 0 and out_own == msg
        bad_fix = not (rc_fix == 0 and out_fix == msg)
        diff = on.read_bytes() != rel.read_bytes()
        print(f"  {n}: decodes with its own passphrase {good_own} (msg {len(msg)} chars); "
              f"fixed passphrase rejected {bad_fix} (rc {rc_fix}); differs from the fixed-key image {diff}")
        ok &= good_own and bad_fix and diff
    return ok


def stats(path: Path) -> dict[str, dict]:
    with path.open() as f:
        return {r["name"]: r for r in csv.DictReader(f, delimiter="\t")}


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pre", action="store_true")
    g.add_argument("--full", action="store_true")
    a = ap.parse_args()
    fs = FrameSize(str(FS))
    names5 = [ln.strip() for ln in (PRE / "names5.txt").read_text().splitlines() if ln.strip()]
    ok = True
    if a.pre:
        print(f"pre-check, {len(names5)} images: flag off vs the release set")
        for n in names5:
            same = (PRE / "off" / CODE / n).read_bytes() == (REL / CODE / n).read_bytes()
            print(f"  {n}: byte-identical {same}")
            ok &= same
        print("flag on (--passphrase-seed 20261210):")
        ok &= decode_checks(names5, PRE / "on" / CODE, fs)
    else:
        rel = sorted(p.name for p in (REL / CODE).glob("*.jpg"))
        rk = sorted(p.name for p in (RK / CODE).glob("*.jpg"))
        same_names = rel == rk
        ex_rel = (REL / f"excluded_{CODE}.txt").read_text()
        ex_rk = (RK / f"excluded_{CODE}.txt").read_text() if (RK / f"excluded_{CODE}.txt").exists() else None
        print(f"names: release {len(rel)}, random-key {len(rk)}, identical {same_names}; "
              f"excluded lists identical {ex_rel == ex_rk}")
        ok &= same_names and ex_rel == ex_rk
        sr, sk = stats(REL / f"stats_{CODE}.tsv"), stats(RK / f"stats_{CODE}.tsv")
        keys = ("nzac", "target_m", "m", "msg_len", "w1", "w2")
        mism = [n for n in sr if n not in sk or any(sr[n][k] != sk[n][k] for k in keys)]
        print(f"stats: {len(sk)} rows; {len(mism)} images differ from the release in {'/'.join(keys)} {mism[:5]}")
        ok &= not mism and len(sk) == len(sr)
        same_bytes = [n for n in rk if (RK / CODE / n).read_bytes() == (REL / CODE / n).read_bytes()]
        print(f"images byte-identical to the fixed-key image: {len(same_bytes)} (want 0)")
        ok &= not same_bytes
        rep = [n for n in names5 if (RK / CODE / n).read_bytes() != (PRE / "on" / CODE / n).read_bytes()]
        print(f"the {len(names5)} pre-check images reproduced byte for byte: {not rep} {rep}")
        ok &= not rep
        dist = sum(float(sk[n]["distortion"]) for n in sk) / sum(float(sr[n]["distortion"]) for n in sk)
        chg = sum(int(sk[n]["changes"]) for n in sk) / sum(int(sr[n]["changes"]) for n in sk)
        print(f"random-key / fixed-key over the set: distortion {dist:.4f}, changes {chg:.4f}")
        print(f"decode, {len(names5)} images of the full set:")
        ok &= decode_checks(names5, RK / CODE, fs)
    print("ALL CHECKS PASS" if ok else "CHECK FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
