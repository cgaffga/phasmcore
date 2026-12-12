"""Frame-exact Ghost stego sets for the paper campaign (plan P2).

Payload p is the number of embedded frame bits m per non-zero AC coefficient of the
cover's luminance (bpnzAC). For every cover and p the message is sized so that the
frame the encoder embeds is round(p * nzAC / 8) bytes, i.e. m is within one byte of
p * nzAC. The script asserts that per image from the encoder's own stats line
(PHASM_GHOST_V3_STATS `m=`) and exits non-zero if any image misses.

Message: a prefix of a random printable-ASCII string (0x20..0x7E, first character
alphanumeric so the CLI never reads it as a flag) seeded by
sha256(cover name | p | seed). Its length is searched against the core's own frame
size (`frame_size` helper = 8 * (50 + phasm_core::compressed_payload_size(text)),
linked to the same core release as the binary under test).

Passphrase: PASSPHRASE for every image (default), or with --passphrase-seed S one passphrase
per image, passphrase_for(stem, S) = the first 32 hex digits of
sha256("phasm-paper-campaign/random-key|<S>|<cover stem>") (added 2026-12-10 for the
random-key SRNet check: the passphrase alone sets the keyed order, the pairs and the STC
matrices; the message, the frame size and PHASM_DETERMINISTIC_SEED's salt/nonce stay as
without the flag). The passphrases are also written to <root>/passphrases_<code>.tsv.

Usage:
  gen_exact.py --bin <phasm> --frame-size <frame_size> --covers <dir> --out <root>
               --payloads 0.02 0.05 ... [--workers 6] [--limit N] [--list names.txt]
               [--si-qf 92 --si-ref <cover jpeg dir>]   # PNG/PGM precovers, Deep Cover path
               [--passphrase-seed S]                    # one passphrase per image
Env passed through to the encoder (e.g. ablation knobs PHASM_V31_ROUNDED=1).

Covers with p * nzAC below the smallest frame (the empty message, 408 bits) cannot carry
p; they are excluded at that payload and listed in <root>/excluded_p<NNNN>.txt.

Output: <root>/p<NNNN>/<stem>.jpg (NNNN = round(p * 10000)) and <root>/stats_p<NNNN>.tsv
with columns: name nzac p target_m m msg_len changes changes2 distortion bound w1 w2 lanes
"""
from __future__ import annotations

import argparse
import hashlib
import os
import random
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jpeglib
import numpy as np

PASSPHRASE = "phasm-paper-campaign"
PRINTABLE = "".join(chr(c) for c in range(0x20, 0x7F))
ALNUM = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
FRAME_OVERHEAD = 50


def passphrase_for(stem: str, seed: int) -> str:
    """The per-image passphrase of --passphrase-seed (random key per image, reproducible)."""
    return hashlib.sha256(f"phasm-paper-campaign/random-key|{seed}|{stem}".encode()).hexdigest()[:32]


def nzac_of(jpeg_path: Path) -> int:
    dct = jpeglib.read_dct(str(jpeg_path))
    y = dct.Y
    return int(np.count_nonzero(y)) - int(np.count_nonzero(y[..., 0, 0]))


class FrameSize:
    """A persistent frame_size helper process per thread."""

    def __init__(self, exe: str):
        self.exe = exe
        self.local = threading.local()

    def bits(self, text: str) -> int:
        p = getattr(self.local, "p", None)
        if p is None:
            p = subprocess.Popen([self.exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
            self.local.p = p
        p.stdin.write(text + "\n")
        p.stdin.flush()
        return int(p.stdout.readline())


ALPHABETS = (PRINTABLE, ALNUM, "0123456789abcdef")


def message_for(fs: FrameSize, name: str, p: float, seed: int, target_bits: int) -> str:
    """A prefix of a seeded random string whose frame is exactly target_bits.

    Brotli's output size skips some values as the text grows, and which ones depends on
    the alphabet (checked 2026-11-09: with all 95 printable characters 172, 174, 175, 178
    and 322-329 payload bytes are never produced; with the 62 alphanumerics every size
    from 1 to 329 is). Attempts cycle through three alphabets with fresh seeds (attempt k
    in the seed), 48 in all. Falls back to the closest frame found (the caller asserts)."""
    if fs.bits("") >= target_bits:
        return ""
    best_msg, best_err = "", None
    for k in range(48):
        alphabet = ALPHABETS[k % len(ALPHABETS)]
        rng = random.Random(hashlib.sha256(f"{name}|{p:.6f}|{seed}|{k}".encode()).digest())
        # first character alphanumeric: a value starting with '-' would be read as a CLI flag
        base = rng.choice(ALNUM) + "".join(rng.choice(alphabet) for _ in range(target_bits // 8 * 3 + 64))
        lo, hi = 0, len(base)
        while lo < hi:  # smallest L with bits(L) >= target (bits is near-monotone in L)
            mid = (lo + hi) // 2
            if fs.bits(base[:mid]) >= target_bits:
                hi = mid
            else:
                lo = mid + 1
        for L in range(max(0, lo - 12), min(len(base), lo + 12) + 1):
            err = abs(fs.bits(base[:L]) - target_bits)
            if best_err is None or err < best_err:
                best_msg, best_err = base[:L], err
            if err == 0:
                return best_msg
    return best_msg


def parse_stats(stderr: str) -> dict:
    line = [ln for ln in stderr.splitlines() if ln.startswith("v3stats")]
    if not line:
        return {}
    out = {}
    for tok in line[-1].split()[2:]:
        k, v = tok.split("=")
        out[k] = v
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--frame-size", required=True)
    ap.add_argument("--covers", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--payloads", required=True, type=float, nargs="+")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--list", type=Path, help="file with cover names (one per line), else all covers")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--si-qf", help="covers are PNG/PGM precovers: Deep Cover encode at this QF")
    ap.add_argument("--si-ref", type=Path, help="dir with the cover JPEGs the writer makes (nzAC source)")
    ap.add_argument("--passphrase-seed", type=int, default=None,
                    help="one passphrase per image, passphrase_for(stem, seed); default: PASSPHRASE for all")
    a = ap.parse_args()

    if a.list:
        names = [ln.strip() for ln in a.list.read_text().splitlines() if ln.strip()]
        covers = [a.covers / n for n in names]
    else:
        pat = ("*.png", "*.pgm") if a.si_qf else ("*.jpg",)
        covers = sorted(c for g in pat for c in a.covers.glob(g))
    if a.limit:
        covers = covers[: a.limit]
    missing = [c for c in covers if not c.exists()]
    if missing:
        print(f"missing covers: {missing[:5]}", file=sys.stderr)
        return 2

    env = dict(os.environ)
    env["PHASM_DETERMINISTIC_SEED"] = str(a.seed)
    env["PHASM_GHOST_V3_STATS"] = "1"
    env.setdefault("PHASM_TMP", "/Volumes/EXTDISK/tmp/phasm")
    env.setdefault("RAYON_NUM_THREADS", "1")
    fs = FrameSize(a.frame_size)

    def ref_jpeg(c: Path) -> Path:
        return (a.si_ref / (c.stem + ".jpg")) if a.si_qf else c

    # sequential: jpeglib (libjpeg via ctypes) aborts when called from several threads
    nz = {c: nzac_of(ref_jpeg(c)) for c in covers}

    def job(args):
        c, p = args
        # p = 0: the empty message, the smallest frame (50 + 1 bytes = 408 bits); its rate
        # varies with nzAC (0.0103 on average on BOSSbase QF75), so it is asserted as m = 408
        code = "empty" if p == 0 else f"p{int(round(p * 10000)):04d}"
        d = a.out / code
        d.mkdir(parents=True, exist_ok=True)
        dst = d / (c.stem + ".jpg")
        target_bits = fs.bits("") if p == 0 else 8 * int(round(p * nz[c] / 8))
        if p > 0 and p * nz[c] < fs.bits("") - 4:
            # the cover cannot carry p: even the empty message's frame (408 bits) is larger.
            # Excluded at this payload (listed in excluded_<code>.txt); all arms use the same rule.
            if dst.exists():
                dst.unlink()
            return (code, c.stem, None, "EXCLUDED")
        msg = "" if p == 0 else message_for(fs, c.stem, p, a.seed, target_bits)
        if dst.exists():
            dst.unlink()  # never trust a partial earlier run
        pw = PASSPHRASE if a.passphrase_seed is None else passphrase_for(c.stem, a.passphrase_seed)
        cmd = [a.bin, "encode", str(c), "--mode", "ghost", "-o", str(dst), "-m", msg, "-p", pw, "--quiet"]
        if a.si_qf:
            cmd += ["--qf", a.si_qf]
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if r.returncode != 0:
            return (code, c.stem, None, f"FAIL {r.stderr.strip()[:200]}")
        st = parse_stats(r.stderr)
        m = int(st.get("m", -1))
        ok = (m == target_bits) if p == 0 else abs(m - p * nz[c]) <= 8
        rate = m / nz[c] if p == 0 else p
        row = [c.stem, nz[c], f"{rate:.4f}", target_bits, m, len(msg), st.get("changes"), st.get("changes2"),
               st.get("distortion"), st.get("bound"), st.get("w1"), st.get("w2"), st.get("lanes")]
        return (code, c.stem, row, None if ok else f"MISS m={m} want {target_bits if p == 0 else p * nz[c]:.1f}")

    jobs = [(c, p) for p in a.payloads for c in covers]
    bad = []
    excluded: dict[str, list] = {}
    by: dict[str, list] = {}
    with ThreadPoolExecutor(a.workers) as ex:
        for code, name, row, err in ex.map(job, jobs):
            if err == "EXCLUDED":
                excluded.setdefault(code, []).append(name)
            elif err:
                bad.append((code, name, err))
            if row:
                by.setdefault(code, []).append(row)
    for code, names in excluded.items():
        (a.out / f"excluded_{code}.txt").write_text("".join(f"{n}\n" for n in sorted(names)))
    header = "name\tnzac\tp\ttarget_m\tm\tmsg_len\tchanges\tchanges2\tdistortion\tbound\tw1\tw2\tlanes\n"
    for code, rows in by.items():
        rows.sort(key=lambda r: r[0])
        with open(a.out / f"stats_{code}.tsv", "w") as f:
            f.write(header)
            for r in rows:
                f.write("\t".join(str(x) for x in r) + "\n")
        if a.passphrase_seed is not None:
            with open(a.out / f"passphrases_{code}.tsv", "w") as f:
                f.write(f"# passphrase_for(stem, {a.passphrase_seed}) = sha256('phasm-paper-campaign/random-key|"
                        f"{a.passphrase_seed}|<stem>').hexdigest()[:32]\nname\tpassphrase\n")
                for r in rows:
                    f.write(f"{r[0]}\t{passphrase_for(r[0], a.passphrase_seed)}\n")
    print(f"{a.out}: {sum(len(r) for r in by.values())} encoded, "
          f"{sum(len(v) for v in excluded.values())} excluded (below the smallest frame), {len(bad)} failed or missed")
    for b in bad[:20]:
        print("  ", *b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
