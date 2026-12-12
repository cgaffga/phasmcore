"""Frame-exact Ghost stego sets with shadow messages (paper plan M3 and M4).

Conventions are gen_exact.py's (P2) and its helpers are imported from it: payload =
embedded frame bits m per non-zero luminance AC coefficient of the cover (bpnzAC), the
message length searched against the release's own Brotli + frame code (`frame_size`
helper), three alphabets, PHASM_DETERMINISTIC_SEED=2026, one rayon thread, the primary
asserted from the encoder's stats line (PHASM_GHOST_V3_STATS `m=`).

What a shadow embeds (core 0.6 = P1 source):
  - shadow frame = [len 2][salt 16][nonce 12][ciphertext P+16] = 46 + P bytes, P = the
    same compressed payload size the primary's frame uses (shadow_layer.rs
    SHADOW_FRAME_OVERHEAD_V1 / build_shadow_frame; ShadowFrame::new, ghost/shadow.rs);
  - RS-coded with parity 4 per block of <= 251 data bytes, and the STC embeds the RS-coded
    bits: m_shadow = 8 * rs_len(46 + P) with rs_len(F) = F + 4 * ceil(F / 251)
    (ShadowFrame::rs_bits, shadow_bits_for_plaintext, ecc::rs_encoded_len_with_parity).
  The encoder sums exactly these (primary frame bits + every shadow's RS-coded bits) for
  its shadow width, and the capacity bands bound the same total (pipeline.rs
  shadows_encode_body `all_bits`; capacity.rs bands_for / shadow_frames_bits). So the
  total m of an image = primary frame bits + sum of the shadows' RS-coded bits.
  The stats line reports the primary only; P comes from the frame_size helper
  (P = bits / 8 - 50, the same core function), so every shadow's m is exact by
  construction, and a decode of the exact message (--verify) confirms it.
  One RS block (P <= 205): m_shadow = 8 * (50 + P), the same as a primary of that P.

Arms (one invocation = one arm at one payload; arm = sh<K>, K = number of shadows, 0..8):
  M3 (outsider), --total p: every arm carries the same total m = 8 * round(p * nzAC / 8).
    Each shadow gets an equal share of floor(total_bytes / (K + 1)) (or --shadow-share f
    of the total, f <= 1/(K+1)), rounded DOWN to an RS-coded size a shadow frame can have
    (RS block edges skip 4 sizes per 255); the primary takes the rest, so the total is
    exact and the primary is never smaller than a shadow (core makes the largest message
    the primary; with these sizes no swap happens, asserted).
    Code p<NNNN> (NNNN = round(p * 10000)), e.g. sh1/p0500.
    Covers are excluded by the most demanding arm of the experiment (--pair-kmax, default
    3): every M3 arm at a payload has the same cover set. sh0 is byte-identical to
    gen_exact.py's release set at p (same message, passphrase and seed) minus those covers.
  M4 (coercer), --primary p1 --shadow-size s: the primary is gen_exact.py's at p1 (same
    message, passphrase, salt and nonce, so the same frame bits in every arm; sh0 is the
    release set at p1). Each of the K shadows has size s: a rate (bpnzAC of RS-coded bits,
    target round(s * nzAC / 8) bytes rounded down to a reachable size) or "<N>B" = a
    compressed payload of N bytes (64B: frame 110 B, RS-coded 114 B = 912 bits).
    Shadow j's message and passphrase do not depend on K, so sh1's shadow is sh2's first.
    Code p<NNNN>-s<SSSS> (rate) or p<NNNN>-b<N> (bytes); sh0 is p<NNNN>.
    "n1 vs n2" of the plan = sh0 vs sh1 (messages counted) or sh1 vs sh2 (shadows counted,
    the naming of the earlier 4e runs): pick by arm.

Capacity rules applied (core enforces only feasibility; these are the apps' rules):
  - one shadow's RS-coded frame <= half the plain maximum: (nzAC // 5 // 2) // 8 bytes
    (capacity.rs shadow_capacity_for); a larger request is clamped (rates) or excluded
    (byte sizes);
  - smallest frames: primary 51 B (empty message), shadow 51 B RS-coded (P = 1);
  - primary's compressed payload >= every shadow's (else core swaps them);
  - total over the apps' maximum nzAC/5 (+ 8 bits) is allowed (M4 sh2 at s = 0.10 with
    p1 = 0.10 is 0.30) but flagged per image (column app_max_ok) and counted.
A cover that misses a rule at this payload is excluded and listed in
<out>/excluded_<arm>_<code>.txt.

Passphrases: the primary's is gen_exact.py's fixed campaign passphrase (byte identity with
the M1 sets); each shadow's is per image, sha256(name | experiment | [arm | p |] slot |
seed). Messages: gen_exact.message_for with a role label in the seed
(name | experiment | arm or size | role).

Note: PHASM_DETERMINISTIC_SEED gives EVERY frame of an encode (primary and shadows) the
same salt and nonce (crypto.rs: a fresh ChaCha8 per encrypt call), hence the same
direction-coin seed; layers own disjoint positions, so this is one keyed coin per
position. Production draws one salt per layer.

Output:
  <out>/<arm>/<code>/<name>.jpg
  <out>/stats_<arm>_<code>.tsv   name nzac p target_m m m_primary k shadow_m shadow_P
                                  msg_len shadow_msg_len changes changes2 shadow_changes
                                  distortion bound w1 w2 lanes app_max_ok
     p = the total rate (M3: the nominal p; M4: m / nzAC as embedded);
     m = m_primary (encoder) + sum(shadow_m); changes/changes2/distortion/bound/w1/w2/lanes
     are the primary's (encoder stats); shadow_changes = changed Y coefficients (cover vs
     stego) - changes. Lists are comma-separated in shadow order (slot 2, 3, ...).
  <out>/excluded_<arm>_<code>.txt, <out>/verify_<arm>_<code>.tsv
Resumable per image: an image counts as done when its JPEG and its row
(<out>/<arm>/.rows_<code>/<name>.tsv) exist and the row's plan matches; writes are atomic.

Usage:
  gen_shadow_exact.py --bin <phasm> --frame-size <frame_size> --covers <dir> --out <root>
      --shadows K (--total p [--shadow-share f] [--pair-kmax 3]
                   | --primary p1 --shadow-size s)
      [--workers 2] [--limit N] [--list names.txt] [--seed 2026] [--verify 20]
"""
from __future__ import annotations

import argparse
import hashlib
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # gen_exact.py (also under python -I)
import jpeglib  # noqa: E402
import numpy as np  # noqa: E402
from gen_exact import FRAME_OVERHEAD, PASSPHRASE, FrameSize, message_for, nzac_of, parse_stats  # noqa: E402

SHADOW_OVERHEAD = 46  # shadow frame without the payload (v1 frame, P <= 65535)
RS_PARITY = 4
RS_K = 255 - RS_PARITY
MIN_FRAME_BYTES = FRAME_OVERHEAD + 1  # empty message: 51 B, primary frame and shadow RS-coded alike
MAX_SHADOWS = 8


def rs_len(f: int) -> int:
    """RS-coded bytes of an f-byte shadow frame (ecc::rs_encoded_len_with_parity, parity 4)."""
    full, rem = divmod(f, RS_K)
    return full * 255 + (rem + RS_PARITY if rem else 0)


def shadow_rs_bytes(p: int) -> int:
    return rs_len(SHADOW_OVERHEAD + p)


def shadow_p_floor(t: int) -> int | None:
    """Largest payload P >= 1 whose RS-coded shadow frame is <= t bytes (None: none fits)."""
    if t < shadow_rs_bytes(1):
        return None
    f = t - RS_PARITY * -(-t // 255)
    while rs_len(f + 1) <= t:
        f += 1
    while rs_len(f) > t:
        f -= 1
    return f - SHADOW_OVERHEAD


def shadow_cap_bytes(nz: int) -> int:
    """Largest RS-coded shadow frame the apps allow: half the plain maximum nzAC/5."""
    return (nz // 5 // 2) // 8


def code4(x: float) -> str:
    return f"{int(round(x * 10000)):04d}"


def parse_size(s: str) -> tuple[str, float]:
    s = s.strip()
    if s.upper().endswith("B"):
        return ("bytes", int(s[:-1]))
    return ("rate", float(s))


def passphrase_for(label: str) -> str:
    return "sh-" + hashlib.sha256(label.encode()).hexdigest()[:24]


class Plan:
    """The sizes of one image: primary frame bytes, shadows' payload bytes (P)."""

    def __init__(self, primary_bytes: int, shadow_p: list[int]):
        self.primary_bytes = primary_bytes
        self.shadow_p = shadow_p
        self.shadow_bytes = [shadow_rs_bytes(p) for p in shadow_p]

    @property
    def total_bits(self) -> int:
        return 8 * (self.primary_bytes + sum(self.shadow_bytes))


def m3_plan(nz: int, p: float, k: int, share: float | None) -> tuple[Plan | None, str]:
    total = int(round(p * nz / 8))
    if k == 0:
        if p * nz < 8 * MIN_FRAME_BYTES - 4:  # gen_exact's rule
            return None, "primary below the smallest frame"
        return Plan(total, []), ""
    f = share if share is not None else 1.0 / (k + 1)
    t = min(int(f * total), shadow_cap_bytes(nz))
    sp = shadow_p_floor(t)
    if sp is None:
        return None, "shadow below the smallest shadow frame (51 B)"
    primary = total - k * shadow_rs_bytes(sp)
    if primary < MIN_FRAME_BYTES:
        return None, "primary below the smallest frame"
    if primary - FRAME_OVERHEAD < sp:
        return None, "a shadow would be larger than the primary (swap)"
    return Plan(primary, [sp] * k), ""


def m4_plan(nz: int, p1: float, k: int, size: tuple[str, float]) -> tuple[Plan | None, str]:
    if p1 * nz < 8 * MIN_FRAME_BYTES - 4:
        return None, "primary below the smallest frame"
    primary = int(round(p1 * nz / 8))
    if k == 0:
        return Plan(primary, []), ""
    kind, v = size
    cap = shadow_cap_bytes(nz)
    if kind == "bytes":
        sp = int(v)
        if shadow_rs_bytes(sp) > cap:
            return None, "shadow over the single-shadow maximum (nzAC/10)"
    else:
        sp = shadow_p_floor(min(int(round(v * nz / 8)), cap))
        if sp is None:
            return None, "shadow below the smallest shadow frame (51 B)"
    if max(primary - FRAME_OVERHEAD, 1) < sp:
        return None, "a shadow would be larger than the primary (swap)"
    return Plan(primary, [sp] * k), ""


def y_coefs(path: Path) -> np.ndarray:
    return jpeglib.read_dct(str(path)).Y


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bin", required=True)
    ap.add_argument("--frame-size", required=True)
    ap.add_argument("--covers", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--shadows", required=True, type=int, help=f"number of shadows K, 0..{MAX_SHADOWS}")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--total", type=float, help="M3: total frame rate p (bpnzAC)")
    g.add_argument("--primary", type=float, help="M4: primary frame rate p1 (bpnzAC)")
    ap.add_argument("--shadow-size", help="M4: each shadow's size, a rate (0.025) or bytes of payload (64B)")
    ap.add_argument("--shadow-share", type=float, help="M3: each shadow's share of the total (default 1/(K+1))")
    ap.add_argument("--pair-kmax", type=int, default=3, help="M3: exclude covers the K=kmax arm cannot carry")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--list", type=Path, help="file with cover names (one per line), else all covers")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--verify", type=int, default=20, help="decode every message of N images (-1: all, 0: none)")
    a = ap.parse_args()

    k = a.shadows
    if not 0 <= k <= MAX_SHADOWS:
        ap.error(f"--shadows must be 0..{MAX_SHADOWS}")
    if a.total is not None:
        exp = "m3"
        if a.shadow_size:
            ap.error("--shadow-size is for M4 (--primary)")
        if a.shadow_share is not None and k and a.shadow_share > 1.0 / (k + 1) + 1e-12:
            ap.error("--shadow-share > 1/(K+1): a shadow would be larger than the primary")
        code = "p" + code4(a.total) + (f"-f{code4(a.shadow_share)}" if a.shadow_share is not None else "")
        kk = sorted({k, max(k, a.pair_kmax)})

        def plan_of(nz):
            for kx in kk:  # the most demanding arm decides the exclusion
                pl, why = m3_plan(nz, a.total, kx, a.shadow_share)
                if pl is None:
                    return None, why + (f" in the K={kx} arm" if kx != k else "")
            return m3_plan(nz, a.total, k, a.shadow_share)
    else:
        exp = "m4"
        if k and not a.shadow_size:
            ap.error("--shadow-size is required with --primary and K > 0")
        size = parse_size(a.shadow_size) if a.shadow_size else None
        if size and size[0] == "rate" and size[1] > a.primary + 1e-12:
            ap.error("shadow rate > primary rate: core would make the shadow the primary")
        scode = "" if not k else (f"-s{code4(size[1])}" if size[0] == "rate" else f"-b{int(size[1])}")
        code = "p" + code4(a.primary) + scode

        def plan_of(nz):
            return m4_plan(nz, a.primary, k, size)

    arm = f"sh{k}"
    if a.list:
        names = [ln.strip() for ln in a.list.read_text().splitlines() if ln.strip()]
        covers = [a.covers / n for n in names]
    else:
        covers = sorted(a.covers.glob("*.jpg"))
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
    set_dir = a.out / arm / code
    rows_dir = a.out / arm / f".rows_{code}"
    set_dir.mkdir(parents=True, exist_ok=True)
    rows_dir.mkdir(parents=True, exist_ok=True)

    # sequential: jpeglib (libjpeg via ctypes) aborts when called from several threads
    nz = {c: nzac_of(c) for c in covers}

    def messages(c: Path, pl: Plan):
        """(primary message, [(shadow message, passphrase)]) and their frame_size bits."""
        if exp == "m4" or k == 0:
            # gen_exact.py's primary at this rate: byte-identical to the release set
            p = a.primary if exp == "m4" else a.total
            prim = message_for(fs, c.stem, p, a.seed, 8 * pl.primary_bytes)
        else:
            prim = message_for(fs, f"{c.stem}|{exp}|{arm}|primary", a.total, a.seed, 8 * pl.primary_bytes)
        sh = []
        for j, sp in enumerate(pl.shadow_p):
            slot = j + 2
            if exp == "m3":
                lab = f"{c.stem}|m3|{arm}|{a.total:.6f}|shadow{slot}"
                pw = passphrase_for(f"{lab}|{a.seed}")
                rate = a.total
            else:  # independent of K: sh1's shadow is sh2's first
                lab = f"{c.stem}|m4|{code.split('-', 1)[1]}|shadow{slot}"
                pw = passphrase_for(f"{c.stem}|m4|shadow{slot}|{a.seed}")
                rate = size[1] if size[0] == "rate" else 0.0
            msg = message_for(fs, lab, rate, a.seed, 8 * (FRAME_OVERHEAD + sp))
            sh.append((msg, pw))
        return prim, sh

    def plan_key(pl: Plan) -> str:
        return f"{8 * pl.primary_bytes}|{','.join(map(str, pl.shadow_p))}"

    def job(c: Path):
        t0 = time.time()
        pl, why = plan_of(nz[c])
        dst = set_dir / (c.stem + ".jpg")
        row_f = rows_dir / (c.stem + ".tsv")
        if pl is None:
            for f in (dst, row_f):
                if f.exists():
                    f.unlink()
            return dict(c=c, excluded=why)
        if dst.exists() and row_f.exists():
            row = row_f.read_text().rstrip("\n").split("\t")
            if row[-1] == plan_key(pl):
                return dict(c=c, row=row[:-1], resumed=True, pl=pl)
        prim, sh = messages(c, pl)
        # sizes from the release's own payload code (frame_size = 8 * (50 + P))
        p_prim_bits = fs.bits(prim)
        p_sh = [fs.bits(m) // 8 - FRAME_OVERHEAD for m, _ in sh]
        tmp = set_dir / f".{c.stem}.tmp.jpg"
        cmd = [a.bin, "encode", str(c), "--mode", "ghost", "-o", str(tmp), "-m", prim, "-p", PASSPHRASE, "--quiet"]
        for j, (m, pw) in enumerate(sh):
            cmd += [f"--shadow-message-{j + 2}", m, f"--shadow-passphrase-{j + 2}", pw]
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if r.returncode != 0:
            if tmp.exists():
                tmp.unlink()
            return dict(c=c, err=f"FAIL {r.stderr.strip()[:200]}")
        st = parse_stats(r.stderr)
        return dict(c=c, pl=pl, prim=prim, sh=sh, p_prim_bits=p_prim_bits, p_sh=p_sh, st=st, tmp=tmp, dst=dst,
                    row_f=row_f, secs=time.time() - t0)

    def finish(res) -> tuple[list | None, str | None]:
        """Main thread: assertions, shadow change count (jpeglib), atomic rename + row."""
        c, pl, st = res["c"], res["pl"], res["st"]
        n = nz[c]
        m_prim = int(st.get("m", -1))
        sh_bits = [8 * shadow_rs_bytes(p) for p in res["p_sh"]]
        m = m_prim + sum(sh_bits)
        errs = []
        # the primary: the encoder's own m (a swap would show the largest shadow's frame here)
        if m_prim != res["p_prim_bits"] or abs(m_prim - 8 * pl.primary_bytes) > 8:
            errs.append(f"primary m={m_prim} frame_size={res['p_prim_bits']} want {8 * pl.primary_bytes}")
        for j, (b, want) in enumerate(zip(sh_bits, pl.shadow_bytes)):
            if abs(b - 8 * want) > 8:
                errs.append(f"shadow{j + 2} m={b} want {8 * want}")
        if res["p_sh"] and max(res["p_sh"]) > m_prim // 8 - FRAME_OVERHEAD:
            errs.append("a shadow is larger than the primary (core swaps them)")
        if exp == "m3" and abs(m - a.total * n) > 8:
            errs.append(f"total m={m} want {a.total * n:.1f}")
        if exp == "m4" and abs(m_prim - a.primary * n) > 8:
            errs.append(f"primary m={m_prim} want {a.primary * n:.1f}")
        cy, sy = y_coefs(c), y_coefs(res["tmp"])
        diff = int(np.count_nonzero(cy != sy))
        changes = int(st.get("changes", -1))
        shadow_changes = diff - changes
        if (k == 0 and shadow_changes != 0) or (k > 0 and shadow_changes <= 0):
            errs.append(f"Y changes {diff} vs primary changes {changes}")
        app_ok = int(m <= n // 5 + 8)
        p_label = a.total if exp == "m3" else m / n
        row = [c.stem, n, f"{p_label:.4f}", pl.total_bits, m, m_prim, k, ",".join(map(str, sh_bits)),
               ",".join(map(str, res["p_sh"])), len(res["prim"]), ",".join(str(len(x)) for x, _ in res["sh"]),
               changes, st.get("changes2"), shadow_changes, st.get("distortion"), st.get("bound"), st.get("w1"),
               st.get("w2"), st.get("lanes"), app_ok]
        row = [str(x) for x in row]
        if errs:
            res["tmp"].unlink()
            return None, "MISS " + "; ".join(errs)
        os.replace(res["tmp"], res["dst"])
        tmp_row = res["row_f"].with_suffix(".tmp")
        tmp_row.write_text("\t".join(row + [plan_key(pl)]) + "\n")
        os.replace(tmp_row, res["row_f"])
        return row, None

    rows, excluded, bad, secs, resumed = [], [], [], [], 0
    with ThreadPoolExecutor(a.workers) as ex:
        for res in ex.map(job, covers):
            if "excluded" in res:
                excluded.append((res["c"].stem, res["excluded"]))
            elif "err" in res:
                bad.append((res["c"].stem, res["err"]))
            elif res.get("resumed"):
                rows.append(res["row"])
                resumed += 1
            else:
                row, err = finish(res)
                if err:
                    bad.append((res["c"].stem, err))
                else:
                    rows.append(row)
                    secs.append(res["secs"])

    key = lambda s: (len(s), s)  # noqa: E731  (numeric names sort like the covers)
    (a.out / f"excluded_{arm}_{code}.txt").write_text("".join(f"{n}\n" for n, _ in sorted(excluded, key=lambda e: key(e[0]))))
    reasons: dict[str, int] = {}
    for _, w in excluded:
        reasons[w] = reasons.get(w, 0) + 1
    rows.sort(key=lambda r: key(r[0]))
    header = ("name\tnzac\tp\ttarget_m\tm\tm_primary\tk\tshadow_m\tshadow_P\tmsg_len\tshadow_msg_len\tchanges\t"
              "changes2\tshadow_changes\tdistortion\tbound\tw1\tw2\tlanes\tapp_max_ok\n")
    with open(a.out / f"stats_{arm}_{code}.tsv", "w") as f:
        f.write(header)
        for r in rows:
            f.write("\t".join(r) + "\n")
    over = sum(1 for r in rows if r[-1] == "0")
    print(f"{set_dir}: {len(rows)} encoded ({resumed} resumed), {len(excluded)} excluded, "
          f"{len(bad)} failed or missed, {over} over the apps' maximum nzAC/5"
          + (f", {np.mean(secs):.2f} s/image/worker" if secs else ""))
    for w, n_ in sorted(reasons.items()):
        print(f"   excluded: {n_} x {w}")
    for b in bad[:20]:
        print("  ", *b)

    # Verify: decode every message (primary and each shadow) of a seeded sample of images.
    if a.verify and rows:
        names = [r[0] for r in rows]
        if a.verify > 0:
            random.Random(f"verify|{arm}|{code}|{a.seed}").shuffle(names)
            names = sorted(names[: a.verify], key=key)
        denv = {kk_: v for kk_, v in env.items() if kk_ not in ("PHASM_GHOST_V3_STATS", "PHASM_DETERMINISTIC_SEED")}
        by_name = {c.stem: c for c in covers}

        def vjob(name):
            c = by_name[name]
            pl, _ = plan_of(nz[c])
            prim, sh = messages(c, pl)
            out = []
            for slot, (msg, pw) in [(1, (prim, PASSPHRASE))] + [(j + 2, x) for j, x in enumerate(sh)]:
                r = subprocess.run([a.bin, "decode", str(set_dir / (name + ".jpg")), "-p", pw, "--quiet"],
                                   capture_output=True, text=True, env=denv)
                out.append((name, slot, int(r.returncode == 0 and r.stdout == msg)))
            return out

        t0 = time.time()
        with ThreadPoolExecutor(a.workers) as ex:
            vres = [x for out in ex.map(vjob, names) for x in out]
        with open(a.out / f"verify_{arm}_{code}.tsv", "w") as f:
            f.write("name\tslot\tok\n")
            for v in vres:
                f.write("\t".join(map(str, v)) + "\n")
        nok = sum(v[2] for v in vres)
        print(f"verify: {len(names)} images, {nok}/{len(vres)} messages decoded exactly "
              f"({sum(1 for v in vres if v[1] == 1 and v[2])} primaries, "
              f"{sum(1 for v in vres if v[1] > 1 and v[2])} shadows), {time.time() - t0:.1f} s")
        if nok != len(vres):
            for v in vres:
                if not v[2]:
                    print("   decode failed:", *v[:2])
            return 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
