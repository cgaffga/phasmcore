"""G4: STC constraint-height sweep on the release (knob build abl5, PHASM_EVAL_STC_H).
Messages exactly as the campaign's gen_exact.py builds them (same functions imported: seeded
message search against core's frame size, PHASM_DETERMINISTIC_SEED=2026, passphrase
phasm-paper-campaign, one rayon thread). Per image and h: the encoder's own stats line
(distortion = sum of rho of the applied changes, changes, changes2, bound, idle positions), the
wall time of the CLI call (sanity only) and the output's sha256.
Usage: g4_hsweep.py --bin <phasm knob> --names subset.txt --n 300 --hs 9 7 8 10 11 12
                    --payloads 0.05 0.10 0.20 --out <dir> [--workers 2] [--unset]
--unset: run without PHASM_EVAL_STC_H (labelled h 'unset').
Writes <out>/h<H>/p<NNNN>/<name>.jpg and appends to <out>/per_image.tsv (resumable)."""
import argparse, hashlib, json, os, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, "/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0/scripts")
import gen_exact as G  # noqa: E402

C = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign")
FS = C / "tools/frame_size/target/release/frame_size"
COV = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/data/bossbase/jpeg_qf75")
COLS = ["h", "code", "name", "nzac", "target_m", "m", "msg_len", "changes", "changes2", "distortion", "bound",
        "w1", "w2", "lanes", "idle1", "idle2", "secs", "sha256"]

ap = argparse.ArgumentParser()
ap.add_argument("--bin", required=True)
ap.add_argument("--names", required=True, type=Path)
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--hs", nargs="+", required=True)
ap.add_argument("--payloads", nargs="+", type=float, default=[0.05, 0.10, 0.20])
ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--workers", type=int, default=2)
a = ap.parse_args()

names = [ln.strip() for ln in a.names.read_text().split() if ln.strip()][: a.n]
a.out.mkdir(parents=True, exist_ok=True)
tsv = a.out / "per_image.tsv"
done = set()
if tsv.exists():
    for ln in tsv.read_text().splitlines()[1:]:
        f = ln.split("\t")
        done.add((f[0], f[1], f[2]))
else:
    tsv.write_text("\t".join(COLS) + "\n")

# messages: cached per (name, p), exactly gen_exact's (seed 2026)
mcache = a.out / "messages.json"
msgs = json.loads(mcache.read_text()) if mcache.exists() else {}
fs = G.FrameSize(str(FS))
nz = {n: G.nzac_of(COV / f"{n}.jpg") for n in names}
for n in names:
    for p in a.payloads:
        k = f"{n}|{p:.4f}"
        if k not in msgs:
            tb = 8 * int(round(p * nz[n] / 8))
            msgs[k] = [G.message_for(fs, n, p, 2026, tb), tb]
mcache.write_text(json.dumps(msgs))

env0 = dict(os.environ)
env0.update(PHASM_DETERMINISTIC_SEED="2026", PHASM_GHOST_V3_STATS="1", RAYON_NUM_THREADS="1",
            PHASM_TMP="/Volumes/EXTDISK/tmp/phasm")
env0.pop("PHASM_EVAL_STC_H", None)
lock = threading.Lock()


def job(args):
    h, p, n = args
    code = f"p{int(round(p * 10000)):04d}"
    if (h, code, n) in done:
        return None
    msg, tb = msgs[f"{n}|{p:.4f}"]
    d = a.out / f"h{h}" / code
    d.mkdir(parents=True, exist_ok=True)
    dst = d / f"{n}.jpg"
    if dst.exists():
        dst.unlink()
    env = dict(env0)
    if h != "unset":
        env["PHASM_EVAL_STC_H"] = h
    cmd = [a.bin, "encode", str(COV / f"{n}.jpg"), "--mode", "ghost", "-o", str(dst), "-m", msg, "-p", G.PASSPHRASE, "--quiet"]
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    secs = time.perf_counter() - t0
    if r.returncode != 0:
        return f"FAIL {h} {code} {n}: {r.stderr.strip()[:200]}"
    st = G.parse_stats(r.stderr)
    m = int(st.get("m", -1))
    if abs(m - p * nz[n]) > 8:
        return f"MISS {h} {code} {n}: m={m}"
    if h != "unset" and st.get("h") != h:
        return f"HMISMATCH {h} {code} {n}: stats h={st.get('h')}"
    sha = hashlib.sha256(dst.read_bytes()).hexdigest()
    row = [h, code, n, nz[n], tb, m, len(msg), st.get("changes"), st.get("changes2"), st.get("distortion"),
           st.get("bound"), st.get("w1"), st.get("w2"), st.get("lanes"), st.get("idle1"), st.get("idle2"),
           f"{secs:.3f}", sha]
    with lock:
        with open(tsv, "a") as f:
            f.write("\t".join(str(x) for x in row) + "\n")
    return None


for h in a.hs:
    t0 = time.time()
    jobs = [(h, p, n) for p in a.payloads for n in names]
    with ThreadPoolExecutor(a.workers) as ex:
        errs = [e for e in ex.map(job, jobs) if e]
    print(f"{time.strftime('%H:%M:%S')} h={h}: {len(jobs)} jobs, {time.time() - t0:.0f} s, {len(errs)} errors", flush=True)
    for e in errs[:10]:
        print("  ", e, flush=True)
