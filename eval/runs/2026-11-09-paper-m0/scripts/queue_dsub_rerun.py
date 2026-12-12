"""Re-run every ensemble (FLD) detector the paper uses under the one-d_sub rule (2026-12-10).

Maintainer form 2026-12-10 ("All paper tables"): about 140 result files still carry the per-arm
d_sub search of the campaign before 2026-12-01, which moves paired differences by up to ~0.01
(RESULTS.md §13). detect.py's default since 2026-12-01 is the rule: d_sub searched once on the
reference (first) arm and reused for every arm. This driver takes the detector jobs of the
campaign queues (their DETECT lists, so the features, names lists and arms are exactly those of the
original runs), keeps the ensemble ones, and runs them again with outputs redirected to
results/dsub_rule/ and scores/dsub_rule/. The old files stay untouched for comparison.

Order (paper priority): M1 rich (DCTR, GFR, DCTR+GFR incl. UERD and juni-dmatch), SCA-GFR, M3, M4,
M2 at QF75 (QF92 is m2qf_*, already under the rule), QF95 (M5), QF95 coding loss.

Left out: dctr10k_val_p4000 (validation only); dctrgfr10k_dmatch_* (superseded by
results/dctrgfr10k_rule_*, run_dsub_rule.sh); every M2 job but the QF75 grid m2_si75_*: the
QF92 / QF95 sets (si92, gP, gD, og*, rs95) were re-run with the right quantisation steps AND the
rule as m2qf_* (queue_m2qf.py, 2026-12-01), so the old runs are superseded (found by the claims
sheet review 2026-12-10); XGB detectors (hist, 4e: no d_sub).

SCA-GFR runs one detect.py per arm (each arm has its own cover features, computed with that arm's
costs), so the rule is applied by hand: the release's run searches d_sub, the other arms get
--ens-dsub <that value>, then campaign_stats.py pairs them as queue_rich.py did.

Resumable: a job is skipped when its output JSON exists. One job at a time, nice 19 (launch with
nohup nice -n 19). Log: campaign/logs/dsub_rerun.log, per job campaign/logs/dsub_rerun/<name>.log.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

SC = Path(__file__).resolve().parent
sys.path.insert(0, str(SC))

import queue_rich as qr  # noqa: E402
import queue_m3 as q3  # noqa: E402
import queue_m4 as q4  # noqa: E402
import queue_m2 as q2  # noqa: E402
import queue_qf95 as q95  # noqa: E402
import queue_qf95_cl as q95cl  # noqa: E402

RUN = SC.parent
RES = RUN / "results"
SCO = RUN / "scores"
OUT_RES = RES / "dsub_rule"
OUT_SCO = SCO / "dsub_rule"
CAMP = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign")
LOG = CAMP / "logs" / "dsub_rerun.log"
JLOG = CAMP / "logs" / "dsub_rerun"
THREADS = int(os.environ.get("DSUB_THREADS", "12"))
SKIP = {"dctr10k_val_p4000", "dctrgfr10k_dmatch_p0500", "dctrgfr10k_dmatch_p1000"}


def log(msg: str) -> None:
    line = f"{dt.datetime.now():%Y-%m-%dT%H:%M:%S} {msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def arg(cmd: list[str], flag: str) -> str | None:
    return cmd[cmd.index(flag) + 1] if flag in cmd else None


def redirect(cmd: list[str]) -> tuple[list[str], str]:
    c = list(cmd)
    out = Path(arg(c, "--out"))
    name = out.stem
    c[c.index("--out") + 1] = str(OUT_RES / out.name)
    s = Path(arg(c, "--scores"))
    c[c.index("--scores") + 1] = str(OUT_SCO / s.name)
    return c, name


def ens_jobs(mod, label: str) -> list[tuple[str, list[str], dict]]:
    jobs = []
    for j in mod.DETECT:
        try:
            cmd = j.cmd()
        except Exception as e:  # a names list that cannot be built: report, skip
            log(f"SKIP {label}/{j.name}: cmd() failed: {e}")
            continue
        if "detect.py" not in " ".join(cmd) or arg(cmd, "--models") != "ens":
            continue
        c, name = redirect(cmd)
        if name in SKIP or (mod is q2 and not name.startswith("m2_si75_")):
            continue
        jobs.append((name, c, dict(getattr(j, "env", {}) or {})))
    return jobs


def env_for(extra: dict) -> dict:
    e = dict(os.environ)
    t = str(THREADS)
    e.update(OMP_NUM_THREADS=t, OPENBLAS_NUM_THREADS=t, MKL_NUM_THREADS=t, VECLIB_MAXIMUM_THREADS=t)
    e.update({k: v for k, v in extra.items() if k not in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                          "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")})
    return e


def run(name: str, cmd: list[str], extra: dict) -> bool:
    out = Path(arg(cmd, "--out")) if "--out" in cmd else None
    if out is not None and out.exists() and out.stat().st_size > 0:
        return True
    t0 = time.time()
    log(f"START {name}")
    with (JLOG / f"{name}.log").open("a") as f:
        rc = subprocess.call(["nice", "-n", "19", *cmd], stdout=f, stderr=subprocess.STDOUT, env=env_for(extra))
    mins = (time.time() - t0) / 60
    ok = rc == 0 and (out is None or out.exists())
    log(f"{'DONE' if ok else 'FAIL'} {name} in {mins:.1f} min (rc {rc})")
    return ok


def sca_code(code: str) -> None:
    """SCA-GFR at one payload: the release searches d_sub, the other arms reuse it, then pair."""
    by_arm = {}
    for name, c, e in ens_jobs(qr, "rich"):
        if name.startswith(f"sca10k_{code}_"):
            by_arm[name.split("_", 2)[2]] = (name, c, e)
    if "phasm" not in by_arm:
        log(f"SKIP sca {code}: no release job")
        return
    name, c, e = by_arm["phasm"]
    if not run(name, c, e):
        return
    js = json.loads(Path(arg(c, "--out")).read_text())
    dsub = js.get("ens_dsub_ref")
    if not dsub:
        log(f"FAIL sca {code}: no ens_dsub_ref in {name}")
        return
    for arm in qr.ARMS4:
        if arm == "phasm" or arm not in by_arm:
            continue
        n2, c2, e2 = by_arm[arm]
        run(n2, c2 + ["--ens-dsub", str(dsub)], e2)
    pair_out = OUT_RES / f"sca10k_{code}.json"
    if not pair_out.exists():
        run(f"sca10k_{code}_pair", [qr.PY, str(SC / "campaign_stats.py"), str(OUT_SCO / f"sca10k_{code}"),
                                    str(pair_out), "--arms", ",".join(qr.ARMS4), "--models", "ens"], {})


def main() -> None:
    for d in (OUT_RES, OUT_SCO, JLOG):
        d.mkdir(parents=True, exist_ok=True)
    rich = [j for j in ens_jobs(qr, "rich") if not j[0].startswith("sca10k_")]
    blocks = [("M1 rich", rich), ("M3", ens_jobs(q3, "m3")), ("M4", ens_jobs(q4, "m4")),
              ("M2 QF75", ens_jobs(q2, "m2")), ("QF95", ens_jobs(q95, "qf95")),
              ("QF95 coding loss", ens_jobs(q95cl, "qf95cl"))]
    total = sum(len(b) for _, b in blocks) + 3 * len(qr.ARMS4) + 3
    log(f"queue start: {total} jobs (incl. SCA-GFR {3 * len(qr.ARMS4)} + 3 pairs), threads {THREADS}")
    for label, jobs in blocks[:1]:
        log(f"block {label}: {len(jobs)} jobs")
        for name, c, e in jobs:
            run(name, c, e)
    log("block SCA-GFR")
    for code in ("p2000", "p1000", "p0500"):
        sca_code(code)
    for label, jobs in blocks[1:]:
        log(f"block {label}: {len(jobs)} jobs")
        for name, c, e in jobs:
            run(name, c, e)
    log("DSUB RERUN DONE")


if __name__ == "__main__":
    if "--list" in sys.argv:
        for mod, lab in ((qr, "rich"), (q3, "m3"), (q4, "m4"), (q2, "m2"), (q95, "qf95"), (q95cl, "qf95cl")):
            js = ens_jobs(mod, lab)
            print(lab, len(js), [n for n, _, _ in js])
        sys.exit(0)
    main()
