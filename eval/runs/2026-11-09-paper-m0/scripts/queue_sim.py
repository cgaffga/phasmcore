"""Second overnight queue (2026-11-09 -> 10): the J-UNIWARD (two cost definitions) and UERD
arms at the same bits per image as the release's sets, at 0.20 / 0.10 / 0.05, with features
and detectors. Same cutoff and markers as queue_night.py (imported).
"""
from __future__ import annotations

import threading

import queue_night as q

SIM = ["juni-pub", "juni-same", "uerd"]
CODES = ["p2000", "p1000", "p0500"]
sim_finished = threading.Event()
EST_GEN = {"juni-pub": 75, "juni-same": 75, "uerd": 25}  # minutes per 1500-image set under load


def lane_gen() -> None:
    for code in CODES:
        for arm in SIM:
            out = q.SETS / arm
            ok = q.run(f"sim_{arm}_{code}", EST_GEN[arm], [q.setdone("phasm", code)],
                       [q.PY, str(q.SC / "gen_sim_exact.py"), "--arm", arm, "--covers", str(q.COV1500),
                        "--phasm-set", str(q.SETS / "phasm"), "--out", str(out), "--codes", code, "--workers", "6"])
            if ok:
                (out / code).mkdir(parents=True, exist_ok=True)
                (out / code / "DONE").write_text("ok\n")
    sim_finished.set()
    q.log("sim gen lane finished")


def lane_extract() -> None:
    for code in CODES:
        for arm in SIM:
            d = q.gfr_dir(arm, code)
            d.mkdir(parents=True, exist_ok=True)
            if not (d / "cover").exists():
                (d / "cover").symlink_to(q.GFR_COVER)
            q.run(f"gfr_{arm}_{code}", 40, [q.setdone(arm, code)],
                  [q.PY, q.EXTRACT, "--cover-dir", str(q.COVJPEG), "--stego-dir", str(q.SETS / arm / code),
                   "--out-dir", str(d), "--workers", "6"], giveup=sim_finished.is_set)
            q.run(f"hist_{arm}_{code}", 6, [q.setdone(arm, code)],
                  [q.PY, str(q.SC / "hist_features.py"), str(q.SETS / arm / code), str(q.hist_dir(arm, code)),
                   "--workers", "4"], giveup=sim_finished.is_set)
    q.extract_finished.set()  # this process's own event: lets its detect lane give up
    q.log("sim extract lane finished")


def lane_detect() -> None:
    for code in CODES:
        q.detect_jobs("sim", code, ["phasm", *SIM])
    q.log("sim detect lane finished")


def main() -> None:
    q.log("sim queue start")
    ts = [threading.Thread(target=f) for f in (lane_gen, lane_extract, lane_detect)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    q.log("SIM QUEUE ALL DONE")


if __name__ == "__main__":
    main()
