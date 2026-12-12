"""Third queue (2026-11-10 early morning): J-UNIWARD simulated at the release's own distortion
(gen_sim_dmatch.py) at 0.20, then features and detectors against the release and `juni-same`.
Sequential, same cutoff (09:30) and markers as queue_night.py (imported).
"""
from __future__ import annotations

import queue_night as q

ARM, CODE = "juni-dmatch", "p2000"


def main() -> None:
    q.log("dmatch queue start")
    out = q.SETS / ARM
    if q.run(f"sim_{ARM}_{CODE}", 40, [q.setdone("phasm", CODE)],
             [q.PY, str(q.SC / "gen_sim_dmatch.py"), "--covers", str(q.COV1500), "--phasm-set",
              str(q.SETS / "phasm"), "--out", str(out), "--codes", CODE, "--workers", "6"]):
        (out / CODE / "DONE").write_text("ok\n")
    q.extract_jobs(ARM, CODE)
    q.extract_finished.set()
    q.detect_jobs("dmatch", CODE, ["phasm", "juni-same", ARM])
    q.log("DMATCH QUEUE ALL DONE")


if __name__ == "__main__":
    main()
