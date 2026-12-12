"""Off-the-shelf view (plan M1 "aletheia EffNet A/B ... mismatched, inference only"; maintainer form
2026-12-08, optional extras): aletheia's two pretrained EfficientNet-B0 detectors (J-UNIWARD on
ALASKA-2 colour, mixed QF; eval/detectors/run_pretrained_effnet.py, weights in
eval/data/pretrained_models/aletheia), unchanged, on BOSSbase QF75 grayscale: the covers and the
release at 0.05 / 0.10 / 0.20, and J-UNIWARD (published code) at 0.20 as their home ground's
algorithm on our source. 1,000 names of the SRNet split's test part (TensorFlow runs on the CPU here).
Per variant (A, B) and their mean (aletheia uses the two as an ensemble): AUC of the stego probability,
cover vs stego on the same images, 95 % bootstrap CI (campaign_stats.auc_boot), P_E at 0.5.
  python -I scripts/aletheia_offshelf.py [--n 1000]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import campaign_stats as cs  # noqa: E402

EVAL = HERE.parents[2]
C = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign")
SPLIT = HERE.parents[1] / "2026-11-15-paper-srnet" / "split" / "boss10k_srnet_split.json"
ARMS = {"cover": EVAL / "data/bossbase/jpeg_qf75", "phasm-p0500": C / "sets/boss75-10k/phasm/p0500",
        "phasm-p1000": C / "sets/boss75-10k/phasm/p1000", "phasm-p2000": C / "sets/boss75-10k/phasm/p2000",
        "juni-pub-p2000": C / "sets/boss75-10k/juni-pub/p2000"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=HERE.parent / "results" / "aletheia_offshelf.json")
    ap.add_argument("--work", type=Path, default=C / "aletheia", help="symlink dirs and cached per-arm scores")
    a = ap.parse_args()
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(int(os.environ.get("OMP_NUM_THREADS", "6")))
    tf.config.threading.set_inter_op_parallelism_threads(2)
    sys.path.insert(0, str(EVAL / "detectors"))
    import run_pretrained_effnet as rpe

    test = [n for n in json.loads(SPLIT.read_text())["test"]]
    names = [n for n in test if all((d / n).exists() for d in ARMS.values())][: a.n]
    work = a.work
    scores = {}
    for arm, d in ARMS.items():
        ld = work / "links" / arm
        ld.mkdir(parents=True, exist_ok=True)
        for n in names:
            if not (ld / n).exists():
                (ld / n).symlink_to(d / n)
        for v in ("A", "B"):
            out = work / f"{arm}_{v}.json"
            if not out.exists():
                rpe.run(ld, v, out)
            per = json.loads(out.read_text())["per_image"]
            scores[(arm, v)] = np.array([per[n]["stego_prob"] for n in names])
    rng = np.random.default_rng(20261208)
    res = {"n": len(names), "tests": {}}
    for v in ("A", "B", "AB"):
        get = (lambda arm: scores[(arm, v)]) if v != "AB" else (lambda arm: (scores[(arm, "A")] + scores[(arm, "B")]) / 2)
        neg = get("cover")
        for arm in ARMS:
            if arm == "cover":
                continue
            pos = get(arm)
            n = len(names)
            bs = [cs.auc_boot(neg, pos, rng.integers(0, n, n)) for _ in range(1000)]
            res["tests"][f"{v}/{arm}"] = {"auc": cs.auc(neg, pos), "auc_ci95": [float(np.percentile(bs, 2.5)),
                                                                           float(np.percentile(bs, 97.5))],
                                         "pe": cs.pe_at(neg, pos, 0.5), "cover_flagged": float(np.mean(neg >= 0.5)),
                                         "stego_flagged": float(np.mean(pos >= 0.5))}
            r = res["tests"][f"{v}/{arm}"]
            print(f"{v} {arm}: AUC {r['auc']:.4f} [{r['auc_ci95'][0]:.4f}, {r['auc_ci95'][1]:.4f}], P_E {r['pe']:.4f}, "
                  f"flagged cover {r['cover_flagged']:.3f} stego {r['stego_flagged']:.3f}", flush=True)
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
