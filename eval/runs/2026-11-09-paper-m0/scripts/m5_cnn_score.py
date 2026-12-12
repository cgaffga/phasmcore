"""M5 remainder, CNN part (maintainer form 2026-12-08): the BOSSbase QF75 CNNs of the campaign applied,
unchanged, to covers they were not trained on. Inference only.

Models (seed 42, each the matched detector of its arm and payload, best checkpoint by validation P_E):
  srnet  campaign/srnet/runs/<arm>-<code>-s42       (SRNet, plain init chain; srnet RESULTS.md)
  jin    campaign/jin/runs/<arm>-<code>-s42          (JIN-SRNet from the authors' weights; jin README);
         at 0.05 <arm>-p0500-from-p1000-s42, the paper's JIN 0.05 models (jin README: the plain
         juni-pub-p0500-s42 run never left chance; fixed 2026-12-09, the first run scored it)
arms phasm (the release) and juni-pub (J-UNIWARD, published code), codes p2000 / p1000 / p0500.
Targets (every model on the stego of its own arm and payload):
  alaska75  cross-source: the 484 ALASKA-2 QF75 covers (data/alaska2/jpeg_qf75) and their M5 sets
            (sets/alaska75/<arm>/<code>, run_m5.sh), all images the set has;
  boss95    cross-QF: the BOSSbase QF95 covers and the M5 QF95 sets (sets/boss95-10k/<arm>/<code>),
            the 4,800 test names of the SRNet split (no scene the models trained on);
  boss75x   the cross test (form 2026-12-08: "the detector doesn't know it's Phasm"): every model on
            the OTHER arm's stego at its own payload, BOSSbase QF75, the SRNet split's test names
            (a J-UNIWARD-trained detector on the release, and the release-trained one on J-UNIWARD).
            The matched number to compare with is the model's own test AUC (same images).
Per model and target: n, AUC with a 95 % bootstrap CI over images (campaign_stats.auc_boot), P_E at
the trained rule (logit difference d = z1 - z0 >= 0), the share of images whose stego scores above its
own cover. The in-source numbers to compare with are the models' own test results (srnet_stats.json,
jin_stats.json; QF95 matched: jin_stats.json "qf95").

Runs on the GPU after the M7 SRNet queue (one GPU job at a time):
  python -I scripts/m5_cnn_score.py [--out results/m5_cnn.json] [--boot 1000]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import campaign_stats as cs  # noqa: E402

RUNS_ROOT = HERE.parents[1]
C = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign")
DATA = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/data")
SPLIT = RUNS_ROOT / "2026-11-15-paper-srnet" / "split" / "boss10k_srnet_split.json"
ARMS, CODES = ("phasm", "juni-pub"), ("p2000", "p1000", "p0500")


def module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def targets(code: str, arm: str) -> dict[str, tuple[Path, Path, list[str]]]:
    out = {}
    a_c, a_s = DATA / "alaska2" / "jpeg_qf75", C / "sets" / "alaska75" / arm / code
    if a_s.is_dir():
        out["alaska75"] = (a_c, a_s, sorted(p.name for p in a_s.glob("*.jpg")))
    test = set(json.loads(SPLIT.read_text())["test"])
    b_c, b_s = DATA / "bossbase" / "jpeg_qf95", C / "sets" / "boss95-10k" / arm / code
    if b_s.is_dir():
        out["boss95"] = (b_c, b_s, sorted(p.name for p in b_s.glob("*.jpg") if p.name in test))
    other = {"phasm": "juni-pub", "juni-pub": "phasm"}[arm]
    x_c, x_s = DATA / "bossbase" / "jpeg_qf75", C / "sets" / "boss75-10k" / other / code
    if x_s.is_dir():
        out["boss75x"] = (x_c, x_s, sorted(p.name for p in x_s.glob("*.jpg") if p.name in test))
    return out


def stats(rows: list[tuple[str, float, float]], boot: int, rng) -> dict:
    c = np.array([r[1] for r in rows])
    s = np.array([r[2] for r in rows])
    n = len(rows)
    bs = [cs.auc_boot(c, s, rng.integers(0, n, n)) for _ in range(boot)]
    return {"n": n, "auc": cs.auc(c, s), "auc_ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "pe": cs.pe_at(c, s, 0.0), "stego_above_own_cover": float(np.mean(s > c))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE.parent / "results" / "m5_cnn.json")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0, help="first N names per target (smoke test)")
    a = ap.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    sr = module(RUNS_ROOT / "2026-11-15-paper-srnet" / "scripts" / "train_srnet_campaign.py", "train_srnet_campaign")
    jn = module(RUNS_ROOT / "2026-11-27-paper-jin" / "scripts" / "train_jin_campaign.py", "train_jin_campaign")
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    rng = np.random.default_rng(20261208)

    srnet = sr.load_srnet()().to(device)
    jin = jn.Detector(jn.build_net("jin-srnet"), jn.ARCHS["jin-srnet"]["mean"], jn.ARCHS["jin-srnet"]["std"]).to(device)

    @torch.no_grad()
    def score_srnet(cdir: Path, sdir: Path, names: list[str]) -> list[tuple[str, float, float]]:
        rows = []
        for i in range(0, len(names), 8):
            ch = names[i:i + 8]
            zc = srnet(torch.stack([sr.load_gray(cdir / n) for n in ch]).to(device)).float().cpu().numpy()
            zs = srnet(torch.stack([sr.load_gray(sdir / n) for n in ch]).to(device)).float().cpu().numpy()
            rows += [(n, float(x[1] - x[0]), float(y[1] - y[0])) for n, x, y in zip(ch, zc, zs)]
        return rows

    for family, root in (("srnet", C / "srnet" / "runs"), ("jin", C / "jin" / "runs")):
        for arm in ARMS:
            for code in CODES:
                job = f"{arm}-{code}-s42"
                if family == "jin" and code == "p0500":
                    job = f"{arm}-p0500-from-p1000-s42"
                ck = root / job / "checkpoints" / "best.pt"
                if not ck.exists():
                    print(f"skip {family} {job}: no checkpoint", flush=True)
                    continue
                st = torch.load(ck, map_location="cpu", weights_only=True)
                model = srnet if family == "srnet" else jin
                (model if family == "srnet" else model.net).load_state_dict(st["model"])
                model.eval()
                for tgt, (cdir, sdir, names) in targets(code, arm).items():
                    names = names[: a.limit or None]
                    key = f"{family}/{job}/{tgt}"
                    if key in res:
                        continue
                    t0 = time.time()
                    if family == "srnet":
                        rows = score_srnet(cdir, sdir, names)
                    else:
                        _, rows = jn.score(model, cdir, sdir, names, device, 8)
                    res[key] = stats(rows, a.boot, rng)
                    a.out.write_text(json.dumps(res, indent=1) + "\n")
                    r = res[key]
                    print(f"{key}: n {r['n']}, AUC {r['auc']:.4f} [{r['auc_ci95'][0]:.4f}, {r['auc_ci95'][1]:.4f}], "
                          f"P_E {r['pe']:.4f} ({time.time() - t0:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
