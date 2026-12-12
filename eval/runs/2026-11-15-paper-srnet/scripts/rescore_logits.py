"""Re-score finished SRNet runs with logits (test split), for TPR at low FPR.

Why: train_srnet_campaign.py stores softmax P(stego) in float32, which saturates at exactly 1.0.
At high payloads tens to hundreds of test covers score 1.0, more than the false alarms allowed at
FPR 1e-2 (48 of 4,800) or 1e-3 (4), so the threshold falls inside the tie and TPR reads 0.
The logit difference z_stego - z_cover is the same ranking without the ties.

For each run (campaign/srnet/runs/<job>/, results.json present, no test_logits.json yet): load
checkpoints/best.pt (the checkpoint test_scores.json came from), score the names of
test_scores.json in its order with the trainer's own model and image loading (eval mode, so a
score does not depend on the batch), write test_logits.json = [[name, d_cover, d_stego], ...]
with d = z1 - z0, and check that softmax(d) reproduces the stored probabilities (max abs diff
logged; the trainer's test P_E at 0.5 must be reproduced exactly by d >= 0).
The trainer is unchanged, so every run keeps the same provenance; run this after each batch.

Usage: rescore_logits.py [job ...]   (default: every finished run without test_logits.json)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_srnet_campaign import load_gray, load_srnet  # noqa: E402

RUNS = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign/srnet/runs")
BS = 8


@torch.no_grad()
def rescore(job: str, model, device) -> None:
    run = RUNS / job
    cfg = json.loads((run / "config.json").read_text())["args"]
    cover_dir, stego_dir = Path(cfg["cover_dir"]), Path(cfg["stego_dir"])
    stored = json.loads((run / "test_scores.json").read_text())
    names = [r[0] for r in stored]
    st = torch.load(run / "checkpoints" / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(st["model"])
    model.eval()
    rows = []
    for i in range(0, len(names), BS):
        chunk = names[i:i + BS]
        c = torch.stack([load_gray(cover_dir / n) for n in chunk]).to(device)
        s = torch.stack([load_gray(stego_dir / n) for n in chunk]).to(device)
        zc, zs = model(c).float().cpu().numpy(), model(s).float().cpu().numpy()
        rows += [(n, float(a[1] - a[0]), float(b[1] - b[0])) for n, a, b in zip(chunk, zc, zs)]
    p_old = np.array([[r[1], r[2]] for r in stored])
    d = np.array([[r[1], r[2]] for r in rows])
    p_new = 1 / (1 + np.exp(-d))
    pe_old = json.loads((run / "results.json").read_text())["test_pe_at_0.5"]
    pe_new = 0.5 * (float((d[:, 0] >= 0).mean()) + float((d[:, 1] < 0).mean()))
    tmp = run / "test_logits.json.tmp"
    tmp.write_text(json.dumps(rows))
    tmp.replace(run / "test_logits.json")
    print(f"{job}: n {len(rows)}, max |softmax(d) - stored| {np.abs(p_new - p_old).max():.2e}, "
          f"P_E(0.5) stored {pe_old:.4f} from logits {pe_new:.4f}, best epoch {st['epoch']}", flush=True)


def main() -> int:
    jobs = sys.argv[1:] or sorted(p.name for p in RUNS.iterdir()
                                  if (p / "results.json").exists() and not (p / "test_logits.json").exists())
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = load_srnet()().to(device)
    for job in jobs:
        rescore(job, model, device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
