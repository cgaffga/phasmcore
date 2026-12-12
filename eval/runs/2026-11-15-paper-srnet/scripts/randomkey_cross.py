"""Cross scores for the random-key check (maintainer decision 2026-12-10): each model on the other set.

If the fixed-key model (phasm-p2000-s42, trained on stego that all share one passphrase) had learned
key-specific structure, it would find the random-key stego (one passphrase per image) worse than
its own. Covers are the same files in both sets, so only the stego scores change.

For each direction, load the model's checkpoints/best.pt (the checkpoint its test scores came from)
and score the test names of its own test_logits.json, in that order, with the trainer's model and
image loading in eval mode: d = z_stego - z_cover (logit difference, as rescore_logits.py). The
cover logits must reproduce the model's own test_logits.json (max abs diff printed).
Writes <random-key run>/cross_logits.json:
  {"fixed_model_on_rk_stego": [[name, d_cover, d_stego], ...], "rk_model_on_fixed_stego": [...]}

Usage: randomkey_cross.py   (after rescore_logits.py on both runs)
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
FIXED, RK = "phasm-p2000-s42", "phasm-rk-p2000-s42"
BS = 8


@torch.no_grad()
def cross(model, device, model_job: str, stego_job: str) -> list:
    run = RUNS / model_job
    cover_dir = Path(json.loads((run / "config.json").read_text())["args"]["cover_dir"])
    stego_dir = Path(json.loads((RUNS / stego_job / "config.json").read_text())["args"]["stego_dir"])
    own = json.loads((run / "test_logits.json").read_text())
    names = [r[0] for r in own]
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
    dc = np.abs(np.array([r[1] for r in rows]) - np.array([r[1] for r in own])).max()
    print(f"{model_job} model on {stego_job} stego ({stego_dir}): n {len(rows)}, best epoch {st['epoch']}, "
          f"max |cover logit - own test_logits| {dc:.2e}", flush=True)
    return rows


def main() -> int:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = load_srnet()().to(device)
    out = {"fixed_model_on_rk_stego": cross(model, device, FIXED, RK),
           "rk_model_on_fixed_stego": cross(model, device, RK, FIXED)}
    tmp = RUNS / RK / "cross_logits.json.tmp"
    tmp.write_text(json.dumps(out))
    tmp.replace(RUNS / RK / "cross_logits.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
