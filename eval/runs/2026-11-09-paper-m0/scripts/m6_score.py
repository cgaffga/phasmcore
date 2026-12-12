"""M6 tile scores of whole test photos (maintainer form 2026-12-01).

For arm A or B and fold k: the fold's JIN-SRNet tile detector (campaign/m6/jin/runs/<arm>-f<k>,
checkpoints/best.pt) scores every full 512x512 tile (grid from (0, 0), rows = height // 512,
columns = width // 512 of the real image) of every test photo of fold k (splits/f<k>.json), in
the cover and in each stego set. The luminance is decoded as the trainer does (IDCT of the
dequantised coefficients + 128, no rounding or clipping), once per image; tiles are cut in memory.

Output: campaign/m6/scores/<arm>-f<k>/<set>.npz with names (photo per tile), r, c and the logit
difference z1 - z0 per tile (float32). Resumable per set. Pooling and statistics: m6_stats.py.
  m6_score.py --arm A --fold 0 [--sets cover max ...] [--limit N] [--device auto]
"""
from __future__ import annotations

import argparse
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import torch

C = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign")
TRAINER = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-27-paper-jin/scripts/train_jin_campaign.py")
SETS = ["cover", "max", "p1000", "comfort", "caution", "p0500", "p0250"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["A", "B"], required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--sets", nargs="+", default=SETS)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--sets-root", type=Path, default=C / "sets/m6")
    ap.add_argument("--splits", type=Path, default=C / "m6/splits")
    ap.add_argument("--run", type=Path, help="default campaign/m6/jin/runs/<arm>-f<k>")
    ap.add_argument("--out", type=Path, help="default campaign/m6/scores/<arm>-f<k>")
    a = ap.parse_args()
    tr = runpy.run_path(str(TRAINER), run_name="m6_score")
    run = a.run or C / f"m6/jin/runs/{a.arm}-f{a.fold}"
    out = a.out or C / f"m6/scores/{a.arm}-f{a.fold}"
    out.mkdir(parents=True, exist_ok=True)
    photos = json.loads((a.splits / f"f{a.fold}.json").read_text())["photos"]["test"][: a.limit or None]

    st = torch.load(run / "checkpoints" / "best.pt", map_location="cpu", weights_only=True)
    spec = tr["ARCHS"][st.get("arch", "jin-srnet")]
    device = tr["pick_device"](a.device)
    model = tr["Detector"](tr["build_net"](st.get("arch", "jin-srnet")), spec["mean"], spec["std"]).to(device)
    model.net.load_state_dict(st["model"])
    model.eval()
    meta = {"run": str(run), "best_epoch": st.get("epoch"), "best_val_pe": st.get("val_pe"), "photos": len(photos)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))

    import jpeglib
    for s in a.sets:
        dst = out / f"{s}.npz"
        if dst.exists():
            continue
        names, rs, cs, zs = [], [], [], []
        for n in photos:
            path = a.sets_root / a.arm / s / f"{n}.jpg"
            d = jpeglib.read_dct(str(path))
            rows, cols = int(d.height) // 512, int(d.width) // 512
            x = tr["decode_y"](path)
            tiles = [(r, c) for r in range(rows) for c in range(cols)]
            for i in range(0, len(tiles), a.batch):
                chunk = tiles[i:i + a.batch]
                xb = torch.stack([tr["as_tensor"](np.ascontiguousarray(x[r * 512:(r + 1) * 512, c * 512:(c + 1) * 512]))
                                  for r, c in chunk]).to(device)
                with torch.no_grad():
                    z = model(xb).float()
                zs.append((z[:, 1] - z[:, 0]).cpu().numpy())
                rs += [r for r, _ in chunk]
                cs += [c for _, c in chunk]
                names += [n] * len(chunk)
        tmp = out / f"{s}.tmp.npz"
        np.savez(tmp, names=np.array(names), r=np.array(rs, np.int16), c=np.array(cs, np.int16),
                 z=np.concatenate(zs).astype(np.float32))
        tmp.rename(dst)
        print(f"{a.arm}-f{a.fold} {s}: {len(photos)} photos, {len(names)} tiles", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
