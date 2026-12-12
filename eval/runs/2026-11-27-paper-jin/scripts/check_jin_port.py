"""Checks behind train_jin_campaign.py (CPU only; run once, results in README.md).

1. Port: the pure-PyTorch JinSRNet against the authors' SRNet.py from JIN_SRNet.zip, which needs
   timm. timm is not installed in eval/.venv; pass --timm-path to an unpacked timm wheel (the
   authors' requirements pin timm==0.4.12). Both load the released weights; outputs on the same
   random inputs must agree in eval mode and in train mode (batch statistics).
2. Decoder: decode_y (no rounding/clipping) against libjpeg's decode (jpeglib.read_spatial,
   rounded and clipped) on a few BOSSbase covers: round(clip(decode_y)) should differ by at most a
   level (libjpeg's integer IDCT), clip(decode_y) by about one level; decode_y itself also keeps
   the values outside 0..255 that libjpeg clips.
3. Compute: forward FLOPs at 512x512 of JinSRNet, the campaign SRNet (Deep-Steganalysis) and
   torchvision EfficientNet-B0, for the GPU-time estimate.

Usage: check_jin_port.py --timm-path <dir with timm/> [--covers N]
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import jpeglib
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_jin_campaign import ARCHS, JinSRNet, build_net, decode_y, weights_of  # noqa: E402

COVERS = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/data/bossbase/jpeg_qf75")
SRNET_RUN = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-15-paper-srnet/scripts")


def check_port(timm_path: Path) -> None:
    sys.path.insert(0, str(timm_path))
    import timm  # noqa: F401

    src = ARCHS["jin-srnet"]["init"].parent / "SRNet.py"
    spec = importlib.util.spec_from_file_location("authors_srnet", src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sd = weights_of(torch.load(ARCHS["jin-srnet"]["init"], map_location="cpu", weights_only=True))
    ref, port = mod.SRNet(3, 2), JinSRNet(3, 2)
    ref.load_state_dict(sd, strict=True)
    port.load_state_dict(sd, strict=True)
    print(f"timm {timm.__version__}; authors' file: {src}")
    print(f"state dict keys: authors {len(ref.state_dict())}, port {len(port.state_dict())}, "
          f"params {sum(p.numel() for p in port.parameters()):,}")
    g = torch.Generator().manual_seed(0)
    x = torch.rand(4, 1, 256, 256, generator=g).expand(-1, 3, -1, -1).contiguous() * 1.2 - 0.1
    for mode in ("eval", "train"):
        getattr(ref, mode)()
        getattr(port, mode)()
        with torch.no_grad():
            a, b = ref(x), port(x)
        print(f"  {mode}: max |authors - port| = {(a - b).abs().max().item():.3e} "
              f"(logit scale {a.abs().max().item():.2f})")


def check_decoder(n: int) -> None:
    names = sorted(p.name for p in COVERS.glob("*.jpg"))[:n]
    worst_r, worst_c, worst_u, frac = 0.0, 0.0, 0.0, []
    for name in names:
        y = decode_y(COVERS / name).astype(np.float64)
        lj = jpeglib.read_spatial(str(COVERS / name)).spatial[..., 0].astype(np.float64)
        r = np.clip(np.round(y), 0, 255)
        worst_r = max(worst_r, float(np.abs(r - lj).max()))
        worst_c = max(worst_c, float(np.abs(np.clip(y, 0, 255) - lj).max()))
        worst_u = max(worst_u, float(np.abs(y - lj).max()))
        frac.append(float((r != lj).mean()))
    print(f"decoder on {len(names)} covers: max |round(clip(y)) - libjpeg| = {worst_r:.0f}, "
          f"pixels differing {np.mean(frac):.2%}; max |clip(y) - libjpeg| = {worst_c:.2f}; "
          f"max |y - libjpeg| = {worst_u:.2f} (y unclipped: values outside 0..255 kept)")


def flops() -> None:
    from torch.utils.flop_counter import FlopCounterMode

    sys.path.insert(0, str(SRNET_RUN))
    from train_srnet_campaign import load_srnet  # noqa: E402

    nets = {"JinSRNet (3 ch)": (JinSRNet(3, 2), 3), "campaign SRNet (1 ch)": (load_srnet()(), 1),
            "EfficientNet-B0 (3 ch)": (build_net("jin-b0"), 3)}
    for label, (net, ch) in nets.items():
        net.eval()
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            net(torch.zeros(1, ch, 512, 512))
        print(f"  {label}: {fc.get_total_flops() / 1e9:.1f} GFLOP forward at 512x512, "
              f"{sum(p.numel() for p in net.parameters()):,} params")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timm-path", type=Path, required=True)
    ap.add_argument("--covers", type=int, default=20)
    a = ap.parse_args()
    torch.set_num_threads(2)
    check_port(a.timm_path)
    check_decoder(a.covers)
    flops()
    return 0


if __name__ == "__main__":
    sys.exit(main())
