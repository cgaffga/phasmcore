"""JIN-pretrained detector, fine-tuned matched, for the paper campaign (plan M1, decision D3).

JIN = J-UNIWARD ImageNet steganalysis pretraining (Butora, Yousfi & Fridrich, "How to Pretrain
for Steganalysis", ACM IH&MMSec 2021; called [B21] below). The detector starts from JIN weights
and is fine-tuned on one campaign stego set (matched), with the recipe of [B21] §3.2.1 / §3.4.

Architectures (--arch):
- jin-srnet: SRNet with the authors' released JIN weights (JIN_SRNet.zip from
  https://janbutora.github.io/downloads/, epoch=56_val_wAUC=0.8921.pt). The model here is a
  pure-PyTorch port of the SRNet.py shipped in that zip (which needs timm): same module names,
  so the released state dict loads with strict=True; timm 0.4.12 layer semantics (3x3 convs
  padding 1 without bias, 1x1 stride-2 shortcut convs padding 0, 3x3 stride-2 average pool
  padding 1, ReLU). Checked numerically against the original file (README).
  Optimiser AdaMax, eps 1e-4, weight decay 2e-4 ([B21] §3.2.1).
- jin-b0: torchvision EfficientNet-B0 from our own June 2026 JIN-style pretraining
  (eval/runs/2026-06-03-jin-pretrain-effnet-T2-s042; J-UNIWARD on 50k ImageNet crops, not the
  authors' weights). AdamW, eps 1e-4, weight decay 1e-3 ([B21] §3.2.1, "B0 was trained with
  AdamW optimizer with weight decay 1e-3 with other hyperparameters unchanged").

Recipe shared by both ([B21] §3.2.1, §3.4, §4.1):
- input: the JPEG luminance decompressed WITHOUT rounding or clipping (dequantised DCT
  coefficients, orthonormal 8x8 IDCT, +128), divided by 255 and copied into the three input
  channels ([B21] §2: grayscale images are fed "by simply copying the luminance representation
  of the image into all three RGB channels"); jin-b0 then applies the ImageNet mean/std its June
  pretraining used;
- no pair constraint: every epoch shuffles all train covers and all train stegos independently
  into mini-batches of --batch-size images ([B21] §3.4: pretrained networks "were always trained
  without the PC"); --pc-epochs N trains the first N epochs with pairs, the authors' fallback for
  runs that do not start converging;
- D4 augmentation (the 8 flips / quarter turns), drawn per image from (seed, epoch), so cover and
  stego and every arm get the same distribution and a resumed run sees the same draws;
- OneCycle LR schedule stepped per batch: max LR 1e-3 at epoch 3, div_factor 25,
  final_div_factor 10, PyTorch defaults otherwise (cosine, beta1 cycled 0.85-0.95), as in the
  authors' Lightning code (github.com/janbutora/pytorch-lightning-steganalysis, LitModel.py);
- 100 epochs ([B21] §3.4), cross-entropy over two outputs, fp32 (the authors used AMP).
Adapted to the campaign: BOSSbase 512x512 gray QF75, the fixed SRNet split (train 4,000 pairs,
not BOSS+BOWS2 14,000 at 256x256); batch 16 images for SRNet (the authors' 64 at 256x256, same
pixels per batch), 24 for B0 (their 96 at 256x256); best epoch on validation P_E (the campaign
rule; the authors used validation accuracy / wAUC).

Campaign protocol, as train_srnet_campaign.py (eval/runs/2026-11-15-paper-srnet/scripts):
- split from the fixed file, intersected with the pairs present; --limit for smoke tests;
- last.pt (model, optimiser, scheduler, RNG, history) after best.pt every epoch, both atomic, so a
  kill at any point resumes at the next epoch; --pause-file stops after the epoch with exit code 3;
- test_scores.json / val_scores.json: [name, P(stego | cover), P(stego | stego)] (softmax, as the
  SRNet runs); test_logits.json / val_logits.json: the same rows with d = z1 - z0 (no saturation
  at 1.0, so TPR at low FPR is defined; srnet_stats.py reads test_logits.json when present);
- results.json last (best_epoch, best_val_pe, test_pe_at_0.5, test_pairs, history, finished).

Usage:
  train_jin_campaign.py --arch jin-srnet --run-dir <dir> --cover-dir <dir> --stego-dir <dir>
                        --split <json> [--init-from <weights>] [--epochs 100] [--seed 42]
                        [--device auto|mps|cpu] [--limit N] [--pause-file <path>]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import jpeglib
import numpy as np
import torch
from torch import nn, optim
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader, Dataset, Sampler

PAUSED = 3
EVAL = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval")
REF = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign/ref/jin")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ARCHS = {
    "jin-srnet": {
        "init": REF / "JIN_SRNet" / "epoch=56_val_wAUC=0.8921.pt",
        "init_sha256": "e1aa1dd6c045c62811039a4a4fe8de39713186a6a49cb0f476525ea3b354eacc",
        "optimizer": "adamax", "weight_decay": 2e-4, "batch_size": 16,
        "mean": (0.0, 0.0, 0.0), "std": (1.0, 1.0, 1.0),
    },
    "jin-b0": {
        "init": EVAL / "runs" / "2026-06-03-jin-pretrain-effnet-T2-s042" / "checkpoints" / "best.pt",
        "init_sha256": "343165382770c85f1718a3f0268570f199cd6a0ecd6c3113b4e6db67d5878be1",
        "optimizer": "adamw", "weight_decay": 1e-3, "batch_size": 24,
        "mean": IMAGENET_MEAN, "std": IMAGENET_STD,
    },
}


# ---------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------
def _conv3(i: int, o: int) -> nn.Conv2d:
    return nn.Conv2d(i, o, 3, stride=1, padding=1, bias=False)


class _L1(nn.Module):  # SRNet_layer1: conv-BN-ReLU
    def __init__(self, i: int, o: int):
        super().__init__()
        self.conv, self.norm, self.act = _conv3(i, o), nn.BatchNorm2d(o), nn.ReLU()

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class _L2(nn.Module):  # SRNet_layer2: L1, conv-BN, identity shortcut
    def __init__(self, i: int, o: int):
        super().__init__()
        self.layer1, self.conv, self.norm = _L1(i, o), _conv3(o, o), nn.BatchNorm2d(o)

    def forward(self, x):
        return self.norm(self.conv(self.layer1(x))) + x


class _L3(nn.Module):  # SRNet_layer3: L1, conv-BN, avg pool /2, 1x1 stride-2 conv-BN shortcut
    def __init__(self, i: int, o: int):
        super().__init__()
        self.layer1, self.conv, self.norm = _L1(i, o), _conv3(o, o), nn.BatchNorm2d(o)
        self.pool = nn.AvgPool2d(3, stride=2, padding=1)
        self.resconv = nn.Conv2d(i, o, 1, stride=2, padding=0, bias=False)
        self.resnorm = nn.BatchNorm2d(o)

    def forward(self, x):
        return self.resnorm(self.resconv(x)) + self.pool(self.norm(self.conv(self.layer1(x))))


class _L4(nn.Module):  # SRNet_layer4: L1, conv-BN
    def __init__(self, i: int, o: int):
        super().__init__()
        self.layer1, self.conv, self.norm = _L1(i, o), _conv3(o, o), nn.BatchNorm2d(o)

    def forward(self, x):
        return self.norm(self.conv(self.layer1(x)))


class JinSRNet(nn.Module):
    """SRNet(in_channels=3, nclasses=2) of JIN_SRNet.zip/SRNet.py without the timm dependency."""

    def __init__(self, in_channels: int = 3, nclasses: int = 2):
        super().__init__()
        c = in_channels
        b1 = []
        for o in (64, 16):
            b1.append(_L1(c, o))
            c = o
        self.block1 = nn.Sequential(*b1)
        self.block2 = nn.Sequential(*[_L2(16, 16) for _ in range(5)])
        b3 = []
        for o in (16, 64, 128, 256):
            b3.append(_L3(c, o))
            c = o
        self.block3 = nn.Sequential(*b3)
        self.block4 = nn.Sequential(_L4(256, 512))
        self.fc = nn.Linear(512, nclasses, bias=True)

    def forward(self, x):
        x = self.block4(self.block3(self.block2(self.block1(x))))
        return self.fc(x.mean((2, 3)))


def build_net(arch: str) -> nn.Module:
    if arch == "jin-srnet":
        return JinSRNet(3, 2)
    from torchvision.models import efficientnet_b0

    net = efficientnet_b0(weights=None)
    net.classifier[1] = nn.Linear(net.classifier[1].in_features, 2)
    return net


class Detector(nn.Module):
    """Gray luminance (B, 1, H, W) in pixel units -> /255 -> three channels -> mean/std -> net."""

    def __init__(self, net: nn.Module, mean, std):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):
        x = x.expand(-1, 3, -1, -1) / 255.0
        return self.net((x - self.mean) / self.std)


def weights_of(obj) -> dict:
    """A plain state dict (the authors' release) or a checkpoint dict with a 'model' entry."""
    return obj["model"] if isinstance(obj, dict) and "model" in obj else obj


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------
_K = np.arange(8)
_DCT = np.sqrt(2 / 8) * np.cos(np.pi * (2 * _K[None, :] + 1) * _K[:, None] / 16)  # [u, x]
_DCT[0] /= np.sqrt(2)


def decode_y(path: Path) -> np.ndarray:
    """Luminance decompressed without rounding or clipping: IDCT(dequantised coefficients) + 128.

    The JPEG 8x8 DCT is the orthonormal 2-D DCT-II (matrix _DCT), so block = _DCT^T C _DCT inverts
    it exactly (= scipy.fft.idctn(norm='ortho') to 1e-12, 2.6x faster); libjpeg's integer IDCT
    with rounding and clipping differs from round(clip(.)) of this by at most one level.
    """
    d = jpeglib.read_dct(str(path))
    tbl = getattr(d, "quant_tbl_no", None)
    q = d.qt[int(tbl[0]) if tbl is not None else 0].astype(np.float64)
    blocks = _DCT.T @ (d.Y.astype(np.float64) * q) @ _DCT + 128.0
    bh, bw = blocks.shape[:2]
    return blocks.transpose(0, 2, 1, 3).reshape(bh * 8, bw * 8).astype(np.float32)


def d4(x: np.ndarray, t: int) -> np.ndarray:
    """One of the 8 dihedral transforms: t % 4 quarter turns, then a left-right flip if t >= 4."""
    x = np.rot90(x, t % 4)
    if t >= 4:
        x = x[:, ::-1]
    return np.ascontiguousarray(x)


def as_tensor(x: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(x).unsqueeze(0)


class Items(Dataset):
    """Unpaired: item k < n is cover k, item k >= n is stego k - n. Key (k, t), t = D4 index."""

    def __init__(self, cover_dir: Path, stego_dir: Path, names: list[str]):
        self.cover_dir, self.stego_dir, self.names = cover_dir, stego_dir, names

    def __len__(self) -> int:
        return 2 * len(self.names)

    def __getitem__(self, key):
        k, t = key
        n = len(self.names)
        label = int(k >= n)
        path = (self.stego_dir if label else self.cover_dir) / self.names[k % n]
        return as_tensor(d4(decode_y(path), t)), label


class Pairs(Dataset):
    """Paired cover/stego. Key (i, t) for training (one D4 draw for both), int i for evaluation."""

    def __init__(self, cover_dir: Path, stego_dir: Path, names: list[str]):
        self.cover_dir, self.stego_dir, self.names = cover_dir, stego_dir, names

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, key):
        i, t = key if isinstance(key, tuple) else (key, 0)
        n = self.names[i]
        return {"cover": as_tensor(d4(decode_y(self.cover_dir / n), t)),
                "stego": as_tensor(d4(decode_y(self.stego_dir / n), t))}


class EpochSampler(Sampler):
    """Shuffle order and D4 draws depend only on (seed, epoch): runs in the main process, so it
    works with persistent workers, and a resumed run sees the same epoch exactly."""

    def __init__(self, n: int, seed: int, salt: int):
        self.n, self.seed, self.salt, self.epoch = n, seed, salt, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.n

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.salt, self.epoch])
        perm, tr = rng.permutation(self.n), rng.integers(0, 8, self.n)
        return iter([(int(p), int(t)) for p, t in zip(perm, tr)])


def unpack_pairs(batch: dict, device) -> tuple[torch.Tensor, torch.Tensor]:
    c = batch["cover"].to(device, non_blocking=True)
    s = batch["stego"].to(device, non_blocking=True)
    y = torch.cat([torch.zeros(c.size(0), dtype=torch.long), torch.ones(s.size(0), dtype=torch.long)])
    return torch.cat([c, s], 0), y.to(device)


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    n = fp = fn = 0
    for b in loader:
        x, y = unpack_pairs(b, device)
        pred = model(x).argmax(1)
        n += y.numel()
        fp += int(((pred == 1) & (y == 0)).sum())
        fn += int(((pred == 0) & (y == 1)).sum())
    return {"pe": (fp + fn) / n, "fp": fp, "fn": fn, "n_pairs": n // 2}


@torch.no_grad()
def score(model, cover_dir: Path, stego_dir: Path, names: list[str], device, bs: int):
    """Rows [name, cover, stego] twice: softmax P(stego) (float32, as the SRNet runs) and the
    logit difference d = z1 - z0 (float32 logits)."""
    model.eval()
    probs, logits = [], []
    for i in range(0, len(names), bs):
        chunk = names[i:i + bs]
        zc = model(torch.stack([as_tensor(decode_y(cover_dir / n)) for n in chunk]).to(device)).float()
        zs = model(torch.stack([as_tensor(decode_y(stego_dir / n)) for n in chunk]).to(device)).float()
        pc, ps = torch.softmax(zc, 1)[:, 1].cpu().numpy(), torch.softmax(zs, 1)[:, 1].cpu().numpy()
        dc, ds = (zc[:, 1] - zc[:, 0]).cpu().numpy(), (zs[:, 1] - zs[:, 0]).cpu().numpy()
        probs += [(n, float(a), float(b)) for n, a, b in zip(chunk, pc, ps)]
        logits += [(n, float(a), float(b)) for n, a, b in zip(chunk, dc, ds)]
    return probs, logits


# ---------------------------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------------------------
def atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def atomic_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def rng_state() -> dict:
    return {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}


def set_rng_state(st: dict) -> None:
    torch.set_rng_state(st["torch"])
    np.random.set_state(st["numpy"])
    random.setstate(st["python"])


def make_optimizer(name: str, params, lr: float, wd: float, eps: float):
    if name == "adamax":
        return optim.Adamax(params, lr=lr, weight_decay=wd, eps=eps)
    return optim.AdamW(params, lr=lr, weight_decay=wd, eps=eps)


def make_scheduler(opt, a, total_steps: int, steps_per_epoch: int, last_epoch: int = -1) -> OneCycleLR:
    # pct_start = 3 / epochs as in the authors' LitModel.py (0.03 at 100 epochs). Capped at 0.5 so
    # a short smoke run keeps a non-empty annealing phase (OneCycleLR divides by its length).
    return OneCycleLR(opt, max_lr=a.lr, total_steps=total_steps,
                      pct_start=min(0.5, a.peak_epoch * steps_per_epoch / total_steps),
                      div_factor=a.div_factor, final_div_factor=a.final_div_factor, last_epoch=last_epoch)


def pick_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "mps":
        return torch.device("mps")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# ---------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=sorted(ARCHS), required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--cover-dir", type=Path, required=True)
    ap.add_argument("--stego-dir", type=Path, required=True)
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--init-from", type=Path, help="default: the arch's JIN weights (ARCHS)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, help="images per batch (even); default 16 SRNet, 24 B0")
    ap.add_argument("--lr", type=float, default=1e-3, help="OneCycle maximum LR")
    ap.add_argument("--peak-epoch", type=float, default=3.0, help="OneCycle reaches the maximum here")
    ap.add_argument("--div-factor", type=float, default=25.0)
    ap.add_argument("--final-div-factor", type=float, default=10.0)
    ap.add_argument("--weight-decay", type=float, help="default 2e-4 SRNet (AdaMax), 1e-3 B0 (AdamW)")
    ap.add_argument("--eps", type=float, default=1e-4)
    ap.add_argument("--pc-epochs", type=int, default=0, help="first N epochs with the pair constraint")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = torch default)")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: use only this many pairs per split")
    ap.add_argument("--pause-file", type=Path)
    a = ap.parse_args()
    spec = ARCHS[a.arch]
    a.batch_size = a.batch_size or spec["batch_size"]
    a.weight_decay = spec["weight_decay"] if a.weight_decay is None else a.weight_decay
    a.init_from = a.init_from or spec["init"]
    if a.batch_size % 2:
        ap.error("--batch-size must be even (pair-constrained epochs use batch-size / 2 pairs)")
    if a.threads:
        torch.set_num_threads(a.threads)

    run = a.run_dir
    ck = run / "checkpoints"
    ck.mkdir(parents=True, exist_ok=True)
    if (run / "results.json").exists():
        print(f"[jin] {run.name}: already complete")
        return 0

    split = json.loads(a.split.read_text())
    have = {p.name for p in a.cover_dir.glob("*.jpg")} & {p.name for p in a.stego_dir.glob("*.jpg")}
    parts = {k: [n for n in split[k] if n in have] for k in ("train", "val", "test")}
    if a.limit:
        parts = {k: v[: a.limit] for k, v in parts.items()}
    print(f"[jin] {run.name} ({a.arch}): pairs train={len(parts['train'])} val={len(parts['val'])} "
          f"test={len(parts['test'])}", flush=True)

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    device = pick_device(a.device)
    model = Detector(build_net(a.arch), spec["mean"], spec["std"]).to(device)
    opt = make_optimizer(spec["optimizer"], model.parameters(), a.lr, a.weight_decay, a.eps)
    steps_per_epoch = (2 * len(parts["train"])) // a.batch_size
    if steps_per_epoch == 0:
        ap.error("fewer training images than one batch")
    total_steps = a.epochs * steps_per_epoch
    sched = make_scheduler(opt, a, total_steps, steps_per_epoch)
    crit = nn.CrossEntropyLoss()

    if not (run / "config.json").exists():
        init_sha = sha256(a.init_from)
        if a.init_from == spec["init"] and init_sha != spec["init_sha256"]:
            raise SystemExit(f"[jin] {a.init_from}: sha256 {init_sha} != recorded {spec['init_sha256']}")
        cfg = {
            "started": datetime.now(timezone.utc).isoformat(),
            "device": str(device),
            "torch": torch.__version__, "numpy": np.__version__,
            "jpeglib": getattr(jpeglib, "__version__", "?"), "python": platform.python_version(),
            "args": {k: str(v) for k, v in vars(a).items()},
            "arch": a.arch, "init_sha256": init_sha,
            "optimizer": spec["optimizer"], "input_mean": spec["mean"], "input_std": spec["std"],
            "steps_per_epoch": steps_per_epoch, "total_steps": total_steps,
            "pairs": {k: len(v) for k, v in parts.items()},
            "input": "luminance, IDCT of dequantised coefficients + 128, no rounding/clipping, /255, x3 channels",
        }
        atomic_text(run / "config.json", json.dumps(cfg, indent=2))

    history, best_pe, start = [], 1.0, 0
    last, best = ck / "last.pt", ck / "best.pt"
    if last.exists():
        # Load on the CPU: the RNG states must stay CPU byte tensors; load_state_dict moves the
        # model and optimiser tensors to the device.
        st = torch.load(last, map_location="cpu", weights_only=False)
        model.net.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        history, best_pe, start = st["history"], st["best_val_pe"], st["epoch"] + 1
        if st.get("total_steps") == total_steps:
            sched.load_state_dict(st["sched"])
        else:
            # --epochs changed since the last run: re-plan the one-cycle curve for the new length,
            # continuing from the steps already taken (the LR curve then differs from a fresh run).
            sched = make_scheduler(opt, a, total_steps, steps_per_epoch, last_epoch=start * steps_per_epoch - 1)
            print(f"[jin] schedule re-planned: total steps {st.get('total_steps')} -> {total_steps}", flush=True)
        set_rng_state(st["rng"])
        print(f"[jin] resumed at epoch {start} (best val P_E {best_pe:.4f})", flush=True)
    else:
        model.net.load_state_dict(weights_of(torch.load(a.init_from, map_location="cpu", weights_only=True)),
                                  strict=True)
        print(f"[jin] init from {a.init_from} (strict load)", flush=True)

    train_items = Items(a.cover_dir, a.stego_dir, parts["train"])
    item_sampler = EpochSampler(len(train_items), a.seed, salt=1)
    item_loader = DataLoader(train_items, batch_size=a.batch_size, sampler=item_sampler, drop_last=True,
                             num_workers=a.workers, persistent_workers=a.workers > 0,
                             prefetch_factor=4 if a.workers else None)
    pair_loader = pair_sampler = None
    if start < a.pc_epochs:
        train_pairs = Pairs(a.cover_dir, a.stego_dir, parts["train"])
        pair_sampler = EpochSampler(len(train_pairs), a.seed, salt=2)
        pair_loader = DataLoader(train_pairs, batch_size=a.batch_size // 2, sampler=pair_sampler,
                                 drop_last=True, num_workers=a.workers)
    val_loader = DataLoader(Pairs(a.cover_dir, a.stego_dir, parts["val"]), batch_size=a.batch_size // 2,
                            num_workers=min(2, a.workers), persistent_workers=a.workers > 0)

    for epoch in range(start, a.epochs):
        pc = epoch < a.pc_epochs
        loader, sampler = (pair_loader, pair_sampler) if pc else (item_loader, item_sampler)
        sampler.set_epoch(epoch)
        model.train()
        t0, loss_sum, n, steps = time.time(), 0.0, 0, 0
        for b in loader:
            if pc:
                x, y = unpack_pairs(b, device)
            else:
                x, y = b[0].to(device, non_blocking=True), b[1].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(x), y)
            loss.backward()
            lr_used = opt.param_groups[0]["lr"]
            opt.step()
            sched.step()
            loss_sum += loss.item() * y.numel()
            n += y.numel()
            steps += 1
        assert steps == steps_per_epoch, (steps, steps_per_epoch)
        val = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": loss_sum / max(n, 1), "val_pe": val["pe"],
                        "epoch_seconds": time.time() - t0, "lr_last_batch": lr_used,
                        "pair_constraint": pc})
        print(f"  ep {epoch:02d}: loss={history[-1]['train_loss']:.4f} val_pe={val['pe']:.4f} "
              f"lr={history[-1]['lr_last_batch']:.2e} ({history[-1]['epoch_seconds']:.0f}s)", flush=True)
        if val["pe"] < best_pe:
            best_pe = val["pe"]
            atomic_save({"model": model.net.state_dict(), "epoch": epoch, "val_pe": best_pe, "arch": a.arch}, best)
        atomic_save({"model": model.net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                     "history": history, "best_val_pe": best_pe, "epoch": epoch, "rng": rng_state(),
                     "arch": a.arch, "total_steps": total_steps}, last)
        if a.pause_file and a.pause_file.exists() and epoch + 1 < a.epochs:
            print(f"[jin] PAUSE file present: stopping after epoch {epoch}", flush=True)
            return PAUSED

    st = torch.load(best, map_location="cpu", weights_only=True)
    model.net.load_state_dict(st["model"])
    bs = a.batch_size // 2
    test, test_d = score(model, a.cover_dir, a.stego_dir, parts["test"], device, bs)
    atomic_text(run / "test_scores.json", json.dumps(test))
    atomic_text(run / "test_logits.json", json.dumps(test_d))
    val_p, val_d = score(model, a.cover_dir, a.stego_dir, parts["val"], device, bs)
    atomic_text(run / "val_scores.json", json.dumps(val_p))
    atomic_text(run / "val_logits.json", json.dumps(val_d))
    pc_ = np.array([r[1] for r in test])
    ps_ = np.array([r[2] for r in test])
    pe05 = 0.5 * (float((pc_ >= 0.5).mean()) + float((ps_ < 0.5).mean()))
    dc_ = np.array([r[1] for r in test_d])
    ds_ = np.array([r[2] for r in test_d])
    pe0 = 0.5 * (float((dc_ >= 0).mean()) + float((ds_ < 0).mean()))
    res = {"best_epoch": st["epoch"], "best_val_pe": best_pe, "test_pe_at_0.5": pe05,
           "test_pe_at_logit_0": pe0, "test_pairs": len(test), "arch": a.arch, "history": history,
           "finished": datetime.now(timezone.utc).isoformat()}
    atomic_text(run / "results.json", json.dumps(res, indent=1))
    print(f"[jin] FINAL test P_E(0.5) = {pe05:.4f} (logit rule {pe0:.4f}), best epoch {st['epoch']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
