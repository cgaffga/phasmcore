"""SRNet training for the paper campaign (plan M1), resumable epoch by epoch.

Same model, loss, optimiser and schedule as every earlier SRNet run (eval/detectors/train_srnet.py
and its scratch copy with --resume): SRNet from Deep-Steganalysis, grayscale 512x512, paired
cover/stego batches (bs 8 pairs), Adam lr 2e-4 (halved for a fine-tune), weight decay 1e-5,
MultiStepLR x0.5 every 30 epochs, best epoch chosen on validation P_E.

Campaign changes:
- the split comes from a fixed file (make_split.py), intersected with the pairs present, so every
  arm at one payload is tested on the same images;
- every epoch saves last.pt (model, optimiser, scheduler, RNG, history) after best.pt, both written
  atomically, so a kill at any point resumes at the next epoch;
- a PAUSE file (--pause-file) is checked after each epoch: the run saves and exits with code 3;
- per-image probabilities for the test split (cover and stego) go to test_scores.json, and for
  the validation split of the best epoch to val_scores.json (protocol P5);
- results.json is written last; its presence means the run is complete.

Usage:
  train_srnet_campaign.py --run-dir <dir> --cover-dir <dir> --stego-dir <dir> --split <json>
                          [--init-from best.pt] [--epochs 80] [--seed 42]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn, optim
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.data import DataLoader, Dataset

EVAL = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval")
DEEP_STEG = EVAL / "third_party" / "Deep-Steganalysis"
PAUSED = 3


def load_srnet():
    stub = types.ModuleType("config")
    stub.mode = "train"
    stub.stego_img_channel = 1
    stub.stego_img_height = 512
    sys.modules["config"] = stub
    sys.path.insert(0, str(DEEP_STEG))
    from models.SRNet import Model  # noqa: E402

    return Model


def load_gray(path: Path) -> torch.Tensor:
    arr = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


class Pairs(Dataset):
    def __init__(self, cover_dir: Path, stego_dir: Path, names: list[str]):
        self.cover_dir, self.stego_dir, self.names = cover_dir, stego_dir, names

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, i: int) -> dict:
        n = self.names[i]
        return {"cover": load_gray(self.cover_dir / n), "stego": load_gray(self.stego_dir / n)}


def unpack(batch: dict, device) -> tuple[torch.Tensor, torch.Tensor]:
    c = batch["cover"].to(device, non_blocking=True)
    s = batch["stego"].to(device, non_blocking=True)
    x = torch.cat([c, s], 0)
    y = torch.cat([torch.zeros(c.size(0), dtype=torch.long), torch.ones(s.size(0), dtype=torch.long)]).to(device)
    return x, y


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    n = fp = fn = 0
    for b in loader:
        x, y = unpack(b, device)
        pred = model(x).argmax(1)
        n += y.numel()
        fp += int(((pred == 1) & (y == 0)).sum())
        fn += int(((pred == 0) & (y == 1)).sum())
    return {"pe": (fp + fn) / n, "fp": fp, "fn": fn, "n_pairs": n // 2}


@torch.no_grad()
def score(model, cover_dir: Path, stego_dir: Path, names: list[str], device, bs: int) -> list:
    model.eval()
    rows = []
    for i in range(0, len(names), bs):
        chunk = names[i:i + bs]
        c = torch.stack([load_gray(cover_dir / n) for n in chunk]).to(device)
        s = torch.stack([load_gray(stego_dir / n) for n in chunk]).to(device)
        pc = torch.softmax(model(c), 1)[:, 1].cpu().numpy()
        ps = torch.softmax(model(s), 1)[:, 1].cpu().numpy()
        rows += [(n, float(a), float(b)) for n, a, b in zip(chunk, pc, ps)]
    return rows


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--cover-dir", type=Path, required=True)
    ap.add_argument("--stego-dir", type=Path, required=True)
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--init-from", type=Path)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: use only this many pairs per split")
    ap.add_argument("--pause-file", type=Path)
    a = ap.parse_args()

    run = a.run_dir
    ck = run / "checkpoints"
    ck.mkdir(parents=True, exist_ok=True)
    if (run / "results.json").exists():
        print(f"[srnet] {run.name}: already complete")
        return 0

    split = json.loads(a.split.read_text())
    have = {p.name for p in a.cover_dir.glob("*.jpg")} & {p.name for p in a.stego_dir.glob("*.jpg")}
    parts = {k: [n for n in split[k] if n in have] for k in ("train", "val", "test")}
    if a.limit:
        parts = {k: v[: a.limit] for k, v in parts.items()}
    print(f"[srnet] {run.name}: pairs train={len(parts['train'])} val={len(parts['val'])} test={len(parts['test'])}", flush=True)

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = load_srnet()().to(device)
    lr = a.lr * 0.5 if a.init_from else a.lr
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=a.weight_decay)
    sched = MultiStepLR(opt, milestones=list(range(30, a.epochs, 30)), gamma=0.5)
    crit = nn.CrossEntropyLoss()

    cfg = {
        "started": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "torch": torch.__version__,
        "args": {k: str(v) for k, v in vars(a).items()},
        "effective_lr": lr,
        "pairs": {k: len(v) for k, v in parts.items()},
    }
    if not (run / "config.json").exists():
        atomic_text(run / "config.json", json.dumps(cfg, indent=2))

    history, best_pe, start = [], 1.0, 0
    last, best = ck / "last.pt", ck / "best.pt"
    if last.exists():
        # Load on the CPU: the RNG states must stay CPU byte tensors; load_state_dict moves the
        # model and optimiser tensors to the device.
        st = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        history, best_pe, start = st["history"], st["best_val_pe"], st["epoch"] + 1
        set_rng_state(st["rng"])
        print(f"[srnet] resumed at epoch {start} (best val P_E {best_pe:.4f})", flush=True)
    elif a.init_from:
        st = torch.load(a.init_from, map_location=device, weights_only=True)
        model.load_state_dict(st["model"])
        print(f"[srnet] init from {a.init_from} (its val P_E {st.get('val_pe', '?')})", flush=True)

    # The shuffle order of epoch e depends only on (seed, e), so a resumed run sees the same order.
    gen = torch.Generator()
    train_loader = DataLoader(Pairs(a.cover_dir, a.stego_dir, parts["train"]), batch_size=a.batch_size,
                              shuffle=True, drop_last=True, num_workers=a.workers, generator=gen,
                              persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers else None)
    val_loader = DataLoader(Pairs(a.cover_dir, a.stego_dir, parts["val"]), batch_size=a.batch_size,
                            num_workers=min(2, a.workers), persistent_workers=a.workers > 0)

    for epoch in range(start, a.epochs):
        gen.manual_seed(a.seed * 1000 + epoch)
        model.train()
        t0, loss_sum, n = time.time(), 0.0, 0
        for b in train_loader:
            x, y = unpack(b, device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * y.numel()
            n += y.numel()
        sched.step()
        val = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": loss_sum / max(n, 1), "val_pe": val["pe"],
                        "epoch_seconds": time.time() - t0})
        print(f"  ep {epoch:02d}: loss={history[-1]['train_loss']:.4f} val_pe={val['pe']:.4f} "
              f"({history[-1]['epoch_seconds']:.0f}s)", flush=True)
        if val["pe"] < best_pe:
            best_pe = val["pe"]
            atomic_save({"model": model.state_dict(), "epoch": epoch, "val_pe": best_pe}, best)
        atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                     "history": history, "best_val_pe": best_pe, "epoch": epoch, "rng": rng_state()}, last)
        if a.pause_file and a.pause_file.exists() and epoch + 1 < a.epochs:
            print(f"[srnet] PAUSE file present: stopping after epoch {epoch}", flush=True)
            return PAUSED

    st = torch.load(best, map_location=device, weights_only=True)
    model.load_state_dict(st["model"])
    test = score(model, a.cover_dir, a.stego_dir, parts["test"], device, a.batch_size)
    atomic_text(run / "test_scores.json", json.dumps(test))
    val_rows = score(model, a.cover_dir, a.stego_dir, parts["val"], device, a.batch_size)
    atomic_text(run / "val_scores.json", json.dumps(val_rows))
    pc = np.array([r[1] for r in test])
    ps = np.array([r[2] for r in test])
    pe05 = 0.5 * (float((pc >= 0.5).mean()) + float((ps < 0.5).mean()))
    res = {"best_epoch": st["epoch"], "best_val_pe": best_pe, "test_pe_at_0.5": pe05,
           "test_pairs": len(test), "history": history, "finished": datetime.now(timezone.utc).isoformat()}
    atomic_text(run / "results.json", json.dumps(res, indent=1))
    print(f"[srnet] FINAL test P_E(0.5) = {pe05:.4f}, best epoch {st['epoch']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
