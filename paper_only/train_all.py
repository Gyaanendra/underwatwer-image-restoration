"""
Unified Controlled Trainer for `paper_only/`.
Trains all 12 model variations on `paper_only/data/lsui_1000_splits.csv` (800 train / 100 val / 100 test)
under ONE strictly identical protocol (FP32, AdamW, CosineAnnealingLR, same img_size, batch_size, epochs, seed).
"""

import os
import sys
import csv
import math
import time
import random
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PAPER_ONLY = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from scripts.paper_exact.cuda_ssm import install_fast_selective_scan
from scripts.waterMamba.watermamba_model import WaterMamba
from scripts.HeroMamba.heromamba_model import HeroMamba, HeroLoss
from scripts.waterMamba.core import calc_psnr, calc_ssim
from scripts.experiments.models_factory import build_experiment_model


ALL_VARIANTS = [
    "WM-1D",
    "WM-Pool",
    "W-B",
    "W-1a",
    "W-R2",
    "HM-1D",
    "HM-Pool",
    "H-N1-SG",
    "H-N1-Ada",
    "H-D2",
    "H-1b",
    "H-D3-Ada",
]


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class LSUI1000Dataset(Dataset):
    def __init__(self, csv_path, split="train", img_size=128):
        import pandas as pd
        df = pd.read_csv(csv_path)
        self.rows = df[df["split"] == split].reset_index(drop=True)
        self.img_size = img_size
        self.split = split
        self.input_dir = PROJECT_ROOT / "dataset" / "LSUI" / "input"
        self.gt_dir = PROJECT_ROOT / "dataset" / "LSUI" / "GT"

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        fname = self.rows.loc[idx, "filename"]
        raw = Image.open(self.input_dir / fname).convert("RGB")
        gt = Image.open(self.gt_dir / fname).convert("RGB")

        raw = raw.resize((self.img_size, self.img_size), Image.BICUBIC)
        gt = gt.resize((self.img_size, self.img_size), Image.BICUBIC)

        if self.split == "train" and random.random() > 0.5:
            raw = TF.hflip(raw)
            gt = TF.hflip(gt)

        return TF.to_tensor(raw), TF.to_tensor(gt), fname


def build_variant(name, img_size, device, use_vgg=True):
    if name == "WM-1D":
        net = WaterMamba(dim=32, img_size=img_size, blocks=1, scan_mode="1d")
        crit = nn.L1Loss()
        is_hero = False
    elif name == "WM-Pool":
        net = WaterMamba(dim=32, img_size=img_size, blocks=1, scan_mode="2d")
        crit = nn.L1Loss()
        is_hero = False
    elif name == "W-B":
        net = build_experiment_model("wm", keep_ccoss=1, attn="none", act="base", scan="pooled_ssm", img_size=img_size)
        crit = nn.L1Loss()
        is_hero = False
    elif name == "W-1a":
        net = build_experiment_model("wm", keep_ccoss=0, attn="sca", act="base", scan="pooled_ssm", img_size=img_size)
        crit = nn.L1Loss()
        is_hero = False
    elif name == "W-R2":
        net = build_experiment_model("wm", keep_ccoss=1, attn="none", act="base", scan="conv1d", img_size=img_size)
        crit = nn.L1Loss()
        is_hero = False
    elif name == "HM-1D":
        net = HeroMamba(dims=(32, 64, 128, 256), scan_mode="1d")
        crit = _hero_loss(use_vgg)
        is_hero = True
    elif name == "HM-Pool":
        net = HeroMamba(dims=(32, 64, 128, 256), scan_mode="2d")
        crit = _hero_loss(use_vgg)
        is_hero = True
    elif name == "H-N1-SG":
        net = build_experiment_model("hm", attn="none", act="simplegate", norm="bn", scales=0, scan="pooled_ssm", img_size=img_size)
        crit = _hero_loss(use_vgg)
        is_hero = True
    elif name == "H-N1-Ada":
        net = build_experiment_model("hm", attn="none", act="adaptivegate", norm="bn", scales=0, scan="pooled_ssm", img_size=img_size)
        crit = _hero_loss(use_vgg)
        is_hero = True
    elif name == "H-D2":
        net = build_experiment_model("hm", attn="none", act="base", norm="ln", scales=0, scan="pooled_ssm", img_size=img_size)
        crit = _hero_loss(use_vgg)
        is_hero = True
    elif name == "H-1b":
        net = build_experiment_model("hm", attn="rc_gate", act="base", norm="bn", scales=0, scan="pooled_ssm", img_size=img_size)
        crit = _hero_loss(use_vgg)
        is_hero = True
    elif name == "H-D3-Ada":
        net = build_experiment_model("hm", attn="none", act="adaptivegate", norm="ln", scales=1, scan="pooled_ssm", img_size=img_size)
        crit = _hero_loss(use_vgg)
        is_hero = True
    else:
        raise ValueError(f"Unknown variant: {name}")

    return net.to(device), crit.to(device), is_hero


def _hero_loss(use_vgg=True):
    try:
        return HeroLoss(alpha=0.3, beta=0.8, gamma=0.1 if use_vgg else 0.0, pretrained_vgg=use_vgg)
    except Exception as exc:
        print(f"[WARN] VGG19 unavailable ({exc}); using gamma=0.")
        return HeroLoss(alpha=0.3, beta=0.8, gamma=0.0, pretrained_vgg=False)


@torch.no_grad()
def evaluate_val(net, loader, device):
    net.eval()
    psnrs, ssims = [], []
    for raw, ref, _ in loader:
        raw = raw.to(device)
        ref = ref.to(device)
        out = torch.clamp(net(raw), 0.0, 1.0)
        for i in range(out.size(0)):
            psnrs.append(calc_psnr(out[i:i+1], ref[i:i+1]))
            ssims.append(calc_ssim(out[i:i+1], ref[i:i+1]))
    return float(np.mean(psnrs)), float(np.mean(ssims))


def train_variant(name, args, device, train_loader, val_loader, history_csv):
    print(f"\n{'='*70}\n[TRAIN] {name} | img={args.img_size} | batch={args.batch_size} | epochs={args.epochs} | FP32\n{'='*70}")
    set_seed(args.seed)
    net, crit, is_hero = build_variant(name, args.img_size, device, use_vgg=not args.no_vgg)
    params_m = sum(p.numel() for p in net.parameters()) / 1e6

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)

    ckpt_dir = PAPER_ONLY / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_psnr = -1.0

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(1, args.epochs + 1):
        net.train()
        t0 = time.time()
        losses = []
        for raw, ref, _ in train_loader:
            raw = raw.to(device, non_blocking=True)
            ref = ref.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            pred = net(raw)
            loss = crit(pred, ref, raw) if is_hero else crit(pred, ref)
            loss.backward()
            opt.step()
            losses.append(loss.item())

        sched.step()
        ep_sec = time.time() - t0
        vram_gb = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
        val_psnr, val_ssim = evaluate_val(net, val_loader, device)
        mean_loss = float(np.mean(losses))

        print(f"[{name}] Ep {epoch:02d}/{args.epochs} | loss={mean_loss:.4f} | val_psnr={val_psnr:.2f} dB | val_ssim={val_ssim:.4f} | {ep_sec:.1f}s | vram={vram_gb:.2f} GB")

        with open(history_csv, "a", newline="") as f:
            csv.writer(f).writerow([name, f"{params_m:.2f}", epoch, f"{mean_loss:.5f}", f"{val_psnr:.4f}", f"{val_ssim:.5f}", f"{ep_sec:.2f}", f"{vram_gb:.3f}"])

        state = {"variant": name, "epoch": epoch, "img_size": args.img_size, "params_m": params_m, "vram_gb": vram_gb, "val_psnr": val_psnr, "state_dict": net.state_dict()}
        torch.save(state, ckpt_dir / f"{name}_last.pth")
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save(state, ckpt_dir / f"{name}_best.pth")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variants", nargs="+", default=ALL_VARIANTS)
    p.add_argument("--img_size", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_vgg", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        install_fast_selective_scan()

    csv_path = PAPER_ONLY / "data" / "lsui_1000_splits.csv"
    train_ds = LSUI1000Dataset(csv_path, split="train", img_size=args.img_size)
    val_ds = LSUI1000Dataset(csv_path, split="val", img_size=args.img_size)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    logs_dir = PAPER_ONLY / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    history_csv = logs_dir / "training_history.csv"
    if not history_csv.exists():
        with open(history_csv, "w", newline="") as f:
            csv.writer(f).writerow(["variant", "params_m", "epoch", "train_loss", "val_psnr", "val_ssim", "epoch_sec", "vram_gb"])

    for v in args.variants:
        train_variant(v, args, device, train_loader, val_loader, history_csv)


if __name__ == "__main__":
    main()
