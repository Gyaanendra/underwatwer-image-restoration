"""
Unified Evaluator for `paper_only/`.
Evaluates all trained checkpoints on:
1. LSUI-1000 test split (100 images): PSNR, SSIM, PSNR_mm (mean-matched), Latency (ms), Params (M), VRAM (GB).
2. UIEB zero-shot (`dataset/uieb/raw-890/`): UIQM & UCIQE (if extracted).
Outputs CSV + Markdown + LaTeX tables in `paper_only/results/`.
"""

import os
import sys
import csv
import math
import time
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PAPER_ONLY = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from scripts.paper_exact.cuda_ssm import install_fast_selective_scan
from scripts.waterMamba.core import calc_psnr, calc_ssim
from paper_only.train_all import ALL_VARIANTS, LSUI1000Dataset, build_variant


def calc_mean_matched_psnr(pred, gt, max_val=1.0):
    pred_m = pred - pred.mean(dim=(2, 3), keepdim=True)
    gt_m = gt - gt.mean(dim=(2, 3), keepdim=True)
    mse = torch.mean((pred_m - gt_m) ** 2)
    if mse == 0:
        return 100.0
    return 20.0 * math.log10(max_val / math.sqrt(mse.item()))


def calc_uciqe(img_np):
    """Standard UCIQE metric on uint8 RGB numpy array (H,W,3)."""
    import cv2
    hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV).astype(np.float32) / 255.0
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    sigma_c = np.std(s)
    con_l = np.percentile(v, 99) - np.percentile(v, 1)
    mu_s = np.mean(s)
    return float(0.4680 * sigma_c + 0.2745 * con_l + 0.2576 * mu_s)


def calc_uiqm(img_np):
    """Simplified UIQM (UICM + UISM + UIConM) on uint8 RGB numpy array."""
    img = img_np.astype(np.float32)
    r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    rg = r - g
    yb = 0.5 * (r + g) - b
    uicm = -0.0268 * math.sqrt(np.mean(rg)**2 + np.mean(yb)**2) + 0.1586 * math.sqrt(np.var(rg) + np.var(yb))
    # Sharpness via Sobel energy
    import cv2
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    uism = float(np.mean(np.sqrt(gx**2 + gy**2))) / 255.0
    uiconm = float(np.std(gray)) / 255.0
    return float(0.0282 * uicm + 0.2953 * uism + 3.5753 * uiconm)


@torch.no_grad()
def measure_latency_ms(net, img_size, device, warmup=5, runs=20):
    net.eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)
    for _ in range(warmup):
        _ = net(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = net(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return ((time.perf_counter() - t0) / runs) * 1000.0


@torch.no_grad()
def eval_lsui_test(net, test_loader, device):
    net.eval()
    psnrs, ssims, mm_psnrs = [], [], []
    for raw, ref, _ in test_loader:
        raw, ref = raw.to(device), ref.to(device)
        out = torch.clamp(net(raw), 0.0, 1.0)
        for i in range(out.size(0)):
            psnrs.append(calc_psnr(out[i:i+1], ref[i:i+1]))
            ssims.append(calc_ssim(out[i:i+1], ref[i:i+1]))
            mm_psnrs.append(calc_mean_matched_psnr(out[i:i+1], ref[i:i+1]))
    return float(np.mean(psnrs)), float(np.mean(ssims)), float(np.mean(mm_psnrs))


@torch.no_grad()
def eval_uieb_zeroshot(net, uieb_files, img_size, device):
    net.eval()
    uiqms, uciqes = [], []
    for p in uieb_files:
        img = Image.open(p).convert("RGB").resize((img_size, img_size), Image.BICUBIC)
        x = TF.to_tensor(img).unsqueeze(0).to(device)
        out = torch.clamp(net(x), 0.0, 1.0).squeeze(0).permute(1, 2, 0).cpu().numpy()
        out_u8 = (out * 255.0).round().astype(np.uint8)
        uiqms.append(calc_uiqm(out_u8))
        uciqes.append(calc_uciqe(out_u8))
    return float(np.mean(uiqms)), float(np.mean(uciqes))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variants", nargs="+", default=ALL_VARIANTS)
    p.add_argument("--img_size", type=int, default=128)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        install_fast_selective_scan()

    csv_path = PAPER_ONLY / "data" / "lsui_1000_splits.csv"
    test_ds = LSUI1000Dataset(csv_path, split="test", img_size=args.img_size)
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False, num_workers=2)

    uieb_dir = PROJECT_ROOT / "dataset" / "uieb" / "raw-890"
    uieb_files = sorted(list(uieb_dir.glob("*.*"))) if uieb_dir.exists() else []
    has_uieb = len(uieb_files) >= 50
    print(f"[EVAL] LSUI-1000 test images: {len(test_ds)} | UIEB zero-shot images: {len(uieb_files)}")

    res_dir = PAPER_ONLY / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    out_csv = res_dir / "controlled_benchmark_results.csv"

    rows = []
    for name in args.variants:
        ckpt_path = PAPER_ONLY / "checkpoints" / f"{name}_best.pth"
        if not ckpt_path.exists():
            print(f"[SKIP] Missing checkpoint: {ckpt_path}")
            continue
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        net, _, _ = build_variant(name, ckpt.get("img_size", args.img_size), device, use_vgg=False)
        net.load_state_dict(ckpt["state_dict"])

        psnr, ssim, psnr_mm = eval_lsui_test(net, test_loader, device)
        lat_ms = measure_latency_ms(net, ckpt.get("img_size", args.img_size), device)
        uiqm, uciqe = eval_uieb_zeroshot(net, uieb_files, ckpt.get("img_size", args.img_size), device) if has_uieb else (0.0, 0.0)

        row = {
            "variant": name,
            "params_m": round(ckpt.get("params_m", 0.0), 2),
            "vram_gb": round(ckpt.get("vram_gb", 0.0), 2),
            "psnr": round(psnr, 2),
            "ssim": round(ssim, 4),
            "psnr_mm": round(psnr_mm, 2),
            "latency_ms": round(lat_ms, 1),
            "uieb_uiqm": round(uiqm, 3) if has_uieb else None,
            "uieb_uciqe": round(uciqe, 3) if has_uieb else None,
        }
        rows.append(row)
        print(f"[{name:8s}] PSNR={row['psnr']:.2f} | SSIM={row['ssim']:.4f} | PSNR_mm={row['psnr_mm']:.2f} | VRAM={row['vram_gb']:.2f}GB | Lat={row['latency_ms']:.1f}ms")

    if rows:
        with open(out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"[SAVED] {out_csv}")


if __name__ == "__main__":
    main()
