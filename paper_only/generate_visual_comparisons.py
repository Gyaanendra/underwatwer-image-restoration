"""
Generate real visual restoration comparisons and RGB channel histograms
from the controlled `paper_only/checkpoints/*_best.pth` models on LSUI-100 test and UIEB-890.
"""

import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import torch
import torchvision.transforms.functional as TF

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PAPER_ONLY = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from scripts.paper_exact.cuda_ssm import install_fast_selective_scan
from scripts.waterMamba.core import calc_psnr, calc_ssim
from paper_only.train_all import LSUI1000Dataset, build_variant
from paper_only.evaluate_all import calc_uiqm, calc_uciqe


MODELS = ["WM-1D", "WM-Pool", "W-1a", "HM-1D", "HM-Pool", "H-D3-Ada"]
RES_DIR = PAPER_ONLY / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def load_models(device, img_size=128):
    loaded = {}
    for name in MODELS:
        ckpt = torch.load(PAPER_ONLY / "checkpoints" / f"{name}_best.pth", map_location=device, weights_only=False)
        net, _, _ = build_variant(name, ckpt.get("img_size", img_size), device, use_vgg=False)
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        loaded[name] = net
    return loaded


@torch.no_grad()
def select_diverse_lsui_scenes(test_ds):
    """Pick 3 LSUI test scenes with strong blue/cyan cast (low R/B ratio) for clear visual contrast."""
    scored = []
    for i in range(len(test_ds)):
        raw, gt, fname = test_ds[i]
        r_mean = raw[0].mean().item()
        b_mean = raw[2].mean().item() + 1e-6
        rb_ratio = r_mean / b_mean
        scored.append((rb_ratio, i, fname))
    scored.sort(key=lambda x: x[0])
    # Pick lowest R/B, ~15th percentile, ~35th percentile
    picks = [scored[0][1], scored[min(12, len(scored)-1)][1], scored[min(28, len(scored)-1)][1]]
    return picks


@torch.no_grad()
def generate_lsui_visuals_and_histograms(loaded, test_ds, device):
    indices = select_diverse_lsui_scenes(test_ds)
    cols = ["Input"] + MODELS + ["Ground Truth"]

    # 1. Visual Grid (3 rows x 8 cols)
    fig, axes = plt.subplots(len(indices), len(cols), figsize=(16.5, 6.8), dpi=220)
    scene_0_outputs = {}

    for r, idx in enumerate(indices):
        raw, gt, fname = test_ds[idx]
        raw_b = raw.unsqueeze(0).to(device)
        gt_b = gt.unsqueeze(0).to(device)

        imgs_for_row = [("Input", raw.permute(1, 2, 0).numpy(), calc_psnr(raw_b, gt_b), calc_ssim(raw_b, gt_b))]
        for m in MODELS:
            out = torch.clamp(loaded[m](raw_b), 0.0, 1.0)
            p = calc_psnr(out, gt_b)
            s = calc_ssim(out, gt_b)
            np_img = out.squeeze(0).permute(1, 2, 0).cpu().numpy()
            imgs_for_row.append((m, np_img, p, s))
        imgs_for_row.append(("Ground Truth", gt.permute(1, 2, 0).numpy(), None, None))

        if r == 0:
            for label, np_img, p, _ in imgs_for_row:
                scene_0_outputs[label] = (np_img, p)

        for c, (label, np_img, p, s) in enumerate(imgs_for_row):
            ax = axes[r, c]
            ax.imshow(np.clip(np_img, 0, 1))
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(label, fontsize=9.5, fontweight="bold", pad=6)
            if p is not None:
                ax.set_xlabel(f"{p:.2f} dB | {s:.3f}", fontsize=8.0)
            else:
                ax.set_xlabel("Reference", fontsize=8.0)
            if c == 0:
                ax.set_ylabel(f"Scene {fname}", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(RES_DIR / "controlled_visual_comparisons.png", dpi=220, bbox_inches="tight")
    plt.close()

    # 2. Spectral RGB Channel Histograms for Scene 0 (strongest red attenuation)
    fig, axes = plt.subplots(2, 4, figsize=(14.5, 5.8), dpi=220)
    axes = axes.flatten()
    bins = np.linspace(0, 255, 36)

    for i, label in enumerate(cols):
        ax = axes[i]
        np_img, p = scene_0_outputs[label]
        u8 = (np.clip(np_img, 0, 1) * 255.0).astype(np.uint8)
        r_ch, g_ch, b_ch = u8[:, :, 0].ravel(), u8[:, :, 1].ravel(), u8[:, :, 2].ravel()

        ax.hist(r_ch, bins=bins, density=True, color="#e11d48", alpha=0.45, label=f"R ({r_ch.mean():.0f})")
        ax.hist(g_ch, bins=bins, density=True, color="#16a34a", alpha=0.45, label=f"G ({g_ch.mean():.0f})")
        ax.hist(b_ch, bins=bins, density=True, color="#2563eb", alpha=0.45, label=f"B ({b_ch.mean():.0f})")

        rb = r_ch.mean() / (b_ch.mean() + 1e-6)
        title_str = f"{label}\nR/B = {rb:.2f}" + (f" | {p:.2f} dB" if p is not None else " (GT)")
        ax.set_title(title_str, fontsize=8.8, fontweight="bold")
        ax.set_xlim(0, 255)
        ax.set_yticks([])
        ax.legend(fontsize=7.2, loc="upper right", frameon=True)
        ax.grid(True, linestyle="--", alpha=0.3)

    plt.suptitle("Spectral RGB Channel Recovery on Attenuated LSUI Test Scene", fontsize=11.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(RES_DIR / "controlled_rgb_histograms.png", dpi=220, bbox_inches="tight")
    plt.close()


@torch.no_grad()
def generate_uieb_visuals(loaded, device, img_size=128):
    uieb_dir = PROJECT_ROOT / "dataset" / "uieb" / "raw-890"
    files = sorted(list(uieb_dir.glob("*.*")))
    if len(files) < 10:
        print("[SKIP] UIEB visual grid skipped (fewer than 10 images).")
        return

    picks = [files[10], files[120]]
    cols = ["Input"] + MODELS
    fig, axes = plt.subplots(len(picks), len(cols), figsize=(15.0, 4.8), dpi=220)

    for r, fpath in enumerate(picks):
        img = Image.open(fpath).convert("RGB").resize((img_size, img_size), Image.BICUBIC)
        raw = TF.to_tensor(img)
        raw_b = raw.unsqueeze(0).to(device)

        u8_in = (raw.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        row_items = [("Input", raw.permute(1, 2, 0).numpy(), calc_uiqm(u8_in), calc_uciqe(u8_in))]

        for m in MODELS:
            out = torch.clamp(loaded[m](raw_b), 0.0, 1.0).squeeze(0).permute(1, 2, 0).cpu().numpy()
            u8_out = (out * 255.0).round().astype(np.uint8)
            row_items.append((m, out, calc_uiqm(u8_out), calc_uciqe(u8_out)))

        for c, (label, np_img, uiqm, uciqe) in enumerate(row_items):
            ax = axes[r, c]
            ax.imshow(np.clip(np_img, 0, 1))
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(label, fontsize=9.5, fontweight="bold", pad=6)
            ax.set_xlabel(f"UIQM {uiqm:.2f} | UCIQE {uciqe:.2f}", fontsize=7.8)
            if c == 0:
                ax.set_ylabel(fpath.name, fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(RES_DIR / "controlled_uieb_comparisons.png", dpi=220, bbox_inches="tight")
    plt.close()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        install_fast_selective_scan()

    test_ds = LSUI1000Dataset(PAPER_ONLY / "data" / "lsui_1000_splits.csv", split="test", img_size=128)
    loaded = load_models(device, img_size=128)
    generate_lsui_visuals_and_histograms(loaded, test_ds, device)
    generate_uieb_visuals(loaded, device, img_size=128)
    print("Saved controlled_visual_comparisons.png, controlled_rgb_histograms.png, and controlled_uieb_comparisons.png")


if __name__ == "__main__":
    main()
