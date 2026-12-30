"""
Generate publication-grade figures in `paper_only/results/` directly from
`paper_only/results/controlled_benchmark_results.csv` and `paper_only/logs/training_history.csv`.
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

PAPER_ONLY = Path(__file__).resolve().parent
RES_DIR = PAPER_ONLY / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RES_DIR / "controlled_benchmark_results.csv")
hist = pd.read_csv(PAPER_ONLY / "logs" / "training_history.csv")

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
})

# 1. Three-Panel Controlled Benchmark Overview (PSNR, Latency vs PSNR, UIEB UIQM)
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=220)

# Panel A: LSUI Test PSNR
colors = [
    "#1f4e78" if v in ("WM-1D", "HM-1D")
    else "#2e7d32" if v in ("WM-Pool", "HM-Pool")
    else "#d97706" if v in ("W-1a", "H-D3-Ada")
    else "#64748b"
    for v in df["variant"]
]
y = np.arange(len(df))
axes[0].barh(y, df["psnr"], color=colors, height=0.68)
axes[0].set_yticks(y)
axes[0].set_yticklabels(df["variant"], fontsize=8.5)
axes[0].invert_yaxis()
axes[0].set_xlim(20.0, 26.8)
axes[0].set_xlabel("LSUI Test PSNR (dB)")
axes[0].set_title("(A) Controlled LSUI-100 PSNR")
axes[0].grid(axis="x", linestyle="--", alpha=0.4)
for idx, val in enumerate(df["psnr"]):
    axes[0].text(val + 0.08, idx, f"{val:.2f}", va="center", fontsize=7.8)

# Panel B: Latency vs. PSNR Pareto
for idx, row in df.iterrows():
    c = colors[idx]
    axes[1].scatter(row["latency_ms"], row["psnr"], s=row["vram_gb"] * 85 + 35, color=c, edgecolors="#111", linewidth=0.7, alpha=0.9)
    dx, dy = 0.4, 0.12
    if row["variant"] in ("W-B", "HM-1D", "H-N1-Ada"):
        dy = -0.22
    axes[1].text(row["latency_ms"] + dx, row["psnr"] + dy, row["variant"], fontsize=7.5)
axes[1].set_xlabel("Single-Image Inference Latency (ms)")
axes[1].set_ylabel("LSUI Test PSNR (dB)")
axes[1].set_title("(B) Latency vs. Fidelity (Size = VRAM)")
axes[1].set_xlim(8, 34)
axes[1].set_ylim(20.8, 26.2)
axes[1].grid(True, linestyle="--", alpha=0.4)

# Panel C: Zero-Shot UIEB UIQM
axes[2].barh(y, df["uieb_uiqm"], color=colors, height=0.68)
axes[2].set_yticks(y)
axes[2].set_yticklabels(df["variant"], fontsize=8.5)
axes[2].invert_yaxis()
axes[2].set_xlim(0.65, 0.90)
axes[2].set_xlabel("UIEB-890 Zero-Shot UIQM")
axes[2].set_title("(C) Zero-Shot UIEB Generalization")
axes[2].grid(axis="x", linestyle="--", alpha=0.4)
for idx, val in enumerate(df["uieb_uiqm"]):
    axes[2].text(val + 0.003, idx, f"{val:.3f}", va="center", fontsize=7.8)

plt.tight_layout()
plt.savefig(RES_DIR / "controlled_overview.png", dpi=220, bbox_inches="tight")
plt.close()

# 2. Validation PSNR Trajectories (WM family & HM family)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=220)
wm_vars = ["WM-1D", "WM-Pool", "W-B", "W-1a", "W-R2"]
hm_vars = ["HM-1D", "HM-Pool", "H-N1-SG", "H-N1-Ada", "H-D2", "H-1b", "H-D3-Ada"]

for v in wm_vars:
    sub = hist[hist["variant"] == v]
    ax1.plot(sub["epoch"], sub["val_psnr"], marker="o", markersize=3.5, linewidth=1.6, label=v)
ax1.set_title("WaterMamba Family (LSUI-100 Val PSNR)")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Validation PSNR (dB)")
ax1.grid(True, linestyle="--", alpha=0.4)
ax1.legend(fontsize=8, loc="lower right")

for v in hm_vars:
    sub = hist[hist["variant"] == v]
    ax2.plot(sub["epoch"], sub["val_psnr"], marker="s", markersize=3.5, linewidth=1.6, label=v)
ax2.set_title("Hero-Mamba Family (LSUI-100 Val PSNR)")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Validation PSNR (dB)")
ax2.grid(True, linestyle="--", alpha=0.4)
ax2.legend(fontsize=8, loc="lower right")

plt.tight_layout()
plt.savefig(RES_DIR / "controlled_training_curves.png", dpi=220, bbox_inches="tight")
plt.close()
print("Saved controlled_overview.png and controlled_training_curves.png")
