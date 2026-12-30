"""
Prepare controlled datasets for `paper_only/`:
1. Slice `dataset/LSUI/lsui_splits.csv` into a deterministic 1,000-image dataset:
   - 800 train, 100 val, 100 test (seed=42) -> `paper_only/data/lsui_1000_splits.csv`
2. Extract `dataset/uieb/raw-890.rar` into `dataset/uieb/raw-890/` if not already extracted.
"""

import os
import subprocess
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PAPER_ONLY = Path(__file__).resolve().parent
DATA_DIR = PAPER_ONLY / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

LSUI_CSV = PROJECT_ROOT / "dataset" / "LSUI" / "lsui_splits.csv"
OUT_CSV = DATA_DIR / "lsui_1000_splits.csv"

UIEB_RAR = PROJECT_ROOT / "dataset" / "uieb" / "raw-890.rar"
UIEB_DIR = PROJECT_ROOT / "dataset" / "uieb" / "raw-890"
SEVEN_ZIP = Path(r"C:\Program Files\7-Zip\7z.exe")


def build_lsui_1000():
    df = pd.read_csv(LSUI_CSV)
    train_df = df[df["split"] == "train"].sample(n=800, random_state=42)
    val_df = df[df["split"] == "val"].sample(n=100, random_state=42)
    test_df = df[df["split"] == "test"].sample(n=100, random_state=42)

    out = pd.concat([train_df, val_df, test_df], ignore_index=True)
    out.to_csv(OUT_CSV, index=False)
    print(f"[LSUI-1000] Saved {len(out)} rows -> {OUT_CSV}")
    print(out["split"].value_counts().to_dict())


def prepare_uieb(password=None):
    if UIEB_DIR.exists() and len(list(UIEB_DIR.glob("*.*"))) >= 800:
        print(f"[UIEB] Already extracted: {len(list(UIEB_DIR.glob('*.*')))} files in {UIEB_DIR}")
        return
    if not UIEB_RAR.exists():
        print(f"[WARNING] UIEB archive not found at {UIEB_RAR}")
        return
    if not SEVEN_ZIP.exists():
        print(f"[WARNING] 7-Zip not found at {SEVEN_ZIP}; extract {UIEB_RAR} manually.")
        return

    if not password:
        print(f"[INFO] {UIEB_RAR} is password-protected. Pass --uieb_password <pw> or extract manually into {UIEB_DIR}.")
        return

    print(f"[UIEB] Extracting {UIEB_RAR} -> {UIEB_RAR.parent} ...")
    subprocess.run([str(SEVEN_ZIP), "x", f"-p{password}", "-y", str(UIEB_RAR), f"-o{UIEB_RAR.parent}"], check=True)
    count = len(list(UIEB_DIR.glob("*.*"))) if UIEB_DIR.exists() else 0
    print(f"[UIEB] Extraction complete: {count} files in {UIEB_DIR}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--uieb_password", type=str, default=None)
    args = p.parse_args()
    build_lsui_1000()
    prepare_uieb(password=args.uieb_password)
