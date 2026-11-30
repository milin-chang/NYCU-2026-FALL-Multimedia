"""HW4 Evaluation Script 2: CAT2000 Dataset.

Downloads CAT2000 trainSet.zip, randomly samples 50 images (seed=42),
runs ResNet-50 (Grad-CAM) and ViT-B/16 (Attention Rollout),
computes CC, NSS, SIM, KL, and AUC, and saves summary statistics,
distributions, and lowest-5 review grids.
"""

from __future__ import annotations

import random
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

from attention_eval_utils import run_evaluation_pipeline

DATASET_NAME = "CAT2000"
SEED = 42
NUM_SAMPLES = 50

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "datasets" / "CAT2000"
OUTPUT_DIR = BASE_DIR / "results_no_salicon" / "CAT2000"

TRAIN_ZIP_URL = "http://saliency.mit.edu/trainSet.zip"


def download_file(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 1024:
        print(f"[{DATASET_NAME}] Already downloaded: {dest.name}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[{DATASET_NAME}] Downloading {url} ...")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))


def ensure_extracted(zip_path: Path, extract_dir: Path) -> Path:
    train_dir = extract_dir / "trainSet"
    if train_dir.exists() and (train_dir / "Stimuli").exists():
        return train_dir
    print(f"[{DATASET_NAME}] Extracting {zip_path.name} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    return train_dir


def prepare_dataset() -> list[dict]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_DIR / "trainSet.zip"
    download_file(TRAIN_ZIP_URL, zip_path)
    train_dir = ensure_extracted(zip_path, DATA_DIR)

    stim_root = train_dir / "Stimuli"
    sal_root = train_dir / "FIXATIONMAPS"
    fix_root = train_dir / "FIXATIONLOCS"

    valid_exts = {".jpg", ".jpeg", ".png"}
    pairs = []
    for cat_dir in sorted(stim_root.iterdir()):
        if not cat_dir.is_dir() or cat_dir.name.startswith(".") or cat_dir.name.lower() == "output":
            continue
        category = cat_dir.name
        for img_path in sorted(cat_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in valid_exts:
                continue
            if img_path.name.startswith("."):
                continue
            stem = img_path.stem
            # Find matching saliency map
            sal_path = sal_root / category / f"{stem}.jpg"
            if not sal_path.exists():
                sal_path = sal_root / category / f"{stem}.png"
            fix_path = fix_root / category / f"{stem}.mat"
            if sal_path.exists():
                pairs.append({
                    "image_id": f"{category}_{stem}",
                    "image_path": img_path,
                    "sal_path": sal_path,
                    "fix_path": fix_path if fix_path.exists() else None,
                    "category": category,
                })

    print(f"[{DATASET_NAME}] Found {len(pairs)} valid image-saliency pairs across categories.")
    rng = random.Random(SEED)
    sampled = rng.sample(pairs, min(NUM_SAMPLES, len(pairs)))
    return sampled


def main() -> None:
    samples = prepare_dataset()
    summary = run_evaluation_pipeline(DATASET_NAME, samples, OUTPUT_DIR)
    print(f"\n=== {DATASET_NAME} Summary ===")
    for model_key in ["ResNet50_GradCAM", "ViT_AttentionRollout"]:
        print(f"\n{model_key}:")
        for m, stats in summary[model_key].items():
            print(f"  {m:4s}: mean={stats['mean']:.4f}, std={stats['std']:.4f}, median={stats['median']:.4f}, min={stats['min']:.4f}, max={stats['max']:.4f}")


if __name__ == "__main__":
    main()
