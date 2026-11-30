"""HW4 Evaluation Script 1: MIT1003 Dataset.

Downloads MIT1003 (ALLSTIMULI.zip + ALLFIXATIONMAPS.zip),
randomly samples 50 images (seed=42), runs ResNet-50 (Grad-CAM) and
ViT-B/16 (Attention Rollout), computes CC, NSS, SIM, KL, and AUC,
and saves summary statistics, distributions, and lowest-5 review grids.
"""

from __future__ import annotations

import random
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

from attention_eval_utils import run_evaluation_pipeline

DATASET_NAME = "MIT1003"
SEED = 42
NUM_SAMPLES = 50

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "datasets" / "MIT1003"
OUTPUT_DIR = BASE_DIR / "results_no_salicon" / "MIT1003"

URLS = {
    "ALLSTIMULI.zip": "https://people.csail.mit.edu/tjudd/WherePeopleLook/ALLSTIMULI.zip",
    "ALLFIXATIONMAPS.zip": "https://people.csail.mit.edu/tjudd/WherePeopleLook/ALLFIXATIONMAPS.zip",
}


def download_file(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 1024:
        print(f"[{DATASET_NAME}] Already downloaded: {dest.name}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[{DATASET_NAME}] Downloading {url} ...")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))


def ensure_extracted(zip_path: Path, extract_dir: Path, check_subdir: str) -> Path:
    target = extract_dir / check_subdir
    if target.exists() and any(target.iterdir()):
        return target
    print(f"[{DATASET_NAME}] Extracting {zip_path.name} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    return target


def prepare_dataset() -> list[dict]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for fname, url in URLS.items():
        download_file(url, DATA_DIR / fname)

    stim_dir = ensure_extracted(DATA_DIR / "ALLSTIMULI.zip", DATA_DIR, "ALLSTIMULI")
    fix_dir = ensure_extracted(DATA_DIR / "ALLFIXATIONMAPS.zip", DATA_DIR, "ALLFIXATIONMAPS")

    # Pair stimuli with fixation maps (_fixMap.jpg) and fixation points (_fixPts.jpg)
    valid_exts = {".jpg", ".jpeg", ".png"}
    pairs = []
    for img_path in sorted(stim_dir.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in valid_exts:
            continue
        if img_path.name.startswith(".") or "__MACOSX" in img_path.parts:
            continue
        stem = img_path.stem
        sal_path = fix_dir / f"{stem}_fixMap.jpg"
        fix_path = fix_dir / f"{stem}_fixPts.jpg"
        if sal_path.exists():
            pairs.append({
                "image_id": stem,
                "image_path": img_path,
                "sal_path": sal_path,
                "fix_path": fix_path if fix_path.exists() else None,
                "category": "NaturalScene",
            })

    print(f"[{DATASET_NAME}] Found {len(pairs)} valid image-saliency pairs.")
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
