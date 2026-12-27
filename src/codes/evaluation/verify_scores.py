"""Cross-check the paper tables against the FFHQ split and saved scores."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GLOBAL = ROOT / "experiment_1_global/results"
ABLATION = ROOT / "experiment_ablation/results"


def index(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        result = {}
        for row in csv.DictReader(stream):
            key = tuple(row[field] for field in fields)
            if key in result:
                raise ValueError(f"Duplicate {key} in {path}")
            result[key] = row
        return result


def verify():
    manifest = ROOT / "codes/dataset/ffhq_hf_split_seed42_1000_125_125.json"
    images = set(json.loads(manifest.read_bytes())["splits"]["test"])
    assert len(images) == 125
    paper = index(GLOBAL / "per_image.csv", ("run", "image"))
    scores = index(GLOBAL / "rescore_100k/per_image.csv", ("run", "image"))
    assert len(paper) == len(scores) == 500
    for scale in ("x4", "x8"):
        for model in ("PA-SFIR", "SwinIR-S"):
            run = f"{scale}_100k_{model}"
            original = index(GLOBAL / "original" / scale / model / "test_per_image.csv", ("image",))
            for image in images:
                key = run, image
                for metric in ("psnr", "ssim", "lpips", "dists", "topiq_fr", "dsl_fiqa"):
                    source = original[image,] if metric == "dists" else scores[key]
                    assert float(paper[key][metric]) == float(source[metric]), (key, metric)
    scores = index(ABLATION / "rescore_30k/per_image.csv", ("run", "image"))
    assert len(scores) == 500
    for arm in ("full", "patch64", "no_gain", "no_wavelet"):
        table = index(ABLATION / arm / "per_image.csv", ("image",))
        assert len(table) == 125
        for image in images:
            key = f"x8_30k_{arm}", image
            for metric in ("topiq_fr", "dsl_fiqa"):
                assert float(table[image,][metric]) == float(scores[key][metric]), (key, metric)
    print("Verified FFHQ test IDs and archived scores for 500 global and 500 ablation rows.")


if __name__ == "__main__":
    verify()
