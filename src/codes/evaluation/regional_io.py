"""Paths and ordering shared by the 100K evaluation scripts."""

import csv
from pathlib import Path
from PIL import Image
import numpy as np

SRC = Path(__file__).resolve().parents[2]
HR = SRC / "codes/dataset/ffhq_1024/test"
OUTPUT = SRC / "codes/reports/regional"
EXP = SRC / "experiment_2_regional"
MASKS = EXP / "masks"
GLOBAL = SRC / "experiment_1_global/results/per_image.csv"


def cases(sr, hr):
    with GLOBAL.open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    for row in sorted(rows, key=lambda r: r["image"]):
        scale, model = row["run"].split("_100k_")
        name = row["image"]
        yield scale, model, sr / scale / model / name, hr / name


def rgb(path):
    with Image.open(path) as im:
        if im.size != (1024, 1024):
            raise ValueError(f"Expected 1024x1024 RGB: {path}")
        return np.asarray(im.convert("RGB"))
