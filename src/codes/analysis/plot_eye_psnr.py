"""Regenerate the paper's paired PSNR scatter from the archived scores."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


def read_pairs(path):
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    scores = {(row["image"], row["variant"]): row for row in rows}
    images = sorted({row["image"] for row in rows})
    variants = sorted({row["variant"] for row in rows})
    assert len(scores) == len(rows) == 500 and len(images) == 125
    pairs = {}
    for image in images:
        eye_scores = [scores[image, variant]["eyes_psnr"] for variant in variants]
        if not all(value and math.isfinite(float(value)) for value in eye_scores):
            continue
        full, patch = scores[image, "full"], scores[image, "patch64"]
        pairs[image] = tuple(float(full[key]) - float(patch[key]) for key in ("psnr", "eyes_psnr"))
    return pairs


def plot(pairs, output):
    selected = ("11646.png", "24080.png")
    disagreement = [xy for xy in pairs.values() if xy[0] > 0 and xy[1] < 0]
    assert len(pairs) == 98 and len(disagreement) == 57
    fig, ax = plt.subplots(figsize=(4.5, 2.9), layout="constrained")
    ax.axvline(0, color="#647784", linewidth=0.75)
    ax.axhline(0, color="#647784", linewidth=0.75)
    ax.scatter(*zip(*pairs.values()), s=20, color="#3b799a", alpha=0.60, linewidths=0)
    ax.scatter(*zip(*disagreement), s=23, facecolor="#d6903c", edgecolor="none", alpha=0.80)
    ax.scatter(*(zip(*(pairs[key] for key in selected))), s=70, facecolor="none",
               edgecolor="#412600", linewidth=1.1)
    for key, offset in zip(selected, ((4, -8), (5, 4))):
        ax.annotate(Path(key).stem, pairs[key], xytext=offset, textcoords="offset points",
                    color="#412600", fontsize=9)
    ax.set(xlabel="Whole-image PSNR difference (dB)", ylabel="Masked eye PSNR difference (dB)",
           xlim=(-0.032, 0.17), ylim=(-0.49, 0.56))
    ax.xaxis.set_major_locator(MultipleLocator(0.05))
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.grid(color="#e3ebef", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#647784")
    fig.savefig(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(read_pairs(args.scores), args.output)
