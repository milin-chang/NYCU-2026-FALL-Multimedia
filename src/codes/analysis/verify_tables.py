"""Check the paper's numeric claims against the included CSVs and timing JSON."""

import csv
import json
import math
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def rows(relative_path):
    with (ROOT / relative_path).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def paired_stats(pairs):
    return statistics.mean(pairs), statistics.stdev(pairs), sum(x > 0 for x in pairs)


def check_baseline():
    per_image = rows("experiment_1_global/results/per_image.csv")
    archived = {row["run"]: row for row in rows("experiment_1_global/results/summary.csv")}
    runs = {
        run: {row["image"]: row for row in per_image if row["run"] == run}
        for run in archived
    }
    timing = json.loads((ROOT / "experiment_1_global/results/inference_vs_swinir_native.json").read_text())
    for scale in (4, 8):
        base = runs[f"x{scale}_100k_SwinIR-S"]
        candidate = runs[f"x{scale}_100k_PA-SFIR"]
        assert base.keys() == candidate.keys() and len(base) == 125
        for run in (f"x{scale}_100k_SwinIR-S", f"x{scale}_100k_PA-SFIR"):
            for metric in ("psnr", "ssim", "lpips", "dists", "topiq_fr", "dsl_fiqa"):
                mean = statistics.mean(float(row[metric]) for row in runs[run].values())
                assert math.isclose(mean, float(archived[run][metric]), abs_tol=1e-10)
        mean, sd, wins = paired_stats([float(candidate[key]["psnr"]) - float(base[key]["psnr"]) for key in base])
        timed = timing["scales"][str(scale)]["results"]
        medians = {}
        for model, result in timed.items():
            assert len(result["samples_ms"]) == 36
            median = statistics.median(result["samples_ms"])
            assert math.isclose(median, result["median_ms"])
            medians[model] = median
        print(f"x{scale}: PSNR gain {mean:.4f} dB, SD {sd:.4f}, wins {wins}/125, "
              f"forward speedup {medians['SwinIR-S'] / medians['PA-SFIR']:.2f}x")


def check_ablation():
    comparisons = rows("experiment_ablation/results/test_comparison.csv")
    variants = ("full", "patch64", "no_gain", "no_wavelet")
    outputs = {
        arm: {row["image"]: row for row in rows(f"experiment_ablation/results/{arm}/per_image.csv")}
        for arm in variants
    }
    reference = outputs["full"]
    for arm, output in outputs.items():
        assert reference.keys() == output.keys() and len(output) == 125
        for comparison in comparisons:
            metric = comparison["metric"]
            mean = statistics.mean(float(row[metric]) for row in output.values())
            assert math.isclose(mean, float(comparison[arm]), abs_tol=1e-9)
        if arm == "full":
            continue
        mean, sd, wins = paired_stats([float(reference[key]["psnr"]) - float(output[key]["psnr"]) for key in output])
        print(f"Full vs {arm}: PSNR gain {mean:+.4f} dB, SD {sd:.4f}, wins {wins}/125")


def check_regional():
    regional = rows("experiment_ablation/results/diagnostics/per_image.csv")
    verified = {
        row["metric"]: row
        for row in rows("experiment_ablation/results/diagnostics/paired.csv")
        if row["vs"] == "patch64" and row["family"] in {"mask", "crop"}
    }
    scores = {(row["image"], row["variant"]): row for row in regional}
    variants = sorted({row["variant"] for row in regional})
    images = sorted({row["image"] for row in regional})
    assert len(scores) == len(regional) == 500 and len(images) == 125
    disagreements = []
    for region in ("face", "skin", "hair", "eyebrows", "nose", "lips", "eyes", "background"):
        print(region, end="")
        for metric, sign in (("psnr", 1), ("ssim", 1), ("lpips", -1), ("dists", -1)):
            key = f"{region}_{metric}"
            differences = []
            for image in images:
                all_scores = [scores[image, variant][key] for variant in variants]
                if not all(value and math.isfinite(float(value)) for value in all_scores):
                    continue
                full, patch = scores[image, "full"], scores[image, "patch64"]
                difference = sign * (float(full[key]) - float(patch[key]))
                differences.append(difference)
                if key == "eyes_psnr" and difference < 0 and float(full["psnr"]) > float(patch["psnr"]):
                    disagreements.append((-difference, image))
            mean = statistics.mean(differences)
            assert len(differences) == int(verified[key]["n"])
            assert math.isclose(mean, float(verified[key]["gain"]), abs_tol=1e-10)
            print(f" | {metric}: {mean:+.5f} (n={len(differences)})", end="")
        print()
    top_two = sorted(disagreements, reverse=True)[:2]
    assert len(disagreements) == 57
    assert [image for _, image in top_two] == ["11646.png", "24080.png"]
    print("57 disagreements. Largest Patch64 eye gains:",
          ", ".join(f"{image}: {gain:.3f} dB" for gain, image in top_two))


if __name__ == "__main__":
    check_baseline()
    check_ablation()
    check_regional()
