"""Run the four native Bicubic x8 PA-SFIR ablations serially on one GPU."""

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

from quality_eval import METRIC_DIRECTIONS
from train_lightweight import ROOT, now, run_paths, write_json


MODEL = "pa-convattn-centered-wavelet-w32"
ARMS = (
    ("full", 128, MODEL),
    ("patch64", 64, MODEL),
    ("no_gain", 128, MODEL + "-no-gain"),
    ("no_wavelet", 128, MODEL + "-no-wavelet"),
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def train_command(name, patch, model, preflight):
    steps = 2 if preflight else 30_000
    command = [
        sys.executable, "-u", str(Path(__file__).with_name("train_lightweight.py")),
        "--name", name, "--model", model, "--patch-size", str(patch),
        "--images", "dataset/ffhq_1024", "--lr-images", "dataset/ffhq_lightweight_x8",
        "--manifest", "dataset/ffhq_hf_split_seed42_1000_125_125.json", "--native-scale", "8",
        "--steps", str(steps), "--schedule-steps", "100000", "--batch", "1",
        "--precision", "bf16", "--lr", "0.0002",
        "--val-every", "10000", "--archive-every", "10000", "--test-at-last",
    ]
    if preflight:
        command.extend(["--log-every", "1", "--val-limit", "1", "--test-limit", "1"])
    return command


def write_comparison(path, arms):
    scores = {}
    expected_images = None
    for arm, run in arms.items():
        evaluation = run / "test"
        with (evaluation / "per_image.csv").open(encoding="utf-8", newline="") as stream:
            images = {row["image"] for row in csv.DictReader(stream)}
        if len(images) != 125 or (expected_images is not None and expected_images != images):
            raise ValueError(f"{arm}: expected the same 125 test images across all ablations")
        expected_images = images
        scores[arm] = read_json(evaluation / "summary.json")["metrics"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        variants = list(scores)[1:]
        writer.writerow(["metric", "better", "full", *variants, *(f"{arm}_minus_full" for arm in variants)])
        for metric, direction in METRIC_DIRECTIONS.items():
            full = scores["full"][metric]
            values = [scores[arm][metric] for arm in variants]
            writer.writerow([metric, direction, full, *values, *(value - full for value in values)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="New suite prefix for log, report and run paths")
    parser.add_argument("--preflight", action="store_true", help="Run two steps and score one image per split")
    args = parser.parse_args()

    _, _, report = run_paths(args.name)
    runs = {}
    for arm, _, _ in ARMS:
        name = f"{args.name}_{arm}"
        paths = run_paths(name)
        if any(path.exists() for path in paths):
            parser.error(f"Existing output for {name}. Use a new suite name for a fresh start.")
        runs[arm] = paths[0]
    report.mkdir(parents=True, exist_ok=False)

    env = os.environ.copy()
    env.setdefault("TRITON_CACHE_DIR", str(ROOT / "src/.triton-cache"))
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / "src/.inductor-cache"))
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    names = {arm: run.name for arm, run in runs.items()}
    steps = 2 if args.preflight else 30_000
    status = {
        "state": "running", "pid": os.getpid(), "total_runs": len(ARMS), "completed": 0,
        "active": [], "queued": list(names.values()), "failed": [],
        "runs": {name: {"state": "queued", "step": 0, "total_steps": steps} for name in names.values()},
    }

    def publish():
        status["updated_utc"] = now()
        write_json(report / "suite_status.json", status)

    for arm, patch, model in ARMS:
        name = names[arm]
        status["queued"].remove(name)
        status["active"] = [name]
        publish()
        with (report / f"{arm}.log").open("x", encoding="utf-8") as log:
            command = train_command(name, patch, model, args.preflight)
            log.write(subprocess.list2cmdline(command) + "\n")
            log.flush()
            with subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT) as child:
                while True:
                    try:
                        code = child.wait(timeout=15)
                        break
                    except subprocess.TimeoutExpired:
                        publish()
        status["active"] = []
        if code:
            status["failed"].append({"run": name, "exit_code": code})
        else:
            status["completed"] += 1
        publish()
    if not args.preflight and not status["failed"]:
        try:
            write_comparison(report / "test_comparison.csv", runs)
        except (OSError, ValueError, KeyError) as error:
            status["comparison_error"] = str(error)
    status["state"] = "failed" if status["failed"] or "comparison_error" in status else "complete"
    publish()
    return int(status["state"] != "complete")


if __name__ == "__main__":
    sys.exit(main())
