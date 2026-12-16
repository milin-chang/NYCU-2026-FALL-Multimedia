"""Train SwinIR-S and PA-SFIR on FFHQ with pure L1 and evaluate eight metrics."""

import argparse
import copy
import csv
import hashlib
import json
import math
import random
import re
import shutil
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.optim.lr_scheduler import MultiStepLR

from benchmark_swinir import KAIR_COMMIT, MODEL_VARIANTS, W32_ABLATIONS, W32_VARIANTS, make_model, make_pair
from quality_eval import METRIC_DIRECTIONS, MetricSuite


ROOT = Path(__file__).resolve().parents[1]
METRICS = tuple(METRIC_DIRECTIONS)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    for attempt in range(100):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 99:
                raise
            time.sleep(0.05)


def log_event(run, kind, **values):
    event = {"time_utc": now(), "event": kind, **values}
    with (run / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps(event, ensure_ascii=False), flush=True)


def run_paths(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("Run name must contain only letters, numbers, hyphens, or underscores.")
    return ROOT / "runs" / name, ROOT / "spec" / f"{name}.json", ROOT / "reports" / name


def split_dir(root, split):
    """Support split-based datasets as well as the legacy flat directory."""
    return root / split if (root / split).is_dir() else root


def metadata_path(root):
    return root / "metadata.json" if (root / "metadata.json").is_file() else root.parent / "metadata.json"


def load_data(manifest_path, images, lr_images):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    splits = manifest["splits"]
    names = [name for split in ("train", "val", "test") for name in splits[split]]
    if len(names) != len(set(names)):
        raise ValueError("Split manifest has duplicate image names.")
    if manifest["counts"] != {split: len(splits[split]) for split in ("train", "val", "test")}:
        raise ValueError("Split manifest counts do not match the filenames.")
    missing = [f"{split}/{name}" for split in ("train", "val", "test") for name in splits[split]
               if not (split_dir(images, split) / name).is_file()
               or not (split_dir(lr_images, split) / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} HR/LR pairs; first: {missing[0]}")
    lr_metadata = metadata_path(lr_images)
    if json.loads(lr_metadata.read_text(encoding="utf-8"))["manifest_sha256"] != sha256(manifest_path):
        raise ValueError("LR images were prepared from a different split manifest.")
    return manifest, lr_metadata


def build_spec(args, manifest, lr_metadata):
    schedule_steps = args.schedule_steps or args.steps
    import DISTS_pytorch
    import lpips
    import piq
    import sewar

    upscale = args.native_scale or 4
    spec = {
        "name": args.name,
        "created_utc": now(),
        "data": {
            "dataset": "FFHQ aligned RGB PNG",
            "images": str(args.images.resolve()),
            "lr_images": str(args.lr_images.resolve()),
            "manifest": str(args.manifest.resolve()),
            "manifest_sha256": sha256(args.manifest),
            "lr_metadata_sha256": sha256(lr_metadata),
            "counts": manifest["counts"],
            "seed": manifest["seed"],
            "degradation": f"KAIR imresize_np bicubic x{upscale} with antialiasing; 8-bit LR PNG",
            "train_patch_lr": args.patch_size,
            "train_patch_hr": args.patch_size * upscale,
            "train_augment_modes": 8,
        },
        "model": {
            "name": f"Lightweight SwinIR-S x{upscale}",
            "source_sha256": sha256(Path(__file__).with_name("network_swinir.py")),
            "kair_commit": KAIR_COMMIT,
            "rstb": 4,
            "stl_per_rstb": 6,
            "embed_dim": 60,
            "attention_heads": 6,
            "window_size": 32 if args.model in W32_VARIANTS else 8,
            "upsampler": "pixelshuffledirect",
            "initialization": "random, no pretrained generator weights",
        },
        "train": {
            "steps": args.steps,
            "batch": args.batch,
            "precision": args.precision,
            "optimizer": "Adam",
            "learning_rate": args.lr,
            "betas": [0.9, 0.999],
            "weight_decay": 0.0,
            "scheduler": "MultiStepLR",
            "milestones": [schedule_steps // 2, schedule_steps * 4 // 5,
                           schedule_steps * 9 // 10, schedule_steps * 19 // 20],
            "gamma": 0.5,
            "loss": "L1 pixel only",
            "ema_decay": 0.999,
            "log_every": args.log_every,
            "save_every": args.save_every,
            "archive_every": args.archive_every,
            "val_every": args.val_every,
            "val_limit": args.val_limit,
            "test_limit": args.test_limit,
            "best_checkpoint_by": "highest validation PSNR",
        },
        "evaluation": {
            "metrics": METRIC_DIRECTIONS,
            "image_format": "RGB uint8 PNG; metrics on saved SR pixels versus HR",
            "psnr_ssim_ms_ssim_fsim_vifp": f"piq=={piq.__version__}",
            "lpips": "lpips==0.1.4; AlexNet v0.1; inputs [-1,1]",
            "dists": "dists-pytorch==0.1; inputs [0,1]",
            "uqi": "sewar==0.4.10; uint8 RGB",
            "validation": f"{min(args.val_limit or manifest['counts']['val'], manifest['counts']['val'])} val images at each val interval",
            "test": f"{min(args.test_limit or manifest['counts']['test'], manifest['counts']['test'])} test images once, using best validation checkpoint",
            "metrics_used_for_gradient": False,
        },
        "software": {
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "piq": piq.__version__,
            "lpips_package": str(Path(lpips.__file__).name),
            "dists_package": str(Path(DISTS_pytorch.__file__).name),
            "sewar_package": str(Path(sewar.__file__).name),
        },
    }
    if args.model != "baseline":
        spec["model"].update({
            "name": f"PA-SFIR x{upscale}", "variant": args.model,
            "replacement_source_sha256": sha256(Path(__file__).with_name("network_replacestl.py")),
            "centered_source_sha256": sha256(Path(__file__).with_name("network_replacestl_centered.py")),
            "wavelet_source_sha256": sha256(Path(__file__).with_name("network_replacestl_wavelet.py")),
            "window32_source_sha256": sha256(Path(__file__).with_name("network_replacestl_wavelet_w32.py")),
            "stl_per_rstb": 1, "convattn_per_rstb": 5, "shared_kernel_size": 13,
            "partial_channels": 8, "perception_map": "shared four-scale centered SAFM gain, mean one",
            "map_contrast_strength": 0.25, "map_updates_per_forward": 1,
            "localmix_blocks": 20, "localmix_hidden_channels": 120,
            "wavelet": "one-level orthonormal Haar DWT/IDWT",
            "wavelet_low": "depthwise 1x1 residual",
            "wavelet_high": "shared depthwise 3x3 residual across LH/HL/HH",
            "wavelet_guidance": "centered PA gain pooled 2x2, HF corrections only",
            "localmix_initialization": "zero residual depthwise convolution",
            "attention": "Compiled FlexAttention with original Swin bias and shifted-window mask",
        })
        if args.model in W32_ABLATIONS:
            ablation = W32_ABLATIONS[args.model]
            model = spec["model"]
            model.update({
                "ablation": ablation,
                "ablation_source_sha256": sha256(Path(__file__).with_name("network_replacestl_ablation.py")),
            })
            if ablation == "no-gain":
                model.update({"perception_map": "unit gain in spatial and HF branches",
                              "map_updates_per_forward": 0, "map_contrast_strength": 0.0,
                              "wavelet_guidance": None})
            else:
                model.update({"localmix_blocks": 0, "localmix_hidden_channels": None,
                              "wavelet": None, "wavelet_low": None, "wavelet_high": None,
                              "wavelet_guidance": None, "localmix_initialization": None})
    if args.test_at_last:
        spec["train"]["test_checkpoint_by"] = "fixed final training step"
        spec["evaluation"]["test"] = f"{min(args.test_limit or manifest['counts']['test'], manifest['counts']['test'])} test images once, using final training checkpoint"
    if args.native_scale:
        spec["data"].update({"effective_downsample_factor": upscale, "model_upscale": upscale,
                             "pre_upsampling": False})
    if args.bicubic_degraded_factor:
        factor = args.bicubic_degraded_factor
        spec["data"].update({"degradation": f"KAIR bicubic 1024 -> {1024 // factor} -> 256; antialiasing; float32 intermediate; final 8-bit RGB PNG",
                             "effective_downsample_factor": factor, "model_upscale": 4})
    return spec


def save_checkpoint(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    torch.save(state, temporary)
    temporary.replace(path)


def archive_checkpoint(last, step):
    """Keep an independent, full training checkpoint without rewriting an existing archive."""
    target = last.parent / f"step_{step:06d}.pth"
    if target.exists():
        return None
    temporary = target.with_suffix(".part")
    shutil.copyfile(last, temporary)
    temporary.replace(target)
    return target


def checkpoint_due(step, total_steps, save_every, archive_every):
    archive = step % archive_every == 0 or step == total_steps
    return step % save_every == 0 or archive, archive


def checkpoint_state(step, best, model, ema, optimizer, scheduler):
    return {
        "step": step,
        "best_psnr": best,
        "model": model.state_dict(),
        "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(),
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
    }


def train_batch(paths, lr_images, step, batch, seed, device, patch_size=64, upscale=4):
    pairs = []
    for offset in range(batch):
        position = (step - 1) * batch + offset
        hr_path = paths[position % len(paths)]
        pairs.append(make_pair(hr_path, lr_images / hr_path.name, seed + position,
                               patch_size=patch_size, upscale=upscale))
    lr = torch.stack([pair[0] for pair in pairs]).to(device)
    hr = torch.stack([pair[1] for pair in pairs]).to(device)
    return lr, hr


@torch.inference_mode()
def evaluate(model, suite, names, images, lr_images, device, precision, output, save_sr=False):
    model.eval()
    if save_sr:
        (output / "sr").mkdir(parents=True, exist_ok=True)
    rows = []
    for index, name in enumerate(names, 1):
        with Image.open(lr_images / name) as source:
            lr_rgb8 = np.asarray(source.convert("RGB"))
        with Image.open(images / name) as target:
            hr_rgb8 = np.asarray(target.convert("RGB"))
        lr = torch.from_numpy(lr_rgb8.copy()).permute(2, 0, 1).unsqueeze(0).to(
            device, dtype=torch.float32) / 255.0
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bf16"):
            sr = model(lr)
        sr_rgb8 = sr.float().clamp(0, 1).mul(255).round().byte().squeeze(0).permute(
            1, 2, 0).cpu().numpy()
        if sr_rgb8.shape != hr_rgb8.shape:
            raise ValueError(f"SR and HR shape mismatch for {name}")
        if save_sr:
            Image.fromarray(sr_rgb8).save(output / "sr" / name)
        values = suite.score(sr_rgb8, hr_rgb8)
        rows.append({"image": name, **values})
        if index % 10 == 0 or index == len(names):
            print(f"Evaluated {index}/{len(names)}: {output.name}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "per_image.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image", *METRICS])
        writer.writeheader()
        writer.writerows(rows)
    average = {metric: statistics.mean(row[metric] for row in rows) for metric in METRICS}
    write_json(output / "summary.json", {"images": len(rows), "metrics": average})
    return average


def write_report(spec, validation, best_step, test_scores, report_dir):
    report_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "name": spec["name"],
        "completed_utc": now(),
        "best_step": best_step,
        "best_by": spec["train"].get("test_checkpoint_by", "validation PSNR"),
        "validation": validation,
        "test": test_scores,
        "metric_directions": METRIC_DIRECTIONS,
    }
    write_json(report_dir / "results.json", result)
    lines = [f"# {spec['name']}", "", "## 實驗規格", "",
             f"- 資料：FFHQ {sum(spec['data']['counts'].values())} 張；訓練／驗證／測試 = "
             f"{spec['data']['counts']['train']}／{spec['data']['counts']['val']}／{spec['data']['counts']['test']}",
             f"- 模型：{spec['model']['name']}，隨機初始化，訓練 {spec['train']['steps']:,} 步",
             f"- 訓練損失：{spec['train']['loss']}",
             f"- 驗證：{spec['evaluation']['validation']}；測試：{spec['evaluation']['test']}",
             (f"- 測試模型：第 {best_step:,} 步（固定最終步數）" if "test_checkpoint_by" in spec["train"]
              else f"- 最佳模型：第 {best_step:,} 步，按驗證 PSNR 選出"), "",
             "## 測試集平均分數", "", "| 指標 | 分數 | 方向 |", "| --- | ---: | --- |"]
    for metric in METRICS:
        lines.append(f"| {metric.upper()} | {test_scores[metric]:.6f} | {METRIC_DIRECTIONS[metric]} |")
    lines += ["", "## 驗證過程", "", "| 步數 | PSNR | SSIM | LPIPS | DISTS | MS-SSIM | FSIM | VIFp | UQI |",
              "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for item in validation:
        scores = item["metrics"]
        lines.append("| " + str(item["step"]) + " | " + " | ".join(
            f"{scores[metric]:.4f}" for metric in METRICS) + " |")
    lines += ["", f"逐張分數與 SR 圖：`runs/{spec['name']}/test/`", ""]
    (report_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="Shared name for spec/, runs/, and reports/")
    parser.add_argument("--manifest", type=Path,
                        default=ROOT / "dataset/ffhq_hf_split_seed42_1000_125_125.json")
    parser.add_argument("--images", type=Path, default=ROOT / "dataset/ffhq_1024")
    parser.add_argument("--lr-images", type=Path,
                        default=ROOT / "dataset/ffhq_lightweight_x4")
    parser.add_argument("--bicubic-degraded-factor", type=int, choices=(16,),
                        help="Pre-downsample factor for data upsampled back to the fixed x4 input size")
    parser.add_argument("--native-scale", type=int, choices=(4, 8),
                        help="Standard bicubic SR with a matching native model upscaler and no pre-upsampling")
    parser.add_argument("--steps", type=int, default=150_000)
    parser.add_argument("--schedule-steps", type=int, help="Reference length for LR milestones")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--patch-size", type=int, default=64, help="Square LR training patch side (HR side is multiplied by model upscale)")
    parser.add_argument("--model", choices=MODEL_VARIANTS, default="baseline")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--val-every", type=int, default=15_000)
    parser.add_argument("--save-every", type=int, default=5_000)
    parser.add_argument("--archive-every", type=int, default=10_000,
                        help="Preserve independent full checkpoints at this interval and the final step")
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--val-limit", type=int, default=None,
                        help="Preflight only: evaluate the first N validation images")
    parser.add_argument("--test-limit", type=int, default=None,
                        help="Preflight only: evaluate the first N test images")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--test-at-last", action="store_true", help="Evaluate the fixed final EMA checkpoint on test.")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Write a queued run spec without starting GPU training")
    args = parser.parse_args()
    upscale = args.native_scale or 4
    window_size = 32 if args.model in W32_VARIANTS else 8
    if not window_size <= args.patch_size <= 256 or args.patch_size % window_size:
        parser.error(f"--patch-size must be a multiple of {window_size} between {window_size} and 256.")
    if args.schedule_steps is not None and args.schedule_steps < args.steps:
        parser.error("--schedule-steps must be at least --steps")
    if min(args.steps, args.batch, args.lr, args.val_every, args.save_every, args.archive_every, args.log_every) <= 0:
        parser.error("Steps, batch, intervals, and learning rate must be positive.")
    if args.val_limit is not None and args.val_limit < 1:
        parser.error("--val-limit must be positive.")
    if args.test_limit is not None and args.test_limit < 1:
        parser.error("--test-limit must be positive.")
    if bool(args.native_scale) == bool(args.bicubic_degraded_factor):
        parser.error("Choose --native-scale 4/8 or --bicubic-degraded-factor 16.")
    if args.native_scale and args.patch_size > 1024 // upscale:
        parser.error(f"LR training patch exceeds the native x{upscale} LR size {1024 // upscale}.")
    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment.")
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        parser.error("BF16 is unavailable on this GPU; use --precision fp32.")
    run, spec_path, report_dir = run_paths(args.name)
    manifest, lr_metadata = load_data(args.manifest, args.images, args.lr_images)
    lr_details = json.loads(lr_metadata.read_text(encoding="utf-8"))
    if args.native_scale:
        if (lr_details.get("method") != f"utils_image.imresize_np, scale={1/upscale:g}, antialiasing=True, single2uint"
                or lr_details.get("lr_size") != [1024 // upscale] * 2
                or lr_details.get("effective_downsample_factor") not in (None, upscale)
                or lr_details.get("pre_upsampling", False)):
            parser.error("LR metadata does not match the requested direct native bicubic scale.")
    elif args.bicubic_degraded_factor:
        factor = args.bicubic_degraded_factor
        if (lr_details.get("method") != "KAIR bicubic downsample then bicubic upsample to fixed x4 input"
                or lr_details.get("effective_downsample_factor") != factor
                or lr_details.get("intermediate_size") != [1024 // factor] * 2
                or lr_details.get("lr_size") != [256, 256]):
            parser.error("LR metadata does not match the requested reduced-resolution bicubic setup.")
    elif lr_details.get("effective_downsample_factor") is not None:
        parser.error("Reduced-resolution LR requires --bicubic-degraded-factor.")
    if "sigma_8bit" in lr_details:
        parser.error("This branch supports bicubic only.")
    expected = build_spec(args, manifest, lr_metadata)
    if spec_path.exists():
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        comparable = {key: value for key, value in spec.items() if key != "created_utc"}
        expected_comparable = {key: value for key, value in expected.items() if key != "created_utc"}
        # Older runs lack this storage-only field; retain their original spec and permit
        # the new archive policy when resuming without changing optimization settings.
        if "archive_every" not in comparable["train"]:
            expected_comparable["train"] = {key: value for key, value in expected_comparable["train"].items()
                                                if key != "archive_every"}
        if comparable != expected_comparable or not args.resume:
            parser.error("Run spec already exists or arguments differ; use --resume with identical settings.")
    elif args.resume:
        parser.error("Cannot resume without an existing run spec.")
    else:
        write_json(spec_path, expected)
        spec = expected
    run.mkdir(parents=True, exist_ok=True)
    if args.prepare_only:
        if args.resume:
            parser.error("--prepare-only cannot be combined with --resume.")
        write_json(run / "status.json", {"state": "queued", "step": 0,
                                           "total_steps": args.steps, "updated_utc": now()})
        log_event(run, "queued", step=0, total_steps=args.steps)
        return
    device = torch.device("cuda")
    seed = manifest["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = make_model(args.model, upscale=upscale).train().to(device)
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
    scheduler = MultiStepLR(optimizer, milestones=spec["train"]["milestones"], gamma=0.5)
    start, best = 0, -math.inf
    last = run / "checkpoints/last.pth"
    if args.resume:
        if last.is_file():
            state = torch.load(last, map_location="cpu", weights_only=False)
            model.load_state_dict(state["model"])
            ema.load_state_dict(state["ema"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            start, best = state["step"], state["best_psnr"]
            torch.set_rng_state(state["torch_rng"])
            torch.cuda.set_rng_state(state["cuda_rng"])
            if "python_rng" in state:
                random.setstate(state["python_rng"])
            if "numpy_rng" in state:
                np.random.set_state(state["numpy_rng"])
            # Recover an archive if the process was interrupted after writing last.pth.
            if checkpoint_due(start, args.steps, args.save_every, args.archive_every)[1]:
                archived = archive_checkpoint(last, start)
                if archived is not None:
                    log_event(run, "checkpoint_archive", step=start, file=archived.name)
            if start >= args.steps:
                parser.error(f"Checkpoint already reached step {start}.")
        elif json.loads((run / "status.json").read_text(encoding="utf-8"))["state"] != "queued":
            parser.error("No checkpoint found for this run.")
    suite = MetricSuite(device)
    train_paths = [split_dir(args.images, "train") / name for name in manifest["splits"]["train"]]
    train_lr_images = split_dir(args.lr_images, "train")
    random.Random(seed).shuffle(train_paths)
    log_event(run, "resume" if start else "start", step=start, total_steps=args.steps,
              gpu=torch.cuda.get_device_name(device), parameters=sum(p.numel() for p in model.parameters()))
    began = time.monotonic()
    validation = []
    for path in sorted((run / "validation").glob("step_*/summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        validation.append({"step": int(path.parent.name.split("_")[1]), "metrics": summary["metrics"]})
    for step in range(start + 1, args.steps + 1):
        lr, hr = train_batch(train_paths, train_lr_images, step, args.batch, seed, device,
                             patch_size=args.patch_size, upscale=upscale)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.precision == "bf16"):
            sr = model(lr)
            loss = F.l1_loss(sr, hr)
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"Non-finite training loss at step {step}.")
        loss.backward()
        optimizer.step()
        scheduler.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 0.001)
        loss_value = loss.item()
        del lr, hr, sr, loss
        if step == start + 1 or step % args.log_every == 0 or step == args.steps:
            elapsed = time.monotonic() - began
            log_event(run, "train", step=step, loss=loss_value,
                      lr=optimizer.param_groups[0]["lr"], elapsed_s=round(elapsed, 2))
            write_json(run / "status.json", {"state": "training", "step": step,
                                               "total_steps": args.steps,
                                               "best_val_psnr": best if math.isfinite(best) else None,
                                               "elapsed_s": elapsed, "updated_utc": now()})
        if step % args.val_every == 0 or step == args.steps:
            output = run / "validation" / f"step_{step:06d}"
            scores = evaluate(ema, suite, manifest["splits"]["val"][:args.val_limit],
                              split_dir(args.images, "val"), split_dir(args.lr_images, "val"),
                              device, args.precision, output)
            validation.append({"step": step, "metrics": scores})
            log_event(run, "validation", step=step, **scores)
            if scores["psnr"] > best:
                best = scores["psnr"]
                save_checkpoint(run / "checkpoints/best.pth",
                                {"step": step, "ema": ema.state_dict(), "validation": scores})
                log_event(run, "best", step=step, psnr=best)
            model.train()
        save_due, archive_due = checkpoint_due(step, args.steps, args.save_every, args.archive_every)
        if save_due:
            save_checkpoint(last, checkpoint_state(step, best, model, ema, optimizer, scheduler))
            log_event(run, "checkpoint", step=step,
                      best_val_psnr=best if math.isfinite(best) else None)
            if archive_due:
                archived = archive_checkpoint(last, step)
                if archived is not None:
                    log_event(run, "checkpoint_archive", step=step, file=archived.name)
    test_checkpoint = last if args.test_at_last else run / "checkpoints/best.pth"
    best_state = torch.load(test_checkpoint, map_location="cpu", weights_only=False)
    ema.load_state_dict(best_state["ema"])
    test_scores = evaluate(ema, suite, manifest["splits"]["test"][:args.test_limit],
                           split_dir(args.images, "test"), split_dir(args.lr_images, "test"),
                           device, args.precision, run / "test", save_sr=True)
    write_report(spec, validation, best_state["step"], test_scores, report_dir)
    log_event(run, "complete", step=args.steps, best_step=best_state["step"], **test_scores)
    write_json(run / "status.json", {"state": "complete", "step": args.steps,
                                       "total_steps": args.steps, "best_step": best_state["step"],
                                       "elapsed_s": time.monotonic() - began, "updated_utc": now()})


if __name__ == "__main__":
    main()
