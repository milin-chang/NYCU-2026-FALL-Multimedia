"""Prepare the three final bicubic conditions using the fixed FFHQ image split."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from benchmark_swinir import PROJECT_ROOT, KAIR_COMMIT
from utils.utils_image import imresize_np, single2uint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=int, choices=(4, 8, 16), required=True)
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "dataset/ffhq_hf_split_seed42_1000_125_125.json")
    parser.add_argument("--images", type=Path, default=PROJECT_ROOT / "dataset/ffhq_1024")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    scale = args.scale
    side = 256 if scale == 16 else 1024 // scale
    out = args.out or PROJECT_ROOT / "dataset" / ("ffhq_lightweight_x4_bicubic_x16_degraded" if scale == 16 else f"ffhq_lightweight_x{scale}")
    manifest_bytes = args.manifest.read_bytes()
    manifest = json.loads(manifest_bytes)
    splits = manifest["splits"]
    counts = {k: len(splits[k]) for k in ("train", "val", "test")}
    names = [n for split in counts for n in splits[split]]
    if counts != manifest["counts"] or len(names) != len(set(names)):
        raise ValueError("Invalid split manifest.")
    info = {"manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(), "images": len(names),
            "counts": counts, "lr_size": [side, side], "layout": "train/val/test", "kair_commit": KAIR_COMMIT}
    if scale == 16:
        info.update({"hr_size": [1024, 1024], "method": "KAIR bicubic downsample then bicubic upsample to fixed x4 input",
                     "effective_downsample_factor": 16, "intermediate_size": [64, 64], "downsample_scale": 1/16,
                     "upsample_scale": 4.0, "antialiasing": True, "quantization": "float32 intermediate; clip/round only final 8-bit RGB PNG"})
    else:
        info["method"] = f"utils_image.imresize_np, scale={1/scale:g}, antialiasing=True, single2uint"
        if scale == 8:
            info.update({"effective_downsample_factor": scale, "pre_upsampling": False})
    metadata = out / "metadata.json"
    if metadata.exists() and json.loads(metadata.read_text(encoding="utf8")) != info:
        raise ValueError(f"Existing metadata differs: {metadata}")
    torch.set_num_threads(1)
    for split in counts:
        folder = out / split
        folder.mkdir(parents=True, exist_ok=True)
        for i, name in enumerate(splits[split], 1):
            target = folder / name
            if target.exists():
                with Image.open(target) as im:
                    if im.size == (side, side) and im.mode == "RGB":
                        im.verify(); continue
            with Image.open(args.images / split / name) as source:
                hr = ImageOps.exif_transpose(source).convert("RGB")
                if hr.size != (1024, 1024):
                    raise ValueError(f"Unexpected HR size for {name}")
                pixels = np.asarray(hr, dtype=np.float32) / 255
            lr = imresize_np(pixels, 1/scale, antialiasing=True)
            if scale == 16:
                lr = imresize_np(lr, 4, antialiasing=True)
            assert lr.shape == (side, side, 3)
            temp = target.with_suffix(".part")
            Image.fromarray(single2uint(lr)).save(temp, format="PNG")
            temp.replace(target)
            if i % 100 == 0 or i == counts[split]: print(f"x{scale} {split}: {i}/{counts[split]}", flush=True)
    metadata.write_text(json.dumps(info, indent=2)+"\n", encoding="utf8")
    print(out)


if __name__ == "__main__":
    main()
