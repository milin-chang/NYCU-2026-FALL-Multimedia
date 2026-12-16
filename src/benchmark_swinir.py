"""Construct the models and extract spatially aligned LR/HR training pairs."""

import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps


PROJECT_ROOT = Path(__file__).resolve().parents[1]
KAIR_ROOT = Path(__file__).resolve().parent / "upstream/KAIR"
KAIR_COMMIT = "fc1732f4a4514e42ce15e5b3a1e18c828af47a1e"
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mpl-cache"))
sys.path.insert(0, str(KAIR_ROOT))


PA_SFIR = "pa-convattn-centered-wavelet-w32"
W32_ABLATIONS = {f"{PA_SFIR}-{arm}": arm for arm in ("no-gain", "no-wavelet")}
W32_VARIANTS = (PA_SFIR, *W32_ABLATIONS)
MODEL_VARIANTS = ("baseline", *W32_VARIANTS)


def make_model(variant="baseline", upscale=4):
    from network_swinir import SwinIR
    from network_replacestl_wavelet_w32 import Window32CenteredWaveletSwinIR
    if variant not in MODEL_VARIANTS or upscale not in (4, 8):
        raise ValueError(f"Unsupported model or scale: {variant}, x{upscale}")
    model_type = Window32CenteredWaveletSwinIR if variant == PA_SFIR else SwinIR
    options = {}
    if variant in W32_ABLATIONS:
        from network_replacestl_ablation import AblationW32SwinIR
        model_type = AblationW32SwinIR
        options["ablation"] = W32_ABLATIONS[variant]
    return model_type(img_size=64, patch_size=1, in_chans=3, embed_dim=60,
                      depths=[6] * 4, num_heads=[6] * 4,
                      window_size=32 if variant in W32_VARIANTS else 8, mlp_ratio=2,
                      upscale=upscale, img_range=1.0, upsampler="pixelshuffledirect",
                      resi_connection="1conv", **options)


def make_pair(path, lr_path, seed, return_transform=False, patch_size=64, upscale=4):
    from utils.utils_image import augment_img

    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    with Image.open(path) as raw:
        hr = np.asarray(ImageOps.exif_transpose(raw).convert("RGB"), dtype=np.float32) / 255.0
    with Image.open(lr_path) as raw:
        lr = np.asarray(raw.convert("RGB"), dtype=np.float32) / 255.0
    if hr.shape[0] != lr.shape[0] * upscale or hr.shape[1] != lr.shape[1] * upscale:
        raise ValueError(f"LR/HR dimensions do not match x{upscale}: {path}, {lr_path}")
    if not 1 <= patch_size <= min(lr.shape[:2]):
        raise ValueError(f"LR patch {patch_size} does not fit {lr.shape[:2]}: {lr_path}")
    x = random.randrange(lr.shape[1] - patch_size + 1)
    y = random.randrange(lr.shape[0] - patch_size + 1)
    lr = lr[y:y + patch_size, x:x + patch_size]
    hr = hr[upscale * y:upscale * (y + patch_size), upscale * x:upscale * (x + patch_size)]
    mode = random.randint(0, 7)
    lr, hr = augment_img(lr, mode), augment_img(hr, mode)
    pair = (torch.from_numpy(np.ascontiguousarray(lr.transpose(2, 0, 1), dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(hr.transpose(2, 0, 1), dtype=np.float32)))
    if return_transform:
        return (*pair, x, y, mode)
    return pair


