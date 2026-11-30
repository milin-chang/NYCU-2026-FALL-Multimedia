"""Shared utilities for HW4 Human-Machine Attention Alignment evaluation.

Provides:
- ResNet-50 Grad-CAM explanation generator
- ViT-B/16 Attention Rollout explanation generator
- Quantitative alignment metrics: CC, NSS, SIM, KL Divergence, AUC-Judd
- Statistics aggregation, distribution plots, and lowest-5 misalignment review grids
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score
import timm
import torch
import torch.nn.functional as F
from torchvision import models, transforms

EVAL_SIZE = (224, 224)
EPS = 1e-10


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_imagenet_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(EVAL_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def load_rgb_image(path: str | Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def load_gray_map(path: str | Path, size: Tuple[int, int] = EVAL_SIZE) -> np.ndarray:
    img = Image.open(path).convert("L").resize(size, Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)
    arr = np.maximum(arr, 0.0)
    if arr.max() > 0:
        arr = arr / arr.max()
    return arr


def load_binary_fixation_map(
    fix_path: Optional[str | Path],
    saliency_map: np.ndarray,
    size: Tuple[int, int] = EVAL_SIZE,
    top_percent: float = 10.0,
) -> Tuple[np.ndarray, bool]:
    """Load binary fixation map if available; otherwise derive from top-percentile of saliency."""
    if fix_path is not None and Path(fix_path).exists():
        ext = Path(fix_path).suffix.lower()
        if ext == ".mat":
            from scipy.io import loadmat
            mat = loadmat(str(fix_path))
            # Case 1: SALICON format with 'gaze' struct and 'resolution'
            if "gaze" in mat and "resolution" in mat:
                res = np.asarray(mat["resolution"]).ravel()
                h, w = int(res[0]), int(res[1])
                out = np.zeros((size[1], size[0]), dtype=np.uint8)
                gaze = mat["gaze"].ravel()
                for subj in gaze:
                    if hasattr(subj, "dtype") and subj.dtype.names and "fixations" in subj.dtype.names:
                        pts = np.asarray(subj["fixations"])
                        if pts.ndim == 2 and pts.shape[1] >= 2 and pts.size > 0:
                            # SALICON fixations are 1-indexed (x, y)
                            xs = pts[:, 0] - 1.0
                            ys = pts[:, 1] - 1.0
                            nx = np.clip((xs * size[0] / w).astype(int), 0, size[0] - 1)
                            ny = np.clip((ys * size[1] / h).astype(int), 0, size[1] - 1)
                            out[ny, nx] = 1
                if out.sum() > 0:
                    return out, True

            # Case 2: Common 2D matrix keys in MIT1003 / CAT2000 .mat fixation files
            arr = None
            for k in ["fixLocs", "fixationPts", "I", "map"]:
                if k in mat:
                    arr = np.asarray(mat[k], dtype=np.float32)
                    break
            if arr is None:
                for k, v in mat.items():
                    if not k.startswith("__") and isinstance(v, np.ndarray) and v.ndim == 2:
                        arr = v.astype(np.float32)
                        break
            if arr is not None and arr.ndim == 2 and arr.max() > 0:
                # Resize by mapping fixation coordinates onto target grid to preserve sparse points
                ys, xs = np.where(arr > 0)
                h, w = arr.shape
                out = np.zeros((size[1], size[0]), dtype=np.uint8)
                ny = np.clip((ys * size[1] / h).astype(int), 0, size[1] - 1)
                nx = np.clip((xs * size[0] / w).astype(int), 0, size[0] - 1)
                out[ny, nx] = 1
                if out.sum() > 0:
                    return out, True
        else:
            img = Image.open(fix_path).convert("L")
            arr = np.asarray(img, dtype=np.float32)
            if arr.max() > 0:
                ys, xs = np.where(arr > 0.5 * arr.max())
                h, w = arr.shape
                out = np.zeros((size[1], size[0]), dtype=np.uint8)
                ny = np.clip((ys * size[1] / h).astype(int), 0, size[1] - 1)
                nx = np.clip((xs * size[0] / w).astype(int), 0, size[0] - 1)
                out[ny, nx] = 1
                if out.sum() > 0:
                    return out, True

    # Fallback: top-percent threshold of human continuous saliency map
    thresh = np.percentile(saliency_map, 100.0 - top_percent)
    binary = (saliency_map >= thresh).astype(np.uint8)
    if binary.sum() == 0 or binary.sum() == binary.size:
        binary = (saliency_map > saliency_map.mean()).astype(np.uint8)
    return binary, False


def _normalize_minmax(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    arr = np.maximum(arr, 0.0)
    mn, mx = arr.min(), arr.max()
    if mx - mn < EPS:
        return np.zeros_like(arr)
    return (arr - mn) / (mx - mn)


def _normalize_prob(arr: np.ndarray) -> np.ndarray:
    arr = np.maximum(np.asarray(arr, dtype=np.float64), 0.0)
    s = arr.sum()
    if s < EPS:
        return np.full_like(arr, 1.0 / arr.size)
    return arr / s


def compute_all_metrics(
    pred_map: np.ndarray,
    human_sal: np.ndarray,
    human_fix: np.ndarray,
) -> Dict[str, float]:
    """Compute all 5 recommended metrics from HW4.pdf: CC, NSS, SIM, KL, AUC."""
    p = np.asarray(pred_map, dtype=np.float64)
    q = np.asarray(human_sal, dtype=np.float64)
    f = (np.asarray(human_fix) > 0)

    # 1. Pearson Correlation Coefficient (CC)
    p_std = p.std()
    q_std = q.std()
    if p_std < EPS or q_std < EPS:
        cc = 0.0
    else:
        p_z = (p - p.mean()) / p_std
        q_z = (q - q.mean()) / q_std
        cc = float(np.mean(p_z * q_z))

    # 2. Normalized Scanpath Saliency (NSS)
    if p_std < EPS or f.sum() == 0:
        nss = 0.0
    else:
        p_z = (p - p.mean()) / p_std
        nss = float(p_z[f].mean())

    # 3. Histogram / Saliency-map Similarity (SIM)
    p_prob = _normalize_prob(p)
    q_prob = _normalize_prob(q)
    sim = float(np.minimum(p_prob, q_prob).sum())

    # 4. KL Divergence: KL(Q || P), lower is better
    kl = float(np.sum(q_prob * np.log((q_prob + EPS) / (p_prob + EPS))))

    # 5. AUC (ROC-AUC against binary fixation map)
    if f.sum() == 0 or f.sum() == f.size:
        auc = 0.5
    else:
        auc = float(roc_auc_score(f.ravel().astype(np.int32), p.ravel()))

    return {
        "CC": cc,
        "NSS": nss,
        "SIM": sim,
        "KL": kl,
        "AUC": auc,
    }


class ResNet50GradCAM:
    """Pretrained ResNet-50 with Grad-CAM on layer4[-1]."""

    def __init__(self, device: torch.device):
        self.device = device
        weights = models.ResNet50_Weights.IMAGENET1K_V2
        self.categories = weights.meta["categories"]
        self.model = models.resnet50(weights=weights).to(device).eval()
        self.transform = get_imagenet_transform()
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None

        target_layer = self.model.layer4[-1]
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def explain(self, image: Image.Image) -> Tuple[np.ndarray, str, float]:
        x = self.transform(image).unsqueeze(0).to(self.device)
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        probs = F.softmax(logits, dim=1)
        conf, pred_idx = probs.max(dim=1)
        idx = int(pred_idx.item())
        score = logits[0, idx]
        score.backward()

        # Global-average pool gradients -> channel weights
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, H, W)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=EVAL_SIZE, mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()
        return _normalize_minmax(cam_np).astype(np.float32), self.categories[idx], float(conf.item())


class ViTAttentionRollout:
    """Pretrained ViT-B/16 with Attention Rollout (Abnar & Zuidema, 2020)."""

    def __init__(self, device: torch.device, discard_ratio: float = 0.0):
        self.device = device
        self.discard_ratio = discard_ratio
        self.model = timm.create_model("vit_base_patch16_224", pretrained=True).to(device).eval()
        self.categories = models.ResNet50_Weights.IMAGENET1K_V2.meta["categories"]
        self.transform = get_imagenet_transform()
        self._attentions: List[torch.Tensor] = []

        for blk in self.model.blocks:
            # Force explicit softmax attention so hook receives (B, H, N, N)
            if hasattr(blk.attn, "fused_attn"):
                blk.attn.fused_attn = False
            blk.attn.attn_drop.register_forward_hook(self._save_attn)

    def _save_attn(self, module, inp, out):
        # out is post-softmax attention weights (B, num_heads, N, N)
        self._attentions.append(out.detach())

    @torch.no_grad()
    def explain(self, image: Image.Image) -> Tuple[np.ndarray, str, float]:
        self._attentions.clear()
        x = self.transform(image).unsqueeze(0).to(self.device)
        logits = self.model(x)
        probs = F.softmax(logits, dim=1)
        conf, pred_idx = probs.max(dim=1)
        idx = int(pred_idx.item())

        # Compute attention rollout across all Transformer layers
        num_tokens = self._attentions[0].shape[-1]
        result = torch.eye(num_tokens, device=self.device)
        eye = torch.eye(num_tokens, device=self.device)

        for attn in self._attentions:
            # Mean across attention heads -> (N, N)
            attn_heads_fused = attn[0].mean(dim=0)
            if self.discard_ratio > 0.0:
                flat = attn_heads_fused.view(-1)
                k = int(flat.numel() * self.discard_ratio)
                if k > 0:
                    _, indices = flat.topk(k, largest=False)
                    flat[indices] = 0.0
            a = 0.5 * attn_heads_fused + 0.5 * eye
            a = a / (a.sum(dim=-1, keepdim=True) + EPS)
            result = torch.matmul(a, result)

        # CLS token attention to spatial patches (14 x 14)
        mask = result[0, 1:]
        grid_size = int(np.sqrt(mask.numel()))
        mask = mask.reshape(1, 1, grid_size, grid_size)
        mask = F.interpolate(mask, size=EVAL_SIZE, mode="bilinear", align_corners=False)
        mask_np = mask.squeeze().cpu().numpy()
        # Mild Gaussian smoothing to reduce patch-boundary artifacts
        mask_np = gaussian_filter(mask_np, sigma=2.0)
        return _normalize_minmax(mask_np).astype(np.float32), self.categories[idx], float(conf.item())


def overlay_heatmap(rgb_img: Image.Image, heatmap: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    img_np = np.asarray(rgb_img.resize(EVAL_SIZE, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    hm = _normalize_minmax(heatmap)
    cmap = plt.get_cmap("jet")(hm)[..., :3]
    blended = (1.0 - alpha) * img_np + alpha * cmap
    return np.clip(blended, 0.0, 1.0)


def save_distribution_plot(df: pd.DataFrame, dataset_name: str, out_path: Path) -> None:
    metrics = ["CC", "NSS", "SIM", "KL", "AUC"]
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    fig.suptitle(f"{dataset_name} (N={len(df)}) — Human-Model Alignment Score Distributions", fontsize=14, fontweight="bold")

    for ax, m in zip(axes, metrics):
        r_vals = df[f"resnet_{m}"].values
        v_vals = df[f"vit_{m}"].values
        ax.hist(r_vals, bins=12, alpha=0.55, label=f"ResNet-50 (μ={r_vals.mean():.3f})", color="#1f77b4")
        ax.hist(v_vals, bins=12, alpha=0.55, label=f"ViT-B/16 (μ={v_vals.mean():.3f})", color="#ff7f0e")
        direction = "↓ better" if m == "KL" else "↑ better"
        ax.set_title(f"{m} ({direction})", fontsize=11)
        ax.set_xlabel("Score")
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def save_lowest5_grid(
    records: List[Dict],
    dataset_name: str,
    model_prefix: str,
    model_label: str,
    out_path: Path,
) -> None:
    """Plot lowest-5 alignment cases (sorted by CC ascending) with clean non-overlapping layout."""
    sorted_recs = sorted(records, key=lambda r: r[f"{model_prefix}_CC"])[:5]
    fig, axes = plt.subplots(5, 3, figsize=(13.5, 17.5))
    fig.suptitle(
        f"{dataset_name} — Lowest 5 Alignment Cases ({model_label}, sorted by CC)",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )

    for row, rec in enumerate(sorted_recs):
        rgb = rec["rgb_img"]
        human_sal = rec["human_sal"]
        model_map = rec[f"{model_prefix}_map"]
        pred_cls = rec[f"{model_prefix}_pred"]
        pred_conf = rec[f"{model_prefix}_conf"]
        cat_info = f" [{rec['category']}]" if rec.get("category") else ""

        axes[row, 0].imshow(rgb.resize(EVAL_SIZE, Image.Resampling.BILINEAR))
        axes[row, 0].set_title(
            f"#{row+1} {rec['image_id']}{cat_info}\nPred: {pred_cls} ({pred_conf:.2f})",
            fontsize=9.5,
            pad=5,
        )

        axes[row, 1].imshow(overlay_heatmap(rgb, human_sal))
        axes[row, 1].set_title("Human Saliency Map" if row == 0 else "", fontsize=10.5, fontweight="bold", pad=5)

        axes[row, 2].imshow(overlay_heatmap(rgb, model_map))
        axes[row, 2].set_title(f"{model_label}" if row == 0 else "", fontsize=10.5, fontweight="bold", pad=5)

        score_str = (
            f"CC={rec[f'{model_prefix}_CC']:.3f} | NSS={rec[f'{model_prefix}_NSS']:.3f} | "
            f"SIM={rec[f'{model_prefix}_SIM']:.3f}\n"
            f"KL={rec[f'{model_prefix}_KL']:.3f} | AUC={rec[f'{model_prefix}_AUC']:.3f}"
        )
        axes[row, 2].set_xlabel(score_str, fontsize=9, labelpad=4)

        for c in range(3):
            axes[row, c].set_xticks([])
            axes[row, c].set_yticks([])

    fig.subplots_adjust(left=0.03, right=0.97, top=0.935, bottom=0.03, wspace=0.12, hspace=0.30)
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def run_evaluation_pipeline(
    dataset_name: str,
    samples: List[Dict],
    output_dir: Path,
) -> Dict:
    """Run ResNet-50 Grad-CAM and ViT Attention Rollout on sampled items and save all outputs.

    Each item in `samples` must be a dict with:
        - image_id: str
        - image_path: Path or str (or 'rgb_img': PIL.Image)
        - sal_path: Path or str (or 'human_sal': np.ndarray)
        - fix_path: Optional[Path or str]
        - category: Optional[str]
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"[{dataset_name}] Running on device: {device} | N={len(samples)}")

    resnet_cam = ResNet50GradCAM(device)
    vit_rollout = ViTAttentionRollout(device)

    rows = []
    vis_records = []
    used_real_fix_count = 0

    for i, item in enumerate(samples, 1):
        rgb = item["rgb_img"] if "rgb_img" in item else load_rgb_image(item["image_path"])
        human_sal = item["human_sal"] if "human_sal" in item else load_gray_map(item["sal_path"])
        human_fix, is_real_fix = load_binary_fixation_map(item.get("fix_path"), human_sal)
        if is_real_fix:
            used_real_fix_count += 1

        r_map, r_cls, r_conf = resnet_cam.explain(rgb)
        v_map, v_cls, v_conf = vit_rollout.explain(rgb)

        r_metrics = compute_all_metrics(r_map, human_sal, human_fix)
        v_metrics = compute_all_metrics(v_map, human_sal, human_fix)

        row = {
            "image_id": item["image_id"],
            "category": item.get("category", ""),
            "used_real_fixation": is_real_fix,
            "resnet_pred": r_cls,
            "resnet_conf": round(r_conf, 4),
            "vit_pred": v_cls,
            "vit_conf": round(v_conf, 4),
        }
        for k, val in r_metrics.items():
            row[f"resnet_{k}"] = round(val, 6)
        for k, val in v_metrics.items():
            row[f"vit_{k}"] = round(val, 6)
        rows.append(row)

        rec = dict(row)
        rec["rgb_img"] = rgb
        rec["human_sal"] = human_sal
        rec["resnet_map"] = r_map
        rec["vit_map"] = v_map
        vis_records.append(rec)

        if i % 10 == 0 or i == len(samples):
            print(f"[{dataset_name}] Processed {i}/{len(samples)}")

    df = pd.DataFrame(rows)
    csv_path = output_dir / "scores_per_image.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # Summary statistics
    metrics = ["CC", "NSS", "SIM", "KL", "AUC"]
    summary = {
        "dataset": dataset_name,
        "num_images": len(df),
        "real_fixation_maps_used": used_real_fix_count,
        "ResNet50_GradCAM": {},
        "ViT_AttentionRollout": {},
    }
    for m in metrics:
        for prefix, label in [("resnet", "ResNet50_GradCAM"), ("vit", "ViT_AttentionRollout")]:
            s = df[f"{prefix}_{m}"]
            summary[label][m] = {
                "mean": round(float(s.mean()), 4),
                "std": round(float(s.std()), 4),
                "median": round(float(s.median()), 4),
                "min": round(float(s.min()), 4),
                "max": round(float(s.max()), 4),
            }

    # Lowest 5 per model (by CC)
    summary["lowest5_ResNet50_by_CC"] = (
        df.sort_values("resnet_CC", ascending=True)
        .head(5)[["image_id", "category", "resnet_pred", "resnet_CC", "resnet_NSS", "resnet_SIM", "resnet_KL", "resnet_AUC"]]
        .to_dict(orient="records")
    )
    summary["lowest5_ViT_by_CC"] = (
        df.sort_values("vit_CC", ascending=True)
        .head(5)[["image_id", "category", "vit_pred", "vit_CC", "vit_NSS", "vit_SIM", "vit_KL", "vit_AUC"]]
        .to_dict(orient="records")
    )

    summary_path = output_dir / "summary_stats.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Plots
    save_distribution_plot(df, dataset_name, output_dir / "score_distributions.png")
    save_lowest5_grid(vis_records, dataset_name, "resnet", "ResNet-50 (Grad-CAM)", output_dir / "lowest5_resnet_gradcam.png")
    save_lowest5_grid(vis_records, dataset_name, "vit", "ViT-B/16 (Attention Rollout)", output_dir / "lowest5_vit_rollout.png")

    print(f"[{dataset_name}] Done! Saved results to {output_dir}")
    return summary
