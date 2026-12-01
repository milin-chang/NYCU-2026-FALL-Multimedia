# PA-SFIR

**Perception-Aware Spatial-Frequency Image Restoration** — lightweight face super-resolution based on SwinIR-S. This branch contains the final model and its reproducible comparison with SwinIR-S; it intentionally excludes earlier pilots and ablation variants.

## Method

PA-SFIR retains one 32×32 shifted-window Swin Transformer layer in each of four residual groups and replaces the other five layers with partial convolutional attention and spatial-frequency feed-forward blocks. A centered multiscale spatial gain guides convolutional attention and Haar-wavelet high-frequency corrections. The model uses an efficient fused attention implementation on CUDA and a compatible CPU fallback. The training strategy uses the complete prepared LR face image for PA-SFIR, rather than random P64 crops.

- [PA-SFIR architecture diagram (scale-independent backbone)](docs/architecture.svg)
- SwinIR-S: W8, 4 groups × 6 STL, 60 channels.
- PA-SFIR: W32, 4 groups × (1 STL + 5 PA-SF blocks), 60 channels.
- Inspiration: [SwinIR (ICCVW 2021)](https://github.com/JingyunLiang/SwinIR), [SAFMN (ICCV 2023)](https://openaccess.thecvf.com/content/ICCV2023/html/Sun_Spatially-Adaptive_Feature_Modulation_for_Efficient_Image_Super-Resolution_ICCV_2023_paper.html), ESC (ICCV 2025), and [WaveFace (CVPR 2024)](https://openaccess.thecvf.com/content/CVPR2024/papers/Miao_WaveFace_Authentic_Face_Restoration_with_Efficient_Frequency_Recovery_CVPR_2024_paper.pdf). The implementation is derived from the local project’s SwinIR/KAIR and modified blocks, not a reproduction of those three papers as complete models.

## Experimental protocol

| Condition | HR → native LR → model input | Generator scale | SwinIR-S patch | PA-SFIR patch |
|---|---|---:|---:|---:|
| Bicubic ×4 | 1024 → 256 → 256 | ×4 | P64 | P256 |
| Bicubic ×8 | 1024 → 128 → 128 | ×8 | P64 | P128 |
| ×16 degradation + pre-upsampling | 1024 → 64 → 256 | ×4 | P64 | P256 |

The third condition is **not standard native ×16 SR**. All six models were trained from random initialization for 100,000 steps, batch 1, BF16, Adam (2e-4, betas 0.9/0.999), MultiStepLR (50K, 80K, 90K, 95K; gamma 0.5), EMA 0.999, **pure L1 pixel loss**. The held-out split is 1,000 training / 125 validation / 125 test FFHQ images, seed 42. Evaluation is full RGB and uses the fixed 100K EMA checkpoint. Here P counts LR pixels, not attention window size. Different patch sizes mean the comparison measures architecture and training strategy jointly, not an architecture-only ablation.

## Final evaluation (125 test images)

| Metric | ×4 SwinIR-S | ×4 PA-SFIR | ×8 SwinIR-S | ×8 PA-SFIR | ×16-deg. SwinIR-S | ×16-deg. PA-SFIR |
|---|---:|---:|---:|---:|---:|---:|
| PSNR ↑ | 35.061941 | **35.193738** | 31.461402 | **31.482407** | 28.346888 | **28.624382** |
| SSIM ↑ | 0.997596 | **0.997643** | 0.954678 | **0.954806** | 0.867915 | **0.874951** |
| LPIPS ↓ | 0.208268 | **0.204868** | 0.349925 | **0.347822** | 0.474296 | **0.460251** |
| DISTS ↓ | 0.111435 | **0.108825** | **0.211827** | 0.213633 | 0.326669 | **0.318994** |
| MS-SSIM ↑ | 0.982213 | **0.982613** | 0.943640 | **0.943800** | 0.878917 | **0.884074** |
| FSIM ↑ | 0.998910 | **0.998933** | 0.978716 | **0.978749** | 0.917440 | **0.923141** |
| VIFp ↑ | 0.555141 | **0.559568** | 0.369995 | **0.371311** | 0.230483 | **0.240072** |
| UQI ↑ | 0.986998 | **0.987966** | 0.979626 | **0.980181** | 0.969801 | **0.970704** |

All final models had their best validation PSNR at 100K. PA-SFIR led all four target structural/image-quality metrics (MS-SSIM, FSIM, VIFp, UQI) at each condition. DISTS worsened slightly at ×8. Results are objective image-quality metrics, not a human perceptual study.

See [machine-readable metrics](reports/final/metrics.json), the six folders under `reports/final/x4`, `x8` and `x16` (original specs with machine-local paths relativized, validation means and test per-image CSV), and [selected comparison cases](reports/final/matched_selection_details.json).

### Numerical plots (100K training steps)

The convergence curves use the 125-image validation split at each 10K checkpoint. The final bars show the eight metrics on the separate 125-image held-out test split.

| Condition | Eight-metric validation curves | Training loss and learning rate | Final test metric bars |
|---|---|---|---|
| Bicubic ×4 | [Convergence curves](reports/final/figures/x4_validation_trend_100k.png) | [Training curves](reports/final/figures/x4_training_convergence_100k.png) | [Bar chart](reports/final/figures/x4_final_evaluation_100k_bars.png) |
| Bicubic ×8 | [Convergence curves](reports/final/figures/x8_validation_trend_100k.png) | [Training curves](reports/final/figures/x8_training_convergence_100k.png) | [Bar chart](reports/final/figures/x8_final_evaluation_100k_bars.png) |
| ×16 degradation | [Convergence curves](reports/final/figures/validation_trend_100k.png) | [Training curves](reports/final/figures/training_convergence_100k.png) | [Bar chart](reports/final/figures/final_evaluation_100k_bars.svg) |

**Model efficiency:** [Parameter count, inference latency, memory and MACs](reports/final/figures/efficiency_comparison_100k_bars.svg) and [benchmark data](reports/final/figures/inference_vs_swinir_100k.json).

The efficiency benchmark used 256×256 model input on RTX 5070 Ti with concurrent training: estimated MACs increased, while parameters, measured median latency and additional forward memory decreased. Do not treat it as an idle-GPU benchmark.

## Figures

### Visual comparisons (100K checkpoints)

Open the matched full-image and enlarged local-detail comparisons for each condition below. Both models use the same input images and crop coordinates.

| Condition | Full-image comparison | Nine local-detail crops |
|---|---|---|
| ×4 | [View full images](reports/final/figures/x4_matched_full_100k.png) | [View enlarged details](reports/final/figures/x4_matched_local_100k.png) |
| ×8 | [View full images](reports/final/figures/x8_matched_full_100k.png) | [View enlarged details](reports/final/figures/x8_matched_local_100k.png) |
| ×16 degradation | [View full images](reports/final/figures/x16_matched_full_100k.png) | [View enlarged details](reports/final/figures/x16_matched_local_100k.png) |

The six image plates use the same held-out images and matched crop coordinates. They are deliberately favorable examples, not a random sample. FFHQ images originate from the [FFHQ dataset](https://github.com/NVlabs/ffhq-dataset); underlying images are subject to their individual licenses.

## Local experiment runs and checkpoints

Download any of the six complete 100K experiments from the release using the links below. Extract each ZIP into `runs/` to restore its original folder name and all saved artifacts. The best checkpoint is included inside each ZIP, at the local path shown in the last column.

| Condition | Model | Generator scale | Download complete run | Best checkpoint (after extraction) |
|---|---|---:|---|---|
| Bicubic ×4 | SwinIR-S | 4 | [Download ZIP (275 MiB)](https://github.com/milin-chang/NYCU-2026-FALL-Multimedia/releases/download/pasfir-100k-runs/bicubic-x4-swinir-s-100k.zip) | `runs/replacestl_native_bicubic_100k_20261201_bicubic_native_x4_baseline_100000steps/checkpoints/best.pth` |
| Bicubic ×4 | PA-SFIR | 4 | [Download ZIP (279 MiB)](https://github.com/milin-chang/NYCU-2026-FALL-Multimedia/releases/download/pasfir-100k-runs/bicubic-x4-pa-sfir-100k.zip) | `runs/replacestl_native_bicubic_100k_20261201_bicubic_native_x4_pa_convattn_centered_wavelet_w32_100000steps/checkpoints/best.pth` |
| Bicubic ×8 | SwinIR-S | 8 | [Download ZIP (266 MiB)](https://github.com/milin-chang/NYCU-2026-FALL-Multimedia/releases/download/pasfir-100k-runs/bicubic-x8-swinir-s-100k.zip) | `runs/replacestl_native_bicubic_100k_20261201_bicubic_native_x8_baseline_100000steps/checkpoints/best.pth` |
| Bicubic ×8 | PA-SFIR | 8 | [Download ZIP (271 MiB)](https://github.com/milin-chang/NYCU-2026-FALL-Multimedia/releases/download/pasfir-100k-runs/bicubic-x8-pa-sfir-100k.zip) | `runs/replacestl_native_bicubic_100k_20261201_bicubic_native_x8_pa_convattn_centered_wavelet_w32_100000steps/checkpoints/best.pth` |
| ×16 degradation | SwinIR-S | 4 | [Download ZIP (242 MiB)](https://github.com/milin-chang/NYCU-2026-FALL-Multimedia/releases/download/pasfir-100k-runs/degradation-x16-swinir-s-100k.zip) | `runs/replacestl_wavelet_x16_mixed_loss_100k_20261130_bicubic_x16_degraded_baseline_100000steps/checkpoints/best.pth` |
| ×16 degradation | PA-SFIR | 4 | [Download ZIP (244 MiB)](https://github.com/milin-chang/NYCU-2026-FALL-Multimedia/releases/download/pasfir-100k-runs/degradation-x16-pa-sfir-100k.zip) | `runs/replacestl_wavelet_x16_w32_p256_l1_100k_20261130_bicubic_x16_degraded_pa_convattn_centered_wavelet_w32_100000steps/checkpoints/best.pth` |

All six `best.pth` checkpoints correspond to 100,000 training steps. Each run has the following layout:

```text
runs/<original-run-name>/
  checkpoints/
    best.pth
    last.pth
    step_010000.pth
    ...
    step_100000.pth
  validation/
  test/
  console.log
  events.jsonl
  status.json
```

The six run folders contain approximately 6.72 GiB of data and are **not tracked by Git**. Both models' complete training outputs and checkpoints are distributed as six ZIP assets (approximately 1.54 GiB total) in the [PA-SFIR 100K Runs Release](https://github.com/milin-chang/NYCU-2026-FALL-Multimedia/releases/tag/pasfir-100k-runs).

For a fresh checkout, download the ZIP files you need from the release and extract them directly into `runs/`. The ZIPs retain the original folder names, so the checkpoint paths above and Demo commands work without renaming any files. The release also provides `SHA256SUMS.txt` for archive verification. The tracked final metric tables and figures remain available under `reports/final/`.

To download all six archives using GitHub CLI (from the repository root):

```powershell
gh release download pasfir-100k-runs --repo milin-chang/NYCU-2026-FALL-Multimedia --pattern "*.zip" --dir release_assets
New-Item -ItemType Directory -Path runs -Force | Out-Null
Get-ChildItem release_assets -Filter "*.zip" | ForEach-Object {
    Expand-Archive -LiteralPath $_.FullName -DestinationPath runs
}
```

The extraction commands are for a fresh checkout; skip extracting files that already exist in your local `runs/` directory. Original FFHQ input images are still obtained separately.

## Reproduce on Windows

Use Python 3.11, Git, and a CUDA-capable PyTorch-compatible GPU. The setup script locates `uv` on PATH or reuses the existing executable, Python installation, pinned KAIR checkout and package cache from the primary Git worktree. For a standalone clone without uv, install it using `winget install --id astral-sh.uv --exact` and reopen the terminal, or pass `-UvPath <path-to-uv.exe>` to the setup script. The script creates this worktree's own virtual environment.

```powershell
.\src\setup.ps1
.\scripts\download_ffhq_split.ps1
& .\src\.venv\Scripts\python.exe .\src\prepare_bicubic.py --scale 4
& .\src\.venv\Scripts\python.exe .\src\prepare_bicubic.py --scale 8
& .\src\.venv\Scripts\python.exe .\src\prepare_bicubic.py --scale 16
```

The tracked split manifest and ID list define the exact 1,250 source images. Dataset images and local experiment runs are kept outside the tracked source tree. To use previously obtained data, place the original aligned RGB PNGs under `dataset/ffhq_1024/{train,val,test}` according to the manifest. Dataset download availability and individual FFHQ licenses may vary.

For each scale, run the two model commands separately (or in separate terminals if GPU memory permits):

```powershell
.\scripts\train_pasfir.ps1 -Scale 4 -Model SwinIR-S
.\scripts\train_pasfir.ps1 -Scale 4 -Model PA-SFIR
.\scripts\train_pasfir.ps1 -Scale 8 -Model SwinIR-S
.\scripts\train_pasfir.ps1 -Scale 8 -Model PA-SFIR
.\scripts\train_pasfir.ps1 -Scale 16 -Model SwinIR-S
.\scripts\train_pasfir.ps1 -Scale 16 -Model PA-SFIR
```

Monitor the reproduced runs with `.\scripts\watch_pasfir.ps1 -Interval 10`.

Training saves `best.pth`, `last.pth`, and an archive every 10K steps, and writes all eight validation/test metrics to `runs/` and `reports/`. Append `-Resume` to restart a run from its own saved checkpoint. The wrapper writes new run names; it does not automatically resume historical results.

## Demo (Pretrained Weights)

No retraining is required. Run the following commands from the PA-SFIR repository root in PowerShell. If the Python environment has not been prepared yet, run `.\src\setup.ps1` first.

The examples use the existing test image `00051.png` from the original experiment worktree. Set the dataset path to your own prepared LR image directory if it is located elsewhere. All examples use the corresponding 100K `best.pth` checkpoint from `runs/` and write the results to `outputs/`.

```powershell
$python = ".\src\.venv\Scripts\python.exe"
$dataset = "../multimedia_final_project/dataset"
```

### Demo A: PA-SFIR, Bicubic ×4

```powershell
& $python .\src\infer_pasfir.py --model pasfir --scale 4 --input "$dataset/ffhq_lightweight_x4/test/00051.png" --weights "runs/replacestl_native_bicubic_100k_20261201_bicubic_native_x4_pa_convattn_centered_wavelet_w32_100000steps/checkpoints/best.pth" --output "outputs/pasfir_x4.png"
```

### Demo B: PA-SFIR, Bicubic ×8

```powershell
& $python .\src\infer_pasfir.py --model pasfir --scale 8 --input "$dataset/ffhq_lightweight_x8/test/00051.png" --weights "runs/replacestl_native_bicubic_100k_20261201_bicubic_native_x8_pa_convattn_centered_wavelet_w32_100000steps/checkpoints/best.pth" --output "outputs/pasfir_x8.png"
```

### Demo C: PA-SFIR, ×16 degradation

```powershell
& $python .\src\infer_pasfir.py --model pasfir --scale 4 --input "$dataset/ffhq_lightweight_x4_bicubic_x16_degraded/test/00051.png" --weights "runs/replacestl_wavelet_x16_w32_p256_l1_100k_20261130_bicubic_x16_degraded_pa_convattn_centered_wavelet_w32_100000steps/checkpoints/best.pth" --output "outputs/pasfir_x16.png"
```

The ×16 degradation experiment uses a pre-upsampled 256×256 LR input and a ×4 generator. Do not use `--scale 16` with this checkpoint.

### Demo D: SwinIR-S comparison, Bicubic ×4

```powershell
& $python .\src\infer_pasfir.py --model baseline --scale 4 --input "$dataset/ffhq_lightweight_x4/test/00051.png" --weights "runs/replacestl_native_bicubic_100k_20261201_bicubic_native_x4_baseline_100000steps/checkpoints/best.pth" --output "outputs/swinir_s_x4.png"
```

To compare the ×8 or ×16 degradation results, select the matching SwinIR-S checkpoint from the local runs table above, use `--model baseline`, and keep the same input and generator scale as the corresponding PA-SFIR demo.

### CLI arguments

| Argument | Meaning |
|---|---|
| `--model pasfir` | Use PA-SFIR |
| `--model baseline` | Use SwinIR-S |
| `--scale 4` or `8` | Generator upsampling factor; must match checkpoint |
| `--input` | Prepared LR image file |
| `--weights` | A compatible EMA checkpoint, such as `best.pth` or `step_030000.pth` |
| `--output` | Destination for the restored PNG |

You can replace the example input path with your own LR image. The script automatically selects CUDA when available, creates the output directory, and prints the checkpoint step after saving the restored image.

KAIR base code is covered by [its MIT license](src/LICENSE-KAIR).
