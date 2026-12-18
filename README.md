# PA-SFIR: Perception-Aware Spatial-Frequency Image Restoration

<p align="center">
  <strong>Lightweight face super-resolution with spatial and frequency-aware features</strong><br>
  NYCU Multimedia · Final Project
</p>

<p align="center">
  <a href="#method">Architecture</a> &nbsp;|&nbsp;
  <a href="#final-evaluation-125-test-images">Results</a> &nbsp;|&nbsp;
  <a href="#visual-results">Visual Results</a> &nbsp;|&nbsp;
  <a href="#model-zoo">Pretrained Models</a> &nbsp;|&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;|&nbsp;
  <a href="https://github.com/milin-chang/NYCU-2026-FALL-Multimedia/releases/tag/pasfir-100k-runs">Release</a>
</p>

<p align="center">
  <a href="docs/teaser_gallery.png"><img src="docs/teaser_gallery.png" width="940" alt="Six FFHQ faces compared using Bicubic, SwinIR-S, PA-SFIR and ground truth across three degradation conditions"></a>
</p>
<p align="center"><em>Six selected FFHQ examples across ×4, ×8 and ×16 degradation. Red boxes locate the 192×192 crop; each row reports its target local metric and the PA-SFIR gain. Click to enlarge.</em></p>

---

## Overview

PA-SFIR is a lightweight face super-resolution model built on SwinIR-S. We replace most Swin Transformer layers with partial convolutional attention and spatial-frequency feed-forward blocks, while retaining shifted-window attention for contextual modeling. The aim is to preserve fine facial structure and visual information without sacrificing general reconstruction quality.

**Highlights**

- **Spatial-frequency feature learning:** centered multiscale spatial modulation and Haar-wavelet high-frequency corrections.
- **100K test results** — PA-SFIR had the better mean on all seven metrics at both ×4 and ×8. See the [paired comparisons](reports/rescore_100k/paired.csv).
- **Lightweight backbone:** for the tested ×4 generator, 11.68% fewer trainable parameters, with lower measured latency and incremental forward memory. Estimated MACs increase; see the [efficiency benchmark](#efficiency).
- **Reproducible experiments:** six complete 100K runs, checkpoints every 10K steps, per-image evaluation reports and ready-to-run inference commands.

## Method

PA-SFIR preserves the residual SwinIR-S backbone and uses three complementary feature-processing mechanisms:

1. **Window attention (W32):** one 32×32 shifted-window Swin Transformer layer per residual group captures contextual features. A fused CUDA attention path is provided, with a compatible CPU fallback.
2. **PA-guided ConvAttn:** partial convolutional attention with a centered, multiscale spatial feature gain.
3. **Spatial-frequency FFN:** Haar DWT/IDWT-based low- and high-frequency feature processing, including modulated high-frequency residual corrections.

| Backbone | Channels | Residual groups | Layers per group |
|---|---:|---:|---|
| SwinIR-S | 60 | 4 | 6 STL (W8) |
| PA-SFIR | 60 | 4 | 1 STL (W32) + 5 PA-SF blocks |

<details open>
<summary><strong>PA-SFIR architecture — click to expand or collapse</strong></summary>
<br>
<p align="center">
  <a href="docs/architecture.svg"><img src="docs/architecture.svg" width="850" alt="Numbered PA-SFIR model architecture"></a>
</p>
<p align="center"><a href="docs/architecture.svg">Open the full-resolution architecture diagram</a></p>
</details>

The backbone is shared across scales; the PixelShuffle output head is scale-specific. The design is inspired by [SwinIR (ICCVW 2021)](https://github.com/JingyunLiang/SwinIR), [SAFMN (ICCV 2023)](https://openaccess.thecvf.com/content/ICCV2023/html/Sun_Spatially-Adaptive_Feature_Modulation_for_Efficient_Image_Super-Resolution_ICCV_2023_paper.html), [ESC (ICCV 2025)](https://www.openaccess.thecvf.com/content/ICCV2025/papers/Lee_Emulating_Self-attention_with_Convolution_for_Efficient_Image_Super-Resolution_ICCV_2025_paper.pdf) and [WaveFace (CVPR 2024)](https://openaccess.thecvf.com/content/CVPR2024/papers/Miao_WaveFace_Authentic_Face_Restoration_with_Efficient_Frequency_Recovery_CVPR_2024_paper.pdf). This project adapts selected ideas rather than reproducing those complete models.

## Experimental Setup

We use a fixed [FFHQ](https://github.com/NVlabs/ffhq-dataset) split with 1,000 training, 125 validation and 125 held-out test images (seed 42). All six models are trained from random initialization for 100,000 steps with **L1 pixel loss only**.

| Condition | HR → native LR → model input | Generator scale | SwinIR-S LR patch | PA-SFIR LR patch |
|---|---|---:|---:|---:|
| Bicubic ×4 | 1024 → 256 → 256 | ×4 | P64 | P256 |
| Bicubic ×8 | 1024 → 128 → 128 | ×8 | P64 | P128 |
| ×16 degradation + pre-upsampling | 1024 → 64 → 256 | ×4 | P64 | P256 |

P denotes the LR training crop side length, not the attention window. The ×16 degradation experiment pre-upsamples the native LR to 256×256 before the ×4 generator; it is **not native ×16 super-resolution**.

<details>
<summary><strong>Training and evaluation settings</strong></summary>

| Setting | Value |
|---|---|
| Training steps | 100,000 |
| Batch size / precision | 1 / BF16 |
| Optimizer | Adam, LR 2e-4, betas (0.9, 0.999) |
| Scheduler | MultiStepLR, milestones 50K / 80K / 90K / 95K, gamma 0.5 |
| Loss | L1 pixel loss |
| EMA decay | 0.999 |
| Validation / checkpoint interval | 10K steps |
| Evaluation | Full RGB, fixed final 100K EMA weights |

All final models attained their best validation PSNR at 100K. The comparison includes both the architecture and training-patch strategy, so it should not be interpreted as an architecture-only ablation.
</details>

## Final evaluation (125 test images)

We rescored saved RGB outputs on the same 125 FFHQ test faces per model. Each value is a mean over images. Arrows show the preferred direction. Bold marks the best mean within each scale.

[Mean scores](reports/rescore_100k/summary.csv) · [Per-image scores](reports/rescore_100k/per_image.csv) · [Paired differences and 95% intervals](reports/rescore_100k/paired.csv) · [Evaluation protocol](reports/rescore_100k/README.md)

### General metrics

| Metric | ×4 SwinIR-S | ×4 PA-SFIR | ×8 SwinIR-S | ×8 PA-SFIR |
| --- | ---: | ---: | ---: | ---: |
| PSNR (dB) ↑ | 35.061941 | **35.193738** | 31.461402 | **31.482407** |
| SSIM ↑ | 0.997596 | **0.997643** | 0.954678 | **0.954806** |
| LPIPS ↓ | 0.208268 | **0.204868** | 0.349925 | **0.347822** |
| TOPIQ-FR ↑ | 0.739976 | **0.752652** | 0.484076 | **0.486117** |
| PieAPP ↓ | 1.038881 | **0.996416** | 2.373075 | **2.364088** |

### Face-domain evaluation

DSL-FIQA estimates facial image quality. MUSIQ is a general image quality model applied here to faces. Both score the output without a reference image. Neither measures identity preservation or directly records human preference.

| Metric | ×4 SwinIR-S | ×4 PA-SFIR | ×8 SwinIR-S | ×8 PA-SFIR |
| --- | ---: | ---: | ---: | ---: |
| DSL-FIQA ↑ | 0.689856 | **0.693373** | 0.546316 | **0.550349** |
| MUSIQ ↑ | 64.729330 | **65.475466** | 52.794642 | **53.241863** |

The TOPIQ-FR gain was larger at ×4 (+0.012676) than at ×8 (+0.002040). The comparisons include the training crop strategy as well as the architecture. The paired intervals describe image-to-image variation for these checkpoints.

<details>
<summary>Original eight-metric results and plots, including ×16 degradation</summary>

The original evaluation below uses a different metric set. The seven-metric rerun covers native ×4 and ×8 only.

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

Bold denotes the better mean on the same 125 test images. PA-SFIR improves all four target image-quality metrics in every condition, with the largest PSNR gain under ×16 degradation (+0.278 dB). These are objective image-quality measurements, **not** statistical significance tests or a human perceptual study.

[Original metrics (JSON)](reports/final/metrics.json) · [×4 per-image reports](reports/final/x4) · [×8 per-image reports](reports/final/x8) · [×16 per-image reports](reports/final/x16)

**Original numerical plots**

The convergence curves use the 125-image validation split at each 10K checkpoint. The final bars show the eight metrics on the separate held-out test split.

| Condition | Eight-metric validation curves | Training loss & LR | Final test metric bars |
|---|---|---|---|
| Bicubic ×4 | [Convergence](reports/final/figures/x4_validation_trend_100k.png) | [Training curves](reports/final/figures/x4_training_convergence_100k.png) | [Bar chart](reports/final/figures/x4_final_evaluation_100k_bars.png) |
| Bicubic ×8 | [Convergence](reports/final/figures/x8_validation_trend_100k.png) | [Training curves](reports/final/figures/x8_training_convergence_100k.png) | [Bar chart](reports/final/figures/x8_final_evaluation_100k_bars.png) |
| ×16 degradation | [Convergence](reports/final/figures/validation_trend_100k.png) | [Training curves](reports/final/figures/training_convergence_100k.png) | [Bar chart](reports/final/figures/final_evaluation_100k_bars.svg) |

<p align="center"><a href="reports/final/figures/final_evaluation_100k_bars.svg"><img src="reports/final/figures/final_evaluation_100k_bars.png" width="820" alt="Final eight-metric comparison at x16 degradation"></a></p>

</details>

### Efficiency

| Metric (×4 generator) | SwinIR-S | PA-SFIR | Change |
|---|---:|---:|---:|
| Trainable parameters | 929,628 | **821,081** | −11.68% |
| Median inference latency | 202.42 ms | **131.44 ms** | −35.07% |
| Additional peak forward memory | 324.59 MiB | **202.28 MiB** | −37.68% |
| Estimated MACs | **69.80 G** | 91.16 G | +30.61% |
| Persistent buffers | **12.75 MiB** | 64.00 MiB | +401.96% |

[Efficiency chart](reports/final/figures/efficiency_comparison_100k_bars.svg) · [Raw benchmark data](reports/final/figures/inference_vs_swinir_100k.json)

The benchmark uses 256×256 LR → 1024×1024 SR, batch 1, BF16, RTX 5070 Ti and 12 interleaved forward trials per model with concurrent training active. Latency excludes loading and warmup. Additional peak forward memory excludes already-loaded weights, persistent buffers and input allocations. Estimated MACs exclude pooling, normalization and elementwise operations. These results should not be interpreted as an idle-GPU benchmark or a reduction in total computation.

## Visual Results

Inspired by the compact, row-wise comparison layout in [SwinIR Figure 5](https://arxiv.org/pdf/2108.10257#page=7), we show several faces in a shared method-column grid. The red box locates the region, and the four adjacent columns compare Bicubic, SwinIR-S, PA-SFIR and the HR reference without changing crop coordinates.

### Compact galleries (eight matched examples per condition)

The same eight distinct FFHQ images and 192×192 crops are used at all three degradation conditions. Two examples are selected for each target metric (MS-SSIM, FSIM, VIFp, UQI). All eight selected regions improve their designated metric at every condition. The gallery covers eyes, lips, hair strands, facial hair, jawlines and wrinkles.

| Condition | Eight matched examples | Full images | Shared four-metric crops | Per-condition four-metric crops | Original nine crops |
|---|---|---|---|---|---|
| Bicubic ×4 | [Gallery](reports/final/figures/x4_compact_gallery_100k.png) | [Full comparison](reports/final/figures/x4_matched_full_100k.png) | [Matched four](reports/final/figures/x4_four_metric_face_matched_100k.png) | [Face-focused four](reports/final/figures/x4_four_metric_face_local_100k.png) | [Nine crops](reports/final/figures/x4_matched_local_100k.png) |
| Bicubic ×8 | [Gallery](reports/final/figures/x8_compact_gallery_100k.png) | [Full comparison](reports/final/figures/x8_matched_full_100k.png) | [Matched four](reports/final/figures/x8_four_metric_face_matched_100k.png) | [Face-focused four](reports/final/figures/x8_four_metric_face_local_100k.png) | [Nine crops](reports/final/figures/x8_matched_local_100k.png) |
| ×16 degradation | [Gallery](reports/final/figures/x16_compact_gallery_100k.png) | [Full comparison](reports/final/figures/x16_matched_full_100k.png) | [Matched four](reports/final/figures/x16_four_metric_face_matched_100k.png) | [Face-focused four](reports/final/figures/x16_four_metric_face_local_100k.png) | [Nine crops](reports/final/figures/x16_matched_local_100k.png) |

<details>
<summary><strong>Bicubic ×4 — eight matched examples</strong></summary>
<br>
<p align="center"><a href="reports/final/figures/x4_compact_gallery_100k.png"><img src="reports/final/figures/x4_compact_gallery_100k.png" width="940" alt="Eight matched local comparisons for Bicubic x4"></a></p>
</details>

<details>
<summary><strong>Bicubic ×8 — eight matched examples</strong></summary>
<br>
<p align="center"><a href="reports/final/figures/x8_compact_gallery_100k.png"><img src="reports/final/figures/x8_compact_gallery_100k.png" width="940" alt="Eight matched local comparisons for Bicubic x8"></a></p>
</details>

<details>
<summary><strong>×16 degradation — eight matched examples</strong></summary>
<br>
<p align="center"><a href="reports/final/figures/x16_compact_gallery_100k.png"><img src="reports/final/figures/x16_compact_gallery_100k.png" width="940" alt="Eight matched local comparisons for x16 degradation"></a></p>
</details>

The candidate pool consists of 3,750 regions per condition (30 crops per held-out image). High-gain regions were visually screened for facial features or hair rather than background, text and eyeglass frames. The scores are computed on unmodified SR/HR crops. These are deliberately favorable **selected examples**, not random samples or a replacement for aggregate evaluation. Individual FFHQ image licenses apply.

[Eight-gallery crop coordinates and scores](reports/final/compact_gallery_selection.json) · [Four-metric crop coordinates and scores](reports/final/four_metric_face_selection.json) · [Original matched selection details](reports/final/matched_selection_details.json)

## Model Zoo

The [100K experiment release](https://github.com/milin-chang/NYCU-2026-FALL-Multimedia/releases/tag/pasfir-100k-runs) contains all six complete runs (approximately 1.54 GiB compressed, 6.72 GiB extracted). Each archive includes all 10K checkpoints, `best.pth`, `last.pth`, validation and test results, and training logs.

| Condition | Model | Generator scale | Download complete run |
|---|---|---:|---|
| Bicubic ×4 | SwinIR-S | 4 | [ZIP · 275 MiB](https://github.com/milin-chang/NYCU-2026-FALL-Multimedia/releases/download/pasfir-100k-runs/bicubic-x4-swinir-s-100k.zip) |
| Bicubic ×4 | PA-SFIR | 4 | [ZIP · 279 MiB](https://github.com/milin-chang/NYCU-2026-FALL-Multimedia/releases/download/pasfir-100k-runs/bicubic-x4-pa-sfir-100k.zip) |
| Bicubic ×8 | SwinIR-S | 8 | [ZIP · 266 MiB](https://github.com/milin-chang/NYCU-2026-FALL-Multimedia/releases/download/pasfir-100k-runs/bicubic-x8-swinir-s-100k.zip) |
| Bicubic ×8 | PA-SFIR | 8 | [ZIP · 271 MiB](https://github.com/milin-chang/NYCU-2026-FALL-Multimedia/releases/download/pasfir-100k-runs/bicubic-x8-pa-sfir-100k.zip) |
| ×16 degradation | SwinIR-S | 4 | [ZIP · 242 MiB](https://github.com/milin-chang/NYCU-2026-FALL-Multimedia/releases/download/pasfir-100k-runs/degradation-x16-swinir-s-100k.zip) |
| ×16 degradation | PA-SFIR | 4 | [ZIP · 244 MiB](https://github.com/milin-chang/NYCU-2026-FALL-Multimedia/releases/download/pasfir-100k-runs/degradation-x16-pa-sfir-100k.zip) |

<details>
<summary><strong>Best checkpoint paths after extraction</strong></summary>

| Condition | Model | Local checkpoint |
|---|---|---|
| ×4 | SwinIR-S | `runs/replacestl_native_bicubic_100k_20261201_bicubic_native_x4_baseline_100000steps/checkpoints/best.pth` |
| ×4 | PA-SFIR | `runs/replacestl_native_bicubic_100k_20261201_bicubic_native_x4_pa_convattn_centered_wavelet_w32_100000steps/checkpoints/best.pth` |
| ×8 | SwinIR-S | `runs/replacestl_native_bicubic_100k_20261201_bicubic_native_x8_baseline_100000steps/checkpoints/best.pth` |
| ×8 | PA-SFIR | `runs/replacestl_native_bicubic_100k_20261201_bicubic_native_x8_pa_convattn_centered_wavelet_w32_100000steps/checkpoints/best.pth` |
| ×16 degradation | SwinIR-S | `runs/replacestl_wavelet_x16_mixed_loss_100k_20261130_bicubic_x16_degraded_baseline_100000steps/checkpoints/best.pth` |
| ×16 degradation | PA-SFIR | `runs/replacestl_wavelet_x16_w32_p256_l1_100k_20261130_bicubic_x16_degraded_pa_convattn_centered_wavelet_w32_100000steps/checkpoints/best.pth` |

All six best checkpoints are at 100K. The ZIP files retain the original run names.
</details>

## Quick Start

### 1. Installation (Windows PowerShell)

Clone this branch, then prepare the local Python/CUDA environment.

~~~powershell
git clone --branch 315551025_PA-SFIR --single-branch https://github.com/milin-chang/NYCU-2026-FALL-Multimedia.git PA-SFIR
cd PA-SFIR
./src/setup.ps1
~~~

Requirements: Git, Python 3.11, `uv`, and a CUDA-capable GPU for GPU inference. Setup reuses available tools from the primary worktree or searches PATH. If `uv` is unavailable, install it using `winget install --id astral-sh.uv --exact`, reopen the terminal, or pass `-UvPath <path-to-uv.exe>` to setup.

### 2. Download a pretrained run

For a quick ×4 PA-SFIR demo, download only the corresponding archive. Install GitHub CLI (`gh`) if needed, or use the ZIP link above.

~~~powershell
gh release download pasfir-100k-runs --repo milin-chang/NYCU-2026-FALL-Multimedia --pattern "bicubic-x4-pa-sfir-100k.zip" --dir release_assets
New-Item -ItemType Directory -Path runs -Force | Out-Null
Expand-Archive -LiteralPath release_assets/bicubic-x4-pa-sfir-100k.zip -DestinationPath runs
~~~

<details>
<summary><strong>Download and extract all six runs</strong></summary>

~~~powershell
gh release download pasfir-100k-runs --repo milin-chang/NYCU-2026-FALL-Multimedia --pattern "*.zip" --dir release_assets
New-Item -ItemType Directory -Path runs -Force | Out-Null
Get-ChildItem release_assets -Filter "*.zip" | ForEach-Object {
    Expand-Archive -LiteralPath $_.FullName -DestinationPath runs
}
~~~

For a fresh checkout only; skip existing archives/folders. SHA-256 verification checksums are included in the [release](https://github.com/milin-chang/NYCU-2026-FALL-Multimedia/releases/tag/pasfir-100k-runs). The extracted structure is:

~~~text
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
~~~

Dataset source images are obtained separately; the `runs/` directory is excluded from Git.
</details>

### 3. Demo (Pretrained Weights)

No retraining is required. Place your own prepared low-resolution image at `input.png`, or change the input path to an existing LR image.

~~~powershell
$python = "./src/.venv/Scripts/python.exe"
& $python ./src/infer_pasfir.py --model pasfir --scale 4 --input input.png --weights "runs/replacestl_native_bicubic_100k_20261201_bicubic_native_x4_pa_convattn_centered_wavelet_w32_100000steps/checkpoints/best.pth" --output outputs/pasfir_x4.png
~~~

The script selects CUDA when available and saves the output PNG.

<details>
<summary><strong>Additional demos: ×8, ×16 degradation and SwinIR-S</strong></summary>

Download and extract the corresponding runs from the Model Zoo before executing the commands.

~~~powershell
# PA-SFIR, native Bicubic x8 (provide a native LR input)
& $python ./src/infer_pasfir.py --model pasfir --scale 8 --input input_x8.png --weights "runs/replacestl_native_bicubic_100k_20261201_bicubic_native_x8_pa_convattn_centered_wavelet_w32_100000steps/checkpoints/best.pth" --output outputs/pasfir_x8.png

# PA-SFIR, x16 degradation (provide the pre-upsampled 256x256 LR input)
& $python ./src/infer_pasfir.py --model pasfir --scale 4 --input input_x16_preupsampled.png --weights "runs/replacestl_wavelet_x16_w32_p256_l1_100k_20261130_bicubic_x16_degraded_pa_convattn_centered_wavelet_w32_100000steps/checkpoints/best.pth" --output outputs/pasfir_x16.png

# SwinIR-S, native Bicubic x4 (same input as the PA-SFIR x4 demo)
& $python ./src/infer_pasfir.py --model baseline --scale 4 --input input.png --weights "runs/replacestl_native_bicubic_100k_20261201_bicubic_native_x4_baseline_100000steps/checkpoints/best.pth" --output outputs/swinir_s_x4.png
~~~

The ×16 degradation condition is not native ×16 SR. For a 1024×1024 original HR image, the native LR is 64×64 and the prepared generator input is 256×256. Use the ×4 generator, not `--scale 16`.

| CLI parameter | Meaning |
|---|---|
| `--model pasfir` / `baseline` | PA-SFIR or SwinIR-S |
| `--scale 4` / `8` | Generator upsampling scale, matching checkpoint |
| `--input` | Prepared LR image |
| `--weights` | Trusted EMA checkpoint (e.g. best.pth, step_030000.pth) |
| `--output` | Destination restored PNG |

The commands also accept prepared FFHQ test inputs, e.g. `dataset/ffhq_lightweight_x4/test/00051.png` after dataset preparation.
</details>

## Training and Reproduction

### Dataset preparation

~~~powershell
./scripts/download_ffhq_split.ps1
& ./src/.venv/Scripts/python.exe ./src/prepare_bicubic.py --scale 4
& ./src/.venv/Scripts/python.exe ./src/prepare_bicubic.py --scale 8
& ./src/.venv/Scripts/python.exe ./src/prepare_bicubic.py --scale 16
~~~

The [fixed split manifest](dataset/ffhq_hf_split_seed42_1000_125_125.json) identifies all 1,250 source images. Previously obtained aligned RGB PNGs can be placed under `dataset/ffhq_1024/{train,val,test}` according to this manifest. Dataset availability and individual FFHQ licenses may vary.

### Train from scratch

~~~powershell
./scripts/train_pasfir.ps1 -Scale 4 -Model SwinIR-S
./scripts/train_pasfir.ps1 -Scale 4 -Model PA-SFIR
./scripts/train_pasfir.ps1 -Scale 8 -Model SwinIR-S
./scripts/train_pasfir.ps1 -Scale 8 -Model PA-SFIR
./scripts/train_pasfir.ps1 -Scale 16 -Model SwinIR-S
./scripts/train_pasfir.ps1 -Scale 16 -Model PA-SFIR
~~~

Run the commands separately, or in separate terminals if GPU memory permits. Monitor training with:

~~~powershell
./scripts/watch_pasfir.ps1 -Interval 10
~~~

Training saves best/last checkpoints and archives every 10K steps. Append `-Resume` to restart a reproduced run from its own saved checkpoint. The wrapper uses new run names and does not automatically resume the historical release runs.

## Repository Structure

~~~text
docs/                     Architecture and visual teaser
src/                      Model, training, inference and metrics code
scripts/                  Dataset, training and monitoring scripts
dataset/                  Tracked split manifest and IDs
reports/final/             Evaluation tables, per-image scores and figures
runs/                     Downloaded experiment folders (Git-ignored)
~~~

## Acknowledgements

This project builds on [SwinIR](https://github.com/JingyunLiang/SwinIR) and [KAIR](https://github.com/cszn/KAIR). We acknowledge the authors of SAFMN, ESC and WaveFace for their spatial, efficient attention and frequency-processing ideas, and the creators of [FFHQ](https://github.com/NVlabs/ffhq-dataset).

The KAIR base code is covered by [its MIT license](src/LICENSE-KAIR). Dataset images are subject to their respective licenses. This is a course research implementation, not an official release of the referenced papers.
