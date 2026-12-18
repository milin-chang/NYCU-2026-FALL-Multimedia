# PA-SFIR ×8 ablation study

How much do training crop size, learned spatial gain and wavelet processing affect face super-resolution? We changed one factor at a time and evaluated all four models on the same 125 FFHQ faces after 30,000 training steps.

**Full led on six of seven metrics.** No Wavelet had the lowest mean PieAPP error. Training with 64 × 64 crops reduced mean PSNR by 0.0377 dB.

## Compare the images

[View matched crops, absolute error maps and local metric scores](https://github.com/milin-chang/NYCU-2026-FALL-Multimedia/tree/315551025_PA-SFIR_ablation_visuals#readme)

The [30K release](https://github.com/milin-chang/NYCU-2026-FALL-Multimedia/releases/tag/pasfir-x8-ablation-30k) contains 500 super-resolved PNGs across four archives. Each ZIP contains 125 images and no model weights. You can compare the outputs without installing anything.

| Variant | LR training input | Change from Full | Images |
| --- | --- | --- | --- |
| Full | 128 × 128 | Complete PA-SFIR with learned gain and wavelet processing | [ZIP](https://github.com/milin-chang/NYCU-2026-FALL-Multimedia/releases/download/pasfir-x8-ablation-30k/pasfir-x8-ablation-30k-full-sr.zip) |
| Patch 64 | 64 × 64 | Train on random crops with the same architecture | [ZIP](https://github.com/milin-chang/NYCU-2026-FALL-Multimedia/releases/download/pasfir-x8-ablation-30k/pasfir-x8-ablation-30k-patch64-sr.zip) |
| No Gain | 128 × 128 | Set the spatial and high-frequency gains to one | [ZIP](https://github.com/milin-chang/NYCU-2026-FALL-Multimedia/releases/download/pasfir-x8-ablation-30k/pasfir-x8-ablation-30k-no-gain-sr.zip) |
| No Wavelet | 128 × 128 | Replace the wavelet feed-forward network with a plain MLP | [ZIP](https://github.com/milin-chang/NYCU-2026-FALL-Multimedia/releases/download/pasfir-x8-ablation-30k/pasfir-x8-ablation-30k-no-wavelet-sr.zip) |

Extract the archives into one folder. Open the same filename in each subfolder to compare the same face at the same zoom. For example, compare `full/00051.png` with `patch64/00051.png`, `no_gain/00051.png` and `no_wavelet/00051.png`. All variants use full images at test time.

## Test results

We rescored saved RGB outputs on the same 125 FFHQ test faces per model. Each value is a mean over images. Arrows show the preferred direction. Bold marks the best mean in each row.

[Mean scores](reports/rescore_30k/summary.csv) · [Per-image scores](reports/rescore_30k/per_image.csv) · [Paired differences and 95% intervals](reports/rescore_30k/paired.csv) · [Evaluation protocol](reports/rescore_30k/README.md)

### General metrics

| Metric | Full | Patch 64 | No Gain | No Wavelet |
| --- | ---: | ---: | ---: | ---: |
| PSNR (dB) ↑ | **31.206921** | 31.169264 | 31.201371 | 31.200192 |
| SSIM ↑ | **0.951939** | 0.951318 | 0.951883 | 0.951841 |
| LPIPS ↓ | **0.367588** | 0.370206 | 0.368139 | 0.368243 |
| TOPIQ-FR ↑ | **0.462953** | 0.461439 | 0.462530 | 0.462390 |
| PieAPP ↓ | 2.543377 | 2.552717 | 2.547107 | **2.540209** |

### Face-domain evaluation

DSL-FIQA estimates facial image quality. MUSIQ is a general image quality model applied here to faces. Both score the output without a reference image. Neither measures identity preservation or directly records human preference.

| Metric | Full | Patch 64 | No Gain | No Wavelet |
| --- | ---: | ---: | ---: | ---: |
| DSL-FIQA ↑ | **0.498083** | 0.494197 | 0.496620 | 0.496557 |
| MUSIQ ↑ | **48.682090** | 48.331372 | 48.548518 | 48.539147 |

Full had higher PSNR, SSIM and TOPIQ-FR and lower LPIPS than No Wavelet. PieAPP ranked them in the opposite order. The average error was 0.003168 lower for No Wavelet. These differences describe one training seed. Patch 64 also changes the number of pixels seen per update by a factor of four, so the comparison cannot isolate spatial context alone.

The [original training-time comparison](reports/ablation_x8_30k/test_comparison.csv) uses eight metrics. The seven-metric tables above come from a separate evaluation of the saved PNGs.

## Experimental setup

- **Data** — The [fixed FFHQ split](dataset/ffhq_hf_split_seed42_1000_125_125.json) contains 1,000 training, 125 validation and 125 test images. Antialiased bicubic downsampling maps each 1024 × 1024 image directly to 128 × 128.
- **Training** — Each variant starts from scratch with seed 42, batch size 1, BF16, Adam and pixel L1 loss. The 100,000-step schedule keeps the learning rate at 0.0002 throughout the first 30,000 steps.
- **Evaluation** — Validation runs every 10,000 steps. Test scores use the final exponential moving average (EMA) weights at step 30,000 with decay 0.999.

## Reproduce the study

These optional steps train all four variants sequentially on one GPU. For the existing results, use the downloads above. The [original PA-SFIR branch](https://github.com/milin-chang/NYCU-2026-FALL-Multimedia/tree/315551025_PA-SFIR) covers the separate 100K experiments.

### 1. Set up the environment

Use Windows PowerShell with Git, Python 3.11, `uv` and a CUDA GPU that supports BF16.

~~~powershell
git clone --single-branch --branch 315551025_PA-SFIR_ablation https://github.com/milin-chang/NYCU-2026-FALL-Multimedia.git PA-SFIR-ablation
Set-Location PA-SFIR-ablation
./src/setup.ps1
$python = "./src/.venv/Scripts/python.exe"
~~~

### 2. Prepare the ×8 inputs

If you already have the aligned FFHQ PNGs in `dataset/ffhq_1024/{train,val,test}` matching the manifest, skip the download command.

~~~powershell
./scripts/download_ffhq_split.ps1
& $python ./src/prepare_bicubic.py --scale 8
~~~

### 3. Run the four variants

Use a fresh suite name for each invocation. The optional preflight runs two steps per variant with one validation image and one test image. Only the full run produces the original eight-metric comparison CSV. The [rescoring protocol](reports/rescore_30k/README.md) documents the separate evaluation.

~~~powershell
& $python ./src/run_pasfir_x8_ablation.py --name x8_check --preflight
& $python ./src/run_pasfir_x8_ablation.py --name x8_30k
~~~

| Output | Path for the full run |
| --- | --- |
| Progress and logs | `reports/x8_30k/suite_status.json` and `reports/x8_30k/<variant>.log` |
| Final checkpoint | `runs/x8_30k_<variant>/checkpoints/step_030000.pth` |
| Test images | `runs/x8_30k_<variant>/test/sr/` |
| Per-image scores | `runs/x8_30k_<variant>/test/per_image.csv` |
| Comparison | `reports/x8_30k/test_comparison.csv` |

Replace `<variant>` with `full`, `patch64`, `no_gain` or `no_wavelet`.

The [experiment runner](src/run_pasfir_x8_ablation.py) defines the four configurations and checks that test filenames match. See the [model changes](src/network_replacestl_ablation.py), [training loop](src/train_lightweight.py) and [metric definitions](src/quality_eval.py) for implementation details.

## Acknowledgements

This project builds on [SwinIR](https://github.com/JingyunLiang/SwinIR) and [KAIR](https://github.com/cszn/KAIR). We acknowledge the authors of SAFMN, ESC and WaveFace for their spatial, efficient attention and frequency-processing ideas, and the creators of [FFHQ](https://github.com/NVlabs/ffhq-dataset).

The KAIR base code is covered by [its MIT license](src/LICENSE-KAIR). Dataset images are subject to their respective licenses. This is a course research implementation, not an official release of the referenced papers.
