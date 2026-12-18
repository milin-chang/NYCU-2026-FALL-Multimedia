# PA-SFIR ×8 · Three paired ablations

[Training crop](#training-crop) · [Spatial gain](#spatial-gain) · [Wavelet processing](#wavelet-processing) · [Five-column gallery](#five-column-gallery) · [All 125 faces](reports/rescore_30k/summary.csv)

Each comparison changes one setting from Full at 30,000 steps. The top row of each overview shows HR, Full and the variant. The bottom row compares absolute RGB errors with HR. **Red means Full has less error, blue means the variant has less error, and white indicates a tie or near tie.** Teal numbers indicate the preferred score in that pair.

These six selected examples illustrate differences and exceptions. Use the [paired results](reports/rescore_30k/paired.csv) for conclusions across the test split. Click any panel for the 1920 × 1080 PNG.

## Training crop

**Does the entire image benefit from a larger training crop?** Full trained on 128 × 128 LR images. Patch 64 trained on 64 × 64 crops. Both reconstruct the entire image at test time. Full leads on mean PSNR by 0.0377 dB and wins on 118 of 125 faces. The comparison also changes the number of supervised pixels per update.

**31882** has the largest PSNR gain (+0.158 dB) and favors Full on all seven metrics. The scores include the background and lettering.

[![Whole image and absolute errors for 31882](comparison/ab/31882_pair.png)](comparison/ab/31882_pair.png)

**29721** reverses the PSNR ranking. Patch 64 wins five metrics, including both no-reference scores. Full retains the advantage on SSIM and LPIPS.

[![Patch 64 counterexample](comparison/ab/29721_pair.png)](comparison/ab/29721_pair.png)

## Spatial gain

**Does learned modulation help every region equally?** On both examples, Full has lower mean absolute RGB error on the mouth and higher error around the eye. The gain field shows the multiplication applied to learned features. Orange raises their amplitude above unit gain, purple lowers it. The map does not measure human attention.

[![Full versus No Gain on 13178](comparison/ab/13178_pair.png)](comparison/ab/13178_pair.png)

[![Matched eye and mouth regions with the learned gain field](comparison/ab/13178_gain.png)](comparison/ab/13178_gain.png)

**13178** illustrates how the choice of metric matters. No Gain has higher eye PSNR, while Full has lower eye LPIPS and PieAPP. Full leads on all five mouth metrics.

<details>
<summary>Second example · 44796 and the local scores for both images</summary>

[![Full versus No Gain on 44796](comparison/ab/44796_pair.png)](comparison/ab/44796_pair.png)

[![Spatial gain and local crops on 44796](comparison/ab/44796_gain.png)](comparison/ab/44796_gain.png)

| Face | Region | Variant | PSNR ↑ | SSIM ↑ | LPIPS ↓ | TOPIQ-FR ↑ | PieAPP ↓ |
|---|---|---|---:|---:|---:|---:|---:|
| 13178 | eye | Full | 33.870483 | 0.896316 | 0.269123 | 0.512834 | 1.894542 |
| 13178 | eye | No Gain | 33.913361 | 0.897139 | 0.270138 | 0.516396 | 2.065334 |
| 13178 | mouth | Full | 31.990320 | 0.910637 | 0.214990 | 0.616133 | 3.071269 |
| 13178 | mouth | No Gain | 31.851625 | 0.909104 | 0.222802 | 0.611025 | 3.351498 |
| 44796 | eye | Full | 30.405506 | 0.768424 | 0.435176 | 0.420055 | 2.956546 |
| 44796 | eye | No Gain | 30.446253 | 0.769598 | 0.435111 | 0.419760 | 2.983653 |
| 44796 | mouth | Full | 35.428177 | 0.934252 | 0.136538 | 0.738429 | 1.342989 |
| 44796 | mouth | No Gain | 35.280144 | 0.932856 | 0.139250 | 0.732134 | 1.396718 |

</details>

## Wavelet processing

**Does the wavelet module improve high-frequency reconstruction?** We applied the same one-level Haar transform to each output and its HR reference. Magnitude shows the amount of high-frequency detail. Coefficient error measures how closely that detail matches HR.

**17576 · Hair.** Full has lower high-frequency error (5.6414 vs. 5.6658). Both reconstructions lose much of the fine structure visible in HR.

[![Full versus No Wavelet on 17576](comparison/ab/17576_pair.png)](comparison/ab/17576_pair.png)

[![High-frequency detail on hair](comparison/ab/17576_haar.png)](comparison/ab/17576_haar.png)

**56980 · Glasses.** No Wavelet has lower high-frequency error (2.5048 vs. 2.5334). It leads on four crop metrics, while LPIPS favors Full. These selected patches do not establish an average effect on all hair or glasses.

[![Full versus No Wavelet on 56980](comparison/ab/56980_pair.png)](comparison/ab/56980_pair.png)

[![High-frequency detail around glasses](comparison/ab/56980_haar.png)](comparison/ab/56980_haar.png)

[Map definitions and reproduction](comparison/ab/README.md) · [Crop scores](comparison/ab/regions.csv) · [Haar errors by band](comparison/ab/haar.csv) · [Whole-image scores](reports/rescore_30k/per_image.csv)

## Five-column gallery

How well does a whole-image score describe a specific feature? Compare four 30K reconstructions with the high-resolution (HR) reference. The cyan box marks exactly the same 192 × 192 pixels in every column. Click a figure to see it at full resolution.

[Eye](#eye) · [Mouth](#mouth) · [Hair](#hair) · [Glasses](#glasses) · [All 125 faces](reports/rescore_30k/summary.csv) · [Training and results](STUDY.md)

**Reading the maps.** The middle row shows identical crops at 2× magnification in the original figure. The bottom row shows the mean absolute RGB error per pixel against HR. Darker means closer to HR. Every map uses the same 0–40 scale on 8-bit RGB values. Brighter errors above 40 share the top color. The MAE caption summarizes the unclipped map. It is a visualization aid.

**Selection.** We scanned 192 × 192 windows at a 32-pixel stride on all 125 images. We inspected large local error differences between Full and individual variants in different areas of the face and selected four illustrative examples. These are deliberately selected cases. They cannot establish a general advantage for an anatomical region or a human preference.

## Eye

**FFHQ 29721.** Patch 64 leads on four of the five crop metrics. Its PSNR exceeds Full by 0.194 dB here. LPIPS instead favors No Wavelet.

[![Eye crops and absolute error maps](comparison/29721.png)](comparison/29721.png)

**General metrics on the crop**

| Metric | Full | Patch 64 | No Gain | No Wavelet |
| --- | ---: | ---: | ---: | ---: |
| PSNR (dB) ↑ | 29.388416 | **29.582434** | 29.419041 | 29.440889 |
| SSIM ↑ | 0.807963 | **0.811010** | 0.808093 | 0.808805 |
| LPIPS ↓ | 0.370898 | 0.371683 | 0.371944 | **0.370604** |
| TOPIQ-FR ↑ | 0.446278 | **0.451756** | 0.447324 | 0.446799 |
| PieAPP ↓ | 2.334416 | **2.256017** | 2.400899 | 2.322672 |

<details>
<summary>Same image · seven whole-image scores</summary>

**General metrics**

| Metric | Full | Patch 64 | No Gain | No Wavelet |
| --- | ---: | ---: | ---: | ---: |
| PSNR (dB) ↑ | 31.896208 | **31.907026** | 31.902430 | 31.900339 |
| SSIM ↑ | 0.950076 | 0.949974 | **0.950134** | 0.950066 |
| LPIPS ↓ | **0.390754** | 0.391137 | 0.391543 | 0.391043 |
| TOPIQ-FR ↑ | 0.432651 | **0.435277** | 0.432722 | 0.432233 |
| PieAPP ↓ | 2.723588 | **2.711244** | 2.719735 | 2.712629 |

**Face-domain evaluation**

| Metric | Full | Patch 64 | No Gain | No Wavelet |
| --- | ---: | ---: | ---: | ---: |
| DSL-FIQA ↑ | 0.504279 | **0.507105** | 0.502371 | 0.504369 |
| MUSIQ ↑ | 46.702263 | **47.649445** | 47.040203 | 46.917721 |

</details>

## Mouth

**FFHQ 13178.** Full leads on SSIM, LPIPS, TOPIQ-FR and PieAPP around the lips and teeth. Patch 64 has a small PSNR advantage.

[![Mouth crops and absolute error maps](comparison/13178.png)](comparison/13178.png)

**General metrics on the crop**

| Metric | Full | Patch 64 | No Gain | No Wavelet |
| --- | ---: | ---: | ---: | ---: |
| PSNR (dB) ↑ | 31.990320 | **32.001892** | 31.851625 | 31.925365 |
| SSIM ↑ | **0.910637** | 0.910193 | 0.909104 | 0.910302 |
| LPIPS ↓ | **0.214990** | 0.226402 | 0.222802 | 0.222067 |
| TOPIQ-FR ↑ | **0.616133** | 0.610023 | 0.611025 | 0.612842 |
| PieAPP ↓ | **3.071269** | 3.405950 | 3.351498 | 3.183121 |

<details>
<summary>Same image · seven whole-image scores</summary>

**General metrics**

| Metric | Full | Patch 64 | No Gain | No Wavelet |
| --- | ---: | ---: | ---: | ---: |
| PSNR (dB) ↑ | **35.730881** | 35.727901 | 35.716862 | 35.715340 |
| SSIM ↑ | **0.970674** | 0.970338 | 0.970610 | 0.970565 |
| LPIPS ↓ | **0.304644** | 0.306993 | 0.305039 | 0.305528 |
| TOPIQ-FR ↑ | 0.523763 | **0.527014** | 0.523703 | 0.525126 |
| PieAPP ↓ | **1.759163** | 1.806978 | 1.801101 | 1.769249 |

**Face-domain evaluation**

| Metric | Full | Patch 64 | No Gain | No Wavelet |
| --- | ---: | ---: | ---: | ---: |
| DSL-FIQA ↑ | **0.514253** | 0.507304 | 0.510615 | 0.512617 |
| MUSIQ ↑ | **55.641068** | 55.186306 | 55.315536 | 55.123543 |

</details>

## Hair

**FFHQ 17576.** Full has the highest PSNR and the lowest LPIPS and PieAPP errors on these strands. No Gain leads on SSIM and TOPIQ-FR.

[![Hair crops and absolute error maps](comparison/17576.png)](comparison/17576.png)

**General metrics on the crop**

| Metric | Full | Patch 64 | No Gain | No Wavelet |
| --- | ---: | ---: | ---: | ---: |
| PSNR (dB) ↑ | **23.287848** | 23.112600 | 23.276443 | 23.185904 |
| SSIM ↑ | 0.583938 | 0.571676 | **0.584667** | 0.580283 |
| LPIPS ↓ | **0.427211** | 0.450603 | 0.433006 | 0.430043 |
| TOPIQ-FR ↑ | 0.506524 | 0.497136 | **0.507413** | 0.503046 |
| PieAPP ↓ | **3.507337** | 3.916270 | 3.623204 | 3.736782 |

<details>
<summary>Same image · seven whole-image scores</summary>

**General metrics**

| Metric | Full | Patch 64 | No Gain | No Wavelet |
| --- | ---: | ---: | ---: | ---: |
| PSNR (dB) ↑ | **30.505707** | 30.429270 | 30.505383 | 30.491686 |
| SSIM ↑ | **0.972274** | 0.971471 | 0.972257 | 0.972199 |
| LPIPS ↓ | **0.226774** | 0.230615 | 0.228190 | 0.226815 |
| TOPIQ-FR ↑ | 0.537109 | 0.532523 | 0.536676 | **0.537756** |
| PieAPP ↓ | **2.061286** | 2.155153 | 2.099462 | 2.081451 |

**Face-domain evaluation**

| Metric | Full | Patch 64 | No Gain | No Wavelet |
| --- | ---: | ---: | ---: | ---: |
| DSL-FIQA ↑ | **0.423763** | 0.418432 | 0.419017 | 0.422949 |
| MUSIQ ↑ | 48.947243 | 48.841354 | 49.054867 | **49.083721** |

</details>

## Glasses

**FFHQ 56980.** No Wavelet leads on PSNR, SSIM and TOPIQ-FR along the frame. LPIPS favors Full and PieAPP favors Patch 64.

[![Glasses crops and absolute error maps](comparison/56980.png)](comparison/56980.png)

**General metrics on the crop**

| Metric | Full | Patch 64 | No Gain | No Wavelet |
| --- | ---: | ---: | ---: | ---: |
| PSNR (dB) ↑ | 29.277561 | 29.405102 | 29.261456 | **29.482132** |
| SSIM ↑ | 0.854006 | 0.856348 | 0.854660 | **0.858203** |
| LPIPS ↓ | **0.288713** | 0.295492 | 0.288839 | 0.294792 |
| TOPIQ-FR ↑ | 0.543219 | 0.546587 | 0.546644 | **0.551607** |
| PieAPP ↓ | 2.301759 | **2.260310** | 2.335728 | 2.272301 |

<details>
<summary>Same image · seven whole-image scores</summary>

**General metrics**

| Metric | Full | Patch 64 | No Gain | No Wavelet |
| --- | ---: | ---: | ---: | ---: |
| PSNR (dB) ↑ | **31.487455** | 31.456444 | 31.473131 | 31.470589 |
| SSIM ↑ | **0.958927** | 0.958466 | 0.958780 | 0.958811 |
| LPIPS ↓ | **0.342566** | 0.343830 | 0.342685 | 0.343332 |
| TOPIQ-FR ↑ | 0.474717 | 0.471447 | 0.473235 | **0.474889** |
| PieAPP ↓ | 2.644489 | **2.617500** | 2.641357 | 2.635730 |

**Face-domain evaluation**

| Metric | Full | Patch 64 | No Gain | No Wavelet |
| --- | ---: | ---: | ---: | ---: |
| DSL-FIQA ↑ | 0.395327 | **0.399321** | 0.397396 | 0.395882 |
| MUSIQ ↑ | **42.277592** | 41.945740 | 42.192348 | 41.652229 |

</details>

## Data and reproduction

We evaluated the five full-reference metrics directly on each 192 × 192 RGB crop before display enlargement. Compare variants within one table. Cropping changes the metric input and its context. DSL-FIQA and MUSIQ use the complete reconstructed image as input. DSL-FIQA evaluates aligned faces and MUSIQ is a general-purpose quality predictor.

[Crop scores](comparison/local_scores.csv) · [Coordinates and errors](comparison/crops.csv) · [Whole-image scores](reports/rescore_30k/per_image.csv) · [Metric settings](reports/rescore_30k/README.md)

Extract all four [30K ZIPs](https://github.com/milin-chang/NYCU-2026-FALL-Multimedia/releases/tag/pasfir-x8-ablation-30k) into a common directory named sr. Provide the corresponding FFHQ reference PNGs in the test folder. With NumPy, Pillow and Matplotlib installed, regenerate the figures and coordinate CSV from the repository root.

~~~sh
python comparison/render.py --hr dataset/ffhq_1024/test --sr sr
~~~

Coordinates use the upper-left origin and exclude the right and bottom boundaries. The reference has zero error by definition. Its error panel holds the shared legend.
