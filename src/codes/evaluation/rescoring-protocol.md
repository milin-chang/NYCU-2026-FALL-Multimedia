# Whole-image evaluation used in the paper

The baseline and ablation tables report PSNR, SSIM, LPIPS, DISTS, TOPIQ-FR, and DSL-FIQA for aligned saved 1024 × 1024 RGB outputs. Every model contributes the same 125 filenames within a comparison. No external RGB border cropping or luminance conversion is applied to the whole-image scores.

- PSNR and SSIM use PIQ 0.8.0 with unit data range. LPIPS uses AlexNet v0.1 and RGB inputs rescaled to [-1, 1].
- DISTS comes from the original test logs. The baseline CSVs retain the original per-image DISTS values separately as well as in the joined table.
- TOPIQ-FR uses PyIQA 0.1.16 and the KADID ResNet-50 checkpoint.
- DSL-FIQA uses the upstream 512-pixel alignment with MTCNN and FaceXFormer, then averages 20 landmark-guided 384 × 384 crops. Crop sampling is seeded by 20 plus the numeric filename. Each model output is aligned independently.

The archived baseline rescore supplies its full RGB metrics other than DISTS. In the ablation table the original test log supplies PSNR, SSIM, LPIPS, and DISTS, and the archived rescore supplies TOPIQ-FR and DSL-FIQA.

The baseline paired CSV retains archived intervals for the scored metrics available in that rescore. Those intervals use 10,000 matched-image bootstrap draws with seed 42. See the [baseline archive](https://github.com/milin-chang/NYCU-2026-FALL-Multimedia/tree/315551025_PA-SFIR/reports/rescore_100k) and [ablation archive](https://github.com/milin-chang/NYCU-2026-FALL-Multimedia/tree/315551025_PA-SFIR_ablation/reports/rescore_30k).
