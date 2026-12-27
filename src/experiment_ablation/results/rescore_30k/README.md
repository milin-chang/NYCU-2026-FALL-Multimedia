# Evaluation protocol

Each run contributes the same 125 aligned FFHQ test filenames. Scores come from saved 1024 × 1024 RGB PNGs. Each image has equal weight in the run mean.

- [summary.csv](summary.csv) contains the arithmetic means. [per_image.csv](per_image.csv) lists the scores by run and filename.
- [paired.csv](paired.csv) reports raw A minus B differences, with wins counted in the preferred direction. Negative values favor A for LPIPS and PieAPP. Positive values favor A for all other metrics.
- The 95% intervals use the 2.5th and 97.5th percentiles of 10,000 bootstrap means. Each draw samples 125 matched image IDs with replacement from the sorted filenames (NumPy default_rng, seed 42). These descriptive intervals reflect variation across images for fixed checkpoints. They do not measure variation across training seeds or human preferences.

## General metrics

All five metrics use the corresponding high-resolution reference. We passed RGB values in [0, 1] without external border cropping or luminance conversion.

| Metric | Implementation |
| --- | --- |
| PSNR and SSIM | PIQ 0.8.0 with data_range=1 and default SSIM downsampling |
| LPIPS | AlexNet, version 0.1, input rescaled to [−1, 1] |
| TOPIQ-FR | PyIQA 0.1.16, topiq_fr, KADID ResNet-50 |
| PieAPP | PyIQA 0.1.16, PieAPP v0.1, 64 × 64 patches with stride 27 |

## Face-domain evaluation

Both scores use only the reconstructed image. Neither score measures identity preservation.

- [DSL-FIQA](https://github.com/DSL-FIQA/DSL-FIQA/tree/902112988a7b9ff0fc37fd41be87164f2066add9) uses the custom DE and IQA checkpoints. We used MTCNN and FaceXFormer with the upstream 512-pixel alignment procedure and a 100% bounding-box margin. Each image score averages 20 predictions on 384 × 384 crops with landmark guidance. We reset NumPy RandomState to 20 plus the numeric image ID for each output, so models share the crop sampling sequence for each face. Alignment is computed independently per output.
- MUSIQ uses the general-purpose KoNiQ-10k checkpoint in PyIQA 0.1.16. We evaluate it on the same face images. It has no face-specific alignment step.
