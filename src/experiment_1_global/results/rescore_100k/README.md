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

## Relative-gain galleries

We rescored both 100K models on 125 saved outputs each at ×4 and ×8. For each metric and scale we divided each paired score difference by the corresponding positive SwinIR-S score and multiplied by 100. Ordering uses full precision. Ties are resolved by ascending filename. Highest percentages can occur at lower baselines, so each panel also gives both raw scores.

[rankings.csv](../../figures/gallery/rankings.csv) lists all 500 comparisons, including negative changes. The top three per group include the manually chosen (x, y) origin and side length of the displayed crop in HR pixels. Changing the illustration box does not change the rank. The top example in each group also has a 1920 × 1080 panel with both metrics.

To regenerate the figures and ranking table, prepare the native ×4 and ×8 dataset inputs and extract the four corresponding 100K archives under runs as described in the [project README](../../README.md). Install NumPy, Pillow and Matplotlib, then run from the repository root.

~~~sh
python src/codes/analysis/render.py
~~~

The renderer reads the saved scores from [per_image.csv](per_image.csv). No training or model inference is required to redraw the figures.

## Visual detail gallery

The main gallery uses a separate set of eight [64 × 64 regions](../../figures/gallery/visible.csv). We screened images with positive relative changes on both scores. We scanned grayscale windows on an eight-pixel grid for large model differences and lower error against HR, then inspected candidates visually. Each displayed region also has lower RGB root mean square error for PA-SFIR on the original 8-bit pixels. The gallery does not establish human preferences or replace test-set statistics.

Run `python src/codes/analysis/visible.py` after the ranking script to regenerate the homepage image, detail panels and self-contained viewer. DSL-FIQA and TOPIQ-FR values come from the whole-image evaluation. The viewer embeds the original crops as lossless PNGs.
