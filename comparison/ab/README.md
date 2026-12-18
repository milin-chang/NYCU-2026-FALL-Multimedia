# Matched A/B panels

All scored RGB outputs are the original 30K EMA PNGs. The [whole-image evaluation](../../reports/rescore_30k/README.md) covers all 125 FFHQ test faces. Only the selected cases receive extra local analysis.

## Selection and interpretation

Run `python comparison/ab/rank_pairs.py` to regenerate [ranking.csv](ranking.csv) and [extremes.csv](extremes.csv) from the seven whole-image metrics. For each variant separately we compute Full minus variant for higher-is-better metrics and variant minus Full for LPIPS and PieAPP. We divide each difference by the sample standard deviation of the 125 paired differences for that metric, without centering. This preserves the equal-score origin. The mean of those seven scaled differences is a selection rule only. Correlated metrics can emphasize similar information. The two ends select the panels. Rankings do not measure visibility or subjective preferences.

- Training crop uses the whole image throughout.
- Spatial gain uses manually matched eye and mouth boxes on the two selected faces.
- Wavelet processing scans all 192-pixel windows on a 32-pixel stride in the two selected images. We show the patch with the largest mean Haar error advantage in the direction of the whole-image winner. The patch score is exploratory and may reflect content outside the face.

Crop origins use top-left (x, y) coordinates in 1024 × 1024 pixels. Every 192 × 192 crop uses the same coordinates in each column. The display enlarges it by 2× with nearest-neighbor replication. We evaluated the native crops using the five full-reference metrics in the linked protocol. Whole-image DSL-FIQA and MUSIQ scores are displayed only in overviews.

## Scales

- RGB error is the average of absolute channel differences from HR, in 8-bit units. The absolute maps use 0–40. The signed map uses variant error minus Full error, from −4 (blue) to +4 (red). The maps saturate for display only. Image scores and MAE use the unmodified arrays.
- The Full model computes one 128 × 128 spatial field after its first convolution. We extracted the field with the 30K EMA weights, BF16 autocast and the original 128 × 128 LR input. A value of 1 preserves amplitude. The shared field is also average-pooled for the high-frequency correction branch. The overlay mixes 53% LR RGB and 47% gain color, on a fixed scale of 0.70–1.30. Solid and dashed outlines identify eye and mouth. These are feature gains, not human attention or pixel-wise causal effects.
- The Haar maps use the same orthonormal sign convention as the [network](../../src/network_replacestl_wavelet.py). We transform output RGB values, independently of the learned feature tensors. Each location averages absolute LH, HL and HH coefficients over three channels. For error, subtract signed HR coefficients before taking absolute values. Every map uses a 0–20 scale. The CSV reports unclipped averages by band and combined.

## Regenerate the panels

From the repository root, extract the four [image archives](https://github.com/milin-chang/NYCU-2026-FALL-Multimedia/releases/tag/pasfir-x8-ablation-30k) under sr, retaining their variant directories. Prepare the HR and native ×8 inputs as described in [the study](../../STUDY.md). With Python, Matplotlib, NumPy and Pillow installed, run the following command.

~~~sh
python comparison/ab/plot_pairs.py --dataset dataset --sr sr
~~~

The script reads the included scores and gain arrays and regenerates the figures and Haar CSV. To extract gain arrays again, a trusted Full 30K training checkpoint and the training environment are required. The public image archives contain no checkpoints.

~~~sh
python comparison/ab/extract_gain.py --checkpoint runs/ablation_x8_repro_full/checkpoints/step_030000.pth --lr dataset/ffhq_lightweight_x8/test
~~~
