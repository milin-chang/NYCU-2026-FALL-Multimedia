# 實驗 2 · 全圖品質改善時，五官是否也改善？

沿用[實驗 1](../experiment_1_global/) 的 125 張 FFHQ 測試圖，比較 100K 的 PA-SFIR（表中 Ours）和 SwinIR-S。兩模型共用每張 HR 的遮罩。×8 時，全圖 PSNR 改善且口部遮罩有效的 92 張影像中，51 張口部 PSNR 下降。這項分析與 [30K Full 對 Patch64](../experiment_ablation/) 分開計算。

| ×8 區域 | 有效影像 | 全圖 PSNR 改善 | 其中局部 PSNR 下降 | 比例 |
|---|---:|---:|---:|---:|
| 眉毛 | 120 | 89 | 44 | 49.4% |
| 眼睛 | 98 | 74 | 30 | 40.5% |
| 鼻部 | 125 | 92 | 43 | 46.7% |
| 口部 | 125 | 92 | 51 | 55.4% |

![全圖各指標改善時，區域 PSNR 下降的比例](figures/rates.png)

## 從 CSV 重算

在倉庫根目錄執行，不需要 GPU、模型或 FFHQ 圖片。預設輸出到 src/codes/reports/regional，封存結果保持不變。

```sh
python -m pip install numpy "pandas>=2,<3" scipy matplotlib
python src/codes/analysis/regional_analysis.py
python src/codes/analysis/regional_figures.py --results src/codes/reports/regional
```

- [全圖分數](../experiment_1_global/results/per_image.csv) 共 500 筆。[逐區分數](results/region_scores.csv) 有 3,868 筆，依倍率、檔名、區域配成 [1,934 對](results/paired.csv)。PSNR、SSIM 及全圖 TOPIQ-FR、DSL-FIQA 取 PA-SFIR 減 SwinIR-S，LPIPS、DISTS 反向相減。正值代表改善。兩欄 error_change 為原始 MSE 差，負值代表誤差降低。
- [區域平均](results/regional.csv) 與 [關聯表](results/association.csv) 分別呈現平均增益及逐圖關係。篩選 scale=x8、global_metric=local_metric=psnr，以上表的 reversals / global_wins 計算比例。平手不計入改善或下降。
- [面積與增益](results/area.csv)、[同一人像內的區域排名](results/within_portrait.csv)、[跨倍率變化](results/scale_change.csv) 和 [兩倍率均改善的子集](results/common_winners.csv) 補充不同配對條件的結果。以人像為單位重抽樣，seed 42，平均值與比例差使用 10,000 次，區域相關係數使用 2,000 次，取第 2.5 和 97.5 百分位。
- [口部散布圖](figures/scatter.png) 比較 ×8 的全圖感知分數增益與口部 PSNR 增益。橘點表示全圖改善但口部退步。

## 從影像重算

[評分指令與外部權重](../codes/evaluation/README.md) 支援從 SR、HR 圖片重算。每個 [遮罩](masks/) 有一張類別 PNG 和一份同名 JSON，記錄類別、像素數與裁切框。BiSeNet 在 512 × 512 HR 縮圖上分類，再以最近鄰放回 1024 × 1024。face 包含皮膚及五官，與子區域重疊。

至少 256 個像素且外框兩邊均達 8 像素才採用。PSNR 僅計算遮罩內 RGB 誤差。外框每邊擴張較長邊的 10%（取整，至少 16 像素）並限制於影像內。擴張後兩邊均達 64 像素才計算矩形內 SSIM、LPIPS、DISTS，其他留空。

![02652 眼部裁切，上排 ×4，下排 ×8](figures/eye_02652.png)

02652 的裁切範圍為 x=[589,701)、y=[455,511)。最右欄僅標示類別 4，橘色代表 PA-SFIR 的 RGB 絕對誤差較低，綠色代表 SwinIR-S 較低。此圖用於定位誤差，不能推論人眼能否察覺差異。
