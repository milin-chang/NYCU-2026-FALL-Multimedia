# Homework 4：人機視覺注意力對齊案例研究

**課程**：115-1 Human Perceptual-Centric Vision and Multimodal Representation Learning  
**組員**：[姓名（314554045）]、[姓名（315551025）]（姓名與貢獻分工待確認）  
**日期**：2026 年 11 月

## 1. 資料集與模型（Dataset and Model）

本研究比較人類視覺注意力與預訓練影像分類模型的空間解釋，使用 **MIT1003、CAT2000 各 50 張影像，共 100 張**。原抽樣流程採固定種子 `seed=42`，目前重跑流程則依 `results_no_salicon/<DATASET>/scores_per_image.csv` 中的影像 ID 與類別取得相同樣本，不重新抽樣。兩份 `summary_stats.json` 均記錄 50 張影像及 50 份真實凝視點資料，本次評估未使用由顯著圖推估的替代凝視點。

- **MIT1003**（Judd et al., 2009）：包含自然場景、人物與街景等影像，提供人類顯著圖與凝視點標註。
- **CAT2000**（Borji & Itti, 2015）：包含 20 類視覺刺激，如黑白影像、線條圖、碎形與自然場景，可用於觀察不同影像風格下的對齊差異。本實驗只分析其中抽樣的 50 張影像。

模型皆使用預訓練權重，不重新訓練：

- **ResNet-50 + Grad-CAM**：使用 `torchvision` 的 `IMAGENET1K_V2` 權重，在 `layer4[-1]` 取得特徵與 top-1 預測類別的梯度，以梯度平均值加權特徵，經 ReLU 與上採樣產生類別相關熱力圖。
- **ViT-B/16 + Attention Rollout**：使用 `timm` 的 `vit_base_patch16_224`，依 Abnar & Zuidema（2020）的注意力傳遞方法，將各層注意力矩陣跨 head 平均、加入殘差並正規化，再逐層相乘，取得 CLS token 對空間 patch 的權重。本設定為 `discard_ratio=0.0`，未結合類別梯度。

## 2. 實驗設計與前處理（Experimental Setup）

### 空間對齊與正規化

RGB 影像輸入與人類顯著圖統一縮放至 **224 × 224**；模型輸入另使用 ImageNet 均值與標準差正規化。凝視點依原始影像尺寸映射至相同的二值網格，避免以連續插值擴散稀疏落點。MIT1003 凝視點影像以最大亮度的一半作為門檻，CAT2000 則讀取 `.mat` 中的凝視點矩陣。

模型熱力圖經非負裁切與 Min-Max 正規化；ViT Rollout 在上採樣後另施加 `sigma=2.0` 的高斯濾波。計算 CC 與 NSS 時使用 Z-score，計算 SIM 與 KL 時將熱力圖正規化為總和為 1 的機率分佈；KL 的對數比值加入 `epsilon=1e-10` 以避免零值問題。

### 五項量化指標

- **CC ↑**：模型熱力圖與人類連續顯著圖的 Pearson 相關係數。
- **NSS ↑**：模型標準化熱力圖在人類凝視點上的平均值。
- **SIM ↑**：模型與人類機率分佈的重疊程度，即各像素機率較小值的總和。
- **KL ↓**：以人類分佈 Q 為基準計算 KL(Q ∥ P)，模型在人類高注意力區給予低機率時可能產生較大值。
- **AUC ↑**：以二值凝視點為正類、其餘像素為負類，使用 `roc_auc_score` 評估熱力圖的排序能力；本實作未做 shuffled AUC 的跨影像負樣本抽樣。

各資料集分別彙整 50 張影像的平均值與標準差；標準差依程式中的 pandas `std()` 計算，為樣本標準差。

## 3. 量化對齊分析（Quantitative Alignment）

**表 1：兩個資料集（各 N = 50）之人機注意力量化對齊結果（Mean ± Std）。** 數值依目前兩份 `summary_stats.json` 整理。

| 資料集 | 模型與解釋方法 | CC ↑ | NSS ↑ | SIM ↑ | KL ↓ | AUC ↑ |
|---|---|---:|---:|---:|---:|---:|
| MIT1003 | ResNet-50 (Grad-CAM) | 0.3248 ± 0.1886 | 0.9611 ± 0.6271 | 0.3463 ± 0.0905 | 1.5496 ± 0.6074 | 0.7519 ± 0.1121 |
| MIT1003 | ViT-B/16 (Rollout) | 0.0669 ± 0.1804 | 0.2764 ± 0.6005 | 0.2329 ± 0.0503 | 1.9048 ± 0.3451 | 0.5905 ± 0.1662 |
| CAT2000 | ResNet-50 (Grad-CAM) | 0.3886 ± 0.1874 | 0.9766 ± 0.5544 | 0.4631 ± 0.0815 | 1.1728 ± 0.6698 | 0.7489 ± 0.1133 |
| CAT2000 | ViT-B/16 (Rollout) | 0.1702 ± 0.2311 | 0.4653 ± 0.6263 | 0.3644 ± 0.0751 | 1.3561 ± 0.3778 | 0.6289 ± 0.1629 |

**圖 1a：MIT1003 五項指標分佈。**

![MIT1003 五項指標分佈](results_no_salicon/MIT1003/score_distributions.png)

**圖 1b：CAT2000 五項指標分佈。**

![CAT2000 五項指標分佈](results_no_salicon/CAT2000/score_distributions.png)

### 量化觀察

1. **目前兩資料集的五項平均指標均由 ResNet-50 + Grad-CAM 較佳。** 例如 MIT1003 的平均 CC 為 0.3248，ViT + Rollout 為 0.0669；CAT2000 則為 0.3886 與 0.1702。KL 同樣由 ResNet 組合較低，但這些平均差異未經顯著性檢定。
2. **對齊度仍有限，且個別影像存在負相關。** 六案例中，ResNet 與 ViT 組合均出現負 CC、負 NSS；因此平均分數較高不代表每張影像都與人類關注位置一致。
3. **本次 CAT2000 抽樣的平均表現優於 MIT1003。** 兩個模型組合皆在 CAT2000 取得較高 CC、NSS、SIM、AUC 與較低 KL。這是目前樣本的觀察，尚不足以斷定所有 CAT2000 類別均較容易對齊，或將差異歸因於特定影像內容。
4. **比較結果同時受到模型與解釋方法影響。** Grad-CAM 以預測類別梯度加權，Rollout 則未結合類別梯度；目前設計未控制解釋方法，不能單獨推論 CNN 架構優於 Transformer。

## 4. 低對齊度案例分析（Misalignment Case Study）

以下六個指定低對齊案例涵蓋兩資料集、兩種模型組合，各含三個 ResNet 與三個 ViT 案例。數值來自 [`figure2_case_scores.csv`](results_no_salicon/figure2_case_scores.csv)，視覺觀察沿用目前的[六案例分析表](results_no_salicon/table2_six_cases.md)。這些案例用於呈現分歧形式，不代表整體樣本的出現比例。

| 案例 | 資料集 / 模型 / 預測 | 關鍵分數 | 人機注意力差異與可能成因分析 |
|---|---|---|---|
| Case 1 | MIT1003｜ResNet-50<br>i2277207572<br>Pred: mosque (0.45) | CC=-0.130<br>NSS=-0.479<br>KL=3.862 | **任務目標與類別詞彙落差（人臉 vs. 背景建築）：** 人類顯著區集中於前景人物的臉部，而 Grad-CAM 高權重區集中於後方建築的拱門與圓頂。此差異可能來自自由觀看與 ImageNet 類別辨識任務的不同。 |
| Case 2 | MIT1003｜ResNet-50<br>i2273330095<br>Pred: king penguin (0.65) | CC=-0.053<br>NSS=-0.167<br>KL=3.270 | **預測與影像內容一致，但關注區域不同（頭部 vs. 軀幹）：** 人類較關注企鵝頭部及後方人物，Grad-CAM 則偏向企鵝的軀幹與黑白紋理。結果顯示，即使分類結果符合影像內容，模型解釋也不一定與人類觀看位置一致。 |
| Case 3 | CAT2000｜ResNet-50<br>BlackWhite_053<br>Pred: picket fence (0.08) | CC=-0.064<br>NSS=-0.184<br>KL=2.543 | **小型顯著物件 vs. 重複背景紋理：** 人類主要注視圍欄上的小鳥，Grad-CAM 高權重區則偏向左側背景及下方格狀圍欄。這可能與模型分類目標、背景線索或解釋圖解析度有關，但不足以直接證明捷徑學習。 |
| Case 4 | CAT2000｜ViT-B/16<br>LineDrawing_039<br>Pred: book jacket (0.15) | CC=-0.426<br>NSS=-0.913<br>AUC=0.194 | **人類中心偏向 vs. 邊緣注意力異常：** 人類顯著區集中於圖像中央的建築線條，Attention Rollout 高權重卻落在灰色邊條與上方空白區域，形成強烈負相關；可能與非自然圖像的構圖或注意力傳遞方式有關。 |
| Case 5 | MIT1003｜ViT-B/16<br>i1275003744<br>Pred: fireboat (0.72) | CC=-0.295<br>NSS=-0.586<br>AUC=0.326 | **局部場景細節 vs. 全域輪廓：** 人類顯著區主要分布於建築立面中段及水際附近的局部區域，Attention Rollout 的高權重則偏向屋頂天際線、影像邊緣與部分水面。即使模型對 fireboat 的預測信心較高，其解釋圖仍與人類凝視位置明顯不同，可能反映分類目標與自由觀看的差異。 |
| Case 6 | CAT2000｜ViT-B/16<br>Fractal_127<br>Pred: lampshade (0.39) | CC=-0.255<br>NSS=-0.581<br>AUC=0.296 | **局部亮點 vs. 抽象幾何圖案：** 此圖由重複的紅色亮點及弧形線條構成。人類顯著區主要集中於中央的紅色亮點，Attention Rollout 高權重則分布在周邊、部分弧線及右下角。這可能反映自由觀看對局部視覺顯著特徵的偏好，以及分類模型處理非自然刺激時的注意力分布差異。 |

**圖 2：六個代表性低對齊案例。** 每組由左至右依序為輸入原圖、人類顯著圖疊加與模型熱力圖疊加。

![六個代表性低對齊案例](results_no_salicon/figure2_six_cases.png)

Case 5 為目前 MIT1003 的 ViT 最低 CC 案例，Case 6 為 CAT2000 的 ViT 第二低 CC 案例。負 CC 表示熱力圖空間分佈呈反向相關；負 NSS 表示人類凝視點的模型權重低於該圖的平均值。熱力圖可支持空間分歧的描述，無法單獨證明背景捷徑、register/sink token 機制或模型實際使用的因果特徵。

## 5. 討論與反思（Discussion）

目前結果顯示，分類模型的空間解釋與人類自由觀看注意力存在落差。案例中的人臉、企鵝頭部、小鳥、場景局部細節或中央亮點，未必是模型解釋中權重最高的位置。即使預測類別與影像內容一致，如 `king penguin`，其熱力圖仍可能與人類觀看區域不同；但本實驗沒有完整分類正確率標註，不能據此量化分類正確性與注意力對齊的關係。

這些差異可能與任務目標及解釋方法有關：人類資料來自自由觀看，模型則執行 ImageNet 分類；Grad-CAM 與 Rollout 的資訊來源也不同。因此，低對齊不等同分類失敗，高對齊也不保證熱力圖忠實反映模型的因果決策。

### 研究限制

- **樣本規模**：每個資料集僅 50 張影像，未做多種種子重複抽樣、逐類別分析或統計顯著性檢定。
- **方法混合因素**：模型架構、預訓練權重與解釋方法同時改變，無法將差異單獨歸因於架構。
- **解析度與前處理**：224 × 224 縮放、Grad-CAM 的低解析度特徵與 ViT 平滑設定可能影響細小物件與邊界區域的分數。
- **機制尚未驗證**：案例分析提供可能原因，未執行遮擋、刪除測試或 token 層級分析。

### 後續實驗構想

可先在相同樣本上比較 Grad-Rollout、不同 `discard_ratio` 與平滑設定，檢查結果對解釋方法的敏感度；再透過遮擋人類高注意力區與模型高權重區，比較預測信心的變化，以評估因果忠實度。另可增加抽樣種子與樣本量，使用成對統計分析檢查平均差異是否穩定。上述項目為後續構想，尚未在本次結果中執行。

## 參考文獻（References）

- Abnar, S., & Zuidema, W. (2020). Quantifying attention flow in transformers. *ACL*.
- Borji, A., & Itti, L. (2015). CAT2000: A large scale fixation dataset for boosting saliency research. *CVPR Workshop on Future of Datasets*.
- Judd, T., Ehinger, K., Durand, F., & Torralba, A. (2009). Learning to predict where humans look. *ICCV*.
- Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*.

## 組員貢獻聲明（Contribution Statement）

以下分工請由組員依實際工作補齊：

- **[姓名（314554045）]**：[填寫實際負責的資料前處理、模型實作、評估、分析或報告工作]。
- **[姓名（315551025）]**：[填寫實際負責的資料前處理、模型實作、評估、分析或報告工作]。

## 結果檔案與重現方式

目前結果位於 [`results_no_salicon/`](results_no_salicon/)，完整操作步驟見 [README.md](README.md)。`python rerun_without_salicon.py` 依現有 CSV 重跑 100 張影像並更新六案例圖；若六案例資料已快取，可使用 `python rerun_without_salicon.py --cases-only` 僅更新案例圖與案例 CSV。重跑不會自動更新本報告、分析表或 Word / PDF，須依新結果同步整理。
