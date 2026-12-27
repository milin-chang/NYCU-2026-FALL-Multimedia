# PA-SFIR ×8 消融評測與案例分析

四組模型共用 125 張 FFHQ 測試圖，在 30K EMA 比較 500 張輸出。Full 在八項全圖指標中有七項平均最佳，但眼部與 HH 頻帶呈現不同取捨。

[訓練設定與原始分數](https://github.com/milin-chang/NYCU-2026-FALL-Multimedia/tree/315551025_PA-SFIR_ablation) · [四組 SR PNG](https://github.com/milin-chang/NYCU-2026-FALL-Multimedia/releases/tag/pasfir-x8-ablation-30k) · [完整報告](../../figures/report.html) · [互動雙眼比較](../../figures/eye_gallery/index.html)

**閱讀方式**　在 GitHub 可直接閱讀下方圖文。要操作滑桿、原位切換模型或展開統計表，請下載分支並保留資料夾結構，用瀏覽器開啟上述兩個 HTML。圖片採相對路徑，單獨下載 HTML 會缺圖。

## 1　哪些改動影響最大？

| 相對 Full 的改動 | Full 的 PSNR 增益（dB） | 95% 配對區間 | Full 勝／負 |
|---|---:|---:|---:|
| No Gain 將空間與高頻增益固定為 1 | +0.00555 | 0.00369 至 0.00748 | 89／36 |
| No Wavelet 將小波 FFN 換成一般 MLP | +0.00673 | 0.00518 至 0.00831 | 100／25 |
| Patch 64 將 LR 訓練尺寸由 128² 改為隨機 64² | +0.03766 | 0.03297 至 0.04272 | 118／7 |

三組 PSNR 比較均通過 Holm 校正。Patch 64 在相同 batch 下每步只看到四分之一的像素，不能單獨歸因於上下文大小。僅有 seed 42，區間反映測試樣本差異，未涵蓋重新訓練的變異。

![八項全圖指標的逐張勝負，綠為 Full 勝，橘為負](../../figures/wins.png)

UQI 的例外值得注意。Full 對 No Gain 有 89 勝，但 36756 和 31882 兩張的差值約為 −0.01774 與 −0.01402，拉低平均差至 −0.000231。中位差為 +0.000015。所有圖片均保留。

[全圖信賴區間](../../figures/global.png) · [人臉品質與身分](../../figures/face.png) · [與分支公布值的差異](release_delta.csv)

DSL-FIQA 三組比較均支持 Full，IFQA 只有對 Patch 64 通過校正。ArcFace 及 68 點 NME 沒有顯示 Full 穩定領先。品質分數不能替代人類偏好判斷。

## 2　Patch 64 為何在眼部領先？

沿用 HR 的 BiSeNet 遮罩，八區各計算四項遮罩指標與四項[外擴裁切指標](../../figures/crop.png)。下圖綠色為 Full 較佳，橘色為消融版本較佳，星號表示該組 Holm 校正後 p < 0.05。

![八個區域的遮罩指標](../../figures/mask.png)

98 張有效眼部遮罩中，Patch 64 有 62 張 PSNR 較高，平均領先 0.0414 dB（校正 p = 0.0494）。MAE 也支持 Patch 64。96 張合格外擴裁切的 DISTS 同方向，LPIPS 則偏向 Full，但校正後未達顯著。裁切含鄰近皮膚，與純眼部遮罩的範圍不同。

把遮罩向內縮 3 px，Patch 64 在內側領先 0.0501 dB，外側 8 px 環帶只領先 0.0030 dB。以 σ = 1 px 高斯平滑 RGB 誤差，平滑分量增益為 +0.0657 dB，剩餘高頻分量為 −0.0015 dB。這些結果較符合局部亮度或對比誤差降低的解釋，尚不能推論睫毛更清晰。

## 3　為何合併高頻改善，HH 卻退步？

![小波與頻率指標](../../figures/frequency.png)

相較 No Wavelet，Full 的 LH、HL RMSE 分別降低 0.000628、0.000662，三帶合併降低 0.000469，但 HH 從 2.113774 增至 2.113992，約增加 0.0103%。125 張中有 80 張 HH 退步，改變 Haar 取樣起點後，四種偏移方向一致。

以亮度 HH 係數 S 和參考 G 計算，MSE = E[S²] − 2E[SG] + E[G²]。Full 相對 No Wavelet 的輸出能量增加 0.001737，交叉項減少 0.000950，合計 MSE 增加 0.000787。增加的訊號只部分對應 HR。三個高頻帶共用卷積和增益可能限制各頻帶的調整，仍需獨立 HH 濾波器或增益的對照實驗驗證。輸出亮度的 HH 與模型內部的特徵頻帶也不等同。

![上排為 Patch 64 眼部增益，下排為 Full 對 No Wavelet 的額外 HH 誤差](../../figures/selected/diagnostics.png)

上圖為事後探索，線段是未校正的 95% bootstrap 區間。另見[逐張診斷](../../figures/selected/diagnostics.csv)及 [FFT 徑向頻譜](../../figures/spectrum.png)。

## 4　能從圖片中看見差異嗎？

98 張有效遮罩中，81 張符合雙眼各至少 256 像素且能放入 480 × 160 框的條件。當中 43 張眼框與全圖 HH 排序相反。下表按目的選例，非隨機抽樣。點圖片編號可比較 HR、Full、No Gain、No Wavelet、Patch 64 的 RGB、RGB 絕對誤差、HH 有號係數與 HH 絕對誤差。

| 案例 | 選取理由 | 眼部 PSNR 差（Patch 64 − Full） | 眼框 HH RMSE 差（Full − No Wavelet） |
|---|---|---:|---:|
| [12370](../../figures/eye_gallery/12370.png) | 接近 98 張眼部增益中位數 | +0.0467 | +0.00143 |
| [29721](../../figures/eye_gallery/29721.png) | Patch 64 眼部優勢最大 | +0.4243 | +0.00227 |
| [03136](../../figures/eye_gallery/03136.png) | Full 眼部優勢最大 | −0.5049 | −0.00064 |
| [20091](../../figures/eye_gallery/20091.png) | 全圖和眼框 HH 都以 No Wavelet 較佳 | +0.1916 | +0.00495 |
| [03538](../../figures/eye_gallery/03538.png) | Full 眼框 HH 優勢最大，全圖排序相反 | +0.0639 | −0.00471 |
| [31882](../../figures/eye_gallery/31882.png) | No Wavelet 眼框 HH 優勢最大 | +0.0428 | +0.00733 |

![雙眼誤差差值圖](../../figures/eye_gallery/delta.png)

左欄為 HR 遮罩輪廓。中欄綠色代表 Patch 64 的 RGB 誤差較小，橘色代表 Full 較小。右欄綠色代表 Full 的 HH 誤差較小，橘色代表 No Wavelet 較小。兩欄分別以 ±2、±0.75 固定色階顯示。29721 的改善在眼內較集中，03136 呈現反例。HH 差異較零碎，放大的誤差色彩不代表正常觀看時可辨認的程度。

[候選圖片與裁切座標](../../figures/eye_gallery/candidates.csv) · [六例逐模型分數](../../figures/eye_gallery/scores.csv)

## 5　統計與核對

- [逐張資料](per_image.csv) 包含 500 筆輸出。[統計總表](summary.csv) 包含 89 項指標 × 4 組，[配對表](paired.csv) 包含 267 組比較。逐指標限四組皆有效的來源圖，缺失不補零。
- 配對表 gain 已統一為正值代表 Full 較佳。以來源圖為單位，seed 42 重抽 10,000 次，取平均差 95% 百分位區間。雙尾 Wilcoxon 符號秩檢定採常態近似，分全圖、頻率、人臉、遮罩、裁切五組各自做 Holm 校正。
- 在 Python 環境安裝 NumPy、pandas 和 SciPy 後，以 `python src/codes/analysis/verify_stats.py` 從逐張 CSV 重算並核對兩份統計表，無須 GPU。此步驟不重新推論模型。完整評測方法與九組依全圖 PSNR 排序的案例收錄於 HTML 報告。
- 本資料夾未重複納入完整資料集、模型權重或 500 張 SR。案例圖片沿用各 FFHQ 來源影像的授權條件。
