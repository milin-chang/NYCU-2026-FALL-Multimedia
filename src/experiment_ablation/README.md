# ×8 消融實驗 · 30K

完成 [×8 資料準備](../../README.md)後，在 `src/codes` 執行。第一行每組試跑兩步，第二行依序訓練四組。各組使用 100K 的學習率排程，在 30K 結束。

~~~powershell
& $python ./src/run_pasfir_x8_ablation.py --name pasfir_check --preflight
& $python ./src/run_pasfir_x8_ablation.py --name pasfir_30k
~~~

[四組設定](configs/)包含 Full、Patch64、No Gain（Unit gain）、No Wavelet（Plain FFN）。Full 的低解析度訓練裁切邊長為 128 像素，Patch64 改用 64 像素。每組在 results 下的同名目錄保留 125 筆逐圖分數與狀態。按 image 配對，合計 500 筆。

[論文比較表](results/test_comparison.csv)的 PSNR、SSIM、LPIPS、DISTS 源於原始測試，TOPIQ-FR 與 DSL-FIQA 來自 [30K 重評](results/rescore_30k/)。LPIPS、DISTS 越低越好，其餘四項越高越好。[訓練比較表](results/ablation_x8_30k/)另存原始指標。

[區域與頻率分析](results/diagnostics/ARCHIVE_PROTOCOL.md) · [診斷圖表](figures/report.html) · [眼部案例](figures/eye_gallery/index.html)

從倉庫根目錄執行下列指令，以封存的逐圖分數重繪 Full 與 Patch64 的眼部 PSNR 散布圖，需安裝 matplotlib。

~~~powershell
python src/codes/analysis/plot_eye_psnr.py src/experiment_ablation/results/diagnostics/per_image.csv src/experiment_ablation/figures/eye-psnr.pdf
~~~
