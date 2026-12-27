# 全圖品質與推論成本 · 100K

完成[環境與資料準備](../../README.md)後，在 `src/codes` 執行。SwinIR-S 的低解析度訓練裁切邊長為 64 像素，PA-SFIR 在 ×4 和 ×8 分別使用 256 與 128 像素。詳見[四組設定](configs/)。

~~~powershell
foreach ($scale in 4, 8) {
    ./scripts/train_pasfir.ps1 -Scale $scale -Model SwinIR-S
    ./scripts/train_pasfir.ps1 -Scale $scale -Model PA-SFIR
}
~~~

單張推論時，請將下列路徑換成 ×4 的低解析度影像與相同模型的 EMA 權重。

~~~powershell
& $python ./src/infer_pasfir.py --model pasfir --scale 4 --input input.png --weights path/to/step_100000.pth --output restored.png
~~~

## 讀取結果

[論文逐圖表](results/per_image.csv) 用 run 識別倍率和模型，用 image 識別測試影像。按倍率和檔名配對，每個倍率的兩個模型各有 125 張。Ours 指 PA-SFIR。PSNR、SSIM、TOPIQ-FR、DSL-FIQA 越高越好，LPIPS、DISTS 越低越好。

- [平均值](results/summary.csv)與[配對差](results/paired.csv)可用來對照論文。配對差為 A 減 B，信賴區間只涵蓋原重評指標。
- [原始測試](results/original/)保留逐張分數、測試摘要與驗證紀錄。論文的 DISTS 取自此處，其他五項取自 [100K 重評](results/rescore_100k/)。
- [推論計時](results/inference_vs_swinir_native.json)保留每組 36 次樣本，以中位數比較。核對程式會輸出 ×4 和 ×8 的 PSNR 增益與加速比。
- [圖例](figures/gallery/compare.html)下載後可離線開啟。重繪需要 HR、LR 和四組 SR PNG。從倉庫根目錄依序執行 `python src/codes/analysis/render.py` 和 `python src/codes/analysis/visible.py`。
