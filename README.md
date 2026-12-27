# Group 06 · PA-SFIR

我們用 FFHQ 人像比較 SwinIR-S 與 PA-SFIR 的全圖超解析品質和推論時間，再以消融實驗檢查模型元件與訓練裁切大小的影響。

[論文 PDF](report/Final-Report/PA-SFIR.pdf) · [Word 與 LaTeX 原稿](report/Final-Report/) · [中英文簡報](report/presentation/) · [報告影片](report/video/multimedia_merged.mp4)

影片約 146 MiB，使用 Git LFS 儲存。若本機的 MP4 只有幾行文字，請安裝 Git LFS，再於倉庫根目錄執行 `git lfs pull`。

## 實驗與結果

| 實驗 | 設定 | 內容 |
| --- | --- | --- |
| [全圖比較](src/experiment_1_global/README.md) | ×4、×8，100K 步 | 兩個模型共 500 筆逐圖分數及推論計時 |
| [區域分析](src/experiment_2_regional/README.md) | ×4、×8，100K 步 | 預留給組員補入遮罩、分數與圖表 |
| [消融實驗](src/experiment_ablation/README.md) | ×8，30K 步 | 四組共 500 筆逐圖分數，含 Full 與 Patch64 的區域診斷 |

論文中的區域比較使用 30K 的 Full 和 Patch64。請與預留的 100K 區域分析分開解讀。

## 核對論文數字

在倉庫根目錄使用 Python 3.11。前兩支程式只需標準函式庫，可核對 FFHQ 測試名單、逐圖分數、平均值、推論時間和眼部案例。最後一支程式使用 NumPy、pandas 和 SciPy 重算消融診斷的統計表。核對數字不需要 GPU 或模型權重。

~~~powershell
python src/codes/evaluation/verify_scores.py
python src/codes/analysis/verify_tables.py
python -m pip install numpy "pandas<3" scipy
python src/codes/analysis/verify_stats.py
~~~

## 準備資料與訓練環境

參考環境為 Windows PowerShell 5.1、Git、uv、Python 3.11 及支援 BF16 的 CUDA GPU。下載影像前請閱讀 [FFHQ 授權與下載說明](https://github.com/NVlabs/ffhq-dataset)。腳本使用 [Hugging Face 鏡像](https://huggingface.co/datasets/marcosv/ffhq-dataset)。

從倉庫根目錄依序執行下列指令。設定腳本會取得指定版本的 KAIR，並依根目錄的 [requirements.txt](requirements.txt) 建立虛擬環境。

~~~powershell
Set-Location src/codes
./src/setup.ps1
./scripts/download_ffhq_split.ps1
$python = "./src/.venv/Scripts/python.exe"
& $python ./src/prepare_bicubic.py --scale 4
& $python ./src/prepare_bicubic.py --scale 8
~~~

下載腳本使用 seed 42，將 1,000 張訓練、125 張驗證和 125 張測試影像放入 `dataset/ffhq_1024`。請保留原始切分名單的換行格式，以通過雜湊檢查。

接著在同一個 PowerShell 視窗依各實驗的 README 執行。新產物寫入 `src/codes` 下的 `runs`、`spec` 和 `reports`。封存設定中的舊機器路徑只供追溯。

## 程式與資料來源

[100K 發布檔](https://github.com/milin-chang/NYCU-2026-FALL-Multimedia/releases/tag/pasfir-100k-runs) · [30K 發布檔](https://github.com/milin-chang/NYCU-2026-FALL-Multimedia/releases/tag/pasfir-x8-ablation-30k) · [評分方法](src/codes/evaluation/rescoring-protocol.md)

訓練時由 [quality_eval.py](src/codes/src/quality_eval.py) 評分。TOPIQ-FR 與 DSL-FIQA 使用封存的重評結果，倉庫未附這兩項的外部模型與完整重評流程。

| 來源分支 | 版本 | 收錄內容 |
| --- | --- | --- |
| 315551025_download_huggface_data | 62492f2 | FFHQ 下載腳本 |
| 315551025_PA-SFIR | 981911a | 主實驗及 100K 結果 |
| 315551025_PA-SFIR_ablation | 8355bd6 | 支援主實驗和消融的共用訓練程式與 30K 結果 |
| 315551025_PA-SFIR_final_report | d23150c | 論文、簡報、診斷資料、設定和論文表格 |
