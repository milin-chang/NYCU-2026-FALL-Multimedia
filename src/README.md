# HW4：Human–Machine Attention Alignment Case Study

本專案為課程 **115-1 Human Perceptual-Centric Vision and Multimodal Representation Learning — Homework 4** 之實驗程式與結果，比較人類視覺注意力與 **ResNet-50 Grad-CAM**、**ViT-B/16 Attention Rollout** 的對齊程度。

目前報告使用 **MIT1003、CAT2000 各 50 張影像，共 100 張**，輸出目錄為 [`results_no_salicon/`](results_no_salicon/)。目前程式與報告均以這兩個資料集為範圍。

## 一、檔案與路徑

以下以壓縮檔根目錄為起點：

```text
.
├── HW4_Report_314554045_315551025.docx  # 報告 Word 版
├── HW4_Report_314554045_315551025.pdf   # 報告 PDF 版
├── docs/
│   ├── HW4.pdf                        # 作業題目
│   ├── HW4_Report_314554045_315551025.docx
│   └── HW4_Report_314554045_315551025.pdf
└── src/
    ├── README.md
    ├── requirements.txt
    ├── attention_eval_utils.py        # 模型解釋、五項指標與繪圖
    ├── prepare_original_samples.py    # 依目前 CSV 取得原抽樣影像
    ├── rerun_without_salicon.py       # 重跑兩資料集並產生六案例圖與分數
    ├── run_mit1003.py                 # 完整下載、seed=42 抽樣與評估
    ├── run_cat2000.py                 # 完整下載、seed=42 抽樣與評估
    ├── HW4_Report_Draft.md            # 兩資料集、六案例之 Markdown 報告
    └── results_no_salicon/
        ├── table1_two_datasets.md     # 兩資料集平均值與標準差
        ├── table2_six_cases.md        # 目前六案例分析（含圖 2）
        ├── figure2_six_cases.png      # 目前報告使用的六案例圖
        ├── figure2_case_scores.csv    # 六案例預測與指標
        ├── MIT1003/
        │   ├── summary_stats.json
        │   ├── scores_per_image.csv
        │   └── score_distributions.png
        └── CAT2000/
            ├── summary_stats.json
            ├── scores_per_image.csv
            └── score_distributions.png
```

本打包檔不含原始資料集與虛擬環境。所有腳本皆以腳本所在的 `src/` 作為路徑基準：資料快取在 `src/datasets/`，兩資料集的輸出在 `src/results_no_salicon/`，不受啟動時的工作目錄影響。

## 二、環境建置

以下指令皆從 `src/` 執行；若位於壓縮檔根目錄，請先執行 `cd src`。建議使用 Python 3.10–3.12 建立虛擬環境。

**Windows（PowerShell）**：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**macOS / Linux**：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

首次評估時，`torchvision` 與 `timm` 會下載 ResNet-50（`IMAGENET1K_V2`）與 ViT-B/16（`vit_base_patch16_224`）預訓練權重。`remotezip` 用於按需取得原抽樣資料。

## 三、執行流程

### 1. 依既有 CSV 重跑原抽樣影像

```bash
python rerun_without_salicon.py
```

腳本讀取 `results_no_salicon/<DATASET>/scores_per_image.csv` 的影像 ID 與類別，取得 MIT1003、CAT2000 各 50 張原抽樣影像及標註，快取於 `datasets/original_subsets/`。優先使用本機 `datasets/MIT1003/`、`datasets/CAT2000/` 內既有 ZIP，否則透過遠端 ZIP 索引與 HTTP Range 取得所需檔案（伺服器須支援 Range 請求）。

評估後會覆寫各資料集的 CSV、JSON、分佈圖，產生最低五案例圖，並更新 `figure2_six_cases.png`、`figure2_case_scores.csv`。**請保留現有兩份 `scores_per_image.csv`，它們同時是重現原抽樣名單的輸入。**

### 2. 僅重繪六案例圖

若六個案例的原圖、顯著圖與凝視點均已快取於 `datasets/original_subsets/`：

```bash
python rerun_without_salicon.py --cases-only
```

此模式只對六個指定案例重新推論，更新合併圖與案例 CSV，不重跑完整 100 張影像。

### 3. 從完整資料集重新抽樣評估

```bash
python run_mit1003.py
python run_cat2000.py
```

兩支腳本分別下載並解壓完整資料至 `datasets/<DATASET>/`，以 `seed=42` 抽樣最多 50 張有效影像，輸出至 `results_no_salicon/<DATASET>/`。若要沿用目前報告的確切影像名單，請使用第 1 節流程；重新抽樣會覆寫作為名單輸入的 CSV。

`attention_eval_utils.py` 為共用模組，不需要單獨執行。評估尺寸預設為 `224×224`、ViT `discard_ratio=0.0`，指標為 CC、NSS、SIM、KL 與 AUC。

## 四、報告與結果查核

- 報告：根目錄的 [PDF](../HW4_Report_314554045_315551025.pdf) 與 [Word](../HW4_Report_314554045_315551025.docx)；作業題目為 [docs/HW4.pdf](../docs/HW4.pdf)。
- Markdown 報告：[`HW4_Report_Draft.md`](HW4_Report_Draft.md)，包含兩資料集統計、分佈圖、六案例分析與研究限制。
- 表 1：[`table1_two_datasets.md`](results_no_salicon/table1_two_datasets.md)，數據來源為各資料集的 `summary_stats.json` 與 `scores_per_image.csv`。
- 表 2 與圖 2：[`table2_six_cases.md`](results_no_salicon/table2_six_cases.md)、[`figure2_six_cases.png`](results_no_salicon/figure2_six_cases.png)、[`figure2_case_scores.csv`](results_no_salicon/figure2_case_scores.csv)。
- 指標分佈圖：[MIT1003](results_no_salicon/MIT1003/score_distributions.png)、[CAT2000](results_no_salicon/CAT2000/score_distributions.png)。

目前打包的結果未附 `lowest5_resnet_gradcam.png` 與 `lowest5_vit_rollout.png`；重新執行完整評估才會產生。統計表與案例分析 Markdown 為整理後的文件，重跑腳本不會自動更新其中的文字或數值，需依新產生的 CSV / JSON 人工同步。

Markdown 報告依目前 `results_no_salicon/` 結果整理；若重新執行實驗，請同步更新報告與表格。Word / PDF 為獨立檔案，修改 Markdown 不會自動更新它們。
