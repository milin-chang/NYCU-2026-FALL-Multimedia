# 100K 影像評分

若只需核對統計，請用[實驗 2 的 CSV 流程](../../experiment_2_regional/)。以下為從圖片重新評分的選項，全部從倉庫根目錄執行。沿用原有下載與推論腳本，不重抽測試名單。

令 SR_ROOT 指向含 x4/SwinIR-S、x4/PA-SFIR、x8/SwinIR-S、x8/PA-SFIR 的目錄，各放 125 張同名 PNG。HR 預設位於 src/codes/dataset/ffhq_1024/test，可用 --hr 指定其他目錄。將指令中的大寫路徑替換為本機路徑。輸出寫入 src/codes/reports/regional。

## 1. 遮罩 PSNR 與裁切評分

```sh
python -m pip install numpy pillow
python src/codes/evaluation/regional_scores.py --sr SR_ROOT
```

預設使用隨附遮罩，將 masked_psnr.csv 與封存值的最大絕對差印到終端。若已安裝訓練環境的 PyTorch、PIQ、LPIPS、DISTS，執行下列指令重算四項分數。首次使用可能下載外部模型權重。無 CUDA 時可改用 --crops cpu。

```sh
python src/codes/evaluation/regional_scores.py --sr SR_ROOT --crops cuda
python src/codes/analysis/regional_analysis.py --scores src/codes/reports/regional/region_scores.csv
```

若需重新生成遮罩，使用 [face-parsing.PyTorch](https://github.com/zllrunning/face-parsing.PyTorch/tree/d2e684cf1588b46145635e8fe7bcc29544e5537e) 及 OpenCV、torchvision。WEIGHTS 內放 79999_iter.pth 與 resnet18-5c106cde.pth。生成後可傳 --masks src/codes/reports/regional/masks 給 regional_scores.py，核對流程預期區域有效名單與封存相同。

```sh
python src/codes/evaluation/parse.py --repo PARSING_REPO --weights WEIGHTS
```

## 2. 全圖外部評分

TOPIQ-FR 和 DSL-FIQA 評估整張 SR 影像。若只重算其中一項，只需安裝對應環境。兩者的 PyTorch 版本不同，請分開建立環境，保留根目錄的訓練環境。評分設定見[原始重評規格](rescoring-protocol.md)。

以下指令使用 Windows PowerShell、Git、uv 和 Python 3.11，在倉庫根目錄執行。先將範例路徑換成自己的 SR 目錄。環境、外部程式和權重放在使用者目錄，無須提交到 Git。

```powershell
$sr = "D:\PA-SFIR\outputs"
$base = Join-Path $HOME "pasfir-eval"
New-Item -ItemType Directory -Force -Path $base | Out-Null
```

### TOPIQ-FR

[requirements-topiq.txt](requirements-topiq.txt) 使用 PyIQA 0.1.16、PyTorch 2.7.1 和 torchvision 0.22.1。首次執行需連網取得 KADID ResNet-50 權重。每張 SR 必須有同名 HR。

```powershell
uv venv --python 3.11 "$base\topiq"
$topiq = "$base\topiq\Scripts\python.exe"
uv pip install --python $topiq --torch-backend cu128 -r src/codes/evaluation/requirements-topiq.txt
uv pip check --python $topiq
& $topiq src/codes/evaluation/topiq_fr.py --sr $sr
```

使用 CPU 時，安裝命令將 `cu128` 改成 `cpu`，評分命令加上 `--device cpu`。若 HR 放在其他目錄，加上 `--hr "D:\PA-SFIR\HR"`。輸出為 `src/codes/reports/regional/topiq_fr.csv`。

### DSL-FIQA

[requirements-dsl.txt](requirements-dsl.txt) 配合 facenet-pytorch 2.6.0 使用 PyTorch 2.2.2、torchvision 0.17.2 及 Pillow 10.2.0。此腳本需要支援這組 CUDA 12.1 套件的 NVIDIA GPU。若 GPU 架構較新，先完成下方的 GPU 運算測試，再下載權重。若只需核對數字，可直接使用[封存分數](../../experiment_1_global/results/per_image.csv)。

```powershell
uv venv --python 3.11 "$base\dsl"
$dsl = "$base\dsl\Scripts\python.exe"
uv pip install --python $dsl --torch-backend cu121 -r src/codes/evaluation/requirements-dsl.txt
uv pip check --python $dsl
& $dsl -c "import torch; print(torch.cuda.get_device_name(0), torch.ones(1, device='cuda').item())"
```

首次執行時取得 [DSL-FIQA 原始碼](https://github.com/DSL-FIQA/DSL-FIQA/tree/902112988a7b9ff0fc37fd41be87164f2066add9) 與 [FaceXFormer 權重](https://huggingface.co/kartiknarayan/facexformer)。評分腳本使用此版本內附的 timm 和 landmark_detection，請保留完整目錄。

```powershell
$repo = "$base\DSL-FIQA"
$weights = "$base\weights"
git clone https://github.com/DSL-FIQA/DSL-FIQA.git $repo
git -C $repo checkout 902112988a7b9ff0fc37fd41be87164f2066add9
New-Item -ItemType Directory -Force -Path "$weights\custom" | Out-Null
Push-Location "$repo\landmark_detection"
& $dsl download_checkpoint.py
Copy-Item "ckpts\model.pt" "$weights\facex.pt"
Pop-Location
```

從[作者提供的模型資料夾](https://drive.google.com/drive/folders/1SQ40NDDGQB4g-sk-uBcRcGnEKrUhQSDt?usp=drive_link) 下載 **custom** 組的 DE.pt 和 IQA.pt，存入 `$weights\custom`。僅使用可信來源的權重。確認下列檔案齊全後執行評分。

```text
weights/
├── facex.pt
└── custom/
    ├── DE.pt
    └── IQA.pt
```

```powershell
& $dsl src/codes/evaluation/dsl.py --sr $sr --repo $repo --weights $weights
```

預設種子為 20 加影像編號，輸出 `src/codes/reports/regional/dsl_filename.csv`。若要使用早期腳本的固定種子 20，加上 `--seed-mode fixed`，結果會寫入 `dsl_fixed.csv`。兩種設定的裁切可能不同。

兩項評分各應產生 500 筆結果。依倍率、模型和檔名配對，保留套件版本、權重與種子紀錄。重跑同一設定會改寫對應的輸出 CSV，實驗 1 的封存分數會保留。
