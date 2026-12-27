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

這兩項只評整張 SR，供分析全圖改善與局部變化的關係。詳見[原始重評規格](rescoring-protocol.md)。各自使用獨立環境，避免與訓練環境的 torch、timm 版本衝突。

- TOPIQ-FR 使用 PyIQA 0.1.16、KADID ResNet-50 與配對 HR。預設 CUDA，可加 --device cpu。輸出 topiq_fr.csv。
- DSL-FIQA 使用 [DSL-FIQA](https://github.com/DSL-FIQA/DSL-FIQA/tree/902112988a7b9ff0fc37fd41be87164f2066add9) 的 CUDA 環境及其 landmark_detection 依賴，包括 facenet-pytorch、pyhocon、ptflops、thop。WEIGHTS 下放 facex.pt、custom/DE.pt、custom/IQA.pt，僅使用可信來源的權重。預設依倉庫規格使用 20 加影像編號作為種子，輸出 dsl_filename.csv。本機舊評分腳本的固定種子 20 可用 --seed-mode fixed 重跑，兩種設定的裁切可能不同。

```sh
python src/codes/evaluation/topiq_fr.py --sr SR_ROOT
python src/codes/evaluation/dsl.py --sr SR_ROOT --repo DSL_REPO --weights WEIGHTS
```

以上重新評分不會覆蓋實驗 1 的封存資料。比對時依倍率、模型和檔名配對，並保留套件版本、權重與種子設定。
