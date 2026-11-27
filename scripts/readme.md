# 下載資料集腳本


> 腳本：download_ffhq_split.ps1

## 規格表

|規格|內容|
|---|---|
|資料集來源| https://huggingface.co/datasets/marcosv/ffhq-dataset|
|訓練集數量|100|
|驗證集數量|125|
|測試集數量|125|
|種子|42|


## 資料集筆記
請求的網址是 `https://huggingface.co/datasets/marcosv/ffhq-dataset`，阿她的 `GET` 長這樣 -> `https://huggingface.co/datasets/marcosv/ffhq-dataset/resolve/main/Part{part}/{name}.png?download=true`

可以拿以下的網址貼到瀏覽器，他就會下載對應的圖片試試看
```sh
https://huggingface.co/datasets/marcosv/ffhq-dataset/resolve/main/Part1/00042.png?download=true
```


## 執行方式

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/download_ffhq_split.ps1
```
會在跟目錄建立以下的資料夾以集內容

```
 dataset/
  ├── ffhq_1024/                              # 共用原始圖片
  ├── ffhq_train_seed42_1250_ids.txt           # 抽樣 ID
  └── ffhq_hf_split_seed42_1000_125_125.json   # 資料集切分名單
```



