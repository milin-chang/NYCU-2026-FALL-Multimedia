# PA-SFIR 期末報告

- `PA-SFIR.pdf` 是以 CVPR 2027 LaTeX 範本編排的英文論文。
- `PA-SFIR.docx` 是同一篇論文的單欄 Word 版，正文、表格、公式和兩段虛擬碼可直接編輯。
- `PA-SFIR_Overleaf.zip` 可用 Overleaf 的 **New Project → Upload Project** 匯入。進入 **Settings → Compiler** 選 **XeLaTeX**，主文件使用 `main.tex`。原始檔也放在 `overleaf/`。 [匯入說明](https://docs.overleaf.com/managing-projects-and-files/uploading-a-project) · [編譯器設定](https://docs.overleaf.com/getting-started/recompiling-your-project/selecting-a-tex-live-version-and-latex-compiler)
- `PA-SFIR_Code_and_Results.zip` 包含專案程式、重現步驟、實驗規格與結果 CSV。資料集從論文與包內的下載連結取得。

報告以 `multimedia_merged.mp4` 的敘事順序為主。主實驗使用已發布、可逐圖核對的重評分數字。影片中的 DSL-FIQA 顯示值與發布版略有差異，兩者的模型排序一致。區域實驗已從 `Final-Report` 分支的逐圖資料重算，與影片中的樣本數、平均差及眼部案例一致。

Baseline 和消融實驗使用 PSNR、SSIM、LPIPS、DISTS、TOPIQ-FR、DSL-FIQA。消融比較 Full、Patch64、Unit gain、Plain FFN 四組。區域評估報告遮罩 PSNR 與裁切 SSIM、LPIPS、DISTS。

摘要與前言以「整體畫質的提升能否反映人臉局部細節的改善」為研究問題。兩節分別交代與 SwinIR-S 的整體畫質比較，以及固定 PA-SFIR 架構後，全臉訓練對鼻部、頭髮、嘴唇和眼部的影響。

撰寫時採用 PaperOrchestra 的素材先行、文獻逐一驗證、依證據繪圖及修訂後再查核的做法。程式包內的 `EVIDENCE.md` 記錄三項實驗的資料來源、版本差異及如何重算。 [PaperOrchestra](https://github.com/google-research/paper-orchestra)

Figure 1 was redrawn as an editable four-panel TikZ diagram using the ISSCC reference's overview-and-detail layout. The Method section includes numbered forward and training pseudocode. Figure labels are typeset by LaTeX. The figure review followed PaperOrchestra's plan, render, critique, and revise cycle using the model source and archived evaluation CSV.
