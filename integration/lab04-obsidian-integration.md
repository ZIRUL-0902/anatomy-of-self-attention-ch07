## Code Lab — Lab 04: Single-Head Attention from Scratch

從 `the robot moves` 的 token IDs 查表建立 $X$，依序作 QKV 投影、Query–Key 內積、scaled logits、stable row-wise Softmax 與 Value 聚合。用手動和向量化兩條路徑核對每個中間值，再用另一組輸入完成獨立評量。

### Learning Objectives

- 從 Embedding Lookup 建構輸入，沿 feature 軸驗算 QKV 投影。
- 列出 stable Softmax 的每個中間矩陣與 shape。
- 比對逐來源的加權貢獻與 $AV$，並區分來源軸和 feature 軸。
- 在 Attention Inspector 調整 Query、Value 和分數縮放，核對注意力不變量。

### Environment and Access

在 Python 3 CPU 環境使用 NumPy、Matplotlib、ipywidgets。可在本機 Jupyter 開啟 `notebooks/lab04-single-head-attention-from-scratch.ipynb`，依序執行。已通過 Notebook 格式、完整本機執行及本機數值驗證。真實 Colab runtime 尚待驗證。

GitHub 儲存庫為私人。從下方 Colab 入口載入時，請以具有儲存庫讀取權限的 GitHub 帳號授權。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZIRUL-0902/anatomy-of-self-attention-ch07/blob/main/notebooks/lab04-single-head-attention-from-scratch.ipynb)

[View Source on GitHub](https://github.com/ZIRUL-0902/anatomy-of-self-attention-ch07/blob/main/notebooks/lab04-single-head-attention-from-scratch.ipynb)

## Chapter 07 Visual Asset Manifest

將 `assets/figures/ch07/` 的 PNG 複製到本章使用的 Obsidian 附件目錄。依節號替換原有圖位並保留圖號。

| 圖號 | 目標小節 | 檔名 |
|---|---|---|
| Figure 7-1 | 7.4.1 | `ch07-01-qkv-projection-walkthrough.png` |
| Figure 7-2 | 7.6.3 | `ch07-02-query-key-score-matrix.png` |
| Figure 7-3 | 7.8.6 | `ch07-03-row-wise-softmax-walkthrough.png` |
| Figure 7-4 | 7.10.2 | `ch07-04-weighted-value-output-matrix.png` |

### Figure 7-1 · 7.4.1

![[ch07-01-qkv-projection-walkthrough.png]]

*Figure 7-1. 同一個輸入矩陣分別經由三個投影得到 $Q$、$K$ 與 $V$。高亮橫列與直欄相乘，算出 $q_{21}=0.4$。*

### Figure 7-2 · 7.6.3

![[ch07-02-query-key-score-matrix.png]]

*Figure 7-2. 每個 $S$ 元素是一對 Query 與 Key 的內積。第三個 Query 和第一個 Key 組合得到 $s_{31}=1.06$。*

### Figure 7-3 · 7.8.6

![[ch07-03-row-wise-softmax-walkthrough.png]]

*Figure 7-3. 對每個 Query 橫列先減去自己的最大值，接著取指數並除以該橫列的分母，得到總和為 1 的權重。*

### Figure 7-4 · 7.10.2

![[ch07-04-weighted-value-output-matrix.png]]

*Figure 7-4. 給定 $A$ 和 $V$，先對每個 Query 的三個來源計算加權向量，再沿來源軸加總成 $Z$。輸出保留 Query 位置與 Value feature。*
