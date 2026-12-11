# Lab 04 Validation Report

## 1. Task Summary

2026-12-11 · CODEX-CH07-LAB04

Chapter 07 的 Lab 04 含八個實驗、兩組有解答的評量與四張教材圖。用 `the robot moves` 從詞彙表與 embeddings 重現完整的單一 head、無 bias、無遮罩 Attention。工作區採用獨立的 Chapter 07 目錄，延續 Chapter 03 和 Chapter 06 的目錄慣例。

## 2. Execution Environment

| 項目 | 實測設定 |
| --- | --- |
| 作業系統 | macOS 27.2.1 / arm64 |
| Python | 3.12.16，CPU，隔離虛擬環境 |
| numpy | 2.5.5 |
| matplotlib | 3.11.2 |
| ipywidgets | 8.1.9 |
| ipython | 9.19.1 |
| nbformat | 5.11.1 |
| nbclient | 0.11.0 |
| jupyter_client | 8.10.0 |
| ipykernel | 7.4.0 |
| Pillow | 13.0.0 |
| Matplotlib backend / 字型 | Agg / DejaVu Sans |
| 本機瀏覽器 | JupyterLab 4.6.7、Chrome 158.0.8127.108、Playwright 1.65.3 |

`python -m pip check` 回報 `No broken requirements found.` 核心數值以 float64 計算，隨機測試使用 `np.random.default_rng(42)`。

## 3. Deliverables

| 實際路徑 | 查核 |
| --- | --- |
| `README.md` | 安裝、Notebook、測試、匯出和製圖指令 |
| `requirements.txt` | 實測直接相依套件版本 |
| `notebooks/lab04-single-head-attention-from-scratch.ipynb` | 格式與完整本機執行，保留輸出 |
| `scripts/generate_ch07_figures.py` | 從 Notebook 的數值定義重建四張圖 |
| `tests/test_lab04.py` | 完整自動測試通過 |
| `reports/lab04-intermediate-results.json` | 同一個 fresh kernel 匯出完整精度的數值與實測驗證 |
| `reports/lab04-validation-report.md` | 本報告 |
| `integration/lab04-obsidian-integration.md` | Lab 04 入口、GitHub 與 Colab 連結及圖位清單 |
| `assets/figures/ch07/ch07-01-qkv-projection-walkthrough.png` | 精確尺寸、PNG 解碼、數據與目視 |
| `assets/figures/ch07/ch07-02-query-key-score-matrix.png` | 精確尺寸、PNG 解碼、數據與目視 |
| `assets/figures/ch07/ch07-03-row-wise-softmax-walkthrough.png` | 精確尺寸、PNG 解碼、數據與目視 |
| `assets/figures/ch07/ch07-04-weighted-value-output-matrix.png` | 精確尺寸、PNG 解碼、數據與目視 |

## 4. Mathematical Verification

固定規格的 $E,W_Q,W_K,W_V$。先由 token IDs $[2,3,4]$ 和 `E[token_ids]` 產生 $X$，再由兩條路徑計算投影、分數、權重及輸出。三個投影共有 $4(2+2+3)=28$ 個參數，同一組參數用於所有 token 位置。

預期引自主任務。另用 Python `decimal`、55 位十進位精度，獨立以逐項內積、指數、加總和除法驗算，沒有調整既有參考矩陣。下表每個物件使用 `rtol=0, atol=1e-8`。實際值在此報告顯示到約 11 位小數，完整精度見 JSON。

| 物件 | 規格值最大絕對誤差 | 獨立 Decimal 最大絕對誤差 | 絕對容差對規格值 | 判定 |
| --- | --- | --- | --- | --- |
| E | 0 | 0 | 1e-08 | PASS |
| token_ids | 0 | 0 | 1e-08 | PASS |
| X | 0 | 0 | 1e-08 | PASS |
| W_Q | 0 | 0 | 1e-08 | PASS |
| W_K | 0 | 0 | 1e-08 | PASS |
| W_V | 0 | 0 | 1e-08 | PASS |
| Q | 1.11e-16 | 1.11e-16 | 1e-08 | PASS |
| K | 1.11e-16 | 1.11e-16 | 1e-08 | PASS |
| V | 1.11e-16 | 1.11e-16 | 1e-08 | PASS |
| K_T | 1.11e-16 | 1.11e-16 | 1e-08 | PASS |
| S | 2.22e-16 | 2.22e-16 | 1e-08 | PASS |
| L | 4.376e-09 | 1.11e-16 | 1e-08 | PASS |
| m | 1.942e-09 | 5.551e-17 | 1e-08 | PASS |
| U | 4.397e-09 | 8.327e-17 | 1e-08 | PASS |
| R | 3.485e-09 | 1.11e-16 | 1e-08 | PASS |
| D | 3.44e-09 | 4.441e-16 | 1e-08 | PASS |
| A | 4.533e-09 | 5.551e-17 | 1e-08 | PASS |
| C | 4.754e-09 | 5.551e-17 | 1e-08 | PASS |
| Z | 2.428e-09 | 1.11e-16 | 1e-08 | PASS |

### `E`

~~~text
預期
[[ 0.0  0.0  0.0  0.0]
 [ 0.1 -0.1  0.0  0.1]
 [ 0.2  0.1 -0.4  0.7]
 [ 0.3  0.8  0.1 -0.2]
 [ 0.6 -0.1  0.5  0.4]
 [-0.2  0.4  0.7  0.1]
 [ 0.1  0.2  0.1 -0.3]
 [ 0.5  0.7 -0.2  0.2]]

實際
[[ 0.0  0.0  0.0  0.0]
 [ 0.1 -0.1  0.0  0.1]
 [ 0.2  0.1 -0.4  0.7]
 [ 0.3  0.8  0.1 -0.2]
 [ 0.6 -0.1  0.5  0.4]
 [-0.2  0.4  0.7  0.1]
 [ 0.1  0.2  0.1 -0.3]
 [ 0.5  0.7 -0.2  0.2]]
~~~

### `token_ids`

~~~text
預期
[2 3 4]

實際
[2 3 4]
~~~

### `X`

~~~text
預期
[[ 0.2  0.1 -0.4  0.7]
 [ 0.3  0.8  0.1 -0.2]
 [ 0.6 -0.1  0.5  0.4]]

實際
[[ 0.2  0.1 -0.4  0.7]
 [ 0.3  0.8  0.1 -0.2]
 [ 0.6 -0.1  0.5  0.4]]
~~~

### `W_Q`

~~~text
預期
[[1. 0.]
 [0. 1.]
 [1. 0.]
 [0. 1.]]

實際
[[1. 0.]
 [0. 1.]
 [1. 0.]
 [0. 1.]]
~~~

### `W_K`

~~~text
預期
[[ 0.  1.]
 [ 1.  0.]
 [ 0. -1.]
 [ 1.  0.]]

實際
[[ 0.  1.]
 [ 1.  0.]
 [ 0. -1.]
 [ 1.  0.]]
~~~

### `W_V`

~~~text
預期
[[ 1.  0.  0.]
 [ 0.  1.  0.]
 [ 0.  0.  1.]
 [ 1. -1.  1.]]

實際
[[ 1.  0.  0.]
 [ 0.  1.  0.]
 [ 0.  0.  1.]
 [ 1. -1.  1.]]
~~~

### `Q`

~~~text
預期
[[-0.2  0.8]
 [ 0.4  0.6]
 [ 1.1  0.3]]

實際
[[-0.2  0.8]
 [ 0.4  0.6]
 [ 1.1  0.3]]
~~~

### `K`

~~~text
預期
[[0.8 0.6]
 [0.6 0.2]
 [0.3 0.1]]

實際
[[0.8 0.6]
 [0.6 0.2]
 [0.3 0.1]]
~~~

### `V`

~~~text
預期
[[ 0.9 -0.6  0.3]
 [ 0.1  1.0 -0.1]
 [ 1.0 -0.5  0.9]]

實際
[[ 0.9 -0.6  0.3]
 [ 0.1  1.0 -0.1]
 [ 1.0 -0.5  0.9]]
~~~

### `K_T`

~~~text
預期
[[0.8 0.6 0.3]
 [0.6 0.2 0.1]]

實際
[[0.8 0.6 0.3]
 [0.6 0.2 0.1]]
~~~

### `S`

~~~text
預期
[[0.32 0.04 0.02]
 [0.68 0.36 0.18]
 [1.06 0.72 0.36]]

實際
[[0.32 0.04 0.02]
 [0.68 0.36 0.18]
 [1.06 0.72 0.36]]
~~~

### `L`

~~~text
預期
[[0.22627417 0.02828427 0.01414214]
 [0.48083261 0.25455844 0.12727922]
 [0.74953319 0.50911688 0.25455844]]

實際
[[0.22627416998 0.02828427125 0.01414213562]
 [0.48083261121 0.25455844123 0.12727922061]
 [0.74953318806 0.50911688245 0.25455844123]]
~~~

### `m`

~~~text
預期
[[0.22627417]
 [0.48083261]
 [0.74953319]]

實際
[[0.22627416998]
 [0.48083261121]
 [0.74953318806]]
~~~

### `U`

~~~text
預期
[[ 0.00000000 -0.19798990 -0.21213203]
 [ 0.00000000 -0.22627417 -0.35355339]
 [ 0.00000000 -0.24041631 -0.49497475]]

實際
[[ 0.00000000000 -0.19798989873 -0.21213203436]
 [ 0.00000000000 -0.22627416998 -0.35355339059]
 [ 0.00000000000 -0.24041630560 -0.49497474683]]
~~~

### `R`

~~~text
預期
[[1.00000000 0.82037814 0.80885789]
 [1.00000000 0.79749942 0.70218850]
 [1.00000000 0.78630045 0.60958630]]

實際
[[1.00000000000 0.82037813996 0.80885789348]
 [1.00000000000 0.79749942129 0.70218850133]
 [1.00000000000 0.78630045164 0.60958630109]]
~~~

### `D`

~~~text
預期
[[2.62923603]
 [2.49968792]
 [2.39588675]]

實際
[[2.62923603344]
 [2.49968792262]
 [2.39588675272]]
~~~

### `A`

~~~text
預期
[[0.38033862 0.31202149 0.30763989]
 [0.40004994 0.31903959 0.28091047]
 [0.41738200 0.32818765 0.25443035]]

實際
[[0.38033861825 0.31202148819 0.30763989356]
 [0.40004993862 0.31903959453 0.28091046685]
 [0.41738199807 0.32818765359 0.25443034834]]
~~~

### `C`

~~~text
預期
[[[ 0.34230476 -0.22820317  0.11410159]
  [ 0.03120215  0.31202149 -0.03120215]
  [ 0.30763989 -0.15381995  0.27687590]]

 [[ 0.36004494 -0.24002996  0.12001498]
  [ 0.03190396  0.31903959 -0.03190396]
  [ 0.28091047 -0.14045523  0.25281942]]

 [[ 0.37564380 -0.25042920  0.12521460]
  [ 0.03281877  0.32818765 -0.03281877]
  [ 0.25443035 -0.12721517  0.22898731]]]

實際
[[[ 0.34230475642 -0.22820317095  0.11410158547]
  [ 0.03120214882  0.31202148819 -0.03120214882]
  [ 0.30763989356 -0.15381994678  0.27687590421]]

 [[ 0.36004494475 -0.24002996317  0.12001498158]
  [ 0.03190395945  0.31903959453 -0.03190395945]
  [ 0.28091046685 -0.14045523343  0.25281942017]]

 [[ 0.37564379826 -0.25042919884  0.12521459942]
  [ 0.03281876536  0.32818765359 -0.03281876536]
  [ 0.25443034834 -0.12721517417  0.22898731351]]]
~~~

### `Z`

~~~text
預期
[[ 0.68114680 -0.07000163  0.35977534]
 [ 0.67285937 -0.06144560  0.34093044]
 [ 0.66289291 -0.04945672  0.32138315]]

實際
[[ 0.68114679880 -0.07000162954  0.35977534086]
 [ 0.67285937106 -0.06144560206  0.34093044230]
 [ 0.66289291196 -0.04945671943  0.32138314757]]
~~~

## 5. Shape Audit

| 物件 | 預期 shape | 實測 shape | 判定 |
| --- | --- | --- | --- |
| E | (8, 4) | (8, 4) | PASS |
| token_ids | (3,) | (3,) | PASS |
| X | (3, 4) | (3, 4) | PASS |
| W_Q | (4, 2) | (4, 2) | PASS |
| W_K | (4, 2) | (4, 2) | PASS |
| W_V | (4, 3) | (4, 3) | PASS |
| Q | (3, 2) | (3, 2) | PASS |
| K | (3, 2) | (3, 2) | PASS |
| V | (3, 3) | (3, 3) | PASS |
| K_T | (2, 3) | (2, 3) | PASS |
| S | (3, 3) | (3, 3) | PASS |
| L | (3, 3) | (3, 3) | PASS |
| m | (3, 1) | (3, 1) | PASS |
| U | (3, 3) | (3, 3) | PASS |
| R | (3, 3) | (3, 3) | PASS |
| D | (3, 1) | (3, 1) | PASS |
| A | (3, 3) | (3, 3) | PASS |
| C | (3, 3, 3) | (3, 3, 3) | PASS |
| Z | (3, 3) | (3, 3) | PASS |

19/19 通過。貢獻的三個軸依序為 Query 位置、來源位置與 Value feature，`C.sum(axis=1)` 得到 `Z.shape == (3,3)`。

## 6. Manual and Vectorized Equivalence

逐項迴圈獨立完成投影、每個 Query 的 dot products、stable Softmax 與來源聚合。向量化路徑使用矩陣乘法、沿橫列的 reduction 與 broadcasting。以下最大絕對差來自 canonical example，`rtol=0, atol=1e-12`。

| 中間物件 | 最大絕對差 | 狀態 |
| --- | --- | --- |
| Q | 0 | PASS |
| K | 0 | PASS |
| V | 0 | PASS |
| K_T | 0 | PASS |
| S | 5.5511e-17 | PASS |
| L | 5.5511e-17 | PASS |
| m | 5.5511e-17 | PASS |
| U | 5.5511e-17 | PASS |
| R | 1.1102e-16 | PASS |
| D | 0 | PASS |
| A | 0 | PASS |
| Z | 0 | PASS |
| C | 0 | PASS |

三個 Query 都逐項核對單 Query 函式與矩陣路徑。顯式 contributions 沿來源軸加總、`matmul_manual(A,V)` 和 `A @ V` 一致。**PASS**。

## 7. Independent Assessment

兩組評量逐項執行手動及向量化路徑，所有中間物件與獨立 Decimal 參考值相符。第一組使用指定輸入，第一個 Query 權重均為 0.5，最後一個 Value feature 在兩個輸出中皆為 1。第二組使用 $n=3,d_{\mathrm{model}}=2,d_k=2,d_v=1$ 及非方形 $K(3,2)$，可揭露轉置與聚合軸錯誤。完整 stages 保留於 Notebook 執行結果與 JSON。

### Assessment A · PASS

~~~text
S
[[1. 1.]
 [2. 0.]]

A
[[0.50000000 0.50000000]
 [0.80442968 0.19557032]]

Z
[[1.00000000 1.50000000 1.00000000]
 [1.60885937 0.58671095 1.00000000]]
~~~

### Assessment B · PASS

~~~text
S
[[1. 0. 1.]
 [2. 1. 4.]
 [5. 2. 9.]]

A
[[0.40111209 0.19777581 0.40111209]
 [0.17837015 0.08794874 0.73368111]
 [0.05543636 0.00664534 0.93791830]]

Z
[[1.40667256]
 [1.18084283]
 [1.09758205]]
~~~

## 8. Mathematical Invariants

| 檢查 | 執行結果 | 狀態 |
| --- | --- | --- |
| Per-Query normalization | row sums [1.0, 1.0, 1.0] | PASS |
| Equal logits | weights [0.2, 0.2, 0.2, 0.2, 0.2] | PASS |
| Identical Values | common output [2.0, -1.0, 0.5] | PASS |
| Constant Value feature | feature 1 [2.5, 2.5, 2.5] | PASS |
| Convex coordinate bounds | min [0.09999999999999998, -0.6, -0.1] / max [1.0, 1.0, 0.9] | PASS |
| Value-only edit | A unchanged， Z changed | PASS |
| Single Query edit | only Query 2 weights and output changed | PASS |
| Key edit | source 1 Key edit changed multiple Query rows | PASS |
| Output rows follow Queries | Q (2, 4) / A (2, 5) / Z (2, 3) | PASS |

七項診斷均重現預期結果。缺少轉置在方形範例可通過 shape 檢查卻得錯誤分數，逐元素乘法在標準例亦然。先將 $A$ 取兩位小數再聚合，$Z$ 的最大絕對誤差為 **0.00338315**。

## 9. Automated Tests

以 `python -m unittest discover -s tests -v` 執行完整套件。23 項測試全部通過，失敗 0、錯誤 0、略過 0。驗證包括完整 19 個物件、種子 42 的矩形與隨機資料、輸入驗證、互動計算、格式、圖檔和匯出。測試與製圖直接載入指定的 Notebook metadata tags。**PASS**。

## 10. Notebook Execution

以 `nbformat.validate()` 驗證格式，並使用 `nbclient.NotebookClient` 以 IPC transport 啟動全新的 `python3` kernel，在空的暫存目錄內依序執行。每格逾時上限 120 秒。執行後再次驗證格式。預設情境的同一 kernel 匯出 JSON，Notebook 保留教材本身的輸出。

| 情境 | 程式儲存格 | 時間 | 靜態圖 | Widget view | 失敗／警告 |
| --- | --- | --- | --- | --- | --- |
| 預設互動 | 21/21 | 1.02 秒 | 1 | 1 | 0 / 0 |
| 模擬 ipywidgets 無法匯入 | 21/21 | 1.09 秒 | 1 | 0 | 0 / 0 |

兩個情境均能無人操作執行到底。**PASS**。

## 11. Scientific Visualization Validation

用 `python scripts/generate_ch07_figures.py` 及 `--output-dir` 在不同路徑輸出。四張交付 PNG 及其重建圖逐位元相同。PNG 完整性、白底及約 300 DPI 已檢查。已目視核對數值小數、負號、矩陣標籤及方向，並檢查文字邊界皆在畫布內且沒有相互重疊。另檢視 Notebook 保存的靜態 Inspector 圖。

| 檔名 | 尺寸／比例 | 數據與數學關係 | 目視 |
| --- | --- | --- | --- |
| `ch07-01-qkv-projection-walkthrough.png` | 4800×2700／16:9 | 同一份 $X$、三套 $W$ 及 $Q,K,V$，顯示 $q_{21}=0.4$ 的逐項乘積。 | PASS |
| `ch07-02-query-key-score-matrix.png` | 4800×2700／16:9 | $Q,K^\top,S$ 的完整數值，標示 Query 和來源軸，以 $s_{31}=1.06$ 驗算。 | PASS |
| `ch07-03-row-wise-softmax-walkthrough.png` | 4800×2700／16:9 | $L,m,U,R,D,A$ 全部列出到六位小數。以完整精度計算各橫列權重和，均顯示為 1.000000。 | PASS |
| `ch07-04-weighted-value-output-matrix.png` | 4800×2700／16:9 | $A,V,Z$ 及 $\mathcal C$ 的九個加權向量，逐 Query 沿來源位置加總。 | PASS |

## 12. Interactive Experiment Validation

數值回呼驗證固定 $K$ 時只編輯一個 Query，其他 Query 結果維持一致。Value 編輯改變輸出且 $A$ 維持一致。另驗證標準、未縮放、零乘數以及重設的數值。**PASS**。

在本機 JupyterLab 與 Chrome 重新啟動 kernel 並執行 Notebook。實際操作 Query 滑桿與位置選擇、Value 來源與 feature、縮放切換及零乘數。重設後圖表 SHA-256 回到初始值，讀值一致，JavaScript 頁面錯誤 0。**PASS**。

## 13. Cross-Chapter Consistency

- 查閱 Chapter 03 的 Lab 01 Notebook。Dot product、矩陣乘法、轉置、逐橫列 stable Softmax、weighted sum、橫列與直欄方向一致。
- 以 Chapter 06 Lab 03 的 canonical cell 重新計算 $X,W_Q,W_K,W_V,Q,K,V,S,L,A,Z$。11 個物件逐項相符，本機最大絕對差為 0。
- Chapter 04、05 和 Chapter 07 的完整 Obsidian Markdown 未在工作區找到。Chapter 06 完整章節正文也未在工作區找到。用主任務提供的詞彙、embedding、投影及規格參考值完成數值核對。正文的公式編號、圖位及 Wikilink 逐檔核對 **NOT TESTED**。現有參考值未發現需要修正的不一致。
- Figure 7-1 至 7-4 的四個小節和 Lab 04 標題皆與主任務對照。Chapter 03 和 Chapter 06 的現有檔案保留原狀。

## 14. Google Colab Compatibility

Locally executed and designed for Google Colab compatibility; actual Colab execution has not been verified. Notebook 採標準格式、Python 3 CPU、可選 widget 與靜態圖，所需輸入全部包含在檔案內。真實 Colab runtime **NOT TESTED**。

## 15. Known Limitations

適用範圍為有限實數的單一 head、無遮罩、無 bias 的合成 forward pass。float64 範圍之外的投影、分數或輸出會回報錯誤。顯式貢獻張量需要 $n_qn_kd_v$ 個元素，用於教材的逐步查核。完整章節原文與真實 Colab runtime 仍待提供或驗證。

## 16. Integration Instructions

將 `integration/lab04-obsidian-integration.md` 的 Lab 04 段落貼入 Chapter 07。把四張 PNG 放到 Vault 的附件目錄，依整合檔內的 7.4.1、7.6.3、7.8.6、7.10.2 對照替換既有圖位。整合檔中的 GitHub 和 Colab 入口均指向 Chapter 07 私人儲存庫的 main 分支。

## 17. Final Acceptance Status

**PASS · 本機交付。** 19 項 shape、完整中間值、兩條實作路徑、九個加權向量、兩組評量、全部自動測試、fresh-kernel 執行及四張科學圖均已驗證。Google Colab runtime 與完整原文稽核保留 **NOT TESTED**。
