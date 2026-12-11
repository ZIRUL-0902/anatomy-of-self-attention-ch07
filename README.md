# Anatomy of Self-Attention

## Chapter 07 — A Complete Numerical Walkthrough

## Lab 04 — Single-Head Attention from Scratch

從 `the robot moves` 和 8×4 的 Embedding Lookup Table 建立 $X$，逐項計算 $Q$、$K$、$V$、分數、stable row-wise Softmax、加權貢獻與 $Z$。Lab 使用單一 head、無遮罩、無 bias 的合成數值。手寫路徑只用迴圈和基本數值運算，向量化路徑使用 NumPy。兩條路徑都會保留中間值以便核對。

Notebook 含八組實驗、Attention Inspector、七個常見錯誤、19 項 shape 稽核及兩組有解答的評量。主要算例的 $(n,d_{\mathrm{model}},d_k,d_v)$ 為 $(3,4,2,3)$。投影層有 28 個參數。

### 專案目錄

| 路徑 | 內容 |
|---|---|
| `notebooks/lab04-single-head-attention-from-scratch.ipynb` | 自含教材與已執行的本機輸出 |
| `assets/figures/ch07/` | Figure 7-1 至 7-4 |
| `scripts/generate_ch07_figures.py` | Matplotlib 製圖 |
| `tests/test_lab04.py` | 數值、互動邏輯、JSON 和 PNG 測試 |
| `reports/` | 驗證報告與完整精度的中間值 JSON |
| `integration/lab04-obsidian-integration.md` | Obsidian 實驗入口及圖號對照 |

製圖與測試讀取已標記的 Notebook 定義儲存格。`lab-core` 包含輸入與數值函式，`lab-reference` 和 `lab-assessment` 提供參考值及評量設定。Notebook 內的運算可直接執行，無須匯入本儲存庫的模組。

### 安裝與本機執行

用 Python 3.12 建立虛擬環境。從本專案根目錄執行：

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
~~~

在 Jupyter 內開啟 [Lab 04](notebooks/lab04-single-head-attention-from-scratch.ipynb)，選擇 **Run All**，或用以下指令在新的 Python kernel 執行，將結果存於暫存目錄：

~~~bash
python - <<'PY'
import os
from pathlib import Path
import tempfile
import nbformat
from jupyter_client import KernelManager
from nbclient import NotebookClient

source = Path("notebooks/lab04-single-head-attention-from-scratch.ipynb")
notebook = nbformat.read(source, as_version=4)
nbformat.validate(notebook)
with tempfile.TemporaryDirectory(prefix="lab04-kernel-") as work:
    kernel = KernelManager(kernel_name="python3", transport="ipc", ip=str(Path(work) / "kernel"))
    runner = NotebookClient(notebook, km=kernel, timeout=120,
                            resources={"metadata": {"path": work}})
    try:
        runner.execute(env=dict(os.environ, MPLBACKEND="Agg"))
    finally:
        if kernel.has_kernel:
            kernel.shutdown_kernel(now=True)
nbformat.validate(notebook)
output = Path(tempfile.mkdtemp(prefix="lab04-executed-")) / source.name
nbformat.write(notebook, output)
print(output)
PY
~~~

用 Matplotlib 生成 4 張 PNG，再執行完整測試：

~~~bash
python scripts/generate_ch07_figures.py
python -m unittest discover -s tests -v
~~~

重新匯出數值時，在 Notebook 完整執行後呼叫 `write_intermediate_results("lab04-intermediate-results.json")`。匯出保留完整精度與本次實際通過的斷言。已交付的檔案見 [中間結果 JSON](reports/lab04-intermediate-results.json)。

### 教材整合與適用範圍

將 [Obsidian 整合檔](integration/lab04-obsidian-integration.md) 的 Lab 04 段落貼到 Chapter 07，並依小節對照替換相同圖號的圖位。Lab 初始選擇第二個 Query。若介面無法顯示 ipywidgets，可讀取靜態預設圖或直接編輯靜態儲存格重畫。

Locally executed and designed for Google Colab compatibility; actual Colab execution has not been verified. 本機驗證與環境版本見 [驗證報告](reports/lab04-validation-report.md)。

顯式的貢獻張量使用 $n_qn_kd_v$ 個元素，供教材逐項檢查。核心使用 float64 並檢查有限輸入、分數與輸出。數值溢位會回報錯誤。合成數字僅用於驗算運算。
