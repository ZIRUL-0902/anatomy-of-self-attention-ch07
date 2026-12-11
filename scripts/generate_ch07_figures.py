"""Render the four Chapter 07 figures from the notebook's numerical cells."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import nbformat
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/lab04-single-head-attention-from-scratch.ipynb"
OUTPUT_DIR = ROOT / "assets/figures/ch07"

INK = "#0F172A"
NEUTRAL = "#64748B"
GRID = "#E2E8F0"
QUERY = ("#2563EB", "#DBEAFE")
KEY = ("#D97706", "#FEF3C7")
VALUE = ("#059669", "#D1FAE5")
ATTENTION = ("#7C3AED", "#EDE9FE")
INPUT = (NEUTRAL, GRID)


def load_lab_cells(*tags):
    """Execute tagged definitions from this project's trusted local notebook."""
    nb = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(nb)
    selected = set(tags)
    found = set()
    namespace = {}
    for cell in nb.cells:
        match = selected.intersection(cell.metadata.get("tags", []))
        if cell.cell_type == "code" and match:
            exec(compile(cell.source, f"{NOTEBOOK.name}:{cell.id}", "exec"), namespace)
            found.update(match)
    if found != selected:
        raise ValueError(f"Missing tagged cells: {selected - found}")
    return namespace


def figure_data():
    lab = load_lab_cells("lab-core")
    example = lab["canonical_case"]()
    trace = lab["self_attention_forward"](*lab["forward_inputs"](example), include_contributions=True)
    return dict(tokens=lab["TOKENS"], **example, **trace)


def style():
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    plt.rcParams.update({
        "font.family": "Inter" if "Inter" in fonts else "DejaVu Sans",
        "figure.facecolor": "white", "savefig.facecolor": "white", "text.color": INK,
    })


def canvas(title, subtitle):
    fig, ax = plt.subplots(figsize=(16, 9), dpi=300, facecolor="white")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set(xlim=(0, 16), ylim=(0, 9))
    ax.set_axis_off()
    ax.text(.8, 8.31, title, fontsize=31, weight="bold", va="top")
    ax.text(.82, 7.66, subtitle, fontsize=15.5, color=NEUTRAL, va="top")
    ax.plot([.82, 15.2], [7.18, 7.18], color=GRID, lw=1.3)
    return fig, ax


def decimal(value, digits):
    rounded = round(float(value), digits)
    if rounded == 0:
        rounded = 0.
    return f"{rounded:.{digits}f}".replace("-", "−")


def matrix(ax, array, x, top, *, cell=(.74, .42), scheme=INPUT, digits=1,
           highlight=(), row_labels=(), col_labels=(), fontsize=14):
    w, h = cell
    color, fill = scheme
    for i, j in np.ndindex(array.shape):
        active = (i, j) in highlight
        box = Rectangle((x + j*w, top - (i+1)*h), w, h,
                        facecolor=fill if active else "#F8FAFC",
                        edgecolor=color if active else "white",
                        linewidth=1.25 if active else 1.)
        ax.add_patch(box)
        ax.text(x + (j+.5)*w, top - (i+.5)*h, decimal(array[i,j], digits), ha="center",
                va="center", color=INK, fontsize=fontsize, weight="bold" if active else "normal")
    ax.add_patch(Rectangle((x, top-array.shape[0]*h), array.shape[1]*w, array.shape[0]*h,
                           facecolor="none", edgecolor=GRID, linewidth=.9))
    for i, label in enumerate(row_labels):
        ax.text(x-.11, top-(i+.5)*h, label, ha="right", va="center", fontsize=11, color=NEUTRAL)
    for j, label in enumerate(col_labels):
        ax.text(x+(j+.5)*w, top+.11, label, ha="center", va="bottom", fontsize=11, color=NEUTRAL)


def matrix_label(ax, x, y, symbol, array, scheme=INPUT, *, size=17):
    ax.text(x, y, f"{symbol}   {array.shape}", fontsize=size, weight="bold",
            color=scheme[0], va="center")


def arrow(ax, start, end, *, color=NEUTRAL):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=16,
                                 color=color, lw=1.45, shrinkA=0, shrinkB=0))


def horizontal_note(ax, text):
    ax.text(.82, .50, text, color=NEUTRAL, fontsize=13, va="center")


def multiplication_text(left, right, digits_left, digits_right):
    return " + ".join(f"({decimal(x, digits_left)} × {decimal(y, digits_right)})"
                      for x, y in zip(left, right))


def qkv_projection(data):
    fig, ax = canvas("Computing Query, Key, and Value",
                     "The same sequence matrix is projected independently through three feature transformations.")
    X = data["X"]
    matrix_label(ax, 1.64, 5.93, "$X$", X)
    matrix(ax, X, 1.64, 5.42, cell=(.76,.58), col_labels=[f"$x_{i+1}$" for i in range(X.shape[1])],
           row_labels=data["tokens"], scheme=QUERY, highlight={(1,j) for j in range(X.shape[1])})
    ax.text(1.64, 3.33, "One row per token", color=NEUTRAL, fontsize=13)
    ax.plot([4.83, 5.65, 5.65], [4.55, 4.55, 6.08], color=NEUTRAL, lw=1.45)
    ax.plot([5.65, 5.65], [4.55, 2.72], color=NEUTRAL, lw=1.45)
    for idx, (name, scheme, role, top) in enumerate(zip(
        "QKV", (QUERY, KEY, VALUE), ("Query", "Key", "Value"),
        (6.39, 4.71, 3.03),
    )):
        W, output = data[f"W_{name}"], data[name]
        ax.text(6.48, top+.20, role, color=scheme[0], fontsize=14, weight="bold")
        arrow(ax, (5.65, top-.31), (6.35, top-.31), color=scheme[0])
        ax.text(7.44, top-.49, r"$X\,\times$", ha="right", va="center", fontsize=19)
        matrix_label(ax, 7.58, top+.05, f"$W_{name}$", W, scheme, size=14)
        matrix(ax, W, 7.58, top-.16, cell=(.63,.285), scheme=scheme, digits=0, fontsize=12.5,
               highlight={(r,0) for r in range(W.shape[0])} if idx == 0 else ())
        arrow(ax, (9.80, top-.58), (10.64, top-.58), color=scheme[0])
        matrix_label(ax, 11.75, top+.05, "$" + name + "$", output, scheme, size=14)
        matrix(ax, output, 11.75, top-.16, cell=(.79,.36), scheme=scheme, row_labels=data["tokens"],
               highlight={(1,0)} if idx == 0 else ())
    ax.add_patch(Rectangle((.82,.79), 14.37,.77, facecolor=QUERY[1], edgecolor="none"))
    terms = multiplication_text(X[1], data["W_Q"][:,0], 1, 0)
    ax.text(1.08, 1.18, f"$q_{{21}}$ = {terms} = {decimal(data['Q'][1,0],1)}",
            color=INK, fontsize=18, va="center")
    horizontal_note(ax, "The highlighted input row and projection column meet in one output feature.")
    return fig


def score_matrix(data):
    fig, ax = canvas("From Query-Key Dot Products to the Score Matrix",
                     "Each score is one Query-Key dot product.")
    Q, K_T, S = (data[name] for name in ("Q","K_T","S"))
    tokens = data["tokens"]
    matrix_label(ax, 1.68, 6.45, "$Q$", Q, QUERY)
    matrix_label(ax, 5.48, 6.45, r"$K^\top$", K_T, KEY)
    matrix_label(ax, 11.22, 6.45, "$S$", S, ATTENTION)
    y = 5.78
    matrix(ax, Q, 1.68, y, cell=(.91,.58), col_labels=["$q_1$", "$q_2$"], row_labels=tokens,
           scheme=QUERY, highlight={(2,j) for j in range(Q.shape[1])})
    ax.text(4.40, 5.21, "×", fontsize=26, color=NEUTRAL, ha="center", va="center")
    matrix(ax, K_T, 5.48, y, cell=(1.01,.58), col_labels=tokens,
           row_labels=["$k_1$","$k_2$"], scheme=KEY,
           highlight={(r,0) for r in range(K_T.shape[0])})
    ax.text(9.48, 5.21, "=", fontsize=26, color=NEUTRAL, ha="center", va="center")
    matrix(ax, S, 11.22, y, cell=(1.06,.58), col_labels=tokens, row_labels=tokens,
           scheme=ATTENTION, digits=2, highlight={(2,0)})
    ax.text(2.59, 3.75, "Query features", ha="center", color=QUERY[0], fontsize=13.5)
    ax.text(7.0, 4.27, "Columns: Key positions", ha="center", color=KEY[0], fontsize=13.5)
    ax.text(12.82, 3.75, "Columns: Key / Source Position", ha="center", color=ATTENTION[0], fontsize=13.5)
    ax.text(10.12, 4.9, "Rows: Query Position", rotation=90, color=ATTENTION[0], fontsize=13,
            ha="center", va="center")
    ax.add_patch(Rectangle((.82,1.48), 14.37, 1.32, facecolor=ATTENTION[1], edgecolor="none"))
    terms = multiplication_text(Q[2], K_T[:,0], 1, 1)
    ax.text(1.12, 2.34, "Highlighted pair    Query: moves    ·    Key: the",
            fontsize=14, weight="bold", color=ATTENTION[0], va="center")
    ax.text(1.12, 1.84, f"$s_{{31}}$ = {terms} = {decimal(S[2,0],2)}",
            fontsize=20, va="center")
    horizontal_note(ax, "The shared feature axis is reduced. Query and source positions remain in S.")
    return fig


def row_softmax(data):
    fig, ax = canvas("Every Step of Stable Row-wise Softmax",
                     "Follow the robot Query through six stages. Each Query uses its own maximum and denominator.")
    positions = {
        "L": (1.13, 6.0, 1, "Scaled logits"),
        "m": (6.17, 6.0, 2, "Row maximums"),
        "U": (11.09,6.0,3,"Shifted logits"),
        "R": (11.09, 2.90, 4, "Exponentials"),
        "D": (6.17, 2.90, 5, "Row denominators"),
        "A": (1.13, 2.90, 6, "Attention weights"),
    }
    for name, (x, top, stage, label) in positions.items():
        values = data[name]
        ax.text(x, top+.43, f"{stage}. {label}  " + "$" + name + "$",
                fontsize=16.8, weight="bold", color=INK)
        matrix(ax, values, x, top, cell=((1.09 if values.shape[1]==1 else 1.04), .47),
               scheme=ATTENTION, digits=6, fontsize=11.7,
               highlight={(1,j) for j in range(values.shape[1])})
    for start,end,label in (
        ((4.43,5.21),(5.65,5.21),r"$m_i=\max_j L_{ij}$"),
        ((7.75,5.21),(10.43,5.21),r"$U_{ij}=L_{ij}-m_i$"),
        ((10.65,2.12),(7.90,2.12),r"$D_i=\sum_j R_{ij}$"),
        ((5.77,2.12),(4.43,2.12),r"$A_{ij}=R_{ij}/D_i$"),
    ):
        arrow(ax, start, end, color=ATTENTION[0])
        ax.text((start[0]+end[0])/2, start[1]+.27, label, ha="center", fontsize=13, color=ATTENTION[0])
    arrow(ax, (12.55,4.39), (12.55,3.60), color=ATTENTION[0])
    ax.text(12.83, 3.96, r"$R_{ij}=\exp(U_{ij})$", va="center", fontsize=13, color=ATTENTION[0])
    row_sums = data["A"].sum(axis=1)
    labels = "    |    ".join(f"{token}: {value:.6f}" for token,value in zip(data["tokens"], row_sums))
    ax.add_patch(Rectangle((.82,.75), 14.37,.48, facecolor=ATTENTION[1], edgecolor="none"))
    ax.text(1.10, .99, "Row sums   " + labels, fontsize=13.5, weight="bold", va="center")
    horizontal_note(ax, "Row sums use full precision. Six-decimal display values may sum to slightly different totals.")
    return fig


def contribution_matrix(data):
    fig, ax = canvas("From Attention Weights to Output Representations",
                     "For each Query, scale every source Value by its weight, then sum along the source axis.")
    A, V, C, Z = (data[name] for name in ("A", "V", "C", "Z"))
    tokens = data["tokens"]
    matrix_label(ax, 1.55, 6.46, "$A$", A, ATTENTION)
    matrix(ax, A, 1.55, 5.93, cell=(1.02,.39), col_labels=tokens, row_labels=tokens,
           scheme=ATTENTION, digits=5, highlight={(1,j) for j in range(A.shape[1])})
    matrix_label(ax, 5.77, 6.46, "$V$", V, VALUE)
    matrix(ax, V, 5.77, 5.93, cell=(.88,.39), col_labels=["$v_1$", "$v_2$", "$v_3$"], row_labels=tokens,
           scheme=VALUE, highlight={(1,j) for j in range(V.shape[1])})
    ax.text(9.23, 6.45, r"Contribution tensor  $\mathcal{C}$"+f"   {C.shape}",
            fontsize=17, weight="bold", color=VALUE[0])
    ax.text(9.23, 5.89, "Axes: Query Position  ·  Source Position  ·  Value Feature",
            fontsize=12.4, color=NEUTRAL)
    ax.text(9.23, 5.33, r"$\mathcal{C}_{ijr}=A_{ij}V_{jr},\quad z_i=\sum_j\alpha_{ij}v_j$",
            fontsize=17, color=INK)

    ax.plot([.82,15.2], [4.45,4.45], color=GRID, lw=1.25)
    starts = (2.45, 5.59, 8.73)
    for j, (x, name) in enumerate(zip(starts, tokens), start=1):
        ax.text(x, 3.94, f"Source {j} · {name}", fontsize=13.4, color=VALUE[0], weight="bold")
        ax.text(x, 3.56, rf"$\alpha_{{i{j}}}v_{{{j}}}$", fontsize=13, color=ATTENTION[0])
    ax.text(.82, 3.94, "Query group", fontsize=13, color=QUERY[0], weight="bold")
    ax.text(12.56, 3.94, f"Output $Z$   {Z.shape}", fontsize=15.5, color=VALUE[0], weight="bold")
    ax.text(12.56, 3.56, r"$\sum_j\mathcal{C}_{ij:}$", fontsize=14, color=NEUTRAL)
    top, h = 3.27, .59
    for i, label in enumerate(tokens):
        y = top - (i+.5)*h
        ax.add_patch(Rectangle((.82, top-(i+1)*h+.017), 10.84, h-.034,
                               facecolor="#ECFDF5" if i==1 else "#F8FAFC", edgecolor="none"))
        ax.text(.98, y, f"{i+1} · {label}", fontsize=13.5, color=QUERY[0], va="center")
        for j, x in enumerate(starts):
            vector = "[" + ", ".join(decimal(value,5) for value in C[i,j]) + "]"
            ax.text(x, y, vector, fontsize=12.6, va="center")
        arrow(ax, (11.77,y), (12.39,y), color=VALUE[0])
    matrix(ax, Z, 12.56, top, cell=(.88,h), scheme=VALUE, digits=5, fontsize=11.5,
           highlight={(i,j) for i,j in np.ndindex(Z.shape)})
    horizontal_note(ax, "Aggregation removes the source-position axis. Query positions and Value features remain.")
    return fig


FIGURES = {
    "ch07-01-qkv-projection-walkthrough.png": qkv_projection,
    "ch07-02-query-key-score-matrix.png": score_matrix,
    "ch07-03-row-wise-softmax-walkthrough.png": row_softmax,
    "ch07-04-weighted-value-output-matrix.png": contribution_matrix,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    style()
    data = figure_data()
    for file_name, draw in FIGURES.items():
        fig = draw(data)
        target = args.output_dir / file_name
        fig.savefig(target, dpi=300)
        plt.close(fig)
        print(target)


if __name__ == "__main__":
    main()
