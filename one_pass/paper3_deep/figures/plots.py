"""Generate the validation budget plot and encrypted-throughput tradeoff with the supplied tables."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[2] / "paper3_pilot"
r = root / "results"
required = [
    r / p
    for p in (
        "sparse/soft.csv",
        "sparse/counts.csv",
        "he/reduced/audit.csv",
        "he/packed/audit.csv",
        "he/factored/audit.csv",
    )
]
if not all(p.is_file() for p in required):
    raise SystemExit(
        "Generate the five aggregate pilot CSVs listed in paper3_deep/README.txt before rendering these figures."
    )
plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.family": "Lato",
        "font.size": 10,
        "svg.fonttype": "none",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#cad6db",
        "axes.labelcolor": "#40556b",
        "text.color": "#17334d",
        "xtick.color": "#40556b",
        "ytick.color": "#40556b",
    }
)


def save(fig, name):
    for ext in ("pdf",):
        fig.savefig(
            Path(__file__).parent / (name + "." + ext),
            bbox_inches="tight",
            pad_inches=0.06,
        )
    plt.close(fig)


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dde7ec", lw=0.8)
    ax.tick_params(length=0, pad=5)


a = pd.read_csv(r / "sparse" / "soft.csv")
b = pd.read_csv(r / "sparse" / "counts.csv")
z = a.merge(b, on=["dataset", "seed", "kib"])
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.55))
for ax, ds, name, lim in zip(
    axes, ["optdigits", "pendigits"], ["OptDigits", "PenDigits"], [(92.5, 99), (74, 97)]
):
    d = z[z.dataset == ds].groupby("kib").sum()
    for k, c, l, mark in [
        ("accepted", "#007c78", "Soft greedy", "o"),
        ("matched_hard", "#204c87", "Hard greedy", "s"),
        ("ordered", "#d08429", "Fixed order", "^"),
        ("random_mean", "#798894", "Random (20)", "x"),
    ]:
        ax.plot(
            np.arange(len(d)),
            d[k] / d.val_x * 100,
            marker=mark,
            ms=4,
            lw=1.8,
            label=l,
            color=c,
        )
    ax.set_title(name, loc="left", weight="bold", fontsize=12)
    ax.set_ylim(*lim)
    ax.set_xticks(range(len(d)), labels=list(d.index))
    ax.set_xlabel("Decoder budget (KiB)")
    style(ax)
axes[0].set_ylabel("Certified coverage (%)")
fig.legend(
    *axes[0].get_legend_handles_labels(),
    ncol=4,
    fontsize=9,
    columnspacing=1.25,
    handlelength=1.6,
    frameon=False,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.16),
)
fig.subplots_adjust(wspace=0.24)
save(fig, "budget")
fig, ax = plt.subplots(figsize=(8.6, 2.8))
for mode, method, label, offset, color in [
    ("reduced", "fast", "Legacy degree 2", (9, 0), "#6b7f92"),
    ("reduced", "precise", "Legacy degree 6", (-115, 1), "#6b7f92"),
    ("reduced", "gap20", "20 / one rule", (10, -3), "#d08429"),
    ("reduced", "bank", "20 / bank", (11, 1), "#007c78"),
    ("packed", "env8", "720 direct", (-90, 0), "#204c87"),
    ("factored", "split", "Split*", (4, -17), "#a4473b"),
]:
    src = pd.read_csv(r / "he" / mode / "audit.csv")
    g = src[src.method == method]
    x = g.mean_batch_s.mean() * 1000
    y = g.accepted.sum() * 100 / g.n.sum()
    ax.scatter(x, y, s=53, color=color, zorder=5)
    ax.annotate(
        label,
        (x, y),
        xytext=offset,
        textcoords="offset points",
        va="center",
        color=color,
        fontsize=10,
        weight="bold",
    )
ax.set_xlabel("Measured warm batch time (ms, 16 inputs)")
ax.set_ylabel("Certified coverage (%)")
ax.set_xlim(75, 580)
ax.set_ylim(-5, 108)
ax.set_xticks([100, 200, 300, 400, 500])
style(ax)
save(fig, "frontier")
