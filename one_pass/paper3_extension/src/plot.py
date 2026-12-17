"""Build the width and implementation controls from the archived audit tables."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np, pandas as pd

base = Path(__file__).resolve().parents[1]
plt.rcParams.update(
    {"font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42}
)
navy = "#203C55"
green = "#007B71"
rust = "#AB4926"
mid = "#65718A"
grey = "#E0E5EA"
fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.75))
fig.subplots_adjust(left=0.077, right=0.99, bottom=0.21, top=0.83, wspace=0.34)
for ax in (a, b):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#96A3AC")
    ax.grid(axis="y", color=grey, lw=0.65)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=4)
data = pd.read_csv(base / "rank/results/paired_summary.csv")
ori = (
    pd.read_csv(base / "oracle/results/summary.csv")
    .groupby("width")
    .sum(numeric_only=True)
)
x = np.arange(3)
ref = data[data.estimator == "rank_128k"].proportion.values * 100
direct = data[data.estimator == "optimized42"].proportion.values * 100
prev = 100 * ori.bank.values / ori.n.values
maxi = 100 * (1 - ori.blocked.values / ori.n.values)
for y, color, marker, style, label in [
    (ref, green, "o", "-", "Basis"),
    (direct, navy, "s", "-", "Direct 42"),
    (maxi, rust, "^", "--", "Ceiling"),
    (prev, mid, "o", ":", "Fixed 14"),
]:
    a.plot(x, y, color=color, marker=marker, linestyle=style, lw=1.55, ms=4)
    a.text(
        2.12,
        y[-1] + (1.45 if label == "Ceiling" else -1.1 if label == "Fixed 14" else 0),
        label,
        ha="left",
        va="center",
        color=color,
        fontsize=8,
    )
a.set(
    xticks=x,
    xticklabels=[16, 32, 64],
    xlabel="Hidden width",
    ylim=(58, 100),
    xlim=(-0.1, 2.95),
    yticks=[60, 70, 80, 90, 100],
)
a.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
a.set_title(
    "(a)  Certified decisions",
    loc="left",
    color=navy,
    weight="bold",
    pad=10,
    fontsize=9.5,
)
s = (
    pd.read_csv(base / "one/audit.csv")
    .groupby(["method", "batch_size"])
    .mean(numeric_only=True)
)
v = pd.read_csv(base / "bsgs/audit.csv").groupby("method").mean(numeric_only=True)
x = np.arange(4)
for kind, color, delta, label in [
    ("full", navy, -0.175, "478 direct"),
    ("rank", green, 0.175, "80 basis"),
]:
    b.bar(x + delta, s.loc[kind].mean_batch_s, width=0.32, color=color, label=label)
b.scatter(
    [2.825, 3.175],
    [v.loc["full"].mean_batch_s, v.loc["rank"].mean_batch_s],
    marker="D",
    s=20,
    edgecolor="white",
    linewidth=0.6,
    color=rust,
    zorder=3,
    label="Diagonal",
)
b.set(
    xticks=x,
    xticklabels=[2, 4, 8, 16],
    xlabel="Inputs per batch",
    ylim=(0, 3.25),
    yticks=[0, 1, 2, 3],
)
b.set_title(
    "(b)  Seconds per batch",
    loc="left",
    color=navy,
    weight="bold",
    pad=10,
    fontsize=9.5,
)
b.legend(
    loc="upper left",
    frameon=False,
    ncol=1,
    fontsize=7.7,
    handlelength=1.3,
    borderaxespad=0.1,
)
for ext in ("pdf", "png"):
    fig.savefig(base / ("evidence." + ext), dpi=190)
