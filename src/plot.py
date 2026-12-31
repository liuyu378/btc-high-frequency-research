"""Figure 1. Equal-count forecast tails versus realized execution."""

import matplotlib as mpl
import pandas as pd

mpl.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt

mpl.rcParams.update(
    {"font.size": 10, "svg.hashsalt": "btc-202509", "svg.fonttype": "path"}
)
f = pd.read_csv("results/forecast.csv")
r = pd.read_csv("results/execution.csv")
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
fig.subplots_adjust(left=0.065, right=0.99, bottom=0.21, top=0.77, wspace=0.32)
for ax in axes:
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.grid(axis="y", color="#e2e9ef")
    ax.set_axisbelow(True)
    ax.axhline(0, color="#718399", lw=0.8)
for m, color in [(1, "#365781"), (2, "#008677")]:
    y = f[(f.feed == 10) & (f.model == m)].sort_values("top", ascending=False)
    axes[0].plot(
        range(4),
        y.realized,
        "o-",
        lw=2.5,
        color=color,
        label=["Perpetual", "Perpetual + spot"][m - 1],
    )
    for ax, col in zip(axes[1:], ["mark500", "net_bp"]):
        z = r[r.model == m].sort_values("feed", ascending=False)[col]
        bars = ax.bar(
            [j + (m - 1.5) * 0.36 for j in range(2)], z, width=0.33, color=color
        )
        ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
        ax.set_xticks([0, 1], ["10 ms", "Recorded"])
        ax.margins(y=0.25)
axes[0].set_xticks(range(4), ["All", "1%", "0.1%", "0.01%"])
axes[0].legend(frameon=False, fontsize=9, loc="upper left")
for ax, title, sub in zip(
    axes,
    ["A    Signed return", "B    Entry markout", "C    Net round trip"],
    [
        "Daily top fraction · 10 ms feed",
        "Feed latency · 500 ms after fill",
        "Feed latency · 0.5 bp per side",
    ],
):
    ax.set_title(title + "  (bp)", loc="left", weight="bold", fontsize=12, pad=14)
    ax.set_xlabel(sub, labelpad=12, fontsize=9)
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/forecast-to-execution.svg", metadata={"Date": None})
