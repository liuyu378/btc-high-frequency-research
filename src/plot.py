"""Figure 1. Equal-count forecast tails versus realized execution."""

import matplotlib as mpl
import pandas as pd

mpl.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.font_manager import get_font_names

fonts = get_font_names()
for family in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC", "SimHei", "WenQuanYi Zen Hei"):
    if family in fonts:
        mpl.rcParams["font.family"] = [family, "DejaVu Sans"]
        break
else:
    # Keep text selectable so the viewer can supply a Chinese font.
    mpl.rcParams["font.sans-serif"] = ["DejaVu Sans", "Noto Sans CJK SC", "Microsoft YaHei", "PingFang SC"]


mpl.rcParams.update(
    {"font.size": 10, "svg.hashsalt": "btc-202509", "svg.fonttype": "path" if mpl.rcParams["font.family"][0] in fonts else "none"}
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
        label=["M1  仅永续", "M2  永续与现货"][m - 1],
    )
    for ax, col in zip(axes[1:], ["mark500", "net_bp"]):
        z = r[r.model == m].sort_values("feed", ascending=False)[col]
        bars = ax.bar(
            [j + (m - 1.5) * 0.36 for j in range(2)], z, width=0.33, color=color
        )
        ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
        ax.set_xticks([0, 1], ["10 ms", "接收记录"])
        ax.margins(y=0.25)
axes[0].set_xticks(range(4), ["全部", "1%", "0.1%", "0.01%"])
axes[0].legend(frameon=False, fontsize=9, loc="upper left")
for ax, title, sub in zip(
    axes,
    ["A    沿预测方向的平均收益", "B    开仓后 500 毫秒 Markout", "C    每笔往返净收益"],
    [
        "每日入选比例 · 行情延迟 10 毫秒",
        "行情接收方式",
        "行情接收方式 · 单边费率 0.5 bp",
    ],
):
    ax.set_title(title + "  (bp)", loc="left", weight="bold", fontsize=12, pad=14)
    ax.set_xlabel(sub, labelpad=12, fontsize=9)
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/forecast-to-execution.svg", metadata={"Date": None})
