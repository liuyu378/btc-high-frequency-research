"""Recompute tables from daily signal statistics and simulated round trips."""

from pathlib import Path

import numpy as np
import pandas as pd

R = Path("results")
R.mkdir(exist_ok=True)
days = [f"2025-09-{k:02}" for k in range(1, 31)]
p = pd.read_csv("data/daily_forecast.csv").sort_values("day", kind="stable")
a = pd.read_csv("data/trades.csv")
assert len(p) == 480 and len(a) == 1311
assert not p.duplicated(["day", "feed", "model", "top"]).any()
np.testing.assert_allclose(a.net, a.gross - 0.5 * a.volume / 10000, atol=1e-7)
np.testing.assert_allclose(
    a.holding_mid - a.spread_bp - a.sweep_bp - a.fee_bp, a.net_bp, atol=1e-7
)
rows = []
rng = np.random.default_rng(202509)
idx = ((rng.integers(30, size=(10000, 10, 1)) + np.arange(3)) % 30).reshape(-1, 30)


def paired(v):
    v = np.asarray(v)
    assert v.shape == (30,)
    return [v.mean(), sum(v > 0), *np.quantile(v[idx].mean(1), [0.025, 0.975])]


ci = []
for (f, k, m), g in p.groupby(["feed", "top", "model"]):
    b = g.sum(numeric_only=True)
    n = b.n
    ic = (b.xy - b.sum_x * b.sum_y / n) / np.sqrt(
        (b.xx - b.sum_x**2 / n) * (b.yy - b.sum_y**2 / n)
    )
    rows.append(
        [
            f,
            k,
            m,
            n,
            g.ic.mean(),
            ic,
            b.hits / b.moves,
            b.moves / n,
            *[
                np.average(g[c], weights=g[w])
                for c, w in [
                    ("pred_abs", "n"),
                    ("mean", "n"),
                    ("mid_mean", "mid_n"),
                    ("early", "split_n"),
                    ("late", "split_n"),
                ]
            ],
        ]
    )
    if m == 2:
        base = p[(p.feed == f) & (p.top == k) & (p.model == 1)]
        for c in ["ic", "mean", "late"]:
            ci.append(
                [f, k, c, *paired(g.set_index("day")[c] - base.set_index("day")[c])]
            )
t = pd.DataFrame(
    rows,
    columns="feed top model count dailyIC pooledIC hit move pred realized mid early late".split(),
)
t.to_csv(R / "forecast.csv", index=False)
print(t.round(5).to_string(index=False))
res = []
for (f, m), g in a.groupby(["feed_ms", "model"]):
    r = dict(
        feed=f,
        model=m,
        N=len(g),
        net=g.net.sum(),
        gross=g.gross.sum(),
        be=g.gross.sum() / g.volume.sum() * 1e4,
        win=(g.net > 0).mean(),
        hold_med=g.hold_ms.median(),
        adverse=(g.mark500.dropna() < 0).mean(),
        nmark=g.mark500.count(),
        sweeps=(g.slip > 0).sum(),
        median_bp=g.net_bp.median(),
    )
    r.update(g.loc[:, "hold_ms":].drop(columns="net").mean().to_dict())
    res.append(r)
    if m == 2:
        z = (
            a[a.feed_ms == f]
            .groupby(["day", "model"])
            .net.sum()
            .unstack(fill_value=0)
            .reindex(days, fill_value=0)
        )
        z.to_csv(R / f"daily_net_{f}.csv")
        ci.append([f, 0, "net_usdt_day", *paired(z[2] - z[1])])
        print(
            f,
            "top3 days",
            z[2].nlargest(3).to_dict(),
            "ex top3",
            z[2].sum() - z[2].nlargest(3).sum(),
            "ex pre",
            z[2].drop([days[0], days[14]]).sum(),
        )
c = pd.DataFrame(ci, columns="feed top metric daily_delta wins lo hi".split())
c.to_csv(R / "paired.csv", index=False)
print(c.round(5).to_string(index=False))
r = pd.DataFrame(res)
r.to_csv(R / "execution.csv", index=False)
print(r.T.round(5).to_string())
np.testing.assert_allclose(r.net, [-148.67, -76.29, -163.30, 295.52], atol=0.005)

grid = pd.read_csv("data/grid.csv")
out = []
for fee, g in grid.groupby("fee_bp"):
    z = g.pivot(index=["feed_ms", "order_ms"], columns="model", values="net")
    assert len(z) == 40 and z.notna().all().all()
    out.append([fee, len(z), int((z[2] > z[1]).sum()), int((z[2] > 0).sum())])
pd.DataFrame(
    out, columns=["fee_bp", "conditions", "M2_beats_M1", "M2_positive"]
).to_csv(R / "sensitivity.csv", index=False)
