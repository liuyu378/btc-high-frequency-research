"""Frozen M1/M2: matched forecast grid and executable strategy, September 2025 UTC."""

from replay import C, O, R, json, month, np, pd, periods, pl

H = [100, 500, 1000, 5000]


def analyze(d):
    file = R / (d + ".npz")
    pred = np.load(file)
    b = pl.read_parquet(C / f"{d}_futures_book.parquet")
    x, _, bid, ask, *_ = [s.to_numpy() for s in b.get_columns()]
    mid = (bid.astype(float) + ask) / 20
    half = (ask - bid) / 20
    tr = pl.read_parquet(C / f"{d}_futures_tr.parquet", columns=["x", "p"])
    fx = tr["x"].to_numpy()
    fp = tr["p"].to_numpy() / 100
    assert np.all(np.diff(fx) >= 0) and np.all(np.diff(x) >= 0)
    gaps = periods(json.loads((O / f"{d}.json").read_text()))

    def ok(t, h):
        v = np.ones(t.size, bool)
        for lo, hi in gaps:
            v &= (t > hi) | (t + h < lo)
        return v

    def quote(t):
        j = x.searchsorted(t, "right") - 1
        return np.where((j >= 0) & (t - x[j] < 250000), mid[j], np.nan)

    def last(t):
        j = fx.searchsorted(t, "right") - 1
        return np.where((j >= 0) & (t - fx[j] < 5000000), fp[j], np.nan)

    t = np.arange(18100, 854900) * 100000
    y = np.log(last(t + 500000) / last(t)) * 10000
    m0 = quote(t)
    z = np.log(quote(t + 500000) / m0) * 10000
    early = np.log(quote(t + 100000) / m0) * 10000
    early[~np.isfinite(z)] = np.nan
    mask = ok(t, 500000) & np.isfinite(y)
    results = []
    for f in (10, 0):
        p1, p2 = [pred[f"p{f}_{m}"] for m in (1, 2)]
        keep = mask & np.isfinite(p1) & np.isfinite(p2)
        yy, zz, ee = y[keep], z[keep], early[keep]
        for m, p in enumerate((p1, p2), 1):
            a = p[keep].astype(float)
            s = np.sign(a)
            xx = np.abs(a)
            for k in [100, 1, 0.1, 0.01]:
                n = max(1, round(k * len(a) / 100))
                # Equal daily counts, ties broken in timestamp order.
                if k == 100:
                    ix = slice(None)
                else:
                    cut = np.partition(xx, -n)[-n]
                    ii = np.flatnonzero(xx > cut)
                    ix = np.r_[ii, np.flatnonzero(xx == cut)[: n - len(ii)]]
                u, v, w = a[ix], yy[ix], zz[ix]
                move = (v != 0) & (u != 0)
                q = np.sign(u) * v
                results.append(
                    dict(
                        day=d,
                        feed=f,
                        model=m,
                        top=k,
                        n=n,
                        ic=np.corrcoef(u, v)[0, 1],
                        hits=(q > 0).sum(),
                        moves=move.sum(),
                        correct=(q > 0).sum() / max(1, move.sum()),
                        mean=q.mean(),
                        mid_mean=np.nanmean(np.sign(u) * w),
                        mid_n=np.isfinite(w).sum(),
                        early=np.nanmean(np.sign(u) * ee[ix]),
                        late=np.nanmean(np.sign(u) * (w - ee[ix])),
                        split_n=np.isfinite(ee[ix]).sum(),
                        pred_abs=np.abs(u).mean(),
                        sum_x=u.sum(),
                        sum_y=v.sum(),
                        xx=(u * u).sum(),
                        yy=(v * v).sum(),
                        xy=(u * v).sum(),
                    )
                )
    df = pd.read_csv(R / (d + ".csv"))
    a = df[df.clean].copy()
    s = a.side.to_numpy()
    t = (a.i.to_numpy() + 18100) * 100000
    t1 = t + 100000
    t2 = (a.j.to_numpy() + 18100) * 100000 + 100000
    j1 = x.searchsorted(t1, "right") - 1
    j2 = x.searchsorted(t2, "right") - 1
    price = a.entry.to_numpy() * 1000 / a.lots.to_numpy()
    scale = 1e4 / price
    a["hold_ms"] = (t2 - t1) / 1000
    a["signed500"] = s * np.log(last(t + 500000) / last(t)) * 1e4
    a["mid500"] = s * (quote(t + 500000) - quote(t)) * scale
    a["latency"] = s * (mid[j1] - quote(t)) * scale
    a["spread_bp"] = (half[j1] + half[j2]) * scale
    a["sweep_bp"] = a.slip / a.entry * 1e4
    a["entry_cost"] = s * (price - mid[j1]) * scale
    a["holding_mid"] = s * (mid[j2] - mid[j1]) * scale
    a["fee_bp"] = a.volume / a.entry * 0.5
    a["gross_bp"] = 1e4 * a.gross / a.entry
    a["net"] = a.gross - a.volume * 0.00005
    a["net_bp"] = a.net / a.entry * 1e4
    np.testing.assert_allclose(
        a.holding_mid - a.spread_bp - a.sweep_bp - a.fee_bp, a.net_bp, atol=1e-7
    )
    for h in H:
        future = np.where(ok(t1, h * 1000), quote(t1 + h * 1000), np.nan)
        a[f"mark{h}"] = s * (future - price) * scale
        a[f"drift{h}"] = s * (future - mid[j1]) * scale
    a.to_csv(R / (d + "_exec.csv"), index=False)
    pd.DataFrame(results).to_csv(R / (d + "_forecast.csv"), index=False)
    pred.close()


if __name__ == "__main__":
    import sys

    for d in sys.argv[1:] or month:
        assert d in month
        analyze(d)
        for name, ref in [("forecast", "daily_forecast"), ("exec", "trades")]:
            actual = pd.read_csv(R / f"{d}_{name}.csv")
            expected = pd.read_csv(f"data/{ref}.csv")
            pd.testing.assert_frame_equal(
                actual.reset_index(drop=True),
                expected[expected.day == d].reset_index(drop=True),
                check_dtype=False,
                rtol=1e-6,
                atol=1e-7,
            )
        print(d, "replay verified")
