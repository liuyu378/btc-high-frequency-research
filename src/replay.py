"""Feed clocks, independent threshold crossings and aggressive execution."""

import json
import sys
import time
from pathlib import Path

import lightgbm as lg
import numpy as np
import pandas as pd
import polars as pl

from book import END, MAXLOT, MINLOT, C, M, O, begin, month, zstd
from features import events, features

E = Path("models")
ORDERS = [10, 50, 100, 200]


def source(d):
    book = pl.read_parquet(C / f"{d}_futures_book.parquet")
    x, l, bid, ask, u, v, depth = [a.to_numpy() for a in book.get_columns()]
    bid = bid.astype(float)
    ask = ask.astype(float)
    u = u / 1e3
    v = v / 1e3
    ofi = (
        (bid >= np.roll(bid, 1)) * u
        - (bid <= np.roll(bid, 1)) * np.roll(u, 1)
        - (ask <= np.roll(ask, 1)) * v
        + (ask >= np.roll(ask, 1)) * np.roll(v, 1)
    )
    ofi[0] = 0
    b = np.column_stack(
        [
            l + begin(d),
            x + begin(d),
            bid + ask,
            (u - v) / (u + v),
            np.cumsum(ofi),
            ask - bid,
        ]
    )
    tr = []
    for m in M:
        f = pl.read_parquet(C / f"{d}_{m}_tr.parquet", columns=["x", "l", "p", "v"])
        tr.append(
            (
                f["x"].to_numpy(),
                f["l"].to_numpy(),
                f["p"].to_numpy() / 100,
                f["v"].to_numpy() / 1e8,
            )
        )
    return b, x, l, depth, tr


def clock(x, l, a):
    return x + a * 1000 if a else np.maximum.accumulate(np.maximum(x + 10000, l))


def signal(d, data, delay, models, *, scores=None):
    b, x, l, depth, [(fx, fl, fp, fq), (sx, sl, sp, sq)] = data
    t = clock(x, l, delay)
    j = np.maximum(0, t.searchsorted(np.arange(1, 86400) * 1000000, "right") - 1)
    p = pd.Series(depth[j])
    w = p.rolling(3600, min_periods=2)
    z = np.nan_to_num((p - w.mean()) / w.std(ddof=0))
    tr = np.column_stack((fx, clock(fx, fl, delay), fp, fq))
    mat, i, g = features(
        d,
        (begin(d), delay * 1000, b, tr, t),
        depth_z=z,
        spot_feed=(clock(sx, sl, delay), sp, sq),
    )
    del tr
    ix = i - 18100
    mid = b[t.searchsorted(g[i], "right") - 1, 2] / 20
    rows = []
    for m, cut, model in models:
        a = np.full(836800, np.nan, "f")
        a[ix] = model.predict(mat[:, : model.num_feature()], num_threads=6).astype("f")
        if scores is not None:
            scores[m] = a
        for u, v, side, _, __, forced in events(a, np.float32(cut), 1, 2):
            lots = int(1e7 / mid[ix.searchsorted(u)])
            assert MINLOT <= lots <= MAXLOT
            rows.append([delay, m, u, v, side, lots, forced, a[u]])
    return rows, len(ix)


def slips(d, meta, index, sides, lots):
    ends = np.cumsum(meta["futures"]["lens"])
    out = np.zeros(len(index), "i4")
    dc = zstd.ZstdDecompressor()
    assert index.min() >= 0 and index.max() < ends[-1]
    for k, hi in enumerate(ends):
        lo = 0 if k == 0 else ends[k - 1]
        use = (index >= lo) & (index < hi)
        if not use.any():
            continue
        buf = dc.decompress((C / f"{d}_{k}_slip.zst").read_bytes())
        a = np.frombuffer(buf, "i4").reshape(hi - lo, 2, MAXLOT - MINLOT + 1)
        out[use] = a[index[use] - lo, (sides[use] > 0).astype(int), lots[use] - MINLOT]
    return out


def periods(meta, window=1800, books=False):
    ranges = []
    for m, kind, a, b, n in meta["windows"]:
        if books and kind == "trade":
            continue
        if b < 0 or a >= END:
            continue
        ranges.append((max(0, a), min(END, b + window * 1000000)))
    merged = []
    for a, b in sorted(ranges):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def fill(d, a, meta, x, b, delays=ORDERS):
    a = pd.concat([a.assign(order_ms=r) for r in delays], ignore_index=True)
    if not len(a):
        return a.reindex(
            columns=list(a.columns)
            + "age_ms valid no_depth entry exit gross slip volume clean short old day".split()
        )
    side = a.side.to_numpy()
    qty = a.lots.to_numpy()
    tm = (a[["i", "j"]].to_numpy() + 18100) * 100000
    arrival = tm + a.order_ms.to_numpy()[:, None] * 1000
    ix = x.searchsorted(arrival, "right") - 1
    assert ix.min() >= 0
    age = (arrival - x[ix]).max(1)
    signs = np.stack([side, -side], axis=1)
    s = slips(d, meta, ix.ravel(), signs.ravel(), np.repeat(qty, 2)).reshape(-1, 2)
    price = (b[ix, 2] + signs * b[ix, 5]) / 2
    val = (price * qty[:, None] + signs * s) * 0.0001
    a["age_ms"] = age / 1e3
    a["valid"] = (age < 250000) & (s.min(1) >= 0)
    a["no_depth"] = s.min(1) < 0
    a["entry"] = val[:, 0]
    a["exit"] = val[:, 1]
    a["gross"] = side * (a.exit - a.entry)
    a["slip"] = s.sum(1) * 0.0001
    a["volume"] = a.entry + a.exit
    a.loc[~a.valid, ["entry", "exit", "gross", "slip", "volume"]] = np.nan
    for name, sec, books in [
        ("clean", 1800, False),
        ("short", 60, False),
        ("old", 1800, True),
    ]:
        ok = a.valid.to_numpy().copy()
        for lo, hi in periods(meta, sec, books):
            ok &= (arrival[:, 1] < lo) | (tm[:, 0] > hi)
        a[name] = ok
    a["day"] = d
    return a


R = O / "unified"
R.mkdir(exist_ok=True)


def cache():
    models = [
        (r.m, r.cut, lg.Booster(model_file=str(E / f"12_M{r.m}.txt")))
        for r in pd.read_csv(E / "cut12.csv").itertuples()
        if r.m in (1, 2)
    ]
    for d in sys.argv[1:] or month:
        assert d in month
        p = R / (d + ".npz")
        if p.exists():
            continue
        data = source(d)
        meta = json.loads((O / f"{d}.json").read_text())
        rows = []
        save = {}
        for delay in [10, 0]:
            sc = {}
            rows += signal(d, data, delay, models, scores=sc)[0]
            for m in sc:
                save[f"p{delay}_{m}"] = sc[m]
        a = pd.DataFrame(
            rows, columns="feed_ms model i j side lots forced score".split()
        )
        y = fill(d, a, meta, data[1], data[0], [100])
        y.to_csv(R / (d + ".csv"), index=False)
        np.savez(R / (d + ".tmp.npz"), **save)
        (R / (d + ".tmp.npz")).replace(p)
        print(time.ctime(), d, len(y), flush=True)
        del data


if __name__ == "__main__":
    cache()
