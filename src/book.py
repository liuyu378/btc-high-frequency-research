"""Build a compact UTC-day BTCUSDT tape from the hourly archive. All times in us."""

import os

os.environ.setdefault("POLARS_MAX_THREADS", "4")
from pathlib import Path

import zstandard as zstd

month = [f"2025-09-{i:02}" for i in range(1, 31)]
root = Path("samples/obi/validation")
home = Path("samples/obi/sep25")


def path(day, m, h, k):

    src = root / day / m / f"{h:02}_{k}.parquet"
    if src.exists():
        return src
    if h == 0 and day in ["2025-09-02", "2025-09-16"]:
        src = root / month[int(day[-2:]) - 2] / m / f"post_{k}.parquet"
        if src.exists():
            return src
    if h == 23 and day == "2025-09-14" and k == "orderbook":
        src = root / "2025-09-15" / m / f"pre_{k}.parquet"
        if src.exists():
            return src
    return home / day / m / f"{h:02}_{k}.parquet.zst"


import json
import sys
import time
import zipfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from numba import njit

O = Path("scratch/tape")
O.mkdir(parents=True, exist_ok=True)
C = home / "clean"
C.mkdir(exist_ok=True, parents=True)
M = ["futures", "spot"]
MINLOT, MAXLOT = 75, 105
END = 86400_000_000


def begin(d):
    return pd.Timestamp(d, tz="UTC").value // 1000


def raw(d, m, h, k):
    if h == -1 and d == month[0]:
        return root / d / m / "pre_orderbook.parquet"
    day = str(date.fromisoformat(d) + timedelta(days=h // 24))
    return path(day, m, h % 24, k)


def ready(d):
    return all(
        raw(d, m, h, k).is_file()
        for m in M
        for k in ["orderbook", "trades"]
        for h in range(-int(k == "orderbook"), 25)
    ) and all(any((root / d / m).glob("*.zip")) for m in M)


def scan(p):
    if p.suffix == ".parquet":
        return pl.scan_parquet(p)
    b = p.read_bytes()
    return pl.scan_parquet(b if b[:4] == b"PAR1" else zstd.decompress(b))


def save(frame, p):
    tmp = p.with_suffix(".partial")
    frame.write_parquet(tmp, compression="zstd", compression_level=2)
    tmp.replace(p)


def quant(x):
    return [round(float(v), 4) for v in np.quantile(x, [0.5, 0.95, 0.99])]


def transactions(d, m, windows):
    start = begin(d)
    spot = m == "spot"
    frames = []
    for h in range(25):
        a = (
            scan(raw(d, m, h, "trades"))
            .select(
                pl.col("trade_id").alias("id"),
                (pl.col("price").cast(pl.Float64) * 100)
                .round()
                .cast(pl.Int64)
                .alias("p"),
                (
                    (pl.col("quantity").cast(pl.Float64) * 1e8).round().cast(pl.Int64)
                    * pl.when(pl.col("is_buyer_maker")).then(-1).otherwise(1)
                ).alias("v"),
                (pl.col("trade_time") * 1000 - start).alias("x"),
                (pl.col("received_time") // 1000 - start).alias("l"),
            )
            .collect()
        )
        frames.append(a.filter((pl.col("x") >= 0) & (pl.col("x") < END)))
    f = pl.concat(frames, rechunk=True)
    del frames
    zero = (f["v"] == 0).sum()
    f = f.filter(pl.col("v") != 0)
    if not f["id"].is_sorted():
        f = f.sort("id", maintain_order=True)
    dup = np.r_[False, np.diff(f["id"].to_numpy()) == 0]
    if dup.any():
        for c in ["p", "v", "x"]:
            assert not np.diff(f[c].to_numpy())[dup[1:]].any()
        f = f.filter(~dup)
    with zipfile.ZipFile(next((root / d / m).glob("*.zip"))) as z:
        ref = pl.read_csv(
            z.read(z.namelist()[0]), columns=[0, 1, 2, 4, 5], has_header=not spot
        )
    ids, p, v, ts, side = [c.to_numpy() for c in ref.get_columns()]
    assert np.all(np.diff(ids) > 0)
    j = ids.searchsorted(f["id"].to_numpy())
    np.testing.assert_array_equal(ids[j], f["id"].to_numpy())
    np.testing.assert_array_equal(np.rint(p[j] * 100), f["p"].to_numpy())
    np.testing.assert_array_equal(
        np.rint(v[j] * 1e8) * np.where(side[j], -1, 1), f["v"].to_numpy()
    )
    ms = ts // 1000 if spot else ts
    np.testing.assert_array_equal(ms[j] * 1000 - start, f["x"].to_numpy())
    missing = np.ones(len(ids), bool)
    missing[j] = False
    mi = np.flatnonzero(missing)
    if len(mi):
        for chunk in np.split(mi, np.flatnonzero(np.diff(mi) > 1) + 1):
            windows.append(
                [
                    m,
                    "trade",
                    int(ms[chunk[0]]) * 1000 - start,
                    int(ms[chunk[-1]]) * 1000 - start,
                    len(chunk),
                ]
            )
    lag = (f["l"] - f["x"]).to_numpy() / 1e3
    res = dict(
        official=len(ids),
        matched=len(f),
        missing=len(mi),
        zero=int(zero),
        duplicates=int(dup.sum()),
        miss_btc=v[missing].sum(),
        official_btc=v.sum(),
        trade_lag=quant(lag),
        neg_trade=int((lag < 0).sum()),
    )
    if not f["x"].is_sorted():
        f = f.sort("x", maintain_order=True)
    save(f, C / f"{d}_{m}_tr.parquet")
    return res


@njit(cache=True)
def prefix(q, blocks, s, i):
    j = i // 256
    return blocks[s, :j].sum() + q[s, j * 256 : i].sum()


@njit(cache=True)
def render(q, blocks, state, px, v, end, reset, spot):
    b, a = state
    n = q.shape[1]
    base = 8000000 if spot else 800000
    rows = np.zeros((len(end), 5), np.int64)
    cost = (
        np.zeros((len(end), 2, MAXLOT - MINLOT + 1), np.int32)
        if not spot
        else np.zeros((0, 2, 1), np.int32)
    )
    i = 0
    for j in range(len(end)):
        if reset[j]:
            q[:] = 0
            blocks[:] = 0
            b = -1
            a = n
        while i < end[j]:
            t = abs(px[i]) - base
            if 0 <= t < n:
                s = int(px[i] < 0)
                if not spot:
                    blocks[s, t // 256] += v[i] - q[s, t]
                q[s, t] = v[i]
                if v[i]:
                    if s == 0 and t > b:
                        b = t
                    if s == 1 and t < a:
                        a = t
            i += 1
        while b >= 0 and q[0, b] == 0:
            b -= 1
        while a < n and q[1, a] == 0:
            a += 1
        if b < 0 or a >= n or b >= a:
            continue
        rows[j, 0] = b + base
        rows[j, 1] = a + base
        rows[j, 2] = q[0, b]
        rows[j, 3] = q[1, a]
        if spot:
            continue
        lo = int(np.ceil((b + a + 2 * base) * 0.4875)) - base + 1
        hi = int(np.floor((b + a + 2 * base) * 0.5125)) - base
        assert 0 < lo < hi < n
        rows[j, 4] = (
            prefix(q, blocks, 0, b + 1)
            - prefix(q, blocks, 0, lo)
            - prefix(q, blocks, 1, hi)
            + prefix(q, blocks, 1, a)
        )
        for s in range(2):
            best = a if s else b
            if q[s, best] >= MAXLOT:
                continue
            # Per-lot slippage in tick-lots, up to 150 levels, for all executable sizes.
            t = best
            filled = total = 0
            step = 1 if s else -1
            for depth in range(150):
                while abs(t - best) < 20000 and q[s, t] == 0:
                    t += step
                if abs(t - best) >= 20000:
                    break
                new = min(MAXLOT, filled + q[s, t])
                for lots in range(max(MINLOT, filled + 1), new + 1):
                    cost[j, s, lots - MINLOT] = total + abs(t - best) * (lots - filled)
                total += abs(t - best) * (new - filled)
                filled = new
                if filled == MAXLOT:
                    break
                t += step
            if filled < MAXLOT:
                cost[j, s, max(0, filled + 1 - MINLOT) :] = -1
    state[0] = b
    state[1] = a
    return rows, cost


def stream(d, m, windows):
    spot = m == "spot"
    n = 6000000 if spot else 600000
    q = np.zeros((2, n), "i8")
    blocks = np.zeros((2, n // 256 + 1), "i8")
    state = np.array([-1, n])
    start = begin(d)
    last = -1
    lastx = -(10**12)
    frames = []
    gaps = snap = bad = entries = 0
    comp = zstd.ZstdCompressor(level=1)
    for h in range(-1, 25):
        f = (
            scan(raw(d, m, h, "orderbook"))
            .select(
                (pl.col("received_time") // 1000 - start).alias("l"),
                (pl.col("event_time") * 1000 - start).alias("x"),
                pl.col("final_update_id").fill_null(-1).alias("u"),
                (
                    (pl.col("first_update_id") - 1)
                    if spot
                    else pl.col("prev_final_update_id")
                )
                .fill_null(-1)
                .alias("prev"),
                (
                    (pl.col("price").cast(pl.Float64) * (100 if spot else 10))
                    .round()
                    .cast(pl.Int64)
                    * pl.when(pl.col("side") == "ask").then(-1).otherwise(1)
                ).alias("p"),
                (pl.col("quantity").cast(pl.Float64) * (1e8 if spot else 1e3))
                .round()
                .cast(pl.Int64)
                .alias("v"),
            )
            .collect(engine="streaming")
        )
        l, x, u, prev, px, v = [c.to_numpy() for c in f.get_columns()]
        ix = np.flatnonzero(np.r_[True, (l[1:] != l[:-1]) | (u[1:] != u[:-1])])
        a = u[ix]
        b = prev[ix]
        t = l[ix]
        st = a == -1
        ex = np.where(st, t, x[ix])
        before = np.r_[last, a[:-1]]
        prior = np.r_[lastx, ex[:-1]]
        gap = (before != -1) & ~st & (before != b)
        last = a[-1]
        lastx = ex[-1]
        for i in np.flatnonzero(gap | st):
            if prior[i] < END and ex[i] > -3600_000_000:
                windows.append(
                    [m, "snapshot" if st[i] else "book", int(prior[i]), int(ex[i]), 1]
                )
        day = (ex >= 0) & (ex < END)
        snap += int((st & day).sum())
        gaps += int((gap & day).sum())
        vals, slip = render(
            q, blocks, state, px, v, np.r_[ix[1:], len(l)], gap | st, spot
        )
        invalid = (vals[:, 0] == 0) & day
        if invalid.any():
            windows.append(
                [
                    m,
                    "invalid",
                    int(ex[invalid].min()),
                    int(ex[invalid].max()),
                    int(invalid.sum()),
                ]
            )
        bad += int(invalid.sum())
        entries += len(l) if 0 <= h < 24 else 0
        keep = day & ~invalid
        if keep.any():
            res = pl.DataFrame(
                dict(
                    x=ex[keep],
                    l=t[keep],
                    bid=vals[keep, 0].astype("i4"),
                    ask=vals[keep, 1].astype("i4"),
                    bq=vals[keep, 2],
                    aq=vals[keep, 3],
                    depth=vals[keep, 4],
                )
            )
            frames.append(res)
            if not spot:
                (C / f"{d}_{len(frames) - 1}_slip.zst").write_bytes(
                    comp.compress(slip[keep].tobytes())
                )
        del l, x, u, prev, px, v, f, vals, slip
    lens = [len(i) for i in frames]
    table = pl.concat(frames, rechunk=True)
    assert table["x"].is_sorted(), (d, m, "out of order")
    t = table["x"].to_numpy()
    lag = (table["l"].to_numpy() - t) / 1000
    assert t[0] < 60e6 and t[-1] > END - 60e6
    save(table, C / f"{d}_{m}_book.parquet")
    return dict(
        batches=len(table),
        bad=bad,
        gaps=gaps,
        snapshots=snap,
        rows=entries,
        book_lag=quant(lag),
        neg_book=int((lag < 0).sum()),
        longest=float(np.diff(t).max() / 1e3),
        lens=lens,
    )


def clean(d):
    print(time.ctime(), "cleaning", d, flush=True)
    start = time.time()
    windows = []
    info = {}
    for m in M:
        info[m] = transactions(d, m, windows)
        print(d, m, "missing", info[m]["missing"], flush=True)
        info[m].update(stream(d, m, windows))
        print(d, m, "book gaps", info[m]["gaps"], flush=True)
    info["windows"] = windows
    (O / f"{d}.tmp").write_text(json.dumps(info))
    (O / f"{d}.tmp").replace(O / f"{d}.json")
    print("ready", d, round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    for d in sys.argv[1:]:
        assert ready(d)
        clean(d)
