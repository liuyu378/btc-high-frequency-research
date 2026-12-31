"""100 ms predictors. Column order is part of the frozen model interface."""

import numpy as np
from numba import njit


def div(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 1e-8)


def diff(x, n):
    c = np.cumsum(x, dtype=float)
    return c - np.r_[np.zeros(n), c[:-n]]


W = [10, 30, 60, 300, 900, 1800]


def regime(tr, bi):
    stride = 10
    ns = np.arange(1, len(bi) + 1) * 1000000
    j = ns.searchsorted(np.maximum(tr[:, 0], tr[:, 1]), "left")

    def agg(x):
        return np.bincount(j, x, minlength=len(ns) + 1)[: len(ns)]

    v = agg(abs(tr[:, 3]))
    imbalance = agg(tr[:, 3])
    money = agg(abs(tr[:, 3]) * tr[:, 2])
    mid = bi[:, 0]
    r = np.diff(np.log(mid), prepend=np.log(mid[0]))
    ix = np.arange(1800, len(mid) - 900, stride)

    def past(x, w, offset=0):
        c = np.cumsum(x)
        return c[ix - offset] - c[ix - offset - w]

    def div(x, y):
        return np.divide(x, y, out=np.zeros_like(x), where=y > 1e-15)

    mat = []
    for w in W:
        ret = past(r, w)
        rv = np.sqrt(np.maximum(0, past(r * r, w)))
        short = max(2, w // 5)
        vs = np.sqrt(np.maximum(0, past(r * r, short)))
        u = past(r, w - 1)
        b = past(r, w - 1, 1)
        cross = past(r * np.roll(r, 1), w - 1) - u * b / (w - 1)
        var1 = past(r * r, w - 1) - u * u / (w - 1)
        var2 = past(r * r, w - 1, 1) - b * b / (w - 1)
        corr = div(cross, np.sqrt(np.maximum(var1, 0) * np.maximum(var2, 0)))
        corr[(var1 < 1e-15) | (var2 < 1e-15)] = 0
        vol = past(v, w)
        mat.append(
            np.column_stack(
                [
                    ret * 1e4,
                    div(abs(ret), past(abs(r), w)),
                    rv * 1e4,
                    div(vs, rv) * np.sqrt(w / short),
                    div(ret, rv),
                    np.clip(corr, -1, 1),
                    div(past(imbalance, w), vol),
                    div(mid[ix] * vol - past(money, w), past(money, w)) * 1e4,
                ]
            )
        )
    x = np.column_stack(mat)

    return ns[ix], x


def features(d, feed, *, depth_z=None, spot_feed=None):
    """Shared feature builder for archived and independently replayed feeds."""
    start, lag, b, tr, t = feed
    g = np.arange(864000, dtype=np.int64) * 100000
    j = np.maximum(t.searchsorted(g, "right") - 1, 0)
    bi = b[j[10::10], 2:5].copy()
    bi[:, 0] /= 20
    u, raw0 = regime(tr, bi)
    z = depth_z
    z = np.nan_to_num(z)

    def agg(ts, price, q):
        ts = ts.astype("i8")
        assert np.all(np.diff(ts) >= 0)
        k = np.maximum(ts.searchsorted(g, "right") - 1, 0)
        bins = np.clip((ts + 99999) // 100000, 0, len(g))

        def sumq(x):
            return np.bincount(bins, x, minlength=len(g) + 1)[:-1]

        return np.log(price[k]) * 1e4, g - ts[k], sumq(abs(q)), sumq(q)

    s, sa, sv, sq = agg(*spot_feed)
    f, fa, fv, fq = agg(tr[:, 1], tr[:, 2], tr[:, 3])
    mid = np.log(b[j, 2] / 20) * 1e4
    i = np.arange(18100, 854900)
    reset = np.maximum.accumulate(np.where(np.diff(t, prepend=-(10**9)) > 5e6, t, 0))
    i = i[
        (sa[i] < 5000000)
        & (fa[i] < 5000000)
        & (g[i] - t[j[i]] < 250000)
        & (g[i] - reset[j[i]] >= 1800e6)
    ]
    assert len(i) and np.min(sa[i]) >= 0 and np.min(fa[i]) >= 0
    si = u.searchsorted(g[i], "right") - 1
    assert si.min() >= 0 and (g[i] - u[si]).max() < 10000000
    ri = g[i] // 1000000 - 1
    raw = raw0[si].reshape(len(i), 6, 8)
    own = [b[j[i], 3], z[ri], b[j[i], 5], f[i] - mid[i], fa[i], g[i] - t[j[i]]]
    for w in [1, 5, 10, 50]:
        own.extend(
            [
                f[i] - f[i - w],
                mid[i] - mid[i - w],
                b[j[i], 4] - b[j[i - w], 4],
                div(diff(fq, w)[i], diff(fv, w)[i]),
                diff(fv, w)[i],
            ]
        )
    for w in [1, 10, 60, 300]:
        own.append(bi[ri, 2] - bi[ri - w, 2])
        if w > 1:
            own.append(diff(bi[:, 1], w)[ri] / w)
    own.extend([raw[:, :, :6].reshape(len(i), 36), raw[:, :, 6]])
    base = np.column_stack(own)

    def avg(x):
        return diff(x, 600) / 600

    def cov(x, y):
        return avg(x * y) - avg(x) * avg(y)

    def corr(x, y):
        return div(cov(x, y), np.sqrt(np.maximum(0, cov(x, x) * cov(y, y))))

    basis = f - s
    rs = s - np.roll(s, 5)
    rf = f - np.roll(f, 5)
    stfi = div(diff(sq, 5), diff(sv, 5))
    ftfi = div(diff(fq, 5), diff(fv, 5))
    ds = np.diff(s, prepend=s[0])
    df = np.diff(f, prepend=f[0])
    beta = div(cov(ds, df), cov(df, df))
    cross = np.column_stack(
        [
            v[i]
            for v in [
                rs,
                rs - rf,
                div(basis - avg(basis), np.sqrt(np.maximum(0, cov(basis, basis)))),
                stfi,
                stfi - ftfi,
                np.log1p(div(diff(sv, 5), 5 * avg(sv))),
                rs - 5 * avg(ds) - beta * (rf - 5 * avg(df)),
                corr(np.roll(df, 1), ds) - corr(np.roll(ds, 1), df),
            ]
        ]
    )

    x = np.column_stack([base, cross]).astype("f")
    assert np.isfinite(x).all() and x.shape[1] == 83
    return x, i, g


@njit(cache=True)
def events(p, cut, n, mode):
    a = np.empty((len(p) // 2 + 2, 6), np.int64)
    k = 0
    i = 1
    while i < len(p) - 1:
        if not np.isfinite(p[i]) or abs(p[i]) < cut:
            i += 1
            continue
        s = 1 if p[i] > 0 else -1
        if p[i - 1] * s >= cut or not np.isfinite(p[i - 1]):
            i += 1
            continue
        j = i + 1
        half = fade = 0
        while j < len(p) - 1 and np.isfinite(p[j]):
            v = s * p[j]
            if half == 0 and v <= 0.5 * abs(p[i]):
                half = j
            if fade == 0 and v <= 0.2 * abs(p[i]):
                fade = j
            if (
                (mode == 0 and j - i >= n)
                or (mode == 1 and fade > 0)
                or (mode == 2 and v < 0)
            ):
                break
            j += 1
        a[k, 0] = i
        a[k, 1] = j
        a[k, 2] = s
        a[k, 3] = half or j
        a[k, 4] = fade or j
        a[k, 5] = int(j == len(p) - 1 or not np.isfinite(p[j]))
        k += 1
        i = j + 1
    return a[:k]
