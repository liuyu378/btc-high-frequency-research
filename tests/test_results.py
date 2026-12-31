"""Regression checks for the paper tables. Run after src/report.py."""

import unittest

import numpy as np
import pandas as pd


class Study(unittest.TestCase):
    def test_daily_pairs(self):
        a = pd.read_csv("data/daily_forecast.csv")
        q = a[(a.top == 0.01) & (a.feed == 10)]
        p = q.pivot(index="day", columns="model", values="mean")
        self.assertEqual(len(p), 30)
        self.assertTrue((p[2] > p[1]).all())
        self.assertEqual(q.groupby("model").n.sum().tolist(), [2314, 2314])

    def test_pnl(self):
        r = pd.read_csv("results/execution.csv").sort_values(["feed", "model"])
        np.testing.assert_allclose(
            r.net, [-148.67, -76.29, -163.30, 295.52], atol=0.005
        )
        self.assertEqual(r.N.tolist(), [139, 454, 181, 537])
        g = pd.read_csv("data/grid.csv")
        z = g[
            (g.order_ms == 100) & (g.fee_bp == 0.5) & g.feed_ms.isin([10, 0])
        ].sort_values(["feed_ms", "model"])
        np.testing.assert_allclose(r.net, z.net, atol=1e-6)

    def test_clock_sensitivity(self):
        p = pd.read_csv("results/paired.csv")
        q = p[p.metric == "net_usdt_day"].set_index("feed")
        self.assertEqual(q.loc[10, "wins"], 24)
        self.assertLess(q.loc[0, "lo"], 0)
        self.assertGreater(q.loc[0, "hi"], 0)
        self.assertGreater(q.loc[10, "lo"], 0)
