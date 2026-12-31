"""Fit the two 2024 models from prepared feature panels; see METHODS.md."""

from pathlib import Path

import lightgbm as lg
import numpy as np
import pandas as pd


def train():
    panel = Path("samples/train")
    out = Path("scratch/refit")
    out.mkdir(exist_ok=True, parents=True)
    xs, ys = [], []
    for m in range(1, 11):
        day = f"2024-{m:02}-01"
        a = np.load(panel / (day + ".npz"))
        xs.append(np.load(panel / (day + ".npy"), mmap_mode="r")[a["r"]])
        ys.append(a["y"][:, 0])
    x, y = np.concatenate(xs), np.concatenate(ys)
    assert x.shape == (836670, 83)
    params = dict(
        num_leaves=15,
        min_data_in_leaf=500,
        learning_rate=0.08,
        lambda_l2=3.0,
        num_threads=4,
        max_bin=63,
        verbosity=-1,
        force_col_wise=True,
        seed=42,
        objective="regression",
    )
    rows = []
    for i, k in enumerate([75, 83], 1):
        ds = lg.Dataset(x[:, :k].copy(), params=params).construct()
        model = lg.train(
            params,
            ds.set_label(np.nan_to_num(y)).set_weight(np.isfinite(y).astype("f")),
            num_boost_round=50,
        )
        model.save_model(str(out / f"12_M{i}.txt"))
        scores = np.concatenate(
            [
                np.abs(
                    model.predict(
                        np.load(panel / f"2024-{m}-01.npy", mmap_mode="r")[:, :k],
                        num_threads=4,
                    )
                ).astype("f")
                for m in [11, 12]
            ]
        )
        rows.append([i, k, np.quantile(scores, 0.9999, method="higher")])
    pd.DataFrame(rows, columns=["m", "k", "cut"]).to_csv(out / "cut12.csv", index=False)


if __name__ == "__main__":
    train()
