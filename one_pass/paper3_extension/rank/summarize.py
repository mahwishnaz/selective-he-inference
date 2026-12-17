"""Nonparametric paired row bootstrap: resample the same development indices for all models."""

import numpy as np
from pathlib import Path
from beans import write_csv


def run(folder):
    rows = []
    for h in (16, 32, 64):
        files = [
            np.load(folder / f"pair{h}_{s}.npz", allow_pickle=False) for s in (7, 8, 9)
        ]
        rank, direct, matched = [
            np.array([a[key] for a in files], float)
            for key in ("rank", "trained", "matched")
        ]
        rng = np.random.default_rng(20261217)
        ids = rng.integers(0, rank.shape[1], size=(2000, rank.shape[1]))
        for title, values in [
            ("rank_128k", rank),
            ("optimized42", direct),
            ("matched_full", matched),
            ("rank_minus_optimized42", rank - direct),
            ("rank_minus_matched", rank - matched),
        ]:
            sample = values.mean(0)[ids].mean(1)
            lo, hi = np.quantile(sample, [0.025, 0.975])
            rows.append(
                dict(
                    hidden=h,
                    estimator=title,
                    n_rows=rank.shape[1],
                    models=rank.shape[0],
                    count=int(values.sum()),
                    proportion=values.mean(),
                    low=lo,
                    high=hi,
                    min_seed=values.mean(1).min(),
                    max_seed=values.mean(1).max(),
                )
            )
            print(
                h,
                title,
                int(values.sum()),
                round(100 * values.mean(), 3),
                round(100 * lo, 3),
                round(100 * hi, 3),
            )
    write_csv(folder / "paired_summary.csv", rows)


if __name__ == "__main__":
    run(Path("results"))
