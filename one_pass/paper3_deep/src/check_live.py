"""Pair the two decoders on identical archived CKKS replies. Time local gate separately."""

import csv
import time

import numpy as np

from environment import require_live_inputs
from lift import Q, i64, ideal, zref
from mix import audit, mix
from train import base, data, load


def replay():
    require_live_inputs(base, shared=True)
    _, _, x, _ = data("bean")
    sel = np.random.default_rng(20261216).permutation(len(x))[:128]
    orig = list(csv.DictReader((base / "he" / "observed.csv").open()))
    results = []
    for d in (2, 3, 4, 6):
        for s in (7, 8, 9):
            name = f"bean{d}_{s}"
            model = load("bean", d, s)
            with np.load(base / "results" / (name + ".npz")) as z:
                b = dict(z)
            with np.load(base / "mix" / (name + ".npz")) as z:
                S = z["S"]
                ideal_pm = z["pred"][sel]
            Z, truth, den = zref(x[sel], model)
            raw, yy = ideal(Z, b)
            values = np.loadtxt(base / "he" / "live" / (name + ".decoded"))
            assert abs(values - np.array(raw / Q**3, dtype=float)).max() <= 2**-16
            y = i64(np.rint(values * Q))
            pr, pm = audit(y, b, S, truth, den)
            for k in range(8):
                ids = slice(k * 16, (k + 1) * 16)
                (r,) = [
                    r
                    for r in orig
                    if [int(r[key]) for key in ("depth", "seed", "batch")] == [d, s, k]
                ]
                assert (pr[ids] >= 0).sum() == int(r["accepted"])
                ts = []
                for _ in range(5):
                    t = time.perf_counter()
                    g, _ = mix(y[ids], b, S)
                    ts.append(time.perf_counter() - t)
                    assert np.array_equal(g, pm[ids])
                results.append(
                    dict(
                        **r,
                        shared=(pm[ids] >= 0).sum(),
                        shared_wrong=(
                            (pm[ids] >= 0) & (pm[ids] != truth[ids].argmax(1))
                        ).sum(),
                        shared_changed=(pm[ids] != ideal_pm[ids]).sum(),
                        shared_median_ms=round(1000 * np.median(ts), 6),
                    )
                )
    with (base / "he" / "shared.csv").open("w") as f:
        wr = csv.DictWriter(f, fieldnames=results[0])
        wr.writeheader()
        wr.writerows(results)


if __name__ == "__main__":
    replay()
