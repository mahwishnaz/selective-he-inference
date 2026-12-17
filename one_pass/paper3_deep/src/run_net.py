"""Use --run to acquire new samples, no flag to audit existing logs."""

import argparse
import csv
import subprocess as sp
import time

import numpy as np

from environment import require_live_inputs
from lift import Q, evaluate, i64, ideal, zref
from train import base, data, load

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--run",
    action="store_true",
    help="Acquire a new measurement on the configured SSH host.",
)
args = parser.parse_args()
require_live_inputs(base, split=False, acquire=args.run)
path = base / "he" / "live"
x, y, xd, yd = data("bean")
sel = np.random.default_rng(20261216).permutation(len(xd))[:128]
X = xd[sel]
results = []


def get(d, s):
    name = f"bean{d}_{s}"
    with np.load(base / "results" / (name + ".npz")) as z:
        bank = dict(z)
    model = load("bean", d, s)
    Z, truth, den = zref(X, model)
    raw, yy = ideal(Z, bank)
    return name, bank, model, truth, den, np.array(raw / Q**3, dtype=float)


for seed in (7, 8, 9):
    cases = [get(d, seed) for d in (2, 3, 4, 6)]
    if args.run:
        import link

        for name, b, model, truth, den, exact in cases:
            w, v = model[0]
            head = np.column_stack([b["B"], b["A"], -b["K"]]) / Q
            header = f"{name} 16 {len(head)} 2 8\n"
            for ext, matrices in [
                ("client", [X, exact]),
                ("model", [w, v[None, :], head]),
            ]:
                with open(link.local / (name + "." + ext), "w") as f:
                    f.write(header)
                    for m in matrices:
                        np.savetxt(f, m, fmt="%.17g")
        names = [c[0] for c in cases]
        sp.run(
            [
                "scp",
                "-q",
                "-o",
                "BatchMode=yes",
                *[str(link.local / (n + ".model")) for n in names],
                link.host + ":" + link.remote + "/",
            ],
            check=True,
        )
        link.trial("live", 4, 48, 0, names)
    rows = list(csv.reader((path / ("log-" + cases[0][0] + ".csv")).open()))
    for name, b, model, truth, den, exact in cases:
        decoded = np.loadtxt(path / (name + ".decoded"))
        assert decoded.shape == exact.shape and np.isfinite(decoded).all()
        err = abs(decoded - exact).max()
        assert err <= 2**-16
        val = i64(np.rint(decoded * Q))
        batches = [
            r for r in rows if r[0] == "sample" and r[1] == name and int(r[5]) >= 0
        ]
        assert [int(r[5]) for r in batches] == list(range(8))
        assert abs(max(float(r[11]) for r in batches) - err) < 1e-13
        for k, r in enumerate(batches):
            ids = slice(16 * k, 16 * (k + 1))
            st = time.perf_counter()
            pred, g = evaluate(val[ids], b)
            gate = time.perf_counter() - st
            ii, jj = np.where(~np.eye(int(b["C"]), dtype=bool))
            assert np.all(
                g.astype(object) * (den // Q) <= truth[ids][:, ii] - truth[ids][:, jj]
            )
            wrong = ((pred >= 0) & (pred != truth[ids].argmax(1))).sum()
            assert wrong == 0
            results.append(
                dict(
                    depth=len(model) - 1,
                    seed=seed,
                    batch=k,
                    n=16,
                    accepted=(pred >= 0).sum(),
                    wrong=wrong,
                    changed=(pred != b["pred"][sel[ids]]).sum(),
                    wire=int(r[9]) + int(r[10]),
                    error=float(r[11]),
                    time_s=float(r[8]),
                    gate_s=gate,
                )
            )
        print(name, err, sum(u["accepted"] for u in results[-8:]), flush=True)
with (base / "he" / ("observed.csv" if args.run else "replay.csv")).open("w") as f:
    wr = csv.DictWriter(f, fieldnames=results[0])
    wr.writeheader()
    wr.writerows(results)
