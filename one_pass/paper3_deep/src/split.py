"""Disclosure control. Release z1 and the entire remaining suffix. Same two-host backend."""

import argparse
import csv
import subprocess as sp

import numpy as np

from environment import require_live_inputs
from lift import Q, R, fix, zref
from train import base, data, load

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--run",
    action="store_true",
    help="Acquire a new measurement on the configured SSH host.",
)
args = parser.parse_args()
require_live_inputs(base, split=True, acquire=args.run)
path = base / "he" / "split"
_, _, x, _ = data("bean")
sel = np.random.default_rng(20261216).permutation(len(x))[:128]
X = x[sel]
out = []
for s in (7, 8, 9):
    cases = []
    for d in [2, 3, 4, 6]:
        name = f"z1d{d}_{s}"
        model = load("bean", d, s)
        Z, truth, den = zref(X, model)
        cases.append((name, model, Z, truth, den))
    if args.run:
        import link

        for name, model, Z, truth, den in cases:
            w, v = model[0]
            head = np.column_stack([np.zeros(16), np.eye(16)])
            header = f"{name} 16 16 1 8\n"
            for ext, matrices in [
                ("client", [X, Z / Q]),
                ("model", [w, v[None, :], head]),
            ]:
                with open(link.local / (name + "." + ext), "w") as f:
                    f.write(header)
                    for a in matrices:
                        np.savetxt(f, a, fmt="%.17g")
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
        link.trial("split", 4, 48, 0, names)
    rows = list(csv.reader((path / ("log-" + cases[0][0] + ".csv")).open()))
    for name, model, Z, truth, den in cases:
        y = np.loadtxt(path / (name + ".decoded"))
        err = np.abs(y - Z / Q).max()
        assert y.shape == Z.shape and err <= 2**-16
        center = np.rint(y * Q).astype("i8").astype(object)
        lo, hi = np.maximum(0, center - 257), np.maximum(0, center + 257)
        scale = Q
        for w, b in model[1:-1]:
            W = fix(w, R).astype(object).T
            B = fix(b, R).astype(object) * scale
            wp, wn = np.maximum(0, W), np.minimum(0, W)
            lo, hi = (
                np.maximum(0, lo @ wp + hi @ wn + B),
                np.maximum(0, hi @ wp + lo @ wn + B),
            )
            scale *= R
        w, b = model[-1]
        i, j = np.where(~np.eye(len(b), dtype=bool))
        D = fix(w[i] - w[j], R).astype(object).T
        g = (
            lo @ np.maximum(0, D)
            + hi @ np.minimum(0, D)
            + fix(b[i] - b[j], R).astype(object) * scale
        )
        assert scale * R == den and (g <= truth[:, i] - truth[:, j]).all()
        win = g.reshape(len(X), len(b), -1).min(2) > 0
        assert ((~win.any(1)) | (win.argmax(1) == truth.argmax(1))).all()
        r = [r for r in rows if r[0] == "sample" and r[1] == name and int(r[5]) >= 0]
        assert len(r) == 8
        for k, t in enumerate(r):
            out.append(
                dict(
                    depth=len(model) - 1,
                    seed=s,
                    batch=k,
                    n=16,
                    accepted=win[16 * k : 16 * k + 16].any(1).sum(),
                    wrong=0,
                    wire=int(t[9]) + int(t[10]),
                    err=t[11],
                    time_s=t[8],
                )
            )
        print(name, win.any(1).sum(), flush=True)
with (base / "he" / "split.csv").open("w") as f:
    wr = csv.DictWriter(f, fieldnames=out[0])
    wr.writeheader()
    wr.writerows(out)
