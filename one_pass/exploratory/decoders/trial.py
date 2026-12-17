"""Early development study. See exploratory/README.txt for scope and inputs."""

from pathlib import Path
import os
import sys
import json
import zipfile
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "paper3_pilot" / "src"))
from gap20 import arr, splits


def data(ds):
    # The original guide and the frozen seed 7 model are identical for each dataset.
    with zipfile.ZipFile(os.environ["SELECTIVE_RELEASE"]) as archive:
        o = json.loads(
            archive.read(
                f"selective-he-inference-v1.0.0/SelectiveHE/runs/stage5/{ds}/seed7/model/model.json"
            )
        )
    A, b, W, v = (arr(o[k]) for k in ("w1", "b1", "w2", "b2"))
    with zipfile.ZipFile(os.environ["SELECTIVE_STARTER"]) as bundle:
        tr, dev, val = [x @ A.T + b for x in splits(bundle, ds)]
    t = (np.maximum(tr, 0) @ W.T + v).argmax(1)
    return W, v, tr, t, dev, val


def evaluate(W, v, tr, t, dev, val, mode, direct):
    # mode = 0 all,1 class,2 pair
    def getz(i, j):
        return tr if mode == 0 else tr[t == i] if mode == 1 else tr[(t == i) | (t == j)]

    def lu(z, i, j):
        U = getz(i, j)
        r = np.maximum(np.sqrt((U**2).mean(0)), 1e-3)
        return z * (U.mean(0) > 0), (z + r) ** 2 / (4 * r)

    def run(z):
        if direct:
            L = np.zeros((len(z), 10, 10))
            for i in range(10):
                for j in range(10):
                    if i == j:
                        L[:, i, j] = np.inf
                        continue
                    l, u = lu(z, i, j)
                    w = W[i] - W[j]
                    L[:, i, j] = l @ w.clip(min=0) + u @ w.clip(max=0) + v[i] - v[j]
        else:
            low = []
            high = []
            for i in range(10):
                l, u = lu(z, i, i)
                w = W[i]
                low.append(l @ w.clip(min=0) + u @ w.clip(max=0) + v[i])
                l, u = lu(z, -1, -1) if mode == 0 else lu_all(z, tr)
                high.append(u @ w.clip(min=0) + l @ w.clip(max=0) + v[i])
            L = np.array(low).T[:, :, None] - np.array(high).T[:, None, :]
            for i in range(10):
                L[:, i, i] = np.inf
        g = L.min(2)
        iy = g.argmax(1)
        ok = g.max(1) > 2**-14
        actual = (z.clip(min=0) @ W.T + v).argmax(1)
        assert (iy[ok] == actual[ok]).all()
        return np.mean(ok)

    def lu_all(z, U):
        r = np.maximum(np.sqrt((U**2).mean(0)), 1e-3)
        return z * (U.mean(0) > 0), (z + r) ** 2 / (4 * r)

    return run(dev), run(val)


if __name__ == "__main__":
    for ds in ["optdigits", "pendigits"]:
        W, v, *other = data(ds)
        for base in [0, np.median(W, axis=0), np.mean(W, axis=0), W.max(0), W.min(0)]:
            print(
                ds,
                str(base)[:13],
                [
                    (m, d, np.round(evaluate(W - base, v, *other, m, d), 4))
                    for m, d in [
                        (0, False),
                        (1, False),
                        (0, True),
                        (1, True),
                        (2, True),
                    ]
                ],
            )
