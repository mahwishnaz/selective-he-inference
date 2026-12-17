"""Exploration of signed lower-bound propagation. Sizes and cluster settings are development choices."""

import sys
from pathlib import Path

import numpy as np
from scipy.cluster.vq import kmeans2

from deep import forward, read
from train import load

base = Path(__file__).resolve().parents[1]


def readmodel(l, s):
    return load("bean", l, s)


def evala(zs, model, mean, rms, method, show=False):
    n = len(zs)
    W, b = model[-1]
    ii, jj = np.where(~np.eye(len(W), dtype=bool))
    w = W[ii] - W[jj]
    c = b[ii] - b[jj]

    def bound(d, off, l):
        if l == 0:
            a = np.maximum(d, 0) * (mean[0] > 0) + np.minimum(d, 0) / 2
            k = -np.minimum(d, 0) / (4 * rms)
            return zs[0] @ a.T - (zs[0] ** 2) @ k.T + off + np.minimum(d, 0) @ rms / 4
        V, v = model[l]
        if method == "res":
            sign = (mean[l] > 0) * 1.0
            u = d * sign
            low = bound(u @ V, off + u @ v, l - 1)
            corr = np.maximum(-d, 0)
            return low + np.minimum(0, children[l]) @ corr.T
        if method == "int":
            return (
                off
                + np.maximum(left[l], 0) @ np.maximum(d, 0).T
                + np.maximum(right[l], 0) @ np.minimum(d, 0).T
            )

    children = {}
    left = [None] * n
    right = [None] * n
    for l in range(1, n):
        V, v = model[l]
        if method == "res":
            s = 2.0 * (mean[l] > 0) - 1
            children[l] = bound(V * s[:, None], v * s, l - 1)
        else:
            left[l] = bound(V, v, l - 1)
            right[l] = -bound(-V, -v, l - 1)
    val = bound(w, c, n - 1)
    return val.reshape(len(val), 7, 6)


def run(file, d, s):
    x, y, xd, yd, *_ = read(Path(file))
    model = readmodel(d, s)
    z, q = forward(x, model)
    zd, qd = forward(xd, model)
    ref = qd.argmax(1)
    print(d, s, "acc", np.mean(ref == yd), flush=True)
    for method in ["res", "int"]:
        best = np.full((len(zd[0]), 7, 6), -np.inf)
        for k in [1, 4, 16, 64, 256]:
            labels = (
                kmeans2(z[0], k, iter=14, minit="++", seed=42)[1]
                if k > 1
                else np.zeros(len(y), int)
            )
            for cl in range(k):
                pick = labels == cl
                mean = [a[pick].mean(0) for a in z]
                rms = np.maximum(0.01, np.sqrt((z[0][pick] ** 2).mean(0)))
                tmp = evala(zd, model, mean, rms, method)
                ii, jj = np.where(~np.eye(7, dtype=bool))
                assert np.all(tmp.reshape(len(ref), 42) <= qd[:, ii] - qd[:, jj] + 1e-8)
                best = np.maximum(best, tmp)
            scores = best.min(2)
            ok = scores.max(1) > 1e-3
            print(d, s, method, k, ok.sum(), ok.mean(), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
