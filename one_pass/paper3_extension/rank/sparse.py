"""Sparse nonuniform envelope: greedy set cover on TRAIN-only rival obligations."""

import numpy as np
from scipy.cluster.vq import kmeans2
from beans import K, compile_head, result, generate, args_for, write_csv

BUDGETS = (42, 56, 70, 84, 112, 168, 252, 336, 512)


def candidates(x, seed=42):
    # Cluster centroids plus deterministic single-row anchors.
    cen = [x.mean(0)]
    rms = [np.sqrt(np.mean(x**2, 0))]
    for k in (2, 4, 8, 16, 32, 64, 128):
        lab = kmeans2(x, k, iter=12, minit="++", seed=seed)[1]
        for r in range(k):
            rows = x[lab == r]
            if len(rows):
                cen.append(rows.mean(0))
                rms.append(np.sqrt(np.mean(rows**2, 0)))
    idx = np.random.default_rng(seed).choice(len(x), min(len(x), 360), replace=False)
    return np.vstack([cen, x[idx]]), np.maximum(np.vstack([rms, np.abs(x[idx])]), 0.01)


def pool(m, r, d, c):
    a = d.clip(min=0) * (m > 0) + d.clip(max=0) / 2
    k = -d.clip(max=0) / (4 * r)
    return compile_head(a, k, d, c)


def select(xt, head, weights=None):
    A, B, b = head
    gains = xt @ A.T - (xt**2) @ B.T + b
    # An obligation for row x and rival j is covered when some witness scores > eta.
    coverage = (gains > 1 / 65536).astype(float)
    live = np.ones(len(xt))
    if weights is None:
        weights = np.ones(len(xt))
    choice = []
    for it in range(72):
        scores = (weights * live) @ coverage
        best = np.argmax(scores)
        if it > 0 and scores[best] <= 0:
            break
        choice.append((float(scores[best]), int(best)))
        live *= 1 - coverage[:, best]
    return choice


def sparse_model(z, t, W, v):
    table = {}
    for i in range(K):
        x = z[t == i]
        m, r = candidates(x)
        for j in range(K):
            if i == j:
                continue
            head = pool(m, r, W[i] - W[j], v[i] - v[j])
            key = (i, j)
            sel = select(x, head)
            table[key] = [(g, key, *[a[u] for a in head]) for g, u in sel]
    first = [s[0] for s in table.values()]
    rest = sorted([r for s in table.values() for r in s[1:]], key=lambda a: -a[0])
    return first + rest


def evaluate(zd, W, v, items):
    scores = np.full((len(zd), 7, 7), -np.inf)
    for i in range(7):
        scores[:, i, i] = np.inf
    idx = 0
    for n in BUDGETS:
        n = min(n, len(items))
        for _, (i, j), a, k, b in items[idx:n]:
            vals = zd @ a - zd**2 @ k + b
            err = (
                (2 * zd.shape[1] + 10)
                * np.finfo(float).eps
                * (abs(zd) @ abs(a) + zd**2 @ abs(k) + abs(b) + 1)
            )
            assert (err < 1e-6).all()
            scores[:, i, j] = np.maximum(scores[:, i, j], vals - 1 / 65536 - err)
        idx = n
        yield n, scores.min(2)
        if n == len(items):
            break


if __name__ == "__main__":
    args = args_for()
    z, t, zd, W, v, ref = generate(args)
    sel = sparse_model(z, t, W, v)
    rows = []
    for n, margin in evaluate(zd, W, v, sel):
        row = result(
            args.width, args.seed, "rival_sparse", 42, "adaptive", n, n, ref, margin
        )
        rows.append(row)
        print(n, row["accepted"], flush=True)
    write_csv(args.output / f"sparse{args.width}_{args.seed}.csv", rows)
