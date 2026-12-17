"""Anchor-linearized ReLU defect propagation for global, deep quadratic gap certificates."""

import csv

import numpy as np
from supports import arguments, candidate_moments

from deep import forward, read


def features(x):
    y = np.column_stack([x, np.ones(len(x))])
    ij = np.triu_indices(y.shape[1])
    return y[:, ij[0]] * y[:, ij[1]]


def triangular(A):
    i, j = np.triu_indices(A.shape[1])
    return A[:, i, j] + A[:, j, i] * (i != j)


def data(a):
    x, y, xd, yd, _, _ = read(a.data)
    with np.load(a.models / f"model{a.depth}_{a.seed}.npz") as f:
        model = [(f[f"w{i}"], f[f"b{i}"]) for i in range(a.depth + 1)]
    z, t = forward(x, model)
    zd, ref = forward(xd, model)
    return model, x, z, t.argmax(1), xd, ref, yd


def choose(X, heads, count=100):
    coverage = (X @ heads.T > 1 / 65536).astype(float)
    live = np.ones(len(X))
    wins = []
    for iteration in range(count):
        gain = live @ coverage
        winner = gain.argmax()
        if iteration and gain[winner] == 0:
            break
        wins.append((int(gain[winner]), winner))
        live *= 1 - coverage[:, winner]
    return wins


def anchors(model, mom, rmin=0.2):
    m = len(mom)
    masks = mom[:, 0] > 0
    radius = np.maximum(np.sqrt(mom[:, 1]), rmin)
    n = model[0][0].shape[1]
    h = np.broadcast_to(np.column_stack([np.eye(n), np.zeros(n)]), (m, n, n + 1))
    affine = []
    for layer, (V, b) in enumerate(model[:-1]):
        U = V @ h
        U[:, :, -1] += b
        affine.append(U)
        h = masks[:, layer, :, None] * U
    return masks, radius, affine, h


def build(model, i, j, pack, mode="signed"):
    masks, radius, affine, h = pack
    W, v = model[-1]
    diff = W[i] - W[j]
    n = h.shape[2]
    coeff = np.zeros((len(h), n, n))
    coeff[:, -1, :] = diff @ h
    coeff[:, -1, -1] += v[i] - v[j]
    lo = hi = np.broadcast_to(diff, (len(h), len(diff)))
    for layer in range(len(model) - 2, -1, -1):
        V, b = model[layer]
        mu = masks[:, layer]
        neg = np.minimum(0, lo)
        r = radius[:, layer]
        U = affine[layer]
        T = U * (1.0 - 2.0 * mu[:, :, None])
        T[:, :, -1] += r
        coeff += T.transpose(0, 2, 1) @ ((neg / (4 * r))[:, :, None] * T)
        if layer > 0:
            pos = np.maximum(0, hi)
            if mode != "loose":
                pos = pos * mu
            lo = neg @ V.clip(min=0) + pos @ V.clip(max=0)
            hi = neg @ V.clip(max=0) + pos @ V.clip(min=0)
    return triangular(coeff)


def select(a, info):
    model, x, z, t, xd, ref, yd = info
    banks = {}
    for i in range(7):
        subset = t == i
        active = [q[subset] for q in z]
        mom = candidate_moments(active, [2, 4, 8, 16, 32, 64, 128], a.anchors)
        pack = anchors(model, mom, float(a.method))
        F = features(x[subset])
        for j in range(7):
            if i == j:
                continue
            head = build(model, i, j, pack)
            picks = choose(F, head)
            banks[i, j] = [(g, i, j, u, head[u]) for g, u in picks]
    return [h[0] for h in banks.values()] + sorted(
        [e for h in banks.values() for e in h[1:]], key=lambda e: -e[0]
    )


def evaluate(a):
    info = data(a)
    model, x, z, t, xd, ref, yd = info
    selected = select(a, info)
    checks = np.zeros((len(ref), 7, 7), bool)
    checks[:, np.arange(7), np.arange(7)] = True
    report = []
    X = features(xd)
    for k, (_, i, j, u, head) in enumerate(selected, 1):
        score = X @ head
        assert np.max(score - (ref[:, i] - ref[:, j])) < 1e-7
        checks[:, i, j] |= score > 1 / 65536
        if k in [42, 84, 168, 336, 512, 1024, 2048, len(selected)]:
            passed = checks.all(2)
            wrong = (passed.any(1) & (passed.argmax(1) != ref.argmax(1))).sum()
            report.append(
                dict(
                    depth=a.depth,
                    seed=a.seed,
                    option=a.method,
                    n=len(ref),
                    reference_correct=int((ref.argmax(1) == yd).sum()),
                    witnesses=k,
                    accepted=int(passed.any(1).sum()),
                    wrong=wrong,
                )
            )
    print(
        a.depth,
        a.seed,
        a.method,
        [(r["witnesses"], round(r["accepted"] * 100 / r["n"], 2)) for r in report],
        flush=True,
    )
    fn = a.out / f"surrogate_{a.depth}_{a.seed}_{a.method.replace('.', 'p')}"
    with fn.with_suffix(".csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=report[0].keys())
        wr.writeheader()
        wr.writerows(report)
    np.savez(fn.with_suffix(".npz"), selected=np.array([s[:4] for s in selected]))
    return selected


if __name__ == "__main__":
    args = arguments()
    if args.method == "scaled":
        args.method = "0.2"
    evaluate(args)
