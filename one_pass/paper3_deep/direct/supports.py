"""Exploratory construction of global concave quadratic supports for deep ReLUs."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.cluster.vq import kmeans2

from deep import forward, read


def load(a):
    x, y, xd, yd, _, _ = read(a.data)
    with np.load(a.models / f"model{a.depth}_{a.seed}.npz") as f:
        model = [(f[f"w{i}"], f[f"b{i}"]) for i in range(a.depth + 1)]
    z, t = forward(x, model)
    zd, ref = forward(xd, model)
    return model, z, t.argmax(1), zd, ref, yd


def candidate_moments(values, clusters, singletons):
    # Columns contain moments E[z], E[z^2], E[h] and E[h^2], h=ReLU(z).
    feature = np.concatenate(values, 1)
    rel = feature.clip(min=0)
    raw = np.column_stack([feature, feature**2, rel, rel**2])
    banks = [raw.mean(0)]
    for k in clusters:
        ix = kmeans2(values[0], k, iter=15, minit="++", seed=42)[1]
        for i in range(k):
            if np.any(ix == i):
                banks.append(raw[ix == i].mean(0))
    if singletons:
        r = np.random.default_rng(42).choice(
            len(raw), min(singletons, len(raw)), replace=False
        )
        banks.extend(raw[r])
    return np.array(banks).reshape(len(banks), 4, len(values), -1)


def scalar(alpha, D, mu, S2):
    # For a fixed diagonal D, maximize the average of a*z - K*z^2 - penalty
    # under the first two moments, with lower target alpha*relu(z) - D*relu(z)^2.
    S2 = np.maximum(S2, 1e-6)
    active = alpha < np.minimum(0, 2 * D * mu)
    A = np.where(mu >= 0, alpha, 2 * D * mu)
    K = D.copy()
    pen = np.where(mu >= 0, 0, D * mu**2)
    u = np.sqrt(S2 / np.maximum(alpha**2 - 2 * alpha * mu * D + D**2 * S2, 1e-24))
    A = np.where(active, alpha * (1 + D * u) / 2, A)
    K = np.where(active, (1 + D * u) ** 2 / (4 * u), K)
    pen = np.where(active, alpha**2 * u / 4, pen)
    return A, K, pen.sum(1)


def build(model, i, j, mom, option="scaled"):
    W, b = model[-1]
    M = len(mom)
    diff = W[i] - W[j]
    A, K, pen = scalar(diff, np.zeros_like(mom[:, 0, -1]), mom[:, 0, -1], mom[:, 1, -1])
    offset = b[i] - b[j] - pen
    trace = [(A.copy(), K.copy())]
    for layer in range(len(model) - 2, 0, -1):
        V, c = model[layer]
        mu, S2, h, U2 = mom[:, :, layer - 1].transpose(1, 0, 2)
        r = h @ V.T + c
        g = (A - 2 * K * r) @ V
        value = offset + np.sum(A * r - K * r * r, 1)
        M = (V.T[None, :, :] * K[:, None, :]) @ V
        scale = np.sqrt(np.maximum(U2 - h * h, 0) + 0.0004)
        if option == "uniform":
            scale = np.ones_like(scale)
        if option == "spectral":
            SS = scale**0.5
            cov = M * SS[:, None, :] * SS[:, :, None]
            D = np.linalg.eigvalsh(cov)[:, -1, None] / SS**2
        else:
            D = np.einsum("bij,bj->bi", np.abs(M), scale) / scale
        alpha = g + 2 * D * h
        A, K, pen = scalar(alpha, D, mu, S2)
        offset = value - np.sum(g * h + D * h * h, 1) - pen
        trace.append((A.copy(), K.copy(), D.copy(), h.copy(), scale.copy()))
    return (A, K, offset), trace


def choose(z, head, count=128):
    A, K, off = head
    score = z @ A.T - z**2 @ K.T + off
    C = (score > 1 / 65536).astype(float)
    live = np.ones(len(z))
    wins = []
    for iteration in range(count):
        gain = live @ C
        winner = gain.argmax()
        if iteration and gain[winner] == 0:
            break
        wins.append((int(gain[winner]), winner))
        live *= 1 - C[:, winner]
    return wins


def evaluate(a):
    model, z, t, zd, ref, yd = load(a)
    Z = zd[0]
    z2 = Z**2
    banks = {}
    for i in range(7):
        subset = t == i
        active = [x[subset] for x in z]
        mom = candidate_moments(active, [2, 4, 8, 16, 32, 64, 128], a.anchors)
        for j in range(7):
            if i == j:
                continue
            head, _ = build(model, i, j, mom, a.method)
            picks = choose(active[0], head)
            banks[i, j] = [
                (g, i, j, A[u], K[u], off[u]) for g, u in picks for A, K, off in [head]
            ]
    selected = [h[0] for h in banks.values()] + sorted(
        [e for h in banks.values() for e in h[1:]], key=lambda e: -e[0]
    )
    checks = np.zeros((len(ref), 7, 7), bool)
    checks[:, np.arange(7), np.arange(7)] = True
    report = []
    for k, (_, i, j, A, K, c) in enumerate(selected, 1):
        score = Z @ A - z2 @ K + c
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
    fn = a.out / f"{a.depth}_{a.seed}_{a.method}"
    with fn.with_suffix(".csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=report[0].keys())
        wr.writeheader()
        wr.writerows(report)
    return selected


def arguments():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--depth", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--models", type=Path, default=Path("models"))
    ap.add_argument("--method", default="scaled")
    ap.add_argument("--anchors", type=int, default=600)
    a = ap.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    return a


if __name__ == "__main__":
    evaluate(arguments())
