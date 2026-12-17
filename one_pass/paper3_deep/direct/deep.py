"""Train-only Dry Bean ReLU references; holdout rows skipped before parsing."""

import hashlib
import zipfile

import numpy as np

SHA = "0a64eff5be87f48c3dbbfc0a12a56c5d5b5167ef8e61cd45d69b3e7c7130c06f"
N = 13611
CLASSES = ["SEKER", "BARBUNYA", "BOMBAY", "CALI", "HOROZ", "SIRA", "DERMASON"]


def read(zip_path):
    if hashlib.sha256(zip_path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Wrong archive")
    idx = np.random.default_rng(20261215).permutation(N)
    T, D = int(0.7 * N), int(0.15 * N)
    roles = np.full(N, -1)
    roles[idx[:T]] = 0
    roles[idx[T : T + D]] = 1
    values = [[], []]
    with zipfile.ZipFile(zip_path) as archive:
        with archive.open("DryBeanDataset/Dry_Bean_Dataset.arff") as f:
            for line in f:
                if line.strip().lower() == b"@data":
                    break
            ix = 0
            for line in f:
                if not line.strip():
                    continue
                role = roles[ix]
                ix += 1
                if role < 0:
                    continue  # do not decode or parse holdout values
                a = line.decode("ascii").strip().split(",")
                assert len(a) == 17
                values[role].append([float(v) for v in a[:-1]] + [CLASSES.index(a[-1])])
    assert ix == N
    train, dev = map(np.array, values)
    mu = train[:, :16].mean(0)
    sd = train[:, :16].std(0)

    def pre(d):
        x = np.rint(np.clip((d[:, :16] - mu) / sd, -4, 4) * 256) / 256
        return x, d[:, 16].astype(int)

    return *pre(train), *pre(dev), mu, sd


def reference(x, y, depth, seed, width=16):
    rng = np.random.default_rng(seed)
    sizes = [x.shape[1]] + [width] * depth + [len(CLASSES)]
    p = []
    for layer, (n, m) in enumerate(zip(sizes, sizes[1:])):
        p.extend(
            [
                rng.normal(0, np.sqrt((2 if layer < depth else 1) / n), (n, m)),
                np.zeros(m),
            ]
        )
    first = [np.zeros_like(t) for t in p]
    second = [np.zeros_like(t) for t in p]
    step = 0
    for epoch in range(100):
        order = rng.permutation(len(x))
        for off in range(0, len(x), 128):
            ix = order[off : off + 128]
            h = [x[ix]]
            z = []
            for layer in range(depth):
                z.append(h[-1] @ p[2 * layer] + p[2 * layer + 1])
                h.append(np.maximum(0, z[-1]))
            out = h[-1] @ p[-2] + p[-1]
            delta = np.exp(out - out.max(1, keepdims=True))
            delta /= delta.sum(1, keepdims=True)
            delta[np.arange(len(ix)), y[ix]] -= 1
            delta /= len(ix)
            grad = [None] * len(p)
            for layer in range(depth, -1, -1):
                grad[2 * layer] = h[layer].T @ delta + 1e-4 * p[2 * layer]
                grad[2 * layer + 1] = delta.sum(0)
                if layer:
                    delta = (delta @ p[2 * layer].T) * (z[layer - 1] > 0)
            step += 1
            for a, g, mm, ss in zip(p, grad, first, second):
                mm *= 0.9
                mm += 0.1 * g
                ss *= 0.999
                ss += 0.001 * g * g
                a -= (
                    0.01
                    / (1 + 0.01 * epoch)
                    * (mm / (1 - 0.9**step))
                    / (np.sqrt(ss / (1 - 0.999**step)) + 1e-8)
                )
    return [
        (np.rint(w * 65536).T / 65536, np.rint(b * 65536) / 65536)
        for w, b in zip(p[::2], p[1::2])
    ]


def forward(x, model):
    z = []
    for w, b in model[:-1]:
        z.append(x @ w.T + b)
        x = np.maximum(z[-1], 0)
    W, v = model[-1]
    return z, x @ W.T + v
