"""Dry Bean transfer: training-only support fitting; development-only evaluation."""

import argparse
import csv
import hashlib
import zipfile
from pathlib import Path
import numpy as np
from scipy.cluster.vq import kmeans2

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


def reference(x, y, h, seed):
    # Match the SelectiveHE starter's one-hidden-layer Adam schedule.
    rng = np.random.default_rng(seed)
    d = x.shape[1]
    k = len(CLASSES)
    p = [
        rng.normal(0, np.sqrt(2 / d), (d, h)),
        np.zeros(h),
        rng.normal(0, np.sqrt(1 / h), (h, k)),
        np.zeros(k),
    ]
    m = [np.zeros_like(t) for t in p]
    s = [np.zeros_like(t) for t in p]
    step = 0
    for epoch in range(100):
        order = rng.permutation(len(x))
        for off in range(0, len(x), 128):
            ii = order[off : off + 128]
            X, Y = x[ii], y[ii]
            W, b, V, v = p
            z = X @ W + b
            h = z.clip(min=0)
            logits = h @ V + v
            prob = np.exp(logits - logits.max(1, keepdims=True))
            prob /= prob.sum(1, keepdims=True)
            prob[np.arange(len(Y)), Y] -= 1
            prob /= len(Y)
            dz = (prob @ V.T) * (z > 0)
            grad = [X.T @ dz + 1e-4 * W, dz.sum(0), h.T @ prob + 1e-4 * V, prob.sum(0)]
            step += 1
            for a, g, mm, ss in zip(p, grad, m, s):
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
    W, b, V, v = [np.rint(t * 65536) / 65536 for t in p]
    return W.T, b, V.T, v


Q = 1 << 24
K = 7
II, JJ = np.where(~np.eye(K, dtype=bool))
WITNESSES = (1, 2, 4, 8, 16, 32)


def centers(z, labels, k):
    sets = []
    for i in range(K):
        x = z[labels == i]
        lab = (
            kmeans2(x, k, iter=30, minit="++", seed=42)[1]
            if k > 1
            else np.zeros(len(x), int)
        )
        sets.append([x[lab == j] if (lab == j).any() else x for j in range(k)])
    return sets


def tangent(z, d):
    # Maximizer of empirical mean certified lower bound among all separable concave quadratic minorants.
    r = np.maximum(np.sqrt(np.mean(z**2, axis=0)), 1e-2)
    return (
        d.clip(min=0) * (np.mean(z, axis=0) > 0) + d.clip(max=0) / 2,
        -d.clip(max=0) / (4 * r),
    )


def compile_head(A, B, D, c):
    # A,B per witness, D directed weight difference, c bias difference.
    a, k, d = [np.rint(x * Q).astype(np.int64) for x in (A, B, D)]
    m = np.maximum(np.maximum(-a, a - d), 0)
    k = np.where((k == 0) & (m > 0), 1, k)
    assert np.all(k >= 0) and np.max(abs(m)) < 2**30
    den = np.maximum(1, 4 * k)
    pen = (m * m + den - 1) // den
    assert np.all(pen * den >= m * m)
    off = np.rint(c * Q).astype(np.int64) - pen.sum(-1)
    return a / Q, k / Q, off / Q


def check(z, W, v, A, B, off, pairs=1):
    # Dyadic inputs and coefficients; exact term products z^2, az,bz^2 and accumulation may round.
    # Bound dot error conservatively using a global magnitude budget. Revisit any uncertain sign.
    n, h = z.shape
    L = z @ A.T - (z * z) @ B.T + off
    err = (
        (2 * h + 10)
        * np.finfo(float).eps
        * (np.abs(z) @ np.abs(A).T + (z * z) @ np.abs(B).T + np.abs(off) + 1)
    )
    assert np.max(err) < 1e-6
    raw = L - 1 / 65536
    uncertain = np.argwhere(np.abs(raw) <= err)
    for i, j in uncertain:
        x = np.rint(z[i] * Q).astype(np.int64).astype(object)
        ai = np.rint(A[j] * Q).astype(np.int64).astype(object)
        bi = np.rint(B[j] * Q).astype(np.int64).astype(object)
        total = (ai @ x) * Q - bi @ (x * x) + round(off[j] * Q) * Q * Q
        raw[i, j] = float(total - Q**3 // 65536) / Q**3
    return raw.reshape(n, 42, pairs).max(2).reshape(n, 7, 6).min(2)


def direct(z, t, zd, W, v, k):
    groups = centers(z, t, k)
    parts = [tangent(xs, W[i] - W[j]) for i, j in zip(II, JJ) for xs in groups[i]]
    A, B = map(np.stack, zip(*parts))
    head = compile_head(
        A, B, np.repeat(W[II] - W[JJ], k, axis=0), np.repeat(v[II] - v[JJ], k)
    )
    return check(zd, W, v, *head, pairs=k), head


def result(h, seed, method, width, nw, outputs, payload, ref, margin):
    pred = margin.argmax(1)
    yes = margin.max(1) > 0
    errors = int(np.sum(yes & (pred != ref)))
    assert errors == 0
    return dict(
        hidden=h,
        seed=seed,
        method=method,
        components=width,
        witnesses=nw,
        outputs=outputs,
        payload_bytes=payload,
        n=len(ref),
        accepted=int(yes.sum()),
        wrong=errors,
    )


def generate(args):
    x, y, xd, yd, mu, sd = read(args.data)
    h = args.width
    seed = args.seed
    W1, b1, W, v = reference(x, y, h, seed)
    z = x @ W1.T + b1
    zd = xd @ W1.T + b1
    t = (z.clip(min=0) @ W.T + v).argmax(1)
    ref = (zd.clip(min=0) @ W.T + v).argmax(1)
    return z, t, zd, W, v, ref


def write_csv(base, rows):
    with base.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)


def args_for():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--output", type=Path, default=Path("results"))
    a = ap.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    if not __debug__:
        raise RuntimeError("Audits must be enabled")
    return a


if __name__ == "__main__":
    args = args_for()
    z, t, zd, W, v, ref = generate(args)
    rows = []
    for k in WITNESSES:
        m, head = direct(z, t, zd, W, v, k)
        row = result(args.width, args.seed, "class_tangent", 42, k, 42 * k, 0, ref, m)
        rows.append(row)
        print(row, flush=True)
    write_csv(args.output / f"direct{args.width}_{args.seed}.csv", rows)
