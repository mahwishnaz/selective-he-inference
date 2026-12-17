"""UCI Dry Bean external pilot on TRAIN and DEV only. No automatic data download.
Place this under external/ alongside ../gap20.py, ../gapbank.py, ../gap90.py.
"""

import argparse
import csv
import hashlib
from pathlib import Path
import sys
import zipfile
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.optimize import minimize, LinearConstraint
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gap20 import Q, fit, compile_head
from gapbank import R, compile_witness, exact_prepare
from gap90 import train_one, compile90, audit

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


def one_pair(i, j, cluster, z, t, H, F, G, W, v):
    # A single ordered gap: global fit, or fit to a training cluster of class i.
    d = W[i] - W[j]
    c = v[i] - v[j]
    H0 = H[t == i]
    start = np.zeros(2 * len(W))
    start[i] = 1
    start[j + len(W)] = 1
    if cluster is None:
        return start
    if cluster is not False:
        H0 = H0[cluster]
    if len(H0) == 0:
        return start

    def cost(p):
        a = p @ F
        g = np.maximum(p @ G, 1e-8)
        m = np.maximum(np.maximum(-a, a - d), 0)
        pen = (m * m) / (4 * g)
        slope = np.where(-a > a - d, -1, 1) * m / (2 * g)
        dp = F @ slope - G @ (pen / g)
        pred = H0 @ p + c - pen.sum()
        val = np.logaddexp(0, 0.03 - pred).sum()
        dl = -expit(0.03 - pred)
        return val / len(pred), (H0.T @ dl - dl.sum() * dp) / len(pred)

    opt = minimize(
        cost,
        start,
        method="SLSQP",
        jac=True,
        bounds=[(-3.0, 3.0)] * (2 * len(W)),
        constraints=LinearConstraint(G.T, 1e-4, np.inf),
        options={"maxiter": 180, "ftol": 1e-8},
    )
    p = opt.x
    if np.all(np.isfinite(p)) and np.all(np.rint(p * R) @ G > 0):
        return p
    return start


def exact_accumulate(audit, pq, off, prev):
    H, true, refdiff = audit
    P = pq.astype(object)
    mg = H @ P.T + off.astype(object) * (Q * Q)
    assert (mg <= refdiff).all()
    # Every component is assumed within eta from the exact dyadic head.
    eta_l1 = (Q**3 // 65536) * np.abs(P).sum(1)
    safe = mg - eta_l1
    if prev is not None:
        safe = np.maximum(prev, safe)
    score = safe.reshape(len(H), true.shape[1], true.shape[1] - 1).min(2)
    ok = score.max(1) > 0
    errors = int(np.count_nonzero(score.argmax(1)[ok] != true.argmax(1)[ok]))
    assert errors == 0
    return safe, int(ok.sum()), errors


def run(ds, h, seed, folder):
    x, y, xd, yd, mu, sd = ds
    W1, b1, W, v = reference(x, y, h, seed)
    z = x @ W1.T + b1
    zd = xd @ W1.T + b1
    ref = (zd.clip(min=0) @ W.T + v).argmax(1)
    t = (z.clip(min=0) @ W.T + v).argmax(1)
    k = len(W)
    proto = dict(
        width=h,
        seed=seed,
        n_train=len(x),
        n_dev=len(xd),
        ref_true=int((ref == yd).sum()),
    )
    print("Reference", proto, flush=True)
    for p in fit(W, v, z, t):
        pass
    A, C, B, E, _ = compile_head(W, v, p)
    F = np.vstack([A, -C]) / Q
    G = np.vstack([B, E]) / Q
    H = z @ F.T - z**2 @ G.T
    ii, jj = np.where(~np.eye(k, dtype=bool))
    clusters = [
        kmeans2(z[t == i], 8, iter=25, minit="++", seed=42)[1] for i in range(k)
    ]
    prepared = exact_prepare(zd, F, G, W, v, ii, jj)
    bank = []
    rows = []
    best = None
    for it in range(10):
        P = np.vstack(
            [
                one_pair(
                    i,
                    j,
                    None if it == 0 else False if it == 1 else clusters[i] == it - 2,
                    z,
                    t,
                    H,
                    F,
                    G,
                    W,
                    v,
                )
                for i, j in zip(ii, jj)
            ]
        )
        pq, off = compile_witness(P, F, G, W, v, ii, jj)
        bank.append((pq, off))
        best, count, errors = exact_accumulate(prepared, pq, off, best)
        rows.append(
            dict(
                **proto,
                method="gap14",
                witnesses=it + 1,
                accepted=count,
                disagreements=errors,
            )
        )
        if it in (0, 1, 9):
            print(rows[-1], flush=True)
    file = folder / f"drybean-h{h}-seed{seed}"
    np.savez(
        file.with_suffix(".npz"),
        W1=W1,
        b1=b1,
        W=W,
        v=v,
        mu=mu,
        sd=sd,
        F=F,
        G=G,
        P_q16=np.array([p for p, o in bank]),
        off_q40=np.array([o for p, o in bank]),
    )
    for hs in zip(*(train_one(i, W, v, z[t == i]) for i in range(k))):
        pass
    direct = compile90(W, v, hs)
    ok, errors = audit(zd, W, v, direct)
    rows.append(
        dict(
            **proto,
            method="direct42",
            witnesses=1,
            accepted=int(ok.sum()),
            disagreements=errors,
        )
    )
    print(rows[-1], flush=True)
    with file.with_suffix(".csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("drybean.zip"))
    ap.add_argument("--widths", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--output", type=Path, default=Path("results"))
    a = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Do not disable audit assertions")
    a.output.mkdir(exist_ok=True, parents=True)
    data = read(a.data)
    for h in a.widths:
        run(data, h, a.seed, a.output)
