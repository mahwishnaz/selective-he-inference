"""Exploratory train/dev/validation only. Never reads .tes or test results.
Usage: OPENBLAS_NUM_THREADS=1 python gap20.py --bundle ...zip --release ...zip --output out
Dependencies: NumPy, SciPy. No repository imports, no network or pickle I/O.
"""

import argparse
import csv
import io
import json
import zipfile
from pathlib import Path
from fractions import Fraction
from functools import lru_cache
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp


def fit(W, v, z, t):
    """Train endpoints only, holding the reference model fixed. Each checkpoint is a pilot ablation."""
    n = len(t)
    k, h = W.shape
    rows = np.arange(n)
    zz = z * z
    c = np.median(W, axis=0)
    pos = (W - c).clip(min=0)
    neg = (W - c).clip(max=0)
    s0 = np.array([z[t == i].mean(0) > 0 for i in range(k)])
    s1 = np.broadcast_to((z.mean(0) > 0), W.shape)
    r0 = np.maximum(
        np.array([np.sqrt((z[t == i] ** 2).mean(0)) for i in range(k)]), 0.01
    )
    r1 = np.broadcast_to(np.maximum(np.sqrt(zz.mean(0)), 0.01), W.shape)
    p0 = np.r_[
        (s0 * pos + neg / 2).ravel(),
        (neg * s1 + pos / 2).ravel(),
        (-neg / 4 / r0).ravel(),
        (pos / 4 / r1).ravel(),
    ]
    box = [(-20.0, 20.0)] * 2 * k * h + [(1e-4, 20.0)] * 2 * k * h
    D = W[:, None, :] - W[None, :, :]

    def unpack(p):
        return p.reshape(4, k, h)

    def calc(p):
        A, C, B, E = unpack(p)
        da = A[:, None, :] - C[None, :, :]
        g = B[:, None, :] + E[None, :, :]
        x = (-da).clip(min=0)
        y = (da - D).clip(min=0)
        q = np.maximum(x, y)
        T = q * q / (4 * g)
        off = v[:, None] - v[None, :] - T.sum(2)
        np.fill_diagonal(off, np.inf)
        return A, C, B, E, off, np.where(x > y, -1, 1) * q / (2 * g), -T / g

    def fun(p, mode, temp):
        A, C, B, E, off, Ta, Tg = calc(p)
        lo = z @ A.T - zz @ B.T
        hi = z @ C.T + zz @ E.T
        gap = lo[rows, t, None] - hi + off[t]
        if mode == "rank":
            val = np.logaddexp(0, (0.05 - gap) / temp).sum()
            dl = -expit((0.05 - gap) / temp) / temp
        else:
            tau = max(0.02, temp * 0.15)
            g = -logsumexp(-gap / tau, axis=1) * tau
            w = np.exp((g[:, None] - gap) / tau)
            if mode == "hinge":
                val = np.logaddexp(0, (-g + 0.05) / temp).sum()
                dl = -w * (expit((-g + 0.05) / temp) / temp)[:, None]
            elif mode == "cov":
                score = expit(-g / temp)
                val = score.sum()
                dl = -w * (score * (1 - score) / temp)[:, None]
            else:
                raise ValueError(mode)
        ds = np.zeros_like(dl)
        ds[rows, t] = dl.sum(1)
        prod = np.zeros((k, k))
        np.add.at(prod, t, dl)
        a = prod[:, :, None] * Ta
        gg = prod[:, :, None] * Tg
        dA = ds.T @ z - a.sum(1)
        dC = -dl.T @ z + a.sum(0)
        dB = -ds.T @ zz - gg.sum(1)
        dE = -dl.T @ zz - gg.sum(0)
        grad = np.r_[dA.ravel(), dC.ravel(), dB.ravel(), dE.ravel()]
        return val / n, grad / n

    def step():
        p = np.clip(p0, *np.array(box).T)
        yield p
        for mode, tau in [("rank", 1.0), ("hinge", 0.35), ("cov", 0.8)]:
            opt = minimize(
                fun,
                p,
                jac=True,
                args=(mode, tau),
                method="L-BFGS-B",
                bounds=box,
                options={"maxiter": 500, "maxcor": 20, "ftol": 1e-9},
            )
            if not np.isfinite(opt.fun):
                raise ArithmeticError("Non-finite objective")
            p = opt.x
            yield p

    return step()


Q = 1 << 24


@lru_cache(maxsize=None)
def num(s):
    return float(Fraction(s))


def arr(a):
    return np.vectorize(num, otypes=[float])(a)


def splits(bundle, ds):
    # Read just .tra from the nested official archive. No test data are parsed.
    raw = zipfile.ZipFile(
        io.BytesIO(bundle.read("SelectiveHE/data/raw/" + ds + ".zip"))
    )
    data = np.loadtxt(io.BytesIO(raw.read(ds + ".tra")), delimiter=",")
    X, y = data[:, :-1], data[:, -1].astype(int)
    X = X / 16 if ds == "optdigits" else (X - 50) / 64
    roles = [[], [], []]
    rng = np.random.default_rng(42)
    for i in sorted(set(y)):
        ix = np.flatnonzero(y == i)
        rng.shuffle(ix)
        m = int(0.7 * len(ix))
        s = m + int(0.15 * len(ix))
        for r, ii in zip(roles, [ix[:m], ix[m:s], ix[s:]]):
            r.extend(ii)
    return [X[sorted(r)] for r in roles]


def compile_head(W, v, p):
    # For one preactivation z, compare a*z-K*z^2 to d*ReLU(z).
    # Its residual supremum over both half-lines is max(0,-a,a-d)^2/(4*K).
    # All coefficients dyadic. Exact integer upper rounding for every scalar penalty.
    k, h = W.shape
    for q in (W, v):
        assert np.all(np.rint(q * Q) == q * Q)
    A, C, B, E = np.rint(p.reshape(4, k, h) * Q).astype(np.int64)
    assert (B > 0).all() and (E > 0).all()
    Wq, vq = (np.rint(q * Q).astype(np.int64) for q in (W, v))
    a = A[:, None, :] - C[None, :, :]
    K = B[:, None, :] + E[None, :, :]
    d = Wq[:, None, :] - Wq[None, :, :]
    m = np.maximum(np.maximum(-a, a - d), 0)
    # bounded weights in [-20,20], no overflow for these models
    assert abs(m).max() < 2**30
    pen = (m * m + 4 * K - 1) // (4 * K)
    assert np.all(pen * (4 * K) >= m * m)
    off = vq[:, None] - vq[None, :] - pen.sum(2)
    np.fill_diagonal(off, 0)
    return A, C, B, E, off


def exact_eval(z, W, v, head):
    # Exact integer audit for the ideal polynomial over the dyadic benchmark inputs.
    # s=2^24 covers z exactly: 16-bit affine weights and /16 or /64 preprocessing.
    s = Q
    k, h = W.shape
    assert np.array_equal(np.rint(z * s), z * s)
    Z = np.rint(z * s).astype(np.int64).astype(object)
    zz = Z * Z
    A, C, B, E, off = (o.astype(object) for o in head)
    L = (Z @ A.T) * s - zz @ B.T
    U = (Z @ C.T) * s + zz @ E.T
    pred = L[:, :, None] - U[:, None, :] + off[None, :, :] * (s * s)
    ref = (
        np.maximum(Z, 0) @ np.rint(W * Q).astype(np.int64).astype(object).T
        + np.rint(v * Q).astype(np.int64).astype(object) * s
    ) * s
    refgap = ref[:, :, None] - ref[:, None, :]
    for i in range(k):
        pred[:, i, i] = 0
    assert (pred <= refgap).all()
    for i in range(k):
        pred[:, i, i] = 10**40
    margin = pred.min(2)
    ok = margin.max(1) > 2 * Q * s * s // 65536
    disagreements = int(np.count_nonzero(margin.argmax(1)[ok] != ref.argmax(1)[ok]))
    assert disagreements == 0
    return ok, disagreements


def original(src, z, W, v, profile):
    d = src("model/" + profile + ".json")
    coef = arr(d["coefficients"])
    y = np.zeros_like(z)
    for c in coef.T[::-1]:
        y = y * z + c
    pred = y @ W.T + v
    g = src(
        "experiment/public/"
        + ("precise_global" if profile == "precise" else "global_pair_interval")
        + ".json"
    )
    cor = np.zeros((10, 10))
    for key, (lower, upper) in g["base"]["values"].items():
        i, j = map(int, key.split(","))
        cor[i, j] = -num(lower)
        cor[j, i] = num(upper)
    margin = pred[:, :, None] - pred[:, None, :] - cor[None, :, :]
    for i in range(10):
        margin[:, i, i] = np.inf
    ii = pred.argmax(1)
    return margin[np.arange(len(ii)), ii].min(1) > 2 * num(d["eta"])


def run(bundle, release, output, ds, seed):
    first = next(
        n
        for n in release.namelist()
        if n.endswith(
            "/SelectiveHE/runs/stage5/" + ds + "/seed" + str(seed) + "/model/model.json"
        )
    )
    pref = first[: -len("model/model.json")]

    def src(n):
        return json.loads(release.read(pref + n))

    model = src("model/model.json")
    W1, b1, W, v = [arr(model[key]) for key in ("w1", "b1", "w2", "b2")]
    X = splits(bundle, ds)
    train, dev, val = [x @ W1.T + b1 for x in X]
    t = (train.clip(min=0) @ W.T + v).argmax(1)
    steps = fit(W, v, train, t)
    # Fixed three-stage objective; earlier rounds optional ablations.
    results = []
    for it, p in enumerate(steps):
        head = compile_head(W, v, p)
        for role, z in [("dev", dev), ("val", val)]:
            ok, disagreements = exact_eval(z, W, v, head)
            fast = original(src, z, W, v, "fast")
            precise = original(src, z, W, v, "precise")
            row = dict(
                dataset=ds,
                seed=seed,
                round=it,
                role=role,
                n=len(z),
                fast_old=int(fast.sum()),
                precise_old=int(precise.sum()),
                gap20=int(ok.sum()),
                gap20_plus_precise=int((ok | precise).sum()),
                disagreements=disagreements,
            )
            results.append(row)
            if it == 3:
                print(row, flush=True)
    out = dict(
        schema="gap20-v1",
        dataset=ds,
        seed=seed,
        source_model_id=model["model_id"],
        Q=Q,
        eta=1 / 65536,
        W1=W1.tolist(),
        b1=b1.tolist(),
        **{k: (a / Q).tolist() for k, a in zip(["A", "C", "B", "E", "off"], head)},
    )
    (output / f"{ds}-seed{seed}.json").write_text(json.dumps(out, indent=1))
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--release", required=True, type=Path)
    ap.add_argument("--bundle", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 8, 9])
    ap.add_argument(
        "--datasets",
        nargs="+",
        choices=["optdigits", "pendigits"],
        default=["optdigits", "pendigits"],
    )
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Do not disable the exact audit assertions")
    args.output.mkdir(exist_ok=True, parents=True)
    bundle = zipfile.ZipFile(args.bundle)
    release = zipfile.ZipFile(args.release)
    rows = []
    for s in args.seeds:
        for ds in args.datasets:
            rows.extend(run(bundle, release, args.output, ds, s))
            with (args.output / "counts.csv").open("w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(rows[0]))
                wr.writeheader()
                wr.writerows(rows)
