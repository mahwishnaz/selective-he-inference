"""Pairwise direct baseline: 90 scalar lower bounds, optimized independently by target class.
Reuses training-split-only reader and exact dyadic constants from gap20.py. These heads are
server-side. Never release independent quadratic components to the client.
"""

from gap20 import arr, splits, Q
import argparse
import csv
import json
import zipfile
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp


def train_one(i, W, v, z):
    # For each rival j: d>0 uses affine lower d*s*z; d<0 uses d*(z+r)^2/(4*r).
    # Here K=-d/(4r)>0 for d<0. Coefficients optimize jointly against all rivals.
    k, h = W.shape
    js = np.arange(k) != i
    d = W[i] - W[js]
    vgap = v[i] - v[js]
    pos = d.clip(min=0)
    neg = d.clip(max=0)
    rms = np.maximum(np.sqrt((z * z).mean(0)), 1e-2)
    s0 = np.broadcast_to((z.mean(0) > 0), d.shape).astype(float)
    p0 = np.where(d >= 0, s0, (-neg / (4 * rms)).clip(min=1e-5)).ravel()
    box = [(0.0, 1.0) if j >= 0 else (1e-5, 20.0) for j in d.ravel()]
    zz = z * z

    def coeff(p):
        P = p.reshape(d.shape)
        a = pos * P + neg / 2
        K = np.where(d < 0, P, 0.0)
        return a, K

    def fun(p, mode, temp):
        a, K = coeff(p)
        R = np.where(d < 0, K, 1.0)
        T = neg**2 / (16 * R)
        pred = z @ a.T - zz @ K.T + vgap - T.sum(1)
        if mode == "rank":
            obj = np.logaddexp(0, (0.05 - pred) / temp).sum()
            dl = -expit((0.05 - pred) / temp) / temp
        else:
            tau = max(0.02, temp * 0.15)
            g = -logsumexp(-pred / tau, axis=1) * tau
            w = np.exp((g[:, None] - pred) / tau)
            if mode == "hinge":
                obj = np.logaddexp(0, (-g + 0.05) / temp).sum()
                dl = -w * (expit((-g + 0.05) / temp) / temp)[:, None]
            elif mode == "cov":
                score = expit(-g / temp)
                obj = score.sum()
                dl = -w * (score * (1 - score) / temp)[:, None]
            else:
                raise ValueError(mode)
        grad = np.where(
            d >= 0, (dl.T @ z) * pos, -dl.T @ zz + dl.sum(0)[:, None] * T / R
        )
        return obj / len(z), grad.ravel() / len(z)

    p = p0
    yield coeff(p)
    for mode, tau in [("rank", 1.0), ("hinge", 0.35), ("cov", 0.8)]:
        opt = minimize(
            fun,
            p,
            jac=True,
            args=(mode, tau),
            method="L-BFGS-B",
            bounds=box,
            options={"maxiter": 350, "maxcor": 20, "ftol": 1e-9},
        )
        if not np.isfinite(opt.fun):
            raise ArithmeticError("Non-finite objective")
        p = opt.x
        yield coeff(p)


def compile90(W, v, heads):
    k, h = W.shape
    assert np.all(np.rint(W * Q) == W * Q) and np.all(np.rint(v * Q) == v * Q)
    rows, cols = np.where(~np.eye(k, dtype=bool))
    A, K = (np.rint(np.vstack(i) * Q).astype(np.int64) for i in zip(*heads))
    D = np.rint((W[rows] - W[cols]) * Q).astype(np.int64)
    m = np.maximum(np.maximum(-A, A - D), 0)
    assert np.all((K > 0) | (m == 0)) and (K >= 0).all()
    assert abs(m).max() < 2**30
    denom = np.maximum(1, 4 * K)
    penalty = (m * m + denom - 1) // denom
    assert np.all(penalty * denom >= m * m)
    off = np.rint((v[rows] - v[cols]) * Q).astype(np.int64) - penalty.sum(1)
    return A, K, off


def audit(z, W, v, head):
    k, h = W.shape
    rows, cols = np.where(~np.eye(k, dtype=bool))
    s = Q
    assert np.array_equal(np.rint(z * s), z * s)
    Z = np.rint(z * s).astype(np.int64).astype(object)
    A, K, off = (a.astype(object) for a in head)
    lower = (Z @ A.T) * s - (Z * Z) @ K.T + off * (s * s)
    ref = (
        np.maximum(Z, 0) @ np.rint(W * Q).astype(np.int64).astype(object).T
        + np.rint(v * Q).astype(np.int64).astype(object) * s
    ) * s
    assert np.all(lower <= ref[:, rows] - ref[:, cols])
    margin = lower.reshape(len(z), k, k - 1).min(2)
    ok = margin.max(1) > Q * s * s // 65536
    errors = int(np.count_nonzero(margin.argmax(1)[ok] != ref.argmax(1)[ok]))
    assert errors == 0
    return ok, errors


def run(bundle, release, output, ds, seed):
    name = next(
        n
        for n in release.namelist()
        if n.endswith(
            "/SelectiveHE/runs/stage5/" + ds + "/seed" + str(seed) + "/model/model.json"
        )
    )
    model = json.loads(release.read(name))
    W1, b1, W, v = [arr(model[key]) for key in ("w1", "b1", "w2", "b2")]
    X = splits(bundle, ds)
    train, dev, val = [x @ W1.T + b1 for x in X]
    t = (train.clip(min=0) @ W.T + v).argmax(1)
    iters = [train_one(i, W, v, train[t == i]) for i in range(len(W))]
    rows = []
    for it, hs in enumerate(zip(*iters)):
        head = compile90(W, v, hs)
        for role, z in [("dev", dev), ("val", val)]:
            ok, errors = audit(z, W, v, head)
            row = dict(
                dataset=ds,
                seed=seed,
                round=it,
                role=role,
                n=len(z),
                gap90=int(ok.sum()),
                disagreements=errors,
            )
            rows.append(row)
            if it == 3:
                print(row, flush=True)
    out = dict(
        schema="gap90-v1",
        dataset=ds,
        seed=seed,
        source_model_id=model["model_id"],
        Q=Q,
        eta=1 / 65536,
        W1=W1.tolist(),
        b1=b1.tolist(),
        **{k: (a / Q).tolist() for k, a in zip(["A", "K", "off"], head)},
    )
    (output / f"{ds}-seed{seed}.json").write_text(json.dumps(out, indent=1))
    return rows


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
        raise RuntimeError("Do not disable exact audit assertions")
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
