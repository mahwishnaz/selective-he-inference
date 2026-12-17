"""Train direct reference control; identical to gap90.py per-class fitter."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from beans import Q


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
