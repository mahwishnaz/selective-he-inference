"""Early development study. See exploratory/README.txt for scope and inputs."""

from pathlib import Path
from trial import data
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp


def fit(W, v, z, t, obj="rank", pinit=None, positive=True):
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
    if pinit is not None:
        p0 = pinit.copy()
    box = [(-20.0, 20.0)] * 2 * k * h + [(1e-4, 20.0)] * 2 * k * h
    D = W[:, None, :] - W[None, :, :]

    def unpack(p):
        return p.reshape(4, k, h)

    def calc(p, grad=False):
        A, C, B, E = unpack(p)
        da = A[:, None, :] - C[None, :, :]
        g = B[:, None, :] + E[None, :, :]
        x = (-da).clip(min=0)
        y = (da - D).clip(min=0)
        q = np.maximum(x, y)
        T = q * q / (4 * g)
        off = v[:, None] - v[None, :] - T.sum(2)
        np.fill_diagonal(off, np.inf)
        if not grad:
            return A, C, B, E, off
        return A, C, B, E, off, np.where(x > y, -1, 1) * q / (2 * g), -T / g

    def fun(p, mode, temp):
        A, C, B, E, off, Ta, Tg = calc(p, True)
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
                raise Exception()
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

    def assess(p, x):
        A, C, B, E, off = calc(p)
        lo = x @ A.T - x**2 @ B.T
        hi = x @ C.T + x**2 @ E.T
        true = x.clip(min=0) @ W.T + v
        gap = lo[:, :, None] - hi[:, None, :] + off
        truegap = true[:, :, None] - true[:, None, :]
        for i in range(k):
            truegap[:, i, i] = np.inf
        assert np.all(gap <= truegap + 1e-8)
        cls = gap.min(2).argmax(1)
        g = gap.min(2).max(1)
        assert np.all(cls[g > 0] == true.argmax(1)[g > 0])
        return np.mean(g > 2**-14)

    def step():
        p = np.maximum(p0, np.array([i[0] for i in box]))
        yield p
        for mode, tau in [
            (obj, 1.0),
            ("hinge", 0.35),
            ("cov", 0.8),
            ("cov", 0.25),
            ("cov", 0.08),
            ("cov", 0.02),
        ]:
            opt = minimize(
                fun,
                p,
                jac=True,
                args=(mode, tau),
                method="L-BFGS-B",
                bounds=box,
                options={"maxiter": 500, "maxcor": 20, "ftol": 1e-9},
            )
            p = opt.x
            yield p

    return step, assess, calc


if __name__ == "__main__":
    for ds in ["optdigits", "pendigits"]:
        W, v, z, t, dev, val = data(ds)
        step, assess, transform = fit(W, v, z, t)
        print(ds, flush=True)
        for it, p in enumerate(step()):
            print(it, np.round([assess(p, x) for x in (z, dev, val)], 4), flush=True)
            results = Path(__file__).parent / "results"
            results.mkdir(exist_ok=True)
            np.save(results / (ds + "-p" + str(it)), p)
