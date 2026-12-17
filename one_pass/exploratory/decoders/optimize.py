"""Early development study. See exploratory/README.txt for scope and inputs."""

from trial import data
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp


def fit(W, v, z, t, learn_center=True, init="median", obj="rank", use_upper=True):
    n = len(t)
    k, h = W.shape
    rows = np.arange(n)
    zz = z * z
    ones = np.ones_like(W)
    c = (
        np.median(W, axis=0)
        if init == "median"
        else W.mean(0)
        if init == "mean"
        else np.zeros(h)
    )
    s0 = np.array([z[t == i].mean(0) > 0 for i in range(k)])
    s1 = np.broadcast_to((z.mean(0) > 0), W.shape)
    r0 = np.maximum(
        np.array([np.sqrt((z[t == i] ** 2).mean(0)) for i in range(k)]), 0.01
    )
    r1 = np.broadcast_to(np.maximum(np.sqrt(zz.mean(0)), 0.01), W.shape)
    p0 = np.r_[s0.ravel(), s1.ravel(), r0.ravel(), r1.ravel(), c]
    costs = []
    Cmax = np.max(abs(W), 0) * 2
    box = [(0, 1)] * 2 * k * h + [(1e-3, 50.0)] * 2 * k * h + list(zip(-Cmax, Cmax))
    if not learn_center:
        box[-h:] = list(zip(c, c))

    def unpack(p):
        sL, sU, rL, rU = p[:-h].reshape(4, k, h)
        c = p[-h:]
        return sL, sU, rL, rU, c

    def transform(p):
        sL, sU, rL, rU, c = unpack(p)
        M = W - c
        pos = M.clip(min=0)
        neg = M.clip(max=0)
        ch = (rL * neg / 4).sum(1) + v
        cl = (rU * pos / 4).sum(1) + v
        return (
            pos * sL + neg / 2,
            neg / (4 * rL),
            ch,
            neg * sU + pos / 2,
            pos / (4 * rU),
            cl,
        )

    def fun(p, mode, temp):
        sL, sU, rL, rU, c = unpack(p)
        M = W - c
        pos = M.clip(min=0)
        neg = M.clip(max=0)
        A, B, b, C, D, d = transform(p)
        lo = z @ A.T + zz @ B.T + b
        hi = z @ C.T + zz @ D.T + d
        hi[rows, t] = -np.inf
        yi = lo[rows, t]
        if mode in ("rank", "top"):
            m = 0.05
            F = np.logaddexp(0, (hi - yi[:, None] + m) / temp)
            du = expit((hi - yi[:, None] + m) / temp) / temp
            val = F.sum()
        else:
            tau = max(0.02, temp * 0.15)
            m = logsumexp(hi / tau, axis=1) * tau
            g = yi - m
            w = np.exp((hi - m[:, None]) / tau)
            if mode == "hinge":
                val = np.logaddexp(0, (-g + 0.05) / temp).sum()
                du = w * (expit((-g + 0.05) / temp) / temp)[:, None]
            elif mode == "cov":
                score = expit(-g / temp)
                val = score.sum()
                du = w * (score * (1 - score) / temp)[:, None]
            else:
                raise Exception()
        dl = np.zeros_like(du)
        dl[rows, t] = -du.sum(1)
        dlz = dl.T @ z
        dlzz = dl.T @ zz
        dl0 = dl.sum(0)[:, None]
        duz = du.T @ z
        duzz = du.T @ zz
        du0 = du.sum(0)[:, None]
        dsL = dlz * pos
        dsU = duz * neg
        drL = (dl0 - dlzz / rL**2) * neg / 4
        drU = (du0 - duzz / rU**2) * pos / 4
        dp = dlz * sL + duzz / (4 * rU) + duz / 2 + du0 * rU / 4
        dn = duz * sU + dlzz / (4 * rL) + dlz / 2 + dl0 * rL / 4
        dc = -np.where(M > 0, dp, dn).sum(0)
        grad = np.r_[dsL.ravel(), dsU.ravel(), drL.ravel(), drU.ravel(), dc]
        return val / n, grad / n

    def assess(p, x):
        A, B, b, C, D, d = transform(p)
        lo = x @ A.T + (x * x) @ B.T + b
        hi = x @ C.T + (x * x) @ D.T + d
        true = x.clip(min=0) @ (W - p[-h:]).T + v
        assert np.all(true >= lo - 1e-8) and np.all(true <= hi + 1e-8)
        cls = lo.argmax(1)
        hi[np.arange(len(x)), cls] = -np.inf
        g = lo.max(1) - hi.max(1)
        assert np.all(cls[g > 0] == true.argmax(1)[g > 0])
        return np.mean(g > 2**-14)

    def step():
        p = p0.copy()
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
                options={"maxiter": 250, "maxcor": 20, "ftol": 1e-8},
            )
            p = opt.x
            yield p

    return step, assess, transform


if __name__ == "__main__":
    for ds in ["optdigits", "pendigits"]:
        W, v, z, t, dev, val = data(ds)
        for c in (False, True):
            step, assess, transform = fit(W, v, z, t, learn_center=c)
            print(ds, c, flush=True)
            for p in step():
                print(np.round([assess(p, x) for x in (z, dev, val)], 4), flush=True)
