"""Frozen quantitative controls adapted from the exploratory GAP and rank pilots."""

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.linalg import qr
from scipy.optimize import LinearConstraint, minimize
from scipy.special import expit, logsumexp

CLASSES = (1, 2, 3, 4, 5, 7)
K = len(CLASSES)
Q = 1 << 24
R = 1 << 16
S = Q * R
WQ = R
TQ = S
II, JJ = np.where(~np.eye(K, dtype=bool))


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


def compile_witness(P, F, G, W, v, ii, jj):
    # F, G, W and v are dyadic with denominator Q. Convert p to denominator R.
    # A and K have denominator S=R*Q. Use arbitrary precision for m^2 and ceiling.
    def iq(w):
        return np.rint(w * Q).astype(np.int64).astype(object)

    assert all(np.all(np.rint(x * Q) == x * Q) for x in (F, G, W, v))
    Pq = np.rint(P * R).astype(np.int64).astype(object)
    a = Pq @ iq(F)
    g = Pq @ iq(G)
    assert np.all(g > 0)
    d = iq(W[ii] - W[jj]) * R
    m = np.maximum(np.maximum(-a, a - d), 0)
    pen = (m * m + 4 * g - 1) // (4 * g)
    assert (pen * 4 * g >= m * m).all()
    off = iq(v[ii] - v[jj]) * R - pen.sum(1)
    assert max(abs(off)) < 2**63
    return Pq.astype(np.int32), off.astype(np.int64)


def compile_candidate(A, B, D, c):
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


def candidates(x, seed=42):
    # Cluster centroids plus deterministic single-row anchors.
    cen = [x.mean(0)]
    rms = [np.sqrt(np.mean(x**2, 0))]
    for k in (2, 4, 8, 16, 32, 64, 128):
        if len(x) < k:
            continue
        lab = kmeans2(x, k, iter=12, minit="++", seed=seed)[1]
        for r in range(k):
            rows = x[lab == r]
            if len(rows):
                cen.append(rows.mean(0))
                rms.append(np.sqrt(np.mean(rows**2, 0)))
    idx = np.random.default_rng(seed).choice(len(x), min(len(x), 360), replace=False)
    return np.vstack([cen, x[idx]]), np.maximum(np.vstack([rms, np.abs(x[idx])]), 0.01)


def pool(m, r, d, c):
    a = d.clip(min=0) * (m > 0) + d.clip(max=0) / 2
    k = -d.clip(max=0) / (4 * r)
    return compile_candidate(a, k, d, c)


def select(xt, head, weights=None):
    A, B, b = head
    gains = xt @ A.T - (xt**2) @ B.T + b
    # An obligation for row x and rival j is covered when some witness scores > eta.
    coverage = (gains > 1 / 65536).astype(float)
    live = np.ones(len(xt))
    if weights is None:
        weights = np.ones(len(xt))
    choice = []
    for it in range(72):
        scores = (weights * live) @ coverage
        best = np.argmax(scores)
        if it > 0 and scores[best] <= 0:
            break
        choice.append((float(scores[best]), int(best)))
        live *= 1 - coverage[:, best]
    return choice


def sparse_model(z, t, W, v):
    table = {}
    for i in range(K):
        x = z[t == i]
        m, r = candidates(x)
        for j in range(K):
            if i == j:
                continue
            head = pool(m, r, W[i] - W[j], v[i] - v[j])
            key = (i, j)
            sel = select(x, head)
            table[key] = [(g, key, *[a[u] for a in head]) for g, u in sel]
    first = [s[0] for s in table.values()]
    rest = sorted([r for s in table.values() for r in s[1:]], key=lambda a: -a[0])
    return first + rest


def iq(x, q):
    assert np.array_equal(np.rint(x * q), x * q)
    return np.rint(x * q).astype(np.int64).astype(object)


def compile_basis(W1, b1, items):
    pair = np.array([(i, j) for gain, (i, j), a, b, c in items])
    A, B, c = [np.array(a) for a in zip(*[it[2:] for it in items])]
    # All target certificates g_i(x) = L_i*x - B_i*(z*z) + e_i. Exact integer numerators.
    Lq = iq(A, Q) @ iq(W1, WQ)
    eq = iq(A, Q) @ iq(b1, WQ) + iq(c, Q) * WQ
    Bq = iq(B, Q)
    M = np.column_stack([Lq.astype(float) / TQ, B])
    _, R, piv = qr(M.T, mode="economic", pivoting=True)
    rank = int((abs(np.diag(R)) > abs(R[0, 0]) * 1e-12).sum())
    piv = piv[:rank]
    others = np.setdiff1d(np.arange(len(items)), piv)
    # Keep basis even when the byte cap truncates non-basis witnesses.
    P = np.linalg.lstsq(M[piv].T, M[others].T, rcond=1e-13)[0].T
    bits = min(30, int(np.floor(np.log2((2**31 - 1) / np.max(abs(P))))))
    assert bits >= 16
    S = 1 << bits
    N = np.rint(P * S).astype(np.int64)
    assert np.max(abs(N)) < 2**31
    N = N.astype(object)
    # Supremum correction over x in [-4,4]^d. With N/2^bits multiplying each basis output,
    # E = decoded_ideal - original = dL*x - dB*(z*z) + dc. Bound E from ABOVE and subtract it.
    dL = N @ Lq[piv] - S * Lq[others]
    dB = N @ Bq[piv] - S * Bq[others]
    dc = N @ eq[piv] - S * eq[others]
    zmax = 4 * np.abs(iq(W1, WQ)).sum(1) + np.abs(iq(b1, WQ))
    # denominator S*Q*WQ^2; ceiling to Q40, including eta and a Q24 guard for client rounding
    err = 4 * np.abs(dL).sum(1) * WQ + np.maximum(-dB, 0) @ (zmax * zmax)
    upper = err + dc * WQ
    guard = np.abs(N).sum(1) * (Q // 65536 + 1) * WQ**2
    penalty = (upper + guard + S * WQ - 1) // (S * WQ)
    assert np.all(penalty * S * WQ >= upper + guard)
    assert np.max(abs(penalty)) < 2**63
    info = dict(
        rank=rank,
        nfeatures=W1.shape[1],
        nlatent=W1.shape[0],
        n_total=len(items),
        rank_z2=int(np.linalg.matrix_rank(B)),
        rank_affine=int(np.linalg.matrix_rank(M[:, : W1.shape[1]])),
        rank_z_z2=int(np.linalg.matrix_rank(np.column_stack([A, B]))),
        qbits=bits,
        max_l1=float(np.max(abs(N).sum(1)) / S),
        mean_l1=float(np.mean(abs(N).sum(1)) / S),
        max_rounding_bound=float(np.max(err) / (S * Q * WQ**2)),
        mean_rounding_bound=float(np.mean(err.astype(float) / (S * Q * WQ**2))),
    )
    return (
        (A, B, c),
        pair,
        piv,
        others,
        N.astype(np.int32),
        penalty.astype(np.int64),
        info,
    )
