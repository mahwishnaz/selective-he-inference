"""End-to-end certificates for multilayer ReLU networks through one encrypted quadratic map."""

import csv
import ctypes as ct
import time
from pathlib import Path

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.linalg import qr

from deep import forward
from environment import require_decoder
from train import base, data, load

Q = 1 << 24
R = 1 << 16


def fix(a, s=Q):
    q = np.rint(a * s)
    assert np.array_equal(a * s, q) and np.max(abs(q)) < 2**56
    return q.astype(np.int64)


def i64(a):
    assert np.max(abs(a)) < 2**62
    return np.array(a, dtype=np.int64)


def zref(x, model):
    q = 256
    a = fix(x, q).astype(object)
    for t, (w, b) in enumerate(model):
        z = a @ fix(w, R).T.astype(object) + fix(b, R).astype(object) * q
        q *= R
        if t == 0:
            first = i64(z)
        a = np.maximum(z, 0)
    return first, z, q


def compile_anchor(model, avg, rms):
    # One row per signed hidden residual at layer 2..D, then every directed output gap.
    h = len(model[0][1])
    layers = len(model) - 1
    w, b = model[-1]
    c = len(b)
    ii, jj = np.where(~np.eye(c, dtype=bool))
    n = (layers - 1) * h
    k = n + len(ii)
    A = np.zeros((k, h), dtype="i8")
    K = A.copy()
    B = np.zeros(k, dtype="i8")
    T = np.zeros((k, n), dtype="i8")
    for ell in range(1, layers + 1):
        if ell == layers:
            d = fix(w[ii] - w[jj])
            v = fix(b[ii] - b[jj])
            ix = slice(n, None)
        else:
            sign = np.where(avg[ell] > 0, 1, -1)
            d = fix(model[ell][0]) * sign[:, None]
            v = fix(model[ell][1]) * sign
            ix = slice((ell - 1) * h, ell * h)
        for l in range(ell - 1, 0, -1):
            V, u = model[l]
            T[ix, (l - 1) * h : l * h] = np.maximum(-d, 0)
            p = (d * (avg[l] > 0)).astype(object)
            v = i64(v.astype(object) + (p @ fix(u, R).astype(object)) // R)
            d = i64((p @ fix(V, R).astype(object)) // R)
        # d applies to nonnegative ReLU(z1). Round the actual supporting parabola safely.
        a = np.where(d >= 0, d * (avg[0] > 0), d // 2)
        cur = np.where(d < 0, np.maximum(1, np.rint(-d / (4 * rms))), 0).astype("i8")
        m = np.maximum(0, np.maximum(-a, a - d)).astype(object)
        assert (cur >= 0).all() and ((cur > 0) | (m == 0)).all()
        den = np.maximum(1, 4 * cur.astype(object))
        pen = (m * m + den - 1) // den
        assert np.all(pen * den >= m * m)
        A[ix] = a
        K[ix] = cur
        B[ix] = i64(v.astype(object) - pen.sum(1))
    return A, K, B, T


def compile_bank(model, z, clusters):
    H = z[0].shape[1]
    C = len(model[-1][1])
    n = H * (len(z) - 1)
    bank = []
    for k in clusters:
        labels = (
            kmeans2(z[0], k, iter=14, minit="++", seed=42)[1]
            if k > 1
            else np.zeros(len(z[0]), int)
        )
        for j in range(k):
            rows = labels == j
            if not np.any(rows):
                continue
            avg = [t[rows].mean(0) for t in z]
            rms = np.maximum(0.01, np.sqrt((z[0][rows] ** 2).mean(0)))
            bank.append(compile_anchor(model, avg, rms))
    A, K, B, T = map(np.concatenate, zip(*bank))
    assert np.all(T >= 0)
    # Choose actual leaf polynomials by pivoted QR. No linear independence assumption in guard.
    mat = np.column_stack([A, K]).astype(float) / Q
    _, q, piv = qr(mat.T, mode="economic", pivoting=True)
    rank = int(np.count_nonzero(abs(np.diag(q)) > abs(q[0, 0]) * 1e-12))
    I = piv[:rank]
    p = np.linalg.lstsq(mat[I].T, mat.T, rcond=1e-13)[0].T
    bits = min(30, int(np.floor(np.log2((2**31 - 1) / np.abs(p).max()))))
    assert bits >= 16
    s = 2**bits
    N = np.rint(p * s)
    assert np.max(np.abs(N)) < 2**31
    N = N.astype(np.int32)
    assert np.array_equal(N[I], np.eye(rank, dtype="i8") * s)
    X = N.astype(object)

    def delta(a):
        return X @ a[I].astype(object) - s * a.astype(object)

    # Bound each signed discrepancy on |x|<=4 and round its correction up to Q24.
    # min(0,child) is 1-Lipschitz and monotone. Lower bounds propagate directly.
    w, b = model[0]
    Z = (4 * np.abs(fix(w, R)).sum(1) + abs(fix(b, R))).astype(object)
    err = abs(delta(A)) @ Z * R + np.maximum(-delta(K), 0) @ (Z * Z)
    num = err + (delta(B) + abs(X).sum(1) * 257) * (R**2)
    den = s * R**2
    guard = i64((num + den - 1) // den)
    assert np.all(guard.astype(object) * den >= num)
    assert np.all(guard[I] == 257)
    return dict(
        A=A[I],
        K=K[I],
        B=B[I],
        P=N,
        guard=guard,
        T=T,
        bits=bits,
        anchors=len(bank),
        pairs=C * (C - 1),
        C=C,
        nodes=n,
    )


def ideal(Z, bank):
    Z = Z.astype(object)
    raw = (
        Z @ bank["A"].T.astype(object) * Q
        - (Z * Z) @ bank["K"].T.astype(object)
        + bank["B"].astype(object) * Q**2
    )
    return raw, i64((raw + Q**2 // 2) // Q**2)


def evaluate(y, bank, anchors=None):
    c = int(bank["C"])
    pairs = int(bank["pairs"])
    nodes = int(bank["nodes"])
    leaves = nodes + pairs
    a = anchors or int(bank["anchors"])
    lib = ct.CDLL(str(Path(__file__).with_name("decoder.so")))
    assert a <= int(bank["anchors"]) and y.shape[1] == bank["P"].shape[1]
    P, G, T = [
        np.ascontiguousarray(bank[name], dtype=ty)
        for name, ty in [("P", np.int32), ("guard", "i8"), ("T", "i8")]
    ]
    y = np.ascontiguousarray(y, dtype="i8")
    result = np.empty((len(y), pairs), dtype="i8")
    assert (
        P.shape[0] >= a * leaves
        and G.size == P.shape[0]
        and T.shape == (P.shape[0], nodes)
    )
    rc = lib.eval_deep(
        len(y),
        a,
        leaves,
        nodes,
        pairs,
        y.shape[1],
        int(bank["bits"]),
        *[ct.c_void_p(t.ctypes.data) for t in (y, P, G, T, result)],
    )
    if rc:
        raise ArithmeticError(rc)
    win = result.reshape(len(y), c, c - 1).min(2)
    assert np.all((win > 0).sum(1) <= 1)
    return np.where(win.max(1) > 0, win.argmax(1), -1), result


def py_one(row, bank):
    a = int(bank["anchors"])
    t = bank["T"].astype(object)
    n = int(bank["nodes"])
    p = int(bank["pairs"])
    y = (bank["P"].astype(object) @ row.astype(object)) // (
        1 << int(bank["bits"])
    ) - bank["guard"].astype(object)
    best = None
    for i in range(a):
        w = i * (n + p)
        u = y[w : w + n + p].copy()
        for j in range(n):
            u[j] = min(0, u[j] + (t[w + j, :j] @ u[:j]) // Q)
        score = u[n:] + (t[w + n : w + n + p] @ u[:n]) // Q
        best = score if best is None else np.maximum(score, best)
    return best


def run(ds, d, s, clusters=(1, 4, 16, 64)):
    name = f"{ds}{d}_{s}"
    x, y, xd, yd = data(ds)
    model = load(ds, d, s)
    z, F = forward(x, model)
    Z, truth, den = zref(xd, model)
    ref = truth.argmax(1)
    assert np.max(abs(xd)) <= 4
    start = time.monotonic()
    bank = compile_bank(model, z, clusters)
    fit = time.monotonic() - start
    raw, yy = ideal(Z, bank)
    res = []
    for a in np.cumsum(clusters):
        t = time.monotonic()
        pred, g = evaluate(yy, bank, int(a))
        tm = time.monotonic() - t
        ii, jj = np.where(~np.eye(int(bank["C"]), dtype=bool))
        assert np.all(g.astype(object) * (den // Q) <= truth[:, ii] - truth[:, jj])
        assert (pred[pred >= 0] == ref[pred >= 0]).all()
        count = int(a) * (int(bank["nodes"]) + int(bank["pairs"]))
        payload = sum(bank[key][:count].nbytes for key in ("P", "guard", "T"))
        info = dict(
            ds=ds,
            depth=d,
            seed=s,
            n=len(ref),
            accuracy=int((ref == yd).sum()),
            anchors=a,
            rank=yy.shape[1],
            leaves=count,
            payload=payload,
            accepted=int((pred >= 0).sum()),
            wrong=0,
            fit_s=round(fit, 4),
            gate_ms16=round(tm / len(yd) * 16000, 4),
        )
        print(list(info.values()), flush=True)
        res.append(info)
    assert np.all(py_one(yy[0], bank) == g[0])
    target = base / "results" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(target) + ".npz", **bank, ref=ref, pred=pred)
    with open(str(target) + ".csv", "w") as f:
        wr = csv.DictWriter(f, fieldnames=res[0])
        wr.writeheader()
        wr.writerows(res)


if __name__ == "__main__":
    import argparse
    import concurrent.futures as cf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset", nargs="?", choices=["bean", "optdigits", "pendigits"]
    )
    parser.add_argument("depth", nargs="?", type=int, choices=[2, 3, 4, 6])
    parser.add_argument("seed", nargs="?", type=int, choices=[7, 8, 9])
    args = parser.parse_args()
    if args.depth is not None and args.seed is None:
        parser.error("Provide depth and seed together.")
    require_decoder()
    if args.seed is not None:
        run(args.dataset, args.depth, args.seed)
    else:
        tasks = [args.dataset] if args.dataset else ["bean", "optdigits", "pendigits"]
        with cf.ProcessPoolExecutor(6) as ex:
            for f in [
                ex.submit(run, ds, d, s)
                for ds in tasks
                for d in (2, 3, 4, 6)
                for s in (7, 8, 9)
            ]:
                f.result()
