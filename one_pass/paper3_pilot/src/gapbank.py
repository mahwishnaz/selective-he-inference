"""Compile multiple client witnesses per ordered gap without changing 20 encrypted outputs.
Train-only fitting; independent exact integer audit on dev/validation. Requires gap20.py.
"""

import argparse
import csv
import json
import zipfile
from pathlib import Path
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.optimize import minimize, LinearConstraint
from scipy.special import expit
from gap20 import Q, arr, splits

R = 1 << 16
S = Q * R


def one_pair(i, j, cluster, z, t, H, F, G, W, v):
    # A single ordered gap: global fit, or fit to a training cluster of class i.
    d = W[i] - W[j]
    c = v[i] - v[j]
    H0 = H[t == i]
    start = np.zeros(20)
    start[i] = 1
    start[j + 10] = 1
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
        bounds=[(-3.0, 3.0)] * 20,
        constraints=LinearConstraint(G.T, 1e-4, np.inf),
        options={"maxiter": 180, "ftol": 1e-8},
    )
    p = opt.x
    if np.all(np.isfinite(p)) and np.all(np.rint(p * R) @ G > 0):
        return p
    return start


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


def exact_prepare(x, F, G, W, v, ii, jj):
    # h=[L,-U] with scale Q^3, truth with scale Q^3*R.
    def iq(w):
        return np.rint(w * Q).astype(np.int64).astype(object)

    assert np.array_equal(np.rint(x * Q), x * Q)
    z = iq(x)
    H = (z @ iq(F).T) * Q - (z * z) @ iq(G).T
    true = ((np.maximum(z, 0) @ iq(W).T) + iq(v) * Q) * S
    return H, true, true[:, ii] - true[:, jj]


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
    score = safe.reshape(len(H), 10, 9).min(2)
    ok = score.max(1) > 0
    errors = int(np.count_nonzero(score.argmax(1)[ok] != true.argmax(1)[ok]))
    assert errors == 0
    return safe, int(ok.sum()), errors


def run(ds, seed, bun, rel, base, out, nclusters):
    name = next(
        n
        for n in rel.namelist()
        if n.endswith(
            "/SelectiveHE/runs/stage5/" + ds + "/seed" + str(seed) + "/model/model.json"
        )
    )
    model = json.loads(rel.read(name))
    W1, b1, W, v = [arr(model[key]) for key in ("w1", "b1", "w2", "b2")]
    X = splits(bun, ds)
    z, dev, val = [x @ W1.T + b1 for x in X]
    t = (z.clip(min=0) @ W.T + v).argmax(1)
    root = json.loads((base / f"{ds}-seed{seed}.json").read_text())
    assert root["source_model_id"] == model["model_id"] and root["eta"] == 1 / 65536
    A, C, B, E = (np.array(root[i]) for i in ("A", "C", "B", "E"))
    F = np.vstack([A, -C])
    G = np.vstack([B, E])
    H = z @ F.T - z**2 @ G.T
    ii, jj = np.where(~np.eye(10, dtype=bool))
    clusters = [
        kmeans2(z[t == i], nclusters, iter=25, minit="++", seed=42)[1]
        for i in range(10)
    ]
    audits = {
        role: exact_prepare(x, F, G, W, v, ii, jj)
        for role, x in [("dev", dev), ("val", val)]
    }
    best = {}
    bank = []
    rows = []
    for it in range(nclusters + 2):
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
        p, off = compile_witness(P, F, G, W, v, ii, jj)
        bank.append((p, off))
        for role, audit in audits.items():
            best[role], count, errors = exact_accumulate(audit, p, off, best.get(role))
            info = dict(
                dataset=ds,
                seed=seed,
                role=role,
                clusters=nclusters,
                witnesses=it + 1,
                n=len(audit[0]),
                accepted=count,
                disagreements=errors,
            )
            if it == nclusters + 1:
                print(info, flush=True)
            rows.append(info)
    # Public levels are in row-major (i,j) order excluding diagonal. No class labels, model
    # coefficients, per-input vectors, or membership bits are needed by the client.
    np.savez(
        out / f"{ds}-seed{seed}.npz",
        P_q16=np.array([p for p, o in bank]),
        off_q40=np.array([o for p, o in bank]),
    )
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--release", required=True, type=Path)
    ap.add_argument("--bundle", required=True, type=Path)
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 8, 9])
    ap.add_argument(
        "--datasets",
        nargs="+",
        choices=["optdigits", "pendigits"],
        default=["optdigits", "pendigits"],
    )
    ap.add_argument("--clusters", type=int, default=8)
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Do not disable exact audit assertions")
    args.output.mkdir(exist_ok=True, parents=True)
    b = zipfile.ZipFile(args.bundle)
    r = zipfile.ZipFile(args.release)
    rows = []
    for s in args.seeds:
        for ds in args.datasets:
            rows.extend(run(ds, s, b, r, args.base, args.output, args.clusters))
            with (args.output / "counts.csv").open("w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(rows[0]))
                wr.writeheader()
                wr.writerows(rows)
