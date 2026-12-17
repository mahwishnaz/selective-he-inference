"""10-output pilot from a train-fitted 20-output head. No official test rows."""

from pathlib import Path
import sys
import argparse
import csv
import json
import zipfile
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.optimize import minimize, LinearConstraint
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gap20 import arr, splits, Q
from gapbank import compile_witness, exact_prepare, exact_accumulate, R


def operate(ds, seed, args, bun, rel):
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
    root = json.loads((args.base / f"{ds}-seed{seed}.json").read_text())
    assert root["source_model_id"] == model["model_id"]
    A, C, B, E = (np.array(root[i]) for i in ("A", "C", "B", "E"))
    F0 = np.vstack([A, -C])
    G0 = np.vstack([B, E])
    H0 = z @ F0.T - z**2 @ G0.T
    anchor = np.ones(20) / np.sqrt(20)
    if args.mode == "pca":
        Hc = (H0 - H0.mean(0)) @ (np.eye(20) - np.outer(anchor, anchor))
        directions = np.linalg.svd(Hc, full_matrices=False)[2][:9]
    elif args.mode == "class":
        directions = np.hstack([np.eye(10), -np.eye(10)]) / np.sqrt(2)
        directions = np.linalg.qr((directions[:9] - directions[9]).T)[0].T
    T = np.vstack([directions, anchor])
    F = np.rint(T @ F0 * Q) / Q
    G = np.rint(T @ G0 * Q) / Q
    assert (G[-1] > 1e-4).all()
    H = z @ F.T - z**2 @ G.T
    ids, js = np.where(~np.eye(10, dtype=bool))
    audits = {
        role: exact_prepare(x, F, G, W, v, ids, js)
        for role, x in [("dev", dev), ("val", val)]
    }
    clusters = [
        kmeans2(z[t == i], 8, iter=25, minit="++", seed=42)[1] for i in range(10)
    ]

    def one(i, j, it):
        X = H[t == i]
        if it > 0:
            X = X[clusters[i] == it - 1]
        d = W[i] - W[j]
        bias = v[i] - v[j]
        x0 = np.zeros(10)
        x0[-1] = 1.0

        def cost(p):
            a = p @ F
            k = np.maximum(p @ G, 1e-8)
            m = np.maximum(np.maximum(-a, a - d), 0)
            pen = m * m / (4 * k)
            grad = F @ (np.where(-a > a - d, -1, 1) * m / (2 * k)) - G @ (pen / k)
            gap = X @ p + bias - pen.sum()
            dl = -expit(0.03 - gap)
            return np.logaddexp(0, 0.03 - gap).mean(), (
                X.T @ dl - grad * dl.sum()
            ) / len(X)

        if len(X) == 0:
            return x0
        r = minimize(
            cost,
            x0,
            method="SLSQP",
            jac=True,
            bounds=[(-3.0, 3.0)] * 10,
            constraints=LinearConstraint(G.T, 1e-4, np.inf),
            options={"maxiter": 180, "ftol": 1e-8},
        )
        return r.x if np.all(np.rint(r.x * R) @ G > 0) else x0

    best = {}
    bank = []
    rows = []
    for it in range(9):
        P = np.vstack([one(i, j, it) for i, j in zip(ids, js)])
        pq, off = compile_witness(P, F, G, W, v, ids, js)
        bank.append((pq, off))
        for role, audit in audits.items():
            best[role], count, err = exact_accumulate(audit, pq, off, best.get(role))
            row = dict(
                dataset=ds,
                seed=seed,
                role=role,
                mode=args.mode,
                witnesses=it + 1,
                n=len(audit[0]),
                accepted=count,
                disagreements=err,
            )
            rows.append(row)
            if it == 8:
                print(row, flush=True)
    file = args.output / f"{ds}-{args.mode}-seed{seed}"
    np.savez(
        file.with_suffix(".npz"),
        F=F,
        G=G,
        P_q16=np.array([p for p, o in bank]),
        off_q40=np.array([o for p, o in bank]),
    )
    with file.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=Path("results"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 8, 9])
    ap.add_argument(
        "--datasets",
        nargs="+",
        choices=["optdigits", "pendigits"],
        default=["optdigits", "pendigits"],
    )
    ap.add_argument("--mode", choices=["pca", "class"], default="pca")
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Do not disable audit assertions")
    args.output.mkdir(exist_ok=True, parents=True)
    b = zipfile.ZipFile(args.bundle)
    r = zipfile.ZipFile(args.release)
    for seed in args.seeds:
        for ds in args.datasets:
            operate(ds, seed, args, b, r)
