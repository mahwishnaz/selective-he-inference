"""Early development study. See exploratory/README.txt for scope and inputs."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "paper3_pilot" / "src"))
from gap20 import arr, splits
import numpy as np
import json
import zipfile
import argparse
from scipy.optimize import minimize, LinearConstraint
from scipy.cluster.vq import kmeans2
from scipy.special import expit


def evaluate(ds, seed, bun, rel, base):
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
    A, C, B, E = (np.array(root[i]) for i in ("A", "C", "B", "E"))
    F = np.vstack([A, -C])
    G = np.vstack([B, E])
    H = z @ F.T - z**2 @ G.T
    iidx, jidx = np.where(~np.eye(10, dtype=bool))
    clusters = [
        kmeans2(z[t == i], 4, iter=25, minit="++", seed=42)[1] for i in range(10)
    ]

    def one_pair(i, j):
        d = W[i] - W[j]
        c = v[i] - v[j]
        I = t == i
        H0 = H[I]
        start = np.zeros(20)
        start[i] = 1
        start[j + 10] = 1

        def cost(p, temp):
            a = p @ F
            g = np.maximum(p @ G, 1e-8)
            m = np.maximum(np.maximum(-a, a - d), 0)
            pen = (m * m) / (4 * g)
            slope = np.where(-a > a - d, -1, 1) * m / (2 * g)
            dp = F @ slope - G @ (pen / g)
            pred = H0 @ p + c - pen.sum()
            val = np.logaddexp(0, (0.03 - pred) / temp).sum()
            dl = -expit((0.03 - pred) / temp) / temp
            return val / len(pred), (H0.T @ dl - dl.sum() * dp) / len(pred)

        yield start
        p = start
        for cluster in (-1, 0, 1, 2, 3):
            p = start
            H0 = H[I] if cluster == -1 else H[I][clusters[i] == cluster]
            tau = 1.0
            bnd = [(-3.0, 3.0) for _ in p]
            opt = minimize(
                cost,
                p,
                args=(tau,),
                method="SLSQP",
                jac=True,
                bounds=bnd,
                constraints=LinearConstraint(G.T, 1e-4, np.inf),
                options={"maxiter": 180, "ftol": 1e-8},
            )
            if np.all(opt.x @ G > 0):
                p = opt.x
            yield p

    seqs = [one_pair(i, j) for i, j in zip(iidx, jidx)]
    best = {}
    for it, ps in enumerate(zip(*seqs)):
        P = np.vstack(ps)
        a = P @ F
        g = P @ G
        m = np.maximum(np.maximum(-a, a - W[iidx] + W[jidx]), 0)
        off = v[iidx] - v[jidx] - (m * m / (4 * g)).sum(1)
        for name, x in [("dev", dev), ("val", val)]:
            T = x @ F.T - x**2 @ G.T
            mg = T @ P.T + off
            truth = x.clip(min=0) @ W.T + v
            assert np.all(mg <= truth[:, iidx] - truth[:, jidx] + 1e-8)
            mg -= np.sum(abs(P), 1) / 65536
            best[name] = np.maximum(best.get(name, -np.inf), mg)
            rate = lambda a: np.mean(a.reshape(len(x), 10, 9).min(2).max(1) > 0)
            print(
                ds,
                seed,
                it,
                name,
                round(rate(mg), 4),
                round(rate(best[name]), 4),
                flush=True,
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument(
        "--base",
        "--output",
        dest="output",
        type=Path,
        required=True,
        help="Existing directory of fitted compact JSON heads",
    )
    args = ap.parse_args()
    b = zipfile.ZipFile(args.bundle)
    r = zipfile.ZipFile(args.release)
    for ds in ("optdigits", "pendigits"):
        evaluate(ds, 7, b, r, args.output)
