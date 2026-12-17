"""Class-gap decoder controls. Fit using the original train role only; audit validation."""

from pathlib import Path
from zipfile import ZipFile
import csv
import io
import json
import os
import sys
import time
import warnings
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.optimize import LinearConstraint, minimize
from scipy.special import expit

HERE = Path(__file__).resolve().parent
PILOT = (
    Path(os.environ.get("MH_PILOT", HERE.parents[1] / "paper3_pilot"))
    .expanduser()
    .resolve()
)
sys.path.insert(0, str(PILOT / "src"))
from gap20 import arr, fit, compile_head, Q
from gapbank import R, S, compile_witness, exact_prepare, exact_accumulate

STARTER = Path(os.environ["SELECTIVE_STARTER"])
RELEASE = Path(os.environ["SELECTIVE_RELEASE"])
ETA = 1 / 65536


def roles(dataset):
    with ZipFile(STARTER) as starter:
        with ZipFile(
            io.BytesIO(starter.read(f"SelectiveHE/data/raw/{dataset}.zip"))
        ) as raw:
            records = np.loadtxt(io.BytesIO(raw.read(dataset + ".tra")), delimiter=",")
    x = records[:, :-1]
    x = x / 16 if dataset == "optdigits" else (x - 50) / 64
    labels = records[:, -1]
    train, val = [], []
    rng = np.random.default_rng(42)
    for label in np.unique(labels):
        ids = np.flatnonzero(labels == label)
        rng.shuffle(ids)
        stop = int(len(ids) * 0.70)
        train.extend(ids[:stop])
        val.extend(ids[stop + int(len(ids) * 0.15) :])
    return x[sorted(train)], x[sorted(val)]


def load(dataset, seed):
    folder = f"selective-he-inference-v1.0.0/SelectiveHE/runs/stage5/{dataset}/seed{seed}/model/"
    with ZipFile(RELEASE) as archive:
        model = json.loads(archive.read(folder + "model.json"))
        profile = json.loads(archive.read(folder + "fast.json"))
    w1, b1, weights, bias = [arr(model[name]) for name in ("w1", "b1", "w2", "b2")]
    lo, hi = arr(model["lower"]), arr(model["upper"])
    left = np.minimum(w1 * lo, w1 * hi).sum(axis=1) + b1
    right = np.maximum(w1 * lo, w1 * hi).sum(axis=1) + b1
    train, val = roles(dataset)
    z, u = train @ w1.T + b1, val @ w1.T + b1
    oracle = (np.maximum(z, 0) @ weights.T + bias).argmax(axis=1)
    clusters = [
        kmeans2(z[oracle == cand], 8, iter=25, minit="++", seed=42)[1]
        for cand in range(10)
    ]
    alpha = arr(profile["coefficients"])
    return z, u, oracle, weights, bias, clusters, left, right, alpha


def compress(weights, z, oracle, clusters, weighted):
    ideal = []
    for cand in range(10):
        samples = z[oracle == cand]
        diff = weights[cand] - np.delete(weights, cand, axis=0)
        pos, neg = np.maximum(diff, 0), np.minimum(diff, 0)
        subsets = [samples] + [samples[clusters[cand] == index] for index in range(8)]
        for group in subsets:
            if len(group) == 0:
                group = samples
            radius = np.maximum(np.sqrt(np.mean(group**2, axis=0)), 0.125)
            linear = pos * (group.mean(axis=0) > 0) + neg / 2
            ideal.append(np.column_stack([linear, -neg / (4 * radius)]))
    features = np.column_stack([z, z**2])
    scale = (
        np.maximum(np.sqrt(np.mean(features**2, axis=0)), 0.125)
        if weighted
        else np.ones(32)
    )
    target = np.vstack(ideal) * scale
    anchor = np.r_[np.zeros(16), np.ones(16) / 16]
    unit = anchor * scale / np.linalg.norm(anchor * scale)
    residual = target - np.outer(target @ unit, unit)
    rows = np.linalg.svd(residual, full_matrices=False)[2][:19]
    row_scale = np.maximum(np.max(np.abs(target @ rows.T), axis=0) / 1.5, 0.01)
    transform = np.vstack([row_scale[:, None] * rows / scale, anchor])
    compiled = np.rint(transform * Q) / Q
    return compiled[:, :16], compiled[:, 16:]


def basis(method, weights, bias, z, oracle, clusters):
    if method in ("svd", "weighted"):
        return compress(weights, z, oracle, clusters, method == "weighted")
    if method == "analytic":
        initial = next(fit(weights, bias, z, oracle))
        first, second, pos, neg, _ = compile_head(weights, bias, initial)
        return np.vstack([first, -second]) / Q, np.vstack([pos, neg]) / Q
    if method == "rival":
        centered = weights - np.median(weights, axis=0)
        pos, neg = np.maximum(centered, 0), np.minimum(centered, 0)
        ranks = (np.maximum(z, 0) @ weights.T + bias).argsort(axis=1)
        winners = [z[oracle == i] for i in range(10)]
        rivals = [z[np.any(ranks[:, -3:-1] == i, axis=1)] for i in range(10)]
        signs = lambda groups: np.stack(
            [np.mean(group, axis=0) > 0 for group in groups]
        )
        rms = lambda groups: np.maximum(
            np.stack([np.mean(group**2, axis=0) ** 0.5 for group in groups]), 0.01
        )
        first = np.vstack(
            [signs(winners) * pos + neg / 2, -(signs(rivals) * neg) - pos / 2]
        )
        second = np.clip(
            np.vstack([-neg / (4 * rms(winners)), pos / (4 * rms(rivals))]), 1e-4, 20.0
        )
        return np.rint(first * Q) / Q, np.rint(second * Q) / Q
    if method == "energy":
        center = weights - np.median(weights, axis=0)
        first = np.vstack([center, np.zeros_like(center)])
        second = np.vstack([np.zeros_like(center), np.abs(center) + (1 / 32)])
        return np.rint(first * Q) / Q, np.rint(second * Q) / Q
    if method == "block":
        first = np.vstack([np.eye(16), np.zeros((4, 16))])
        second = np.vstack([np.zeros((16, 16)), np.repeat(np.eye(4), 4, axis=1)])
        return first, second
    if method == "random":
        rng = np.random.default_rng(20261215)
        first = rng.normal(size=(20, 16)) / 4
        second = np.abs(rng.normal(size=(20, 16))) / 16
        first[-1] = 0
        second[-1] = 1 / 8
        return np.rint(first * Q) / Q, np.rint(second * Q) / Q
    raise ValueError(method)


def warm_start(method, cand, rival, weights):
    init = np.zeros(20)
    if method in ("analytic", "rival"):
        init[cand] = 1
        init[rival + 10] = 1
    elif method == "energy":
        init[cand] = 0.5
        init[rival] = -0.5
        init[10:] = 0.005
    elif method == "block":
        init[:16] = np.clip(0.5 * (weights[cand] - weights[rival]), -3, 3)
        init[16:] = 0.05
    elif method == "random":
        init[-1] = 0.4
    elif method in ("svd", "weighted"):
        init[-1] = 0.4
    return init


def witness(start, inputs, F, G, diff, bias):
    def loss(p):
        linear = p @ F
        curvature = np.maximum(p @ G, 1e-8)
        excursion = np.maximum(np.maximum(-linear, linear - diff), 0)
        penalty = excursion**2 / (4 * curvature)
        derivative = (
            np.where(-linear > linear - diff, -1, 1) * excursion / (2 * curvature)
        )
        gradient = F @ derivative - G @ (penalty / curvature)
        gap = inputs @ p + bias - penalty.sum()
        dloss = -expit(0.03 - gap)
        return np.logaddexp(0, 0.03 - gap).mean(), (
            inputs.T @ dloss - dloss.sum() * gradient
        ) / len(gap)

    if not len(inputs):
        return start, False
    result = minimize(
        loss,
        start,
        jac=True,
        method="SLSQP",
        bounds=[(-3, 3)] * len(start),
        constraints=LinearConstraint(G.T, 1e-4, np.inf),
        options={"maxiter": 180, "ftol": 1e-8},
    )
    if np.isfinite(result.x).all() and np.all(np.rint(result.x * R) @ G > 0):
        return result.x, bool(result.success)
    return start, False


def run(dataset, seed, method):
    start_time = time.monotonic()
    z, u, oracle, weights, bias, clusters, left, right, alpha = load(dataset, seed)
    if method == "learned_replay":
        file = PILOT / "results" / "compact" / f"{dataset}-seed{seed}.json"
        stored = json.loads(file.read_text())
        F = np.vstack([stored["A"], -np.array(stored["C"])])
        G = np.vstack([stored["B"], stored["E"]])
    else:
        F, G = basis(method, weights, bias, z, oracle, clusters)
    responses = z @ F.T - z**2 @ G.T
    ii, jj = np.where(~np.eye(10, dtype=bool))
    training_by_class = [responses[oracle == cand] for cand in range(10)]
    audit = exact_prepare(u, F, G, weights, bias, ii, jj)
    best = None
    all_rows = []
    for layer in range(10):
        P = []
        failures = 0
        for cand, rival in zip(ii, jj):
            row = warm_start(
                "analytic" if method == "learned_replay" else method,
                cand,
                rival,
                weights,
            )
            group = training_by_class[cand]
            if layer > 1:
                group = group[clusters[cand] == layer - 2]
            if layer:
                row, success = witness(
                    row,
                    group,
                    F,
                    G,
                    weights[cand] - weights[rival],
                    bias[cand] - bias[rival],
                )
                failures += int(not success)
            P.append(row)
        pq, off = compile_witness(np.vstack(P), F, G, weights, bias, ii, jj)
        best, passed, wrong = exact_accumulate(audit, pq, off, best)
        all_rows.append(
            dict(
                dataset=dataset,
                seed=seed,
                method=method,
                scalar_outputs=20,
                witnesses=layer + 1,
                val_n=len(u),
                certified=passed,
                disagreements=wrong,
                solver_not_success=failures,
                elapsed=round(time.monotonic() - start_time, 2),
            )
        )
    save(dataset, seed, method, all_rows)


def save(dataset, seed, method, rows):
    with (HERE / f"{dataset}-{seed}-{method}.csv").open("w") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(
        dataset,
        seed,
        method,
        [row["certified"] for row in rows],
        rows[-1]["elapsed"],
        flush=True,
    )


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), sys.argv[3])
