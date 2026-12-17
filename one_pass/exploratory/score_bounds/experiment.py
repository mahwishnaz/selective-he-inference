"""Development-only envelope screen with the original validation subset."""

from pathlib import Path
from fractions import Fraction
import io
import json
import numpy as np
from zipfile import ZipFile

import os

release_path = Path(os.environ["SELECTIVE_RELEASE"])
starter_path = Path(os.environ["SELECTIVE_STARTER"])
parse = np.vectorize(lambda value: float(Fraction(value)), otypes=[float])


def load(dataset):
    with ZipFile(starter_path) as starter:
        with ZipFile(
            io.BytesIO(starter.read("SelectiveHE/data/raw/" + dataset + ".zip"))
        ) as original:
            data = np.loadtxt(
                io.BytesIO(original.read(dataset + ".tra")), delimiter=","
            )
    with ZipFile(release_path) as release:
        base = (
            "selective-he-inference-v1.0.0/SelectiveHE/runs/stage5/"
            + dataset
            + "/seed7/"
        )
        model = json.loads(release.read(base + "model/model.json"))
        profile = json.loads(release.read(base + "model/fast.json"))
    inputs = data[:, :-1] / 16 if dataset == "optdigits" else (data[:, :-1] - 50) / 64
    labels = data[:, -1]
    rng = np.random.default_rng(42)
    roles = [[], [], []]
    for label in np.unique(labels):
        ids = np.flatnonzero(labels == label)
        rng.shuffle(ids)
        train, dev = int(len(ids) * 0.7), int(len(ids) * 0.15)
        for values, idx in zip(
            roles, [ids[:train], ids[train : train + dev], ids[train + dev :]]
        ):
            values.extend(idx.tolist())
    train, dev, val = (np.array(sorted(values)) for values in roles)
    selected = val[
        np.sort(np.random.default_rng(101).choice(len(val), size=128, replace=False))
    ]
    weights, bias, out, bout, lower, upper = (
        parse(model[name]) for name in ["w1", "b1", "w2", "b2", "lower", "upper"]
    )
    coefs = parse(profile["coefficients"])
    hidden = inputs @ weights.T + bias
    true = np.maximum(hidden, 0) @ out.T + bout
    poly = (coefs[:, 0] + hidden * (coefs[:, 1] + hidden * coefs[:, 2])) @ out.T + bout
    assert (
        sum(np.argmax(poly[selected], axis=1) == np.argmax(true[selected], axis=1))
        == ({"optdigits": 121, "pendigits": 111}[dataset])
    )
    left = np.minimum(weights * lower, weights * upper).sum(axis=1) + bias
    right = np.maximum(weights * lower, weights * upper).sum(axis=1) + bias
    return locals()


def benchmark(dataset):
    data = load(dataset)
    hidden, dev, selected, val, true, poly, out, bout, left, right = (
        data[name]
        for name in [
            "hidden",
            "dev",
            "selected",
            "val",
            "true",
            "poly",
            "out",
            "bout",
            "left",
            "right",
        ]
    )
    truth = true.argmax(axis=1)
    pass_pairs = np.full((len(hidden), 10, 10), -np.inf)
    for cand in range(10):
        train = hidden[dev][truth[dev] == cand]
        for opp in range(10):
            if cand == opp:
                pass_pairs[:, cand, opp] = np.inf
                continue
            diff = out[cand] - out[opp]
            center = train.mean(axis=0)
            scales = np.maximum(np.sqrt(np.mean(train**2, axis=0)), 1e-6)
            upper = (hidden + scales) ** 2 / (4 * scales)
            width = np.where(right == left, 1, right - left)
            lower_opt = np.stack(
                [np.zeros_like(train), train, (train - left) * train / width], axis=2
            )
            chosen = np.argmax(lower_opt.mean(axis=0), axis=1)
            lower = np.choose(
                chosen,
                [np.zeros_like(hidden), hidden, (hidden - left) * hidden / width],
            )
            signed = np.where(diff >= 0, lower, upper)
            signed[:, left >= 0] = hidden[:, left >= 0]
            signed[:, right <= 0] = 0
            bound = signed @ diff + bout[cand] - bout[opp]
            assert (bound <= true[:, cand] - true[:, opp] + 1e-9).all()
            pass_pairs[:, cand, opp] = bound
    confidence = pass_pairs.min(axis=2).max(axis=1)
    certified = confidence > 1e-4
    agree = poly.argmax(axis=1) == truth
    print(
        dataset,
        "pair",
        certified[selected].sum(),
        (certified & agree)[selected].sum(),
        certified[val].mean(),
        np.percentile(confidence[val], [5, 25, 50, 75, 95]),
    )
    for offset in ["none", "median", "mean"]:
        center = {
            "none": 0,
            "median": np.median(out, axis=0),
            "mean": np.mean(out, axis=0),
        }[offset]
        weights = out - center
        lower_opt = np.stack(
            [np.zeros_like(hidden), hidden, (hidden - left) * hidden / width], axis=2
        )
        lower = np.choose(
            lower_opt[dev].mean(axis=0).argmax(axis=1), np.moveaxis(lower_opt, -1, 0)
        )
        scale = np.maximum(np.sqrt(np.mean(hidden[dev] ** 2, axis=0)), 1e-6)
        upper = (hidden + scale) ** 2 / (4 * scale)
        for bound in [lower, upper]:
            bound[:, left >= 0] = hidden[:, left >= 0]
            bound[:, right <= 0] = 0
        lo = lower @ np.maximum(weights, 0).T + upper @ np.minimum(weights, 0).T + bout
        hi = upper @ np.maximum(weights, 0).T + lower @ np.minimum(weights, 0).T + bout
        candidates = lo.argmax(axis=1)
        hi[np.arange(len(hidden)), candidates] = -np.inf
        certified = lo.max(axis=1) > hi.max(axis=1) + 1e-4
        assert np.all(candidates[certified] == truth[certified])
        print(
            dataset,
            "interval20",
            offset,
            certified[selected].sum(),
            (certified & agree)[selected].sum(),
            certified[val].mean(),
        )


if __name__ == "__main__":
    for dataset in ["optdigits", "pendigits"]:
        benchmark(dataset)
