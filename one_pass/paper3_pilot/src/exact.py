from fractions import Fraction as Q
from pathlib import Path
import csv
import io
import json
import math
import numpy as np
from zipfile import ZipFile
import os

starter_path = Path(
    os.environ.get("SELECTIVE_STARTER", "3_Selective_HE_Implementation_Bundle.zip")
)
release_path = Path(
    os.environ.get("SELECTIVE_RELEASE", "selective-he-inference-v1.0.0.zip")
)

WEIGHT = 1 << 16
PRECISION = 1 << 24
ETA = Q(1, 65536)
NCLASSES = 10


def numerical(array, scale):
    def parse(value):
        raw = Q(value) * scale
        assert raw.denominator == 1
        return raw.numerator

    return np.vectorize(parse, otypes=[np.int64])(array)


def inputs(dataset):
    with ZipFile(starter_path) as starter:
        with ZipFile(
            io.BytesIO(starter.read("SelectiveHE/data/raw/" + dataset + ".zip"))
        ) as original:
            data = np.loadtxt(
                io.BytesIO(original.read(dataset + ".tra")),
                delimiter=",",
                dtype=np.int64,
            )
    seed = np.random.default_rng(42)
    rows = [[], []]
    for label in np.unique(data[:, -1]):
        indices = np.flatnonzero(data[:, -1] == label)
        seed.shuffle(indices)
        start = int(len(indices) * 0.7)
        last = start + int(len(indices) * 0.15)
        rows[0].extend(indices[start:last])
        rows[1].extend(indices[last:])
    development, validation = (np.array(sorted(values)) for values in rows)
    selected = np.sort(
        np.random.default_rng(101).choice(len(validation), size=128, replace=False)
    )
    offset, scale = (0, 16) if dataset == "optdigits" else (50, 64)
    return (
        data[development, :-1] - offset,
        data[validation, :-1] - offset,
        scale,
        selected,
    )


def model_for(dataset, seed):
    with ZipFile(release_path) as release:
        folder = f"selective-he-inference-v1.0.0/SelectiveHE/runs/stage5/{dataset}/seed{seed}/model/"
        model = json.loads(release.read(folder + "model.json"))
        profile = json.loads(release.read(folder + "fast.json"))
    return model, profile


def exact_hidden(model, x, scale):
    weights = numerical(model["w1"], WEIGHT)
    bias = numerical(model["b1"], WEIGHT)
    return x @ weights.T + scale * bias


def exact_reference(model, hidden, scale):
    weights = numerical(model["w2"], WEIGHT)
    bias = numerical(model["b2"], WEIGHT)
    return np.maximum(hidden, 0) @ weights.T + bias * scale * WEIGHT


def exact_poly(model, profile, hidden, scale):
    base = WEIGHT * scale
    z = hidden.astype(object)
    intercept, slope, square = numerical(profile["coefficients"], PRECISION).T.astype(
        object
    )
    activ = intercept * base**2 + z * (slope * base + square * z)
    return (
        activ @ numerical(model["w2"], WEIGHT).astype(object).T
        + numerical(model["b2"], WEIGHT).astype(object) * PRECISION * base**2
    )


def endpoints(model):
    left = list(map(Q, model["lower"]))
    right = list(map(Q, model["upper"]))
    intervals = []
    for row, bias in zip(model["w1"], model["b1"]):
        items = [
            (Q(weight) * lo, Q(weight) * hi) for weight, lo, hi in zip(row, left, right)
        ]
        intervals.append(
            (Q(bias) + sum(map(min, items)), Q(bias) + sum(map(max, items)))
        )
    return intervals


def class_clusters(samples, count):
    if count == 1:
        return [samples]
    centers = [np.mean(samples, axis=0)]
    for index in range(1, count):
        distance = np.sum(
            (samples[:, None, :] - np.array(centers)[None, :, :]) ** 2, axis=2
        )
        centers.append(samples[distance.min(axis=1).argmax()])
    for _ in range(20):
        distance = np.sum(
            (samples[:, None, :] - np.array(centers)[None, :, :]) ** 2, axis=2
        )
        cluster = distance.argmin(axis=1)
        groups = [samples[cluster == index] for index in range(count)]
        for index, group in enumerate(groups):
            if len(group) == 0:
                largest = np.argmax([len(part) for part in groups])
                source = groups[largest]
                if len(source) <= 1:
                    groups[index] = samples
                else:
                    farthest = np.sum(
                        (source - source.mean(axis=0)) ** 2, axis=1
                    ).argmax()
                    groups[index] = source[farthest : farthest + 1]
                    groups[largest] = np.delete(source, farthest, axis=0)
        new = [group.mean(axis=0) for group in groups]
        if np.array_equal(new, centers):
            break
        centers = new
    return groups


def build_envelopes(intervals, samples, min_scale=Q(1, 8)):
    envelopes = []
    for idx, (left, right) in enumerate(intervals):
        if left >= 0:
            lower = upper = (Q(0), Q(1), Q(0))
        elif right <= 0:
            lower = upper = (Q(0), Q(0), Q(0))
        else:
            values = samples[:, idx]
            mean = np.mean(values)
            moment = np.mean(values**2)
            best = np.argmax(
                [0, mean, (moment - float(left) * mean) / float(right - left)]
            )
            lower = [
                (Q(0), Q(0), Q(0)),
                (Q(0), Q(1), Q(0)),
                (Q(0), -left / (right - left), 1 / (right - left)),
            ][best]
            radius = max(min_scale, Q(round(math.sqrt(moment) * (1 << 16)), 1 << 16))
            upper = (radius / 4, Q(1, 2), 1 / (4 * radius))
        envelopes.append((lower, upper))
    return envelopes


def compile_head(weights, intercept, intervals, envelopes):
    linear = []
    quadratic = []
    constant = intercept
    slack = Q(0)
    for weight, (left, right), (lower, upper) in zip(weights, intervals, envelopes):
        base, first, second = lower if weight >= 0 else upper
        constant += base * weight
        a = round(first * weight * PRECISION)
        b = round(second * weight * PRECISION)
        radius = max(abs(left), abs(right))
        slack += (
            abs(first * weight - Q(a, PRECISION)) * radius
            + abs(second * weight - Q(b, PRECISION)) * radius**2
        )
        linear.append(a)
        quadratic.append(b)
    safe = math.floor((constant - slack) * PRECISION)
    return [safe, *linear, *quadratic]


def compile_pair(model, dev_z, dev_ref, clusters, min_scale=Q(1, 8)):
    intervals = endpoints(model)
    weights = np.array(
        [[Q(value) for value in row] for row in model["w2"]], dtype=object
    )
    bias = list(map(Q, model["b2"]))
    heads = []
    for candidate in range(NCLASSES):
        selected = dev_z[dev_ref.argmax(axis=1) == candidate]
        if not len(selected):
            selected = dev_z
        for group in class_clusters(selected, clusters):
            envelopes = build_envelopes(intervals, group, min_scale)
            for competitor in range(NCLASSES):
                if competitor == candidate:
                    continue
                heads.append(
                    compile_head(
                        weights[candidate] - weights[competitor],
                        bias[candidate] - bias[competitor],
                        intervals,
                        envelopes,
                    )
                )
    return np.array(heads, dtype=np.int64)


def scores(heads, hidden, scale):
    base = WEIGHT * scale
    z = hidden.astype(object)
    inputs = np.column_stack([np.full(len(z), base**2, dtype=object), z * base, z * z])
    return inputs @ heads.astype(object).T, PRECISION * base**2


def evaluate(dataset, seed, counts=(1, 2, 4, 8), min_scale=Q(1, 8)):
    model, profile = model_for(dataset, seed)
    development, validation, scale, pilot = inputs(dataset)
    dev_hidden = exact_hidden(model, development, scale)
    val_hidden = exact_hidden(model, validation, scale)
    dev_ref = exact_reference(model, dev_hidden, scale)
    val_ref = exact_reference(model, val_hidden, scale)
    original = exact_poly(model, profile, val_hidden, scale)
    same = original.argmax(axis=1) == val_ref.argmax(axis=1)
    if seed == 7:
        assert same[pilot].sum() == ({"optdigits": 121, "pendigits": 111}[dataset])
    dev_z = dev_hidden.astype(np.float64) / (WEIGHT * scale)
    for count in counts:
        heads = compile_pair(model, dev_z, dev_ref, count, min_scale)
        values, denom = scores(heads, val_hidden, scale)
        pairwise = values.reshape(len(validation), NCLASSES, count, NCLASSES - 1).max(
            axis=2
        )
        for cand in range(NCLASSES):
            ref_gaps = val_ref[:, cand, None] - np.delete(val_ref, cand, axis=1)
            assert (
                pairwise[:, cand, :]
                <= ref_gaps.astype(object) * (denom // (WEIGHT**2 * scale))
            ).all()
        margins = pairwise.min(axis=2)
        cert = margins.max(axis=1) > 2 * ETA * denom
        assert (margins.argmax(axis=1)[cert] == val_ref.argmax(axis=1)[cert]).all()
        yield dict(
            dataset=dataset,
            seed=seed,
            heads=len(heads),
            dev=len(dev_z),
            validation=len(val_ref),
            accepted=int(cert.sum()),
            rate=round(cert.mean(), 6),
            accepted_128=int(cert[pilot].sum()),
            fast_agrees=int(same.sum()),
            accepted_with_fast=int((cert & same).sum()),
            accepted_128_with_fast=int((cert & same)[pilot].sum()),
            at_guard_0_01=int((margins.max(axis=1) > Q(1, 100) * denom).sum()),
            at_guard_0_1=int((margins.max(axis=1) > Q(1, 10) * denom).sum()),
            max_coeff=float(abs(heads).max() / PRECISION),
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions for the exact audit")
    (Path(__file__).resolve().parents[1] / "results").mkdir(exist_ok=True)
    with (Path(__file__).resolve().parents[1] / "results" / "bounded.csv").open(
        "w"
    ) as target:
        writer = None
        for dataset in ["optdigits", "pendigits"]:
            for seed in [7, 8, 9]:
                for row in evaluate(dataset, seed):
                    if writer is None:
                        writer = csv.DictWriter(target, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    print(
                        row["dataset"],
                        row["seed"],
                        row["heads"],
                        row["accepted"],
                        row["validation"],
                        row["accepted_128"],
                        row["accepted_with_fast"],
                        row["at_guard_0_1"],
                        flush=True,
                    )
