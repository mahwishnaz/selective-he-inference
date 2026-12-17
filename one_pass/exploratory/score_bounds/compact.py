from experiment import load
import numpy as np


def bounds(data, subset):
    hidden, left, right = (data[name] for name in ["hidden", "left", "right"])
    stable = (left >= 0) | (right <= 0)
    width = np.where(stable, 1, right - left)
    lower_options = np.stack(
        [np.zeros_like(hidden), hidden, (hidden - left) * hidden / width], axis=2
    )
    lower = np.choose(
        lower_options[subset].mean(axis=0).argmax(axis=1),
        np.moveaxis(lower_options, -1, 0),
    )
    scale = np.maximum(np.sqrt(np.mean(hidden[subset] ** 2, axis=0)), 1e-6)
    upper = (hidden + scale) ** 2 / (4 * scale)
    for bound in [lower, upper]:
        bound[:, left >= 0] = hidden[:, left >= 0]
        bound[:, right <= 0] = 0
    return lower, upper


def evaluate(data, offset, conditioned=True, upper_mode="all", group_count=1):
    hidden, dev, true, poly, out, bout = (
        data[name] for name in ["hidden", "dev", "true", "poly", "out", "bout"]
    )
    truth = true.argmax(axis=1)
    weights = out - offset
    cand_order = np.argsort(true[dev], axis=1)
    lo = np.zeros((len(hidden), 10))
    hi = np.zeros_like(lo)
    lower, upper = bounds(data, dev)
    for cand in range(10):
        if conditioned:
            lower, upper = bounds(data, dev[truth[dev] == cand])
        lo[:, cand] = (
            lower @ np.maximum(weights[cand], 0)
            + upper @ np.minimum(weights[cand], 0)
            + bout[cand]
        )
        subset = {
            "all": np.ones(len(dev), dtype=bool),
            "other": truth[dev] != cand,
            "2nd": cand_order[:, -2] == cand,
            "3rd": (cand_order[:, -3:-1] == cand).any(axis=1),
        }[upper_mode]
        lower, upper = bounds(data, dev[subset])
        hi[:, cand] = (
            upper @ np.maximum(weights[cand], 0)
            + lower @ np.minimum(weights[cand], 0)
            + bout[cand]
        )
    candidates = lo.argmax(axis=1)
    hi[np.arange(len(hidden)), candidates] = -np.inf
    cert_gap = lo.max(axis=1) - hi.max(axis=1)
    cert = cert_gap > 1e-4
    assert np.all(candidates[cert] == truth[cert])
    return cert_gap


def summary(data, gap):
    selected, dev, val, poly, true = (
        data[name] for name in ["selected", "dev", "val", "poly", "true"]
    )
    cert = gap > 1e-4
    agree = poly.argmax(axis=1) == true.argmax(axis=1)
    return f"{cert[dev].mean():.3f} {cert[selected].sum()}/128 orig={(cert & agree)[selected].sum()}/128 all={cert[val].sum()}/{len(val)} ({cert[val].mean():.3f})"


if __name__ == "__main__":
    for dataset in ["optdigits", "pendigits"]:
        data = load(dataset)
        out = data["out"]
        for offset in [0, 0.25, 0.5, 0.75, 1]:
            for mode in ["all", "other", "2nd", "3rd"]:
                gap = evaluate(data, np.quantile(out, offset, axis=0), True, mode)
                print(dataset, offset, mode, summary(data, gap))
