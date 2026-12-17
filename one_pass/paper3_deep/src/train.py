"""Train ReLU references with a fixed schedule; never read any official digit test role."""

import io
import zipfile
from pathlib import Path

import numpy as np

from deep import forward, read, reference
from environment import require_files, required_path

base = Path(__file__).resolve().parents[1]


def data(ds):
    if ds == "bean":
        return read(required_path("BEAN_ZIP"))[:4]
    assert ds in ("optdigits", "pendigits")
    with zipfile.ZipFile(required_path("SELECTIVE_STARTER")) as outer:
        with zipfile.ZipFile(
            io.BytesIO(outer.read("SelectiveHE/data/raw/" + ds + ".zip"))
        ) as z:
            t = np.loadtxt(io.BytesIO(z.read(ds + ".tra")), delimiter=",")
    y = t[:, -1].astype(int)
    x = t[:, :-1] / 16 if ds == "optdigits" else (t[:, :-1] - 50) / 64
    rng = np.random.default_rng(42)
    train = []
    val = []
    for cls in range(10):
        ii = np.flatnonzero(y == cls)
        rng.shuffle(ii)
        n = int(0.7 * len(ii))
        m = int(0.15 * len(ii))
        train.extend(ii[:n])
        val.extend(ii[n + m :])
    train.sort()
    val.sort()
    return x[train], y[train], x[val], y[val]


def model_path(ds, d, s):
    return base / "models" / f"{ds}{d}_{s}.npz"


def load(ds, d, s):
    require_files(
        [model_path(ds, d, s)], "Train references first with python3 src/train.py."
    )
    with np.load(model_path(ds, d, s)) as p:
        return [(p[f"w{i}"], p[f"b{i}"]) for i in range(d + 1)]


def train(ds, d, s):
    x, y, u, v = data(ds)
    m = reference(x, y, d, s, classes=int(y.max()) + 1)
    z, log = forward(u, m)
    dst = model_path(ds, d, s)
    dst.parent.mkdir(exist_ok=True, parents=True)
    np.savez(
        dst,
        **{
            k + str(i): a
            for i, layer in enumerate(m)
            for k, a in zip(("w", "b"), layer)
        },
    )
    orig = base / "direct" / "models" / f"model{d}_{s}.npz"
    if ds == "bean" and orig.exists():
        p = np.load(orig)
        q = np.load(dst)
        assert all(np.array_equal(p[k], q[k]) for k in p)
    print(ds, d, s, len(y), len(v), int((log.argmax(1) == v).sum()), flush=True)


if __name__ == "__main__":
    import argparse
    import concurrent.futures as cf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", choices=["bean", "optdigits", "pendigits", "all"], default="all"
    )
    args = parser.parse_args()
    tasks = (
        ["bean", "optdigits", "pendigits"] if args.dataset == "all" else [args.dataset]
    )
    if "bean" in tasks:
        required_path("BEAN_ZIP")
    if any(ds != "bean" for ds in tasks):
        required_path("SELECTIVE_STARTER")
    with cf.ProcessPoolExecutor(6) as ex:
        futs = [
            ex.submit(train, ds, d, s)
            for ds in tasks
            for d in (2, 3, 4, 6)
            for s in (7, 8, 9)
        ]
        for f in futs:
            f.result()
