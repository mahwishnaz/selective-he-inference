import ctypes as ct
from pathlib import Path

import numpy as np
from scipy.cluster.vq import kmeans2

from deep import forward
from environment import require_decoder, require_files
from lift import Q, evaluate, ideal, zref
from train import base, data, load


def signs(z):
    out = []
    for k in (1, 4, 16, 64):
        labels = (
            kmeans2(z[0], k, iter=14, minit="++", seed=42)[1]
            if k > 1
            else np.zeros(len(z[0]), int)
        )
        for j in range(k):
            rows = labels == j
            if np.any(rows):
                out.append(np.concatenate([t[rows].mean(0) > 0 for t in z[1:]]))
    return np.array(out, dtype="u1")


def mix(y, b, S, a=None):
    c = int(b["C"])
    p = int(b["pairs"])
    n = int(b["nodes"])
    a = a or int(b["anchors"])
    assert S.shape == (int(b["anchors"]), n) and a <= len(S)
    P, G, T = [
        np.ascontiguousarray(b[key], dtype=ty)
        for key, ty in [("P", np.int32), ("guard", "i8"), ("T", "i8")]
    ]
    S = np.ascontiguousarray(S, dtype="u1")
    y = np.ascontiguousarray(y, dtype="i8")
    g = np.empty((len(y), p), dtype="i8")
    assert (
        y.shape[1] == P.shape[1]
        and len(P) == len(G) == len(T) == len(S) * (n + p)
        and T.shape[1] == n
    )
    lib = ct.CDLL(str(Path(__file__).with_name("decoder.so")))
    ret = lib.eval_mix(
        len(y),
        a,
        16,
        n,
        p,
        y.shape[1],
        int(b["bits"]),
        *[ct.c_void_p(t.ctypes.data) for t in (y, P, G, T, S, g)],
    )
    if ret:
        raise ArithmeticError(ret)
    win = g.reshape(len(y), c, c - 1).min(2)
    assert np.all((win > 0).sum(1) <= 1)
    return np.where(win.max(1) > 0, win.argmax(1), -1), g


def audit(y, b, S, truth, den, a=None):
    pr, go = evaluate(y, b, a)
    pm, gm = mix(y, b, S, a)
    ii, jj = np.where(~np.eye(int(b["C"]), dtype=bool))
    assert (gm >= go).all()
    assert np.all(gm.astype(object) * (den // Q) <= truth[:, ii] - truth[:, jj])
    assert ((pm < 0) | (pm == truth.argmax(1))).all()
    return pr, pm


def study(ds, d, s):
    x, y, xd, yd = data(ds)
    model = load(ds, d, s)
    z, _ = forward(x, model)
    S = signs(z)
    name = f"{ds}{d}_{s}"
    require_files(
        [base / "results" / (name + ".npz")],
        "Compile the client banks first with src/lift.py.",
    )
    with np.load(base / "results" / (name + ".npz")) as file:
        b = dict(file)
    Z, truth, den = zref(xd, model)
    _, yy = ideal(Z, b)
    pr, pm = audit(yy, b, S, truth, den)
    assert np.array_equal(pr, b["pred"])
    np.savez_compressed(base / "mix" / (name + ".npz"), S=S, pred=pm)
    return ds, d, s, len(pr), int((pr >= 0).sum()), int((pm >= 0).sum()), S.nbytes


if __name__ == "__main__":
    import argparse
    import concurrent.futures as cf
    import csv

    parser = argparse.ArgumentParser(
        description="Share signed intermediate bounds and check dominance."
    )
    parser.add_argument(
        "--dataset", choices=["bean", "optdigits", "pendigits", "all"], default="all"
    )
    args = parser.parse_args()
    tasks = (
        ["bean", "optdigits", "pendigits"] if args.dataset == "all" else [args.dataset]
    )
    require_decoder()
    (base / "mix").mkdir(parents=True, exist_ok=True)
    name = "summary.csv" if args.dataset == "all" else args.dataset + ".csv"
    with cf.ProcessPoolExecutor(6) as ex, (base / "mix" / name).open("w") as f:
        wr = csv.writer(f)
        wr.writerow(
            ["ds", "depth", "seed", "n", "independent", "shared", "extra_bytes"]
        )
        for ft in [
            ex.submit(study, ds, d, s)
            for ds in tasks
            for d in [2, 3, 4, 6]
            for s in [7, 8, 9]
        ]:
            record = ft.result()
            print(record, flush=True)
            wr.writerow(record)
