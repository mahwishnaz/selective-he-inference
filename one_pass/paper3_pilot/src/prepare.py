"""Prepare packed single-host CKKS inputs strictly from the original validation role."""

from pathlib import Path
import json
from zipfile import ZipFile
import numpy as np
from gap20 import arr, num
import exact as ex
from fractions import Fraction

root = Path(__file__).resolve().parents[1]
out = root / "work"


def make(ds, seed=7):
    model, _ = ex.model_for(ds, seed)
    dev, val, scale, sel = ex.inputs(ds)
    X = val[sel] / scale
    w, b, W, v = [arr(model[k]) for k in ("w1", "b1", "w2", "b2")]
    z = X @ w.T + b
    y = (np.maximum(z, 0) @ W.T + v).argmax(1)
    d = dev / scale @ w.T + b
    dy = np.maximum(d, 0) @ W.T + v
    with ZipFile(ex.release_path) as f:
        pref = f"selective-he-inference-v1.0.0/SelectiveHE/runs/stage5/{ds}/seed{seed}/"
        read = lambda p: json.loads(f.read(pref + p + ".json"))
        for name, gate in [
            ("fast", "global_pair_interval"),
            ("precise", "precise_global"),
        ]:
            a = arr(read("model/" + name)["coefficients"])
            head = np.column_stack(
                [v + W @ a[:, 0]] + [W * a[:, i] for i in range(1, a.shape[1])]
            )
            corr = np.zeros((10, 10))
            for key, (lo, hi) in read("experiment/public/" + gate)["base"][
                "values"
            ].items():
                i, j = map(int, key.split(","))
                corr[i, j] = num(lo)
                corr[j, i] = -num(hi)
            yield ds + str(seed) + "_" + name, X, w, b, z, y, head, corr
    yield ds + str(seed) + "_split", X, w, b, z, y, np.column_stack(
        [np.zeros(16), np.eye(16)]
    ), (W, v)
    for folder, method in [("compact", "gap20"), ("direct", "gap90")]:
        m = json.loads(
            (root / "results" / folder / f"{ds}-seed{seed}.json").read_text()
        )
        assert m["source_model_id"] == model["model_id"]
        A = np.array(m["A"])
        off = np.array(m["off"])
        if method == "gap20":
            h = np.column_stack(
                [
                    np.zeros(20),
                    np.vstack([A, m["C"]]),
                    np.vstack([-np.array(m["B"]), m["E"]]),
                ]
            )
        else:
            h = np.column_stack([off, A, -np.array(m["K"])])
        yield ds + str(seed) + "_" + method, X, w, b, z, y, h, off
    for k in (1, 4, 8):
        h = ex.compile_pair(model, d, dy, k) / ex.PRECISION
        yield ds + str(seed) + f"_env{k}", X, w, b, z, y, h, None


def expected(z, h):
    return (
        h[:, 0]
        + np.hstack([z**i for i in range(1, 1 + (h.shape[1] - 1) // 16)]) @ h[:, 1:].T
    )


def gate(method, score, off):
    eta = 1 / 65536 if method != "precise" else 1 / 1048576
    if method == "split":
        W, v = off
        f = np.maximum(score, 0) @ W.T + v
        g = f[:, :, None] - f[:, None, :] - eta * np.abs(W[:, None] - W[None, :]).sum(2)
        g[:, np.arange(10), np.arange(10)] = np.inf
        return f.argmax(1), g.min(2).max(1) > 0
    if method in ["fast", "precise", "gap20"]:
        L = score[:, :10]
        U = score[:, -10:]
        M = L[:, :, None] - U[:, None, :] + off
        M[:, np.arange(10), np.arange(10)] = np.inf
        val = M.min(2)
        i = val.argmax(1) if method == "gap20" else L.argmax(1)
        return i, val[np.arange(len(i)), i] > 2 * eta
    M = score.reshape(len(score), 10, -1, 9).max(2).min(2)
    return M.argmax(1), M.max(1) > eta


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[7])
    args = ap.parse_args()
    out.mkdir(exist_ok=True)
    for seed in args.seeds:
        for ds in ("optdigits", "pendigits"):
            for name, X, w, b, z, y, h, off in make(ds, seed):
                score = expected(z, h)
                i, ok = gate(name.split("_")[1], score, off)
                print(name, ok.sum(), (i[ok] != y[ok]).sum())
                assert (i[ok] == y[ok]).all()
                with (out / (name + ".case")).open("w") as f:
                    print(
                        name,
                        X.shape[1],
                        len(h),
                        (h.shape[1] - 1) // 16,
                        len(X) // 16,
                        file=f,
                    )
                    for a in (w, b, h, X, score):
                        np.savetxt(f, np.atleast_2d(a), fmt="%.17g")
                    method = name.split("_")[1]
                    if method in ("fast", "precise"):
                        with ZipFile(ex.release_path) as release:
                            p = f"selective-he-inference-v1.0.0/SelectiveHE/runs/stage5/{ds}/seed{seed}/model/"
                            coef = arr(
                                json.loads(release.read(p + method + ".json"))[
                                    "coefficients"
                                ]
                            )
                            W = arr(json.loads(release.read(p + "model.json"))["w2"])
                        np.savetxt(f, coef[:, 1:].T, fmt="%.17g")
                        np.savetxt(f, W, fmt="%.17g")
