"""Sparse client witnesses. Public model binding / signatures outside this pilot payload."""

from gap20 import splits, arr
from gapclient import load_bank
import numpy as np
from pathlib import Path
from zipfile import ZipFile
import json, csv, struct
from prepare import root
from exact import starter_path, release_path, model_for
from time import perf_counter

folder = root / "results" / "sparse"
folder.mkdir(exist_ok=True, parents=True)


def pack(p, off, ids):
    # First 90 rows implicit: L_i - U_j. Other rows carry one index, offset and 20 coefficients.
    return (
        b"GAP1"
        + struct.pack("<I", len(ids))
        + off[:90].astype("<i8").tobytes()
        + b"".join(struct.pack("<Bq20i", int(j % 90), int(off[j]), *p[j]) for j in ids)
    )


def unpack(blob):
    (n,) = struct.unpack_from("<I", blob, 4)
    if blob[:4] != b"GAP1" or len(blob) != 728 + n * 89:
        raise ValueError("bad size")
    a, b = np.where(~np.eye(10, dtype=bool))
    p = np.zeros((90 + n, 20), dtype=np.int64)
    idx = np.arange(90 + n)
    p[:90][np.arange(90), a] = 65536
    p[:90][np.arange(90), b + 10] = -65536
    off = np.zeros(90 + n, dtype=np.int64)
    off[:90] = np.frombuffer(blob[8:728], "<i8")
    for j in range(n):
        i, o, *w = struct.unpack_from("<Bq20i", blob, 728 + 89 * j)
        if i >= 90:
            raise ValueError("bad pair")
        idx[90 + j] = i
        off[90 + j] = o
        p[90 + j] = w
    if np.max(abs(p)) > 3 * 65536 or not np.all((off >= -(2**60)) & (off <= 2**60)):
        raise ValueError("bad payload")
    return p.T.copy(), off, idx


def client(x, table):
    p, o, i = table
    valid = np.all(np.isfinite(x) & (np.abs(x) <= 32768), axis=1)
    v = np.rint(np.where(valid[:, None], x, 0.0) * 2**24).astype(np.int64) @ p + o
    base = v[:, :90].copy()
    np.maximum.at(base.T, i[90:], v[:, 90:].T)
    m = base.reshape(len(v), 10, 9).min(2)
    return np.where(valid & ((m > 0).sum(1) == 1), m.argmax(1), -1)


def greedy(win, y):
    # One uncovered item per (development sample, correct class, rival).
    items = (np.arange(90)[None, :] // 9 == y[:, None]) & ~win[:, :90]
    order = []
    limit = win.shape[1] // 90
    while True:
        gain = (win.reshape(len(y), limit, 90) & items[:, None, :]).sum(0).ravel()
        j = gain.argmax()
        if not gain[j]:
            break
        order.append(j)
        items[:, j % 90] &= ~win[:, j]
    return order


def run(ds, seed):
    m, _ = model_for(ds, seed)
    W, v = [arr(m[k]) for k in ["w2", "b2"]]
    a = json.loads((root / "results" / "compact" / f"{ds}-seed{seed}.json").read_text())
    A, C, B, E = [np.array(a[k]) for k in ("A", "C", "B", "E")]
    p, off = load_bank(root / "results" / "bank" / f"{ds}-seed{seed}.npz")
    p = p.T
    _, dev, val = splits(ZipFile(starter_path), ds)

    def xy(x):
        z = x @ np.array(a["W1"]).T + np.array(a["b1"])
        return np.c_[z @ A.T - (z * z) @ B.T, z @ C.T + (z * z) @ E.T], (
            z.clip(min=0) @ W.T + v
        ).argmax(1)

    u, t = xy(dev)
    x, y = xy(val)
    assert max(abs(u).max(), abs(x).max()) < 32768
    wins = lambda X: np.rint(X * 2**24).astype(np.int64) @ p.T + off > 0
    order = greedy(wins(u), t)
    w = wins(x)
    default = np.arange(90, len(p))

    def coverage(ids):
        joint = w[:, :90].copy()
        for j in ids:
            joint[:, j % 90] |= w[:, j]
        accept = joint.reshape(len(y), 10, 9).all(2)
        assert np.all(accept.sum(1) <= 1)
        assert accept.sum() == accept[np.arange(len(y)), y].sum()
        return int(accept.sum())

    rng = np.random.default_rng(42)
    perms = [rng.permutation(default) for _ in range(20)]
    full = coverage(default)
    he = np.loadtxt(root / "results" / "he" / "packed" / f"{ds}{seed}_gap20.decoded")
    from exact import inputs

    pick = inputs(ds)[-1]
    for kib in [1, 4, 8, 16, 32, 64]:
        n = (kib * 1024 - 728) // 89
        ids = order[:n]
        blob = pack(p, off, ids)
        assert len(blob) <= kib * 1024
        table = unpack(blob)
        lab = client(x, table)
        ok = lab >= 0
        assert np.all(lab[ok] == y[ok]) and ok.sum() == coverage(ids)
        hh = client(he, table)
        passed = hh >= 0
        assert np.all(hh[passed] == y[pick][passed])
        if kib == 16:
            (folder / f"{ds}-seed{seed}.bin").write_bytes(blob)
        yield dict(
            dataset=ds,
            seed=seed,
            kib=kib,
            bytes=len(blob),
            extra=len(ids),
            val=len(y),
            certified=int(ok.sum()),
            ordered=coverage(default[:n]),
            random_mean=np.mean([coverage(v[:n]) for v in perms]),
            full=full,
            he_n=len(he),
            he_certified=int(passed.sum()),
            he_errors=int((hh[passed] != y[pick][passed]).sum()),
        )


if __name__ == "__main__":
    rows = [
        r
        for ds in ("optdigits", "pendigits")
        for seed in [7, 8, 9]
        for r in run(ds, seed)
    ]
    with (folder / "counts.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        if r["kib"] == 16:
            print(r)
