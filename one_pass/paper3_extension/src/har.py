"""Prospective transfer check. Usage: python har.py fit|seal|score /path/to/har.zip ."""

import numpy as np, os, io, hashlib, sys, csv, json
from pathlib import Path
from zipfile import ZipFile
from scipy.cluster.vq import kmeans2

here = Path(__file__).resolve()
out = here.parents[1] / "har"
src = here.parents[2] / "paper3_pilot" / "src"
sys.path[:0] = [str(src), str(src / "external")]
import drybean as db
from gap20 import Q, fit, compile_head
from gapbank import R, compile_witness, exact_prepare
from gap90 import train_one, compile90, audit

db.CLASSES = list(range(6))
ii, jj = np.where(~np.eye(6, dtype=bool))
seeds = (7, 8, 9)


def load(file, part):
    with ZipFile(file) as outer, ZipFile(
        io.BytesIO(outer.read("UCI HAR Dataset.zip"))
    ) as z:

        def read(s):
            return np.loadtxt(
                io.BytesIO(z.read(f"UCI HAR Dataset/{part}/{s}_{part}.txt"))
            )

        return read("X"), read("y").astype(int) - 1, read("subject").astype(int)


def transform(x, mu, V, sd):
    return np.rint(np.clip((x - mu) @ V / sd, -4, 4) * 256) / 256


def train(x, y, seed):
    W1, b1, W, v = db.reference(x, y, 16, seed)
    z = x @ W1.T + b1
    t = (z.clip(min=0) @ W.T + v).argmax(1)
    clusters = [
        kmeans2(z[t == i], 8, iter=25, minit="++", seed=42)[1] for i in range(6)
    ]
    obj = dict(W1=W1, b1=b1, W=W, v=v)
    checkpoints = list(fit(W, v, z, t))
    for tag, p in [("analytic", checkpoints[0]), ("learned", checkpoints[-1])]:
        A, C, B, E, _ = compile_head(W, v, p)
        F, G = np.vstack([A, -C]) / Q, np.vstack([B, E]) / Q
        H = z @ F.T - z**2 @ G.T
        bank = []
        for it in range(10):
            P = np.vstack(
                [
                    db.one_pair(
                        i,
                        j,
                        (
                            None
                            if it == 0
                            else False if it == 1 else clusters[i] == it - 2
                        ),
                        z,
                        t,
                        H,
                        F,
                        G,
                        W,
                        v,
                    )
                    for i, j in zip(ii, jj)
                ]
            )
            bank.append(compile_witness(P, F, G, W, v, ii, jj))
        obj.update(
            {
                tag + "F": F,
                tag + "G": G,
                tag + "P": np.stack([r[0] for r in bank]),
                tag + "O": np.stack([r[1] for r in bank]),
            }
        )
    for hs in zip(*(train_one(i, W, v, z[t == i]) for i in range(6))):
        pass
    obj["A"], obj["K"], obj["off"] = compile90(W, v, hs)
    np.savez(out / f"model{seed}.npz", **obj)
    print("trained", seed, flush=True)


def seal(file):
    deps = [
        here,
        out / "PROTOCOL.txt",
        out / "pre.npz",
        *[out / f"model{i}.npz" for i in seeds],
        *[
            src / s
            for s in ("external/drybean.py", "gap20.py", "gap90.py", "gapbank.py")
        ],
    ]
    return {
        os.path.relpath(p, out): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in deps
    } | {"UCI-outer-zip": hashlib.sha256(file.read_bytes()).hexdigest()}


def measure(X, y, s, seed):
    m = dict(np.load(out / f"model{seed}.npz"))
    w, b, W, v = [m[k] for k in ("W1", "b1", "W", "v")]
    z = X @ w.T + b
    ref = (z.clip(min=0) @ W.T + v).argmax(1)
    ans = {"accuracy": ref == y}
    sel = np.concatenate([np.where(s == i)[0][:16] for i in np.unique(s)])
    for tag in ["analytic", "learned"]:
        F, G, P, O = [m[tag + a] for a in "FGPO"]
        H, true, diff = exact_prepare(z, F, G, W, v, ii, jj)
        assert np.array_equal(ref, true.argmax(1))
        best = None
        for i, (p, o) in enumerate(zip(P, O)):
            p = p.astype(object)
            l = H @ p.T + o.astype(object) * Q**2
            assert np.all(l <= diff)
            l -= np.abs(p).sum(1) * (Q**3 // 65536)
            best = l if best is None else np.maximum(l, best)
            score = best.reshape(len(X), 6, 5).min(2)
            ok = score.max(1) > 0
            assert np.array_equal(score[ok].argmax(1), ref[ok])
            if i in (0, 1, 9):
                ans[tag + str(i + 1)] = ok
    direct = [m[k] for k in ["A", "K", "off"]]
    ans["direct"], err = audit(z, W, v, direct)
    assert err == 0
    # Save only the predeclared encrypted execution sample, locally, after sealing.
    for key, head in [
        ("learned", np.column_stack([np.zeros(len(F)), F, -G])),
        ("direct", np.column_stack([direct[2], direct[0], -direct[1]]) / Q),
    ]:
        name = f"har{seed}_{key}"
        truth = head[:, 0] + np.hstack([z[sel], z[sel] ** 2]) @ head[:, 1:].T
        with (out / (name + ".case")).open("w") as f:
            print(name, X.shape[1], len(head), 2, len(sel) // 16, file=f)
            for a in (w, b, head, X[sel], truth):
                np.savetxt(f, np.atleast_2d(a), fmt="%.17g")
    np.savez(out / f"decisions{seed}.npz", **ans, ref=ref, subjects=s, sample=sel)
    return ans


def report(s, results):
    people = np.unique(s)
    idx = np.random.default_rng(20261215).integers(
        len(people), size=(20000, len(people))
    )
    byperson = np.array([(s == i).sum() for i in people]) * len(seeds)
    a = {k: np.stack([r[k] for r in results]).astype(int) for k in results[0]}
    for k in ("learned1", "analytic10", "direct"):
        a["gain_vs_" + k] = a["learned10"] - a[k]
    rows = []
    for k, z in a.items():
        v = np.array([z[:, s == i].sum() for i in people])
        samples = (v[idx].sum(1) / byperson[idx].sum(1)) * 100
        l, h = np.percentile(samples, [2.5, 97.5])
        print(k, z.sum(1), z.sum(), z.mean() * 100, l, h, flush=True)
        rows.append(
            dict(
                measure=k,
                n=z.size,
                count=z.sum(),
                pct=z.mean() * 100,
                p025=l,
                p975=h,
                **{f"seed{j}": z[i].sum() for i, j in enumerate(seeds)},
                **{
                    f"subject{j}_pct": 100 * v[i] / byperson[i]
                    for i, j in enumerate(people)
                },
            )
        )
    with (out / "summary.csv").open("w") as f:
        wr = csv.DictWriter(f, fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    assert __debug__
    op, file = sys.argv[1], Path(sys.argv[2])
    if op == "fit":
        x, y, s = load(file, "train")
        mu = x.mean(0)
        V = np.linalg.eigh((x - mu).T @ (x - mu))[1][:, ::-1][:, :32]
        V *= np.sign(V[np.abs(V).argmax(0), np.arange(32)])
        sd = ((x - mu) @ V).std(0)
        np.savez(out / "pre.npz", mu=mu, V=V, sd=sd, subjects=np.unique(s))
        X = transform(x, mu, V, sd)
        for seed in seeds:
            train(X, y, seed)
    elif op == "seal":
        with (out / "freeze.json").open("x") as f:
            json.dump(seal(file), f, indent=2)
    elif op == "score":
        assert seal(file) == json.loads((out / "freeze.json").read_text())
        pre = np.load(out / "pre.npz")
        with (out / "opened.txt").open("x") as f:
            f.write("Scored once after local seal. No external timestamp.\n")
        x, y, s = load(file, "test")
        assert not set(s).intersection(pre["subjects"])
        print("test", x.shape, np.unique(s, return_counts=True))
        X = transform(x, pre["mu"], pre["V"], pre["sd"])
        report(s, [measure(X, y, s, seed) for seed in seeds])
        assert seal(file) == json.loads((out / "freeze.json").read_text())
    else:
        raise ValueError(op)
