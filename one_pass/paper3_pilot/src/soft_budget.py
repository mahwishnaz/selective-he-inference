"""Post hoc, diminishing returns surrogate; fixed protocol. No validation-based fitting."""

from budget import *


def sequence(raw, y, hard=False):
    # Score development and train rows. sum_{x,j} max_{t in S} u(L_ijt), a monotone
    # submodular surrogate, not actual reference coverage (a conjunction).
    # Only a small submatrix per class needs to be considered.
    order = []
    for i in range(10):
        x = raw[y == i]
        utility = np.clip(
            0.5 + x.reshape(len(x), 10, 10, 9)[:, :, i, :] / 4.0, 0.0, 1.0
        )
        if hard:
            utility = (x.reshape(len(x), 10, 10, 9)[:, :, i, :] > 0).astype(float)
        for j in range(9):
            block = utility[:, :, j]
            best = block[:, 0]
            used = [0]
            for _ in range(9):
                gain = np.maximum(0, block - best[:, None]).sum(0)
                gain[used] = -1
                k = int(gain.argmax())
                used.append(k)
                order.append((gain[k], 90 * k + i * 9 + j))
                best = np.maximum(best, block[:, k])
    # Groups have disjoint sample-rival items: merge descending local gains.
    return [v[1] for v in sorted(order, key=lambda v: (-v[0], v[1]))]


def trial(ds, seed):
    m, _ = model_for(ds, seed)
    W, v = [arr(m[k]) for k in ("w2", "b2")]
    a = json.loads((root / "results" / "compact" / f"{ds}-seed{seed}.json").read_text())
    A, C, B, E = [np.array(a[k]) for k in ("A", "C", "B", "E")]
    p, off = load_bank(root / "results" / "bank" / f"{ds}-seed{seed}.npz")
    p = p.T
    tr, dev, val = splits(ZipFile(starter_path), ds)

    def xy(x):
        z = x @ np.array(a["W1"]).T + np.array(a["b1"])
        return np.c_[z @ A.T - (z * z) @ B.T, z @ C.T + (z * z) @ E.T], (
            z.clip(min=0) @ W.T + v
        ).argmax(1)

    u, t = xy(np.vstack([tr, dev]))
    x, y = xy(val)
    assert np.abs(u).max() < 32768
    raw = (np.rint(u * 2**24).astype(np.int64) @ p.T + off) / 2**40
    order = sequence(raw, t)
    matched_hard = sequence(raw, t, hard=True)
    dev_only = sequence(raw[-len(dev):], t[-len(dev):])
    assert len(order) == 810 and len(set(order)) == 810
    # Additional control: global layer first, random remaining rows.
    rng = np.random.default_rng(42)
    control = [
        np.r_[np.arange(90, 180), rng.permutation(np.arange(180, 900))]
        for _ in range(20)
    ]
    wins = (np.rint(x * 2**24).astype(np.int64) @ p.T + off) > 0

    def count(ids):
        w = wins[:, :90].copy()
        for j in ids:
            w[:, j % 90] |= wins[:, j]
        return int(w.reshape(len(y), 10, 9).all(2).any(1).sum())

    for kib in (1, 4, 8, 16, 32, 64):
        n = (kib * 1024 - 728) // 89
        ids = order[:n]
        blob = pack(p, off, ids)
        lab = client(x, unpack(blob))
        ok = lab >= 0
        assert np.all(lab[ok] == y[ok]) and ok.sum() == count(ids)
        if kib == 16:
            (folder / f"{ds}-seed{seed}-soft.bin").write_bytes(blob)
        yield dict(
            dataset=ds,
            seed=seed,
            kib=kib,
            val=len(y),
            bytes=len(blob),
            accepted=int(ok.sum()),
            matched_hard=count(matched_hard[:n]),
            soft_dev=count(dev_only[:n]),
            base_then_random=np.mean([count(row[:n]) for row in control]),
        )


if __name__ == "__main__":
    rows = [
        r
        for ds in ("optdigits", "pendigits")
        for seed in (7, 8, 9)
        for r in trial(ds, seed)
    ]
    with (folder / "soft.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for row in rows:
        if row["kib"] == 16:
            print(row)
