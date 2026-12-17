"""Exact integer compiler for the selected anchor-defect pilot.
Only the frozen owner compiler uses weights, masks or radii. Client receives no model/trunk.
"""

import csv

import numpy as np
from supports import arguments, candidate_moments
from surrogate import data, features

Q = 1 << 24
S = 1 << 16


def q16(x):
    assert np.array_equal(np.rint(x * S), x * S)
    return np.rint(x * S).astype(np.int64).astype(object)


def geometry(model, mom, rmin):
    masks = mom[:, 0] > 0
    radii = (
        np.rint(np.maximum(np.sqrt(mom[:, 1]), rmin) * S)
        .astype(np.int64)
        .astype(object)
    )
    assert np.all(radii > 0)
    n = model[0][0].shape[1]
    h = np.broadcast_to(
        np.column_stack([np.eye(n, dtype=int), np.zeros(n, dtype=int)]).astype(object),
        (len(mom), n, n + 1),
    )
    affine = []
    for layer, (V, b) in enumerate(model[:-1]):
        U = q16(V) @ h
        U[:, :, -1] += q16(b) * int(S**layer)
        affine.append(U)
        h = masks[:, layer, :, None] * U
    return masks, radii, affine, h


def compile_target(model, i, j, pack):
    masks, radii, affine, h = pack
    W, v = model[-1]
    depth = len(model) - 1
    d = q16(W[i] - W[j])
    n = h.shape[2]
    terms = np.zeros((len(h), n, n), dtype=object)
    # common denominator = Q*S^(2*depth)
    terms[:, -1, :] = (d @ h) * (Q * S ** (depth - 1))
    terms[:, -1, -1] += int(q16(np.array([v[i] - v[j]]))[0]) * (
        Q * S ** (2 * depth - 1)
    )
    lo = hi = np.broadcast_to(d, (len(h), len(d)))
    for layer in range(depth - 1, -1, -1):
        mu = masks[:, layer]
        U = affine[layer]
        neg = np.minimum(0, lo)
        pos = np.maximum(0, hi) * mu
        r = radii[:, layer]
        den = 4 * r * S ** (depth - layer - 1)
        # k >= -min(0,lower adjoint)/(4*r), rounded conservatively upward.
        kk = (-neg * Q + den - 1) // den
        assert np.all(kk * den >= -neg * Q)
        T = U * (1 - 2 * mu[:, :, None].astype(int)).astype(object)
        T[:, :, -1] += r * S**layer
        terms -= (T.transpose(0, 2, 1) @ (kk[:, :, None] * T)) * S ** (
            2 * (depth - layer - 1)
        )
        if layer:
            V = q16(model[layer][0])
            lo = neg @ np.maximum(0, V) + pos @ np.minimum(0, V)
            hi = neg @ np.minimum(0, V) + pos @ np.maximum(0, V)
    ii, jj = np.triu_indices(n)
    co = terms[:, ii, jj] + terms[:, jj, ii] * (ii != jj)
    D = S ** (2 * depth)
    rounded = (co + D // 2) // D
    # deduct the worst possible increase after rounding over the clipped cube.
    maxfeat = np.where(ii == n - 1, 1, 4) * np.where(jj == n - 1, 1, 4)
    safety = (np.abs(rounded * D - co) @ maxfeat.astype(object) + D - 1) // D
    rounded[:, -1] -= safety
    assert np.max(np.abs(rounded)) < 2**62
    return rounded.astype(np.int64)


def exact_mat(X, C):
    # X features have denominator 2^16, C coefficients denominator 2^24.
    m = np.max(np.abs(X))
    size = np.abs(C.astype(object)).sum(1) * int(m)
    small = size < 2**63
    if np.all(small):
        return X @ C.T
    raw = (X @ np.where(small[:, None], C, 0).T).astype(object)
    raw[:, ~small] = X.astype(object) @ C[~small].T
    return raw


def exactref(x, model):
    H = np.rint(x * 256).astype(np.int64).astype(object)
    den = 256
    for layer, (V, b) in enumerate(model):
        den *= S
        H = H @ q16(V).T + q16(b) * (den // S)
        if layer != len(model) - 1:
            H = np.maximum(0, H)
    return H, den


def exact(a):
    model, x, z, t, xd, ref, yd = data(a)
    X = features(xd)
    fn = a.out / f"surrogate_{a.depth}_{a.seed}_{a.method.replace('.', 'p')}"
    selected = np.load(fn.with_suffix(".npz"))["selected"][:1024]
    assert np.array_equal(np.rint(X * S), X * S)
    Xi = np.rint(X * S).astype(np.int64)
    coeff = np.zeros((len(selected), X.shape[1]), np.int64)
    for i in range(7):
        subset = t == i
        active = [q[subset] for q in z]
        mom = candidate_moments(active, [2, 4, 8, 16, 32, 64, 128], a.anchors)
        for j in range(7):
            if i == j:
                continue
            ids = np.flatnonzero((selected[:, 1] == i) & (selected[:, 2] == j))
            mus = mom[selected[ids, 3]]
            pack = geometry(model, mus, float(a.method))
            coeff[ids] = compile_target(model, i, j, pack)
    H, den = exactref(xd, model)
    score = exact_mat(Xi, coeff)
    ok = np.zeros((len(X), 7, 7), bool)
    ok[:, np.arange(7), np.arange(7)] = True
    rows = []
    for r, (_, i, j, u) in enumerate(selected):
        assert np.all(score[:, r].astype(object) * den <= (H[:, i] - H[:, j]) * (Q * S))
        ok[:, i, j] |= score[:, r] > Q
        if r + 1 in [42, 84, 168, 336, 512, len(selected)]:
            accepted = ok.all(2)
            lab = H.argmax(1)
            passes = accepted.any(1)
            disagreements = int((accepted.argmax(1)[passes] != lab[passes]).sum())
            assert disagreements == 0
            rows.append(
                dict(
                    depth=a.depth,
                    seed=a.seed,
                    n=len(X),
                    witnesses=r + 1,
                    reference_correct=int((lab == yd).sum()),
                    accepted=int(passes.sum()),
                    wrong=disagreements,
                )
            )
    print(a.depth, a.seed, [(r["witnesses"], r["accepted"]) for r in rows], flush=True)
    with (a.out / f"exact_{a.depth}_{a.seed}.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)
    np.savez(a.out / f"exact_{a.depth}_{a.seed}.npz", coeff=coeff, ids=selected[:, 1:3])


if __name__ == "__main__":
    args = arguments()
    if not __debug__:
        raise RuntimeError("Do not disable integer audit assertions")
    if args.method == "scaled":
        args.method = "0.2"
    exact(args)
