"""Rank-revealing sparse certificate bank, with exact clipping-domain rounding correction.
The client sees genuine direct certificates plus an explicit linear decoder; no model secrecy.
"""

import numpy as np
from scipy.linalg import qr
from beans import args_for, read, reference, result, write_csv, Q
from sparse import sparse_model

WQ = 1 << 16
TQ = Q * WQ


def iq(x, q):
    assert np.array_equal(np.rint(x * q), x * q)
    return np.rint(x * q).astype(np.int64).astype(object)


def compile_basis(W1, b1, items):
    pair = np.array([(i, j) for gain, (i, j), a, b, c in items])
    A, B, c = [np.array(a) for a in zip(*[it[2:] for it in items])]
    # All target certificates g_i(x) = L_i*x - B_i*(z*z) + e_i. Exact integer numerators.
    Lq = iq(A, Q) @ iq(W1, WQ)
    eq = iq(A, Q) @ iq(b1, WQ) + iq(c, Q) * WQ
    Bq = iq(B, Q)
    M = np.column_stack([Lq.astype(float) / TQ, B])
    _, R, piv = qr(M.T, mode="economic", pivoting=True)
    rank = int((abs(np.diag(R)) > abs(R[0, 0]) * 1e-12).sum())
    piv = piv[:rank]
    others = np.setdiff1d(np.arange(len(items)), piv)
    # Keep basis even when the byte cap truncates non-basis witnesses.
    P = np.linalg.lstsq(M[piv].T, M[others].T, rcond=1e-13)[0].T
    bits = min(30, int(np.floor(np.log2((2**31 - 1) / np.max(abs(P))))))
    assert bits >= 16
    S = 1 << bits
    N = np.rint(P * S).astype(np.int64)
    assert np.max(abs(N)) < 2**31
    N = N.astype(object)
    # Supremum correction over x in [-4,4]^d. With N/2^bits multiplying each basis output,
    # E = decoded_ideal - original = dL*x - dB*(z*z) + dc. Bound E from ABOVE and subtract it.
    dL = N @ Lq[piv] - S * Lq[others]
    dB = N @ Bq[piv] - S * Bq[others]
    dc = N @ eq[piv] - S * eq[others]
    zmax = 4 * np.abs(iq(W1, WQ)).sum(1) + np.abs(iq(b1, WQ))
    # denominator S*Q*WQ^2; ceiling to Q40, including eta and a Q24 guard for client rounding
    err = 4 * np.abs(dL).sum(1) * WQ + np.maximum(-dB, 0) @ (zmax * zmax)
    upper = err + dc * WQ
    guard = np.abs(N).sum(1) * (Q // 65536 + 1) * WQ**2
    penalty = (upper + guard + S * WQ - 1) // (S * WQ)
    assert np.all(penalty * S * WQ >= upper + guard)
    assert np.max(abs(penalty)) < 2**63
    info = dict(
        rank=rank,
        nfeatures=W1.shape[1],
        nlatent=W1.shape[0],
        n_total=len(items),
        rank_z2=int(np.linalg.matrix_rank(B)),
        rank_affine=int(np.linalg.matrix_rank(M[:, : W1.shape[1]])),
        rank_z_z2=int(np.linalg.matrix_rank(np.column_stack([A, B]))),
        qbits=bits,
        max_l1=float(np.max(abs(N).sum(1)) / S),
        mean_l1=float(np.mean(abs(N).sum(1)) / S),
        max_rounding_bound=float(np.max(err) / (S * Q * WQ**2)),
        mean_rounding_bound=float(np.mean(err.astype(float) / (S * Q * WQ**2))),
    )
    return (
        (A, B, c),
        pair,
        piv,
        others,
        N.astype(np.int32),
        penalty.astype(np.int64),
        info,
    )


def eval_row(z, W, v, head, pair, piv, others, N, penalty, info):
    Z = iq(z, Q)
    A, B, c = head
    # Exact ideal outputs, then deterministic client rounding to Q24.
    e = (Z @ iq(A[piv], Q).T) * Q - (Z * Z) @ iq(B[piv], Q).T + iq(c[piv], Q) * Q**2
    basis = (e + (Q**2 // 2)) // (Q**2)
    assert np.max(abs(basis * Q**2 - e)) <= Q**2 // 2
    raw = basis - Q // 65536 - 1
    # Exact integer reconstructions, charged per component with ||p||_1*(eta+2^-24).
    S = 1 << info["qbits"]
    dec = (basis @ N.astype(object).T) * WQ - penalty.astype(object) * S
    true = (np.maximum(Z, 0) @ iq(W, Q).T) + iq(v, Q) * Q
    i, j = pair[piv].T
    assert (raw * Q <= true[:, i] - true[:, j]).all()
    i, j = pair[others].T
    assert (dec * Q <= (true[:, i] - true[:, j]) * (S * WQ)).all()
    # Greedy rows appear in original order when not selected as pivots.
    ok = np.zeros((len(z), 7, 7), bool)
    for a in range(7):
        ok[:, a, a] = True
    for r, (i, j) in enumerate(pair[piv]):
        ok[:, i, j] |= raw[:, r] > 0
    last = 0
    for cap in (32768, 65536, 131072, 999999999):
        n = min(len(others), (cap - 16 - len(piv)) // (4 * len(piv) + 9))
        for r in range(last, n):
            i, j = pair[others[r]]
            ok[:, i, j] |= dec[:, r] > 0
        last = n
        accepted = ok.all(2)
        assert (accepted.sum(1) <= 1).all()
        yield cap, n, accepted.astype(float)


def run(args):
    x, y, xd, yd, mu, sd = read(args.data)
    W1, b1, W, v = reference(x, y, args.width, args.seed)
    z = x @ W1.T + b1
    zd = xd @ W1.T + b1
    t = (z.clip(min=0) @ W.T + v).argmax(1)
    ref = (zd.clip(min=0) @ W.T + v).argmax(1)
    items = sparse_model(z, t, W, v)[:512]
    head, pair, piv, others, N, penalty, info = compile_basis(W1, b1, items)
    rows = []
    for cap, n, margin in eval_row(zd, W, v, head, pair, piv, others, N, penalty, info):
        payload = 16 + len(piv) + n * (4 * len(piv) + 9)
        row = result(
            args.width,
            args.seed,
            "rank_sparse",
            len(piv),
            len(piv) + n,
            len(piv),
            payload,
            ref,
            margin,
        )
        row.update(info)
        row["cap"] = cap
        rows.append(row)
        print(
            cap,
            info["rank"],
            row["accepted"],
            info["max_l1"],
            info["max_rounding_bound"],
            flush=True,
        )
    write_csv(args.output / f"rank{args.width}_{args.seed}.csv", rows)


if __name__ == "__main__":
    run(args_for())
