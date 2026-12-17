"""Rowwise matched pilots for the 128KiB cap and direct controls. No development feedback."""

import numpy as np
from beans import args_for, read, reference
from rank import compile_basis, eval_row
from direct_control import train_one, compile90, audit
from sparse import sparse_model


def evaluate(args):
    x, y, xd, yd, mu, sd = read(args.data)
    W1, b1, W, v = reference(x, y, args.width, args.seed)
    z = x @ W1.T + b1
    zd = xd @ W1.T + b1
    t = (z.clip(min=0) @ W.T + v).argmax(1)
    items = sparse_model(z, t, W, v)[:512]
    head, pair, piv, others, N, penalty, info = compile_basis(W1, b1, items)
    matched = np.zeros((len(zd), 7, 7), bool)
    for i in range(7):
        matched[:, i, i] = True
    for cap, n, margin in eval_row(zd, W, v, head, pair, piv, others, N, penalty, info):
        if cap == 131072:
            rankpass = margin.max(1) > 0
            order = np.r_[piv, others[:n]]
            break
    A, B, c = head
    # Identical set of returned direct witnesses without compression and with the same eta.
    # Float lower-certificate rounding is bounded explicitly; refuse ambiguous signs.
    raw = zd @ A[order].T - (zd**2) @ B[order].T + c[order] - 1 / 65536
    err = (
        (2 * args.width + 10)
        * np.finfo(float).eps
        * (abs(zd) @ abs(A[order]).T + (zd**2) @ abs(B[order]).T + abs(c[order]) + 1)
    )
    assert np.all(abs(raw) > err)
    for j, (i, r) in enumerate(pair[order]):
        matched[:, i, r] |= raw[:, j] > 0
    uncompressed = matched.all(2).any(1)
    for hs in zip(*(train_one(i, W, v, z[t == i]) for i in range(7))):
        pass
    ctl = compile90(W, v, hs)
    refpass, err = audit(zd, W, v, ctl)
    assert err == 0
    k = len(piv)
    # Full-rank risk: report algebraic diagnostics, not a public decoding attack.
    M = np.column_stack([A[piv] @ W1, -B[piv]])
    assert np.linalg.matrix_rank(M) == k
    np.savez(
        args.output / f"pair{args.width}_{args.seed}.npz",
        rank=rankpass,
        trained=refpass,
        matched=uncompressed,
        condition=np.linalg.cond(M),
    )
    print(
        args.width,
        args.seed,
        rankpass.sum(),
        uncompressed.sum(),
        refpass.sum(),
        np.linalg.cond(M),
        flush=True,
    )


if __name__ == "__main__":
    evaluate(args_for())
