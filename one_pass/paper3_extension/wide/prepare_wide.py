"""Prepare width-64 128-row exact cases from shuffled development indices only."""

import argparse
import struct
from pathlib import Path
import numpy as np
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rank"))
from beans import Q, read, reference
from sparse import sparse_model
from rank import compile_basis, iq

D = 64
N = 128
DEVSAMPLE = 20261216


def compile_model(data, seed, folder):
    x, y, xd, yd, mu, sd = data
    W1, b1, W, v = reference(x, y, D, seed)
    z = x @ W1.T + b1
    t = (z.clip(min=0) @ W.T + v).argmax(1)
    indices = np.random.default_rng(DEVSAMPLE).permutation(len(xd))[:N]
    X = xd[indices]
    zd = X @ W1.T + b1
    items = sparse_model(z, t, W, v)[:512]
    head, pair, piv, others, weights, penalty, info = compile_basis(W1, b1, items)
    n = min(len(others), (131072 - 16 - len(piv)) // (4 * len(piv) + 9))
    assert len(piv) == 80 and len(piv) + n == 478
    order = np.r_[piv, others[:n]]
    ids = np.array([7 * i + j for i, j in pair[order]], dtype=np.uint8)
    # Wire layout header: magic, scores, reconstructed, Q bits, H, eta denominator.
    decoder = (
        struct.pack("<4sHHHHI", b"RDB1", len(piv), n, info["qbits"], D, 65536)
        + ids.tobytes()
        + weights[:n].astype("<i4").tobytes()
        + penalty[:n].astype("<i8").tobytes()
    )
    assert len(decoder) == 131038
    (folder / f"dry{seed}.bin").write_bytes(decoder)
    A, B, c = head
    Z = iq(zd, Q)
    truth = (
        (Z @ iq(A[order], Q).T) * Q
        - (Z * Z) @ iq(B[order], Q).T
        + iq(c[order], Q) * Q**2
    )
    ref = (np.maximum(Z, 0) @ iq(W, Q).T) + iq(v, Q) * Q
    labels = ref.argmax(1)
    output = np.array(truth / (Q**3), float)
    np.savetxt(folder / f"dry{seed}.labels", labels.astype(int), fmt="%d")
    np.savez(
        folder / f"dry{seed}.npz",
        reference=labels.astype(np.int64),
        indices=indices,
        truth=output,
        raw=zd,
        coeff=np.column_stack([c[order], A[order], -B[order]]),
    )
    for batch in [16]:
        for method, nd in [("rank", len(piv)), ("full", len(order))]:
            name = f"dry{seed}_{method}_b{batch}"
            with (folder / (name + ".case")).open("w") as f:
                print(name, X.shape[1], nd, 2, len(X) // batch, file=f)
                for a in (
                    W1,
                    b1,
                    np.column_stack([c[order], A[order], -B[order]])[:nd],
                    X,
                    output[:, :nd],
                ):
                    np.savetxt(f, np.atleast_2d(a), fmt="%.17g")
    print(
        seed,
        nd,
        info["rank"],
        len(decoder),
        np.bincount(labels.astype(int)),
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 8, 9])
    ap.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = ap.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for s in args.seeds:
        compile_model(read(args.data), s, args.output)
