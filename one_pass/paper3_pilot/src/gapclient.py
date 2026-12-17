"""Integer client for compiled witnesses on decoded [L_0,...,L_9,U_0,...,U_9]."""

from pathlib import Path
import numpy as np


def load_bank(path, eta=1 / 65536):
    """Load once per model. Arrays are ordered by witness, then i,j excluding i=j."""
    with np.load(Path(path), allow_pickle=False) as f:
        P = np.array(f["P_q16"], dtype=np.int64)
        off = np.array(f["off_q40"], dtype=np.int64)
    if P.ndim != 3 or P.shape[1:] != (90, 20) or off.shape != P.shape[:2]:
        raise ValueError("Invalid bank shape")
    if not (
        0 <= eta <= 1
        and np.all((-3 * 65536 <= P) & (P <= 3 * 65536))
        and np.all((-(2**60) <= off) & (off <= 2**60))
    ):
        raise ValueError("Invalid bank coefficient or eta")
    # P is defined on [L, -U]. Flip here to take [L, U] directly.
    P[:, :, 10:] *= -1
    # At most one additional 2^-24 unit for client rounding.
    inflated = (int(np.ceil(eta * 2**24)) + 1) * np.abs(P).sum(axis=-1)
    return P.reshape(-1, 20).T.copy(), (off - inflated).reshape(-1)


def decide(decoded, bank):
    """Return candidate labels (−1 for reject) and lower bounds on the winning margin."""
    y = np.atleast_2d(np.asarray(decoded, dtype=np.float64))
    if y.ndim != 2 or y.shape[1] != 20:
        raise ValueError("Expected n x 20 decoded [L,U] logits")
    P, intercept = bank
    # 20 * 3 * 2^16 * 2^24 * 32768 < 2^62. Invalid rows fail closed.
    valid = np.all(np.isfinite(y) & (np.abs(y) <= 32768), axis=1)
    x = np.rint(np.where(valid[:, None], y, 0.0) * 2**24).astype(np.int64)
    gaps = (x @ P + intercept).reshape(len(x), -1, 10, 9)
    margin = gaps.max(1).min(2)
    ok = valid & ((margin > 0).sum(1) == 1)
    return np.where(ok, margin.argmax(1), -1), np.where(
        valid, margin.max(1) / 2**40, -np.inf
    )
