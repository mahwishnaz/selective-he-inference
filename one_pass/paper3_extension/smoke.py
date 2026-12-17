"""Run a synthetic exact-arithmetic and transport-format check without data, HE or SSH."""

from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import numpy as np

root = Path(__file__).resolve().parent
sys.path[:0] = [str(root / "rank"), str(root / "src")]
from beans import compile_head, tangent
from rank import compile_basis
from link import separate_case


def check_bounds():
    # Both signs and zero are present in each hidden coordinate.
    x = np.array(
        [
            [a, b]
            for a in (-4.0, -1.0, 0.0, 1.0, 4.0)
            for b in (-4.0, -1.0, 0.0, 1.0, 4.0)
        ]
    )
    W = np.eye(2)
    b = np.zeros(2)
    items = []
    targets = []
    for i, d in enumerate(
        np.array([[1.0, -1.0], [-1.0, 1.0], [1.0, 1.0], [-1.0, -1.0]])
    ):
        for sample in (x, x[x[:, 0] >= 0], x[x[:, 1] < 0]):
            a, k = tangent(sample, d)
            A, K, c = compile_head(a[None, :], k[None, :], d[None, :], np.zeros(1))
            items.append((0, (i, i + 1), A[0], K[0], c[0]))
            targets.append(np.maximum(0, x) @ d)
    (A, K, c), _, piv, rem, N, penalty, info = compile_basis(W, b, items)
    ideal = x @ A.T - (x * x) @ K.T + c
    assert np.all(ideal <= np.stack(targets, axis=1))
    assert 0 < len(piv) < len(items) and len(rem) > 0
    # The decoded response can perturb every pivot simultaneously.
    for sign in (-1, 1):
        decoded = ideal[:, piv] + sign * 2.0**-16
        y = np.rint(decoded * 2**24).astype(np.int64).astype(object)
        lhs = (y @ N.astype(object).T) * (1 << 16) - penalty.astype(object) * (
            1 << info["qbits"]
        )
        rhs = np.rint(ideal[:, rem] * (1 << 40)).astype(np.int64).astype(object) * (
            1 << info["qbits"]
        )
        assert (lhs <= rhs).all()


def check_transport():
    with TemporaryDirectory() as scratch:
        for name, d, n, degree, batches, tail in [
            ("optdigits7_gap20", 64, 20, 2, 8, 0),
            ("pendigits8_precise", 16, 10, 6, 8, 16),
            ("pendigits9_fast", 16, 10, 2, 8, 12),
            ("har7_direct", 32, 30, 2, 9, 0),
            ("har8_learned", 32, 12, 2, 9, 0),
        ]:
            path = Path(scratch) / (name + ".case")
            header = f"{name} {d} {n} {degree} {batches}\n"
            model = "model\n" * (17 + n)
            private = "client-only\n" * (32 * batches)
            extra = "profile\n" * tail
            path.write_text(header + model + private + extra)
            assert separate_case(path) == (
                name,
                header + private,
                header + model + extra,
            )
            path.write_text(header + model + private + extra + "unexpected\n")
            try:
                separate_case(path)
            except ValueError:
                pass
            else:
                raise AssertionError("An invalid case was accepted")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable Python assertions.")
    check_bounds()
    check_transport()
    print("Extension smoke checks passed. Synthetic fixtures only.")
