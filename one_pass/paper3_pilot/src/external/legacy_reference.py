"""Optional post-hoc legacy reference. Set PYTHONPATH to the extracted SelectiveHE/ folder."""

from pathlib import Path
from fractions import Fraction
import csv
import os
import numpy as np
from drybean import read, CLASSES
from selective_he.model import Model
from selective_he.training import fit_profile, polynomial_float
from selective_he.verify import verify_box
from selective_he.artifact import make_global_artifact


def evaluate(file, X):
    with np.load(file, allow_pickle=False) as a:
        W, b, V, v = [a[k] for k in ("W1", "b1", "W", "v")]
    model = Model(
        W.tolist(),
        b.tolist(),
        V.tolist(),
        v.tolist(),
        [-4] * 16,
        [4] * 16,
        class_labels=CLASSES,
    )
    ref = ((X @ W.T + b).clip(min=0) @ V.T + v).argmax(1)
    for deg, eta in [(2, "1/65536"), (6, "1/1048576")]:
        p, _ = fit_profile(model, degree=deg, eta=eta)
        cert = verify_box(model, p, subdivisions=1)
        artifact = make_global_artifact(
            model, p, cert, kind="pair_interval", bound_bits=20
        )
        lo = np.zeros((7, 7))
        for pair, (lower, upper) in artifact["base"]["values"].items():
            i, j = map(int, pair.split(","))
            lo[i, j] = float(Fraction(lower))
            lo[j, i] = -float(Fraction(upper))
        y = polynomial_float(model, p, X)
        i = y.argmax(1)
        gap = y[np.arange(len(y)), i, None] - y + lo[i]
        gap[np.arange(len(y)), i] = np.inf
        ok = gap.min(1) > 2 * float(Fraction(eta))
        assert (i[ok] == ref[ok]).all()
        yield dict(
            model=file.stem,
            degree=deg,
            n=len(X),
            reference_agreement=int((i == ref).sum()),
            accepted=int(ok.sum()),
            disagreements=int(np.sum(i[ok] != ref[ok])),
        )


if __name__ == "__main__":
    _, _, X, _, _, _ = read(Path(os.environ.get("BEAN_ZIP", "drybean.zip")))
    rows = [
        r for f in sorted(Path("results").glob("drybean-*.npz")) for r in evaluate(f, X)
    ]
    if not rows:
        raise FileNotFoundError("Run drybean.py first from src/external")
    with Path("results/legacy.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)
    print(rows)
