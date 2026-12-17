import argparse
import hashlib
from pathlib import Path

import numpy as np

from deep import forward, read, reference

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, type=Path)
ap.add_argument("--depth", type=int, required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--out", type=Path, default=Path("models"))
a = ap.parse_args()
a.out.mkdir(exist_ok=True, parents=True)
x, y, xd, yd, mu, sd = read(a.data)
model = reference(x, y, a.depth, a.seed)
arrays = {
    k + str(i): a for i, layer in enumerate(model) for k, a in zip(("w", "b"), layer)
}
np.savez(a.out / f"model{a.depth}_{a.seed}.npz", **arrays)
print(
    a.depth,
    a.seed,
    ((forward(xd, model)[1].argmax(1) == yd).sum()),
    hashlib.sha256(
        np.concatenate([a.ravel() for a in arrays.values()]).astype("<f8").tobytes()
    ).hexdigest(),
    flush=True,
)
