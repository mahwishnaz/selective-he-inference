"""Generate concise evidence tables from the archived validation measurements."""

from prepare import root, gate
from gap20 import splits, arr, original
from gapclient import load_bank, decide
from exact import inputs, starter_path, release_path
from budget import unpack, client
from zipfile import ZipFile
from pathlib import Path
import pandas as pd, numpy as np, json

r = root / "results"


def test(ds, seed):
    with ZipFile(release_path) as release:
        pref = f"selective-he-inference-v1.0.0/SelectiveHE/runs/stage5/{ds}/seed{seed}/"

        def read(n):
            return json.loads(release.read(pref + n))

        m = read("model/model.json")
        W1, b1, W, v = [arr(m[k]) for k in ["w1", "b1", "w2", "b2"]]
        a = json.loads((r / "compact" / f"{ds}-seed{seed}.json").read_text())
        A, C, B, E = [np.array(a[k]) for k in ("A", "C", "B", "E")]
        val = splits(ZipFile(starter_path), ds)[2]
        z = val @ W1.T + b1
        y = (z.clip(min=0) @ W.T + v).argmax(1)
        raw = np.c_[z @ A.T - (z * z) @ B.T, z @ C.T + (z * z) @ E.T]
        bank = load_bank(r / "bank" / f"{ds}-seed{seed}.npz")
        pick = inputs(ds)[-1]
        he = np.loadtxt(r / "he" / "reduced" / f"{ds}{seed}_gap20.decoded")
        theo = decide(raw, bank)[0]
        actual = decide(he, bank)[0]
        assert (theo[pick] == actual).all() and np.all((theo == -1) | (theo == y))
        sparse = unpack((r / "sparse" / f"{ds}-seed{seed}-soft.bin").read_bytes())
        ls = client(raw, sparse)
        hs = client(he, sparse)
        assert (ls[pick] == hs).all() and np.all((ls == -1) | (ls == y))
        pm = original(read, z, W, v, "precise")
        # Apply the original full fast directional and exact-winner tests.
        tmp = arr(read("model/fast.json")["coefficients"])
        logit = (tmp[:, 0] + z * (tmp[:, 1] + z * tmp[:, 2])) @ W.T + v
        same = logit.argmax(1) == y
        orig = original(read, z, W, v, "fast")
        return dict(
            dataset=ds,
            seed=seed,
            val_n=len(val),
            legacy2=orig.sum(),
            legacy6=pm.sum(),
            old_fast_agrees=same.sum(),
            bank=(theo >= 0).sum(),
            rescue_by_precise=(pm & (theo < 0)).sum(),
            sparse16=(ls >= 0).sum(),
            bank_and_old_fast=(same & (theo >= 0)).sum(),
            he_n=len(pick),
            he_bank=(actual >= 0).sum(),
            he_sparse16=(hs >= 0).sum(),
            he_sparse_wrong=((hs != -1) & (hs != y[pick])).sum(),
        )


tab = pd.DataFrame(
    test(ds, seed) for ds in ("optdigits", "pendigits") for seed in (7, 8, 9)
)
tab.to_csv(r / "validation.csv", index=False)
print(tab.groupby("dataset").sum().to_string())
for mode in ["reduced", "packed", "factored", "common"]:
    src = r / "he" / mode / "audit.csv"
    if not src.is_file():
        continue
    a = pd.read_csv(src)
    print(
        mode,
        a.groupby("method")
        .agg(
            dict(
                n="sum",
                accepted="sum",
                wrong="sum",
                mean_batch_s="mean",
                max_error="max",
                rows_over_eta="sum",
            )
        )
        .to_string(),
    )
