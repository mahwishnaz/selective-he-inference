"""Local prospective evaluation. See segment/plan.txt and README."""

import csv
import hashlib
import zipfile

import numpy as np

from deep import forward, reference
from environment import require_decoder, required_path
from lift import compile_bank, ideal, zref
from mix import audit, signs
from train import base

root = base / "segment"
frozen = root / "frozen"
manifest = root / "manifest.sha256"
src = base / "src"


def get(part):
    with zipfile.ZipFile(datafile) as zipf:
        rows = [
            t.strip().split(",")
            for t in zipf.read("segmentation." + part).decode("ascii").splitlines()
            if t.strip() and not t.strip().startswith((";", "REGION-CENTROID"))
        ]
    return np.array([r[1:] for r in rows], float), np.array([r[0] for r in rows])


def norm(x, mu, sd):
    return np.rint(np.clip((x - mu) / sd, -4, 4) * 256) / 256


settings = [(d, s) for d in (2, 3, 4, 6) for s in (7, 8, 9)]


def digest():
    paths = (
        [root / "plan.txt", src / "decoder.so"]
        + [
            src / (n + ".py")
            for n in ["segment", "lift", "deep", "train", "mix", "environment"]
        ]
        + [src / (n + ".cpp") for n in ["decoder", "mix"]]
        + sorted(frozen.glob("*.npz"))
    )
    return "".join(
        hashlib.sha256(p.read_bytes()).hexdigest()
        + "  "
        + str(p.relative_to(base))
        + "\n"
        for p in paths
    )


def fit():
    if manifest.exists() or any(frozen.iterdir()) or any((root / "results").iterdir()):
        raise SystemExit(
            "Use a separate clean directory for a new replication. Existing fitted and tested runs are retained."
        )
    x, y = get("data")
    labels, Y = np.unique(y, return_inverse=True)
    assert x.shape == (210, 19) and len(labels) == 7
    mu, sd = x.mean(0), x.std(0)
    sd[sd == 0] = 1
    x = norm(x, mu, sd)
    np.savez(frozen / "prep.npz", mu=mu, sd=sd, labels=labels)
    for d, s in settings:
        model = reference(x, Y, d, s)
        z, _ = forward(x, model)
        b = compile_bank(model, z, (1, 4, 16, 64))
        S = signs(z)
        assert len(S) == int(b["anchors"])
        np.savez_compressed(
            frozen / f"m{d}_{s}.npz",
            **b,
            S=S,
            **{
                k + str(i): a
                for i, layer in enumerate(model)
                for k, a in zip(("w", "b"), layer)
            },
        )
        print(d, s, len(S), len(b["B"]), flush=True)
    manifest.write_text(digest())


def test():
    if not manifest.exists() or manifest.read_text() != digest():
        raise SystemExit(
            "A matching locally fitted manifest is required. Run the fit step in a clean directory first."
        )
    out = root / "results"
    if any(out.iterdir()):
        raise SystemExit(
            "Results already exist or a previous test began. Do not reopen this split."
        )
    with (out / "started.txt").open("x") as f:
        f.write("Local test started. Keep this file with the results.\n")
    prep = np.load(frozen / "prep.npz")
    x, y = get("test")
    labels = prep["labels"]
    assert x.shape == (2100, 19) and set(y) == set(labels)
    Y = np.searchsorted(labels, y)
    x = norm(x, prep["mu"], prep["sd"])
    records = []
    for d, s in settings:
        with np.load(frozen / f"m{d}_{s}.npz") as z:
            b = dict(z)
        model = [(b[f"w{i}"], b[f"b{i}"]) for i in range(d + 1)]
        Z, truth, den = zref(x, model)
        _, yy = ideal(Z, b)
        pr, pm = audit(yy, b, b["S"], truth, den)
        single, ss = audit(yy, b, b["S"], truth, den, 1)
        assert np.array_equal(single, ss)
        ref = truth.argmax(1)
        rec = dict(
            depth=d,
            seed=s,
            n=len(ref),
            correct=(ref == Y).sum(),
            anchors=int(b["anchors"]),
            rank=len(b["B"]),
            single=(single >= 0).sum(),
            independent=(pr >= 0).sum(),
            shared=(pm >= 0).sum(),
            wrong=((pm >= 0) & (pm != ref)).sum(),
            lost=((pr >= 0) & (pm < 0)).sum(),
        )
        records.append(rec)
        print(rec, flush=True)
        np.savez_compressed(
            out / f"m{d}_{s}.npz", ref=ref, single=single, independent=pr, shared=pm
        )
    assert manifest.read_text() == digest()
    with (out / "summary.csv").open("w") as f:
        wr = csv.DictWriter(f, fieldnames=records[0])
        wr.writeheader()
        wr.writerows(records)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["fit", "test"])
    args = parser.parse_args()
    datafile = required_path("SEGMENT_ZIP")
    if (
        hashlib.sha256(datafile.read_bytes()).hexdigest()
        != "db4297f9a7d6acfe63495452118bdeff9c0d0eab14c75bd0ee7678f79f488914"
    ):
        raise SystemExit("Image Segmentation archive checksum mismatch.")
    require_decoder()
    frozen.mkdir(exist_ok=True, parents=True)
    (root / "results").mkdir(exist_ok=True, parents=True)
    {"fit": fit, "test": test}[args.phase]()
