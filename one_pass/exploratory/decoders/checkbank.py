"""Early development study. See exploratory/README.txt for scope and inputs."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "paper3_pilot" / "src"))
from gap20 import arr, splits, original
from gapclient import load_bank, decide
import zipfile

import json
import csv

import numpy as np
from time import perf_counter
import argparse
import os

parser = argparse.ArgumentParser(
    description="Check pilot predictions against the two original score profiles."
)
pilot = Path(__file__).resolve().parents[2] / "paper3_pilot/results"
parser.add_argument("--base", type=Path, default=pilot / "compact")
parser.add_argument("--bank", type=Path, default=pilot / "bank")
args = parser.parse_args()
if not (args.base / "counts.csv").exists() or not any(args.base.glob("*.json")):
    parser.error("Fit the compact pilot heads and bank first.")
bundle = zipfile.ZipFile(os.environ["SELECTIVE_STARTER"])
rel = zipfile.ZipFile(os.environ["SELECTIVE_RELEASE"])

rows = list(csv.DictReader((args.base / "counts.csv").open()))
for f in sorted(args.base.glob("*.json")):
    d = json.loads(f.read_text())
    bank = load_bank(args.bank / f.with_suffix(".npz").name)
    ds, seed = d["dataset"], d["seed"]
    A, C, B, E = [np.array(d[k]) for k in ("A", "C", "B", "E")]
    start = next(
        n
        for n in rel.namelist()
        if n.endswith(
            "/SelectiveHE/runs/stage5/" + ds + "/seed" + str(seed) + "/model/model.json"
        )
    )[: -len("model/model.json")]
    src = lambda n: json.loads(rel.read(start + n))
    W, v = map(arr, [src("model/model.json")[k] for k in ("w2", "b2")])
    for role, x in zip(("dev", "val"), splits(bundle, ds)[1:]):
        z = x @ np.array(d["W1"]).T + np.array(d["b1"])
        y = np.c_[z @ A.T - z**2 @ B.T, z @ C.T + z**2 @ E.T]
        t = perf_counter()
        labels, margin = decide(y, bank)
        te = perf_counter() - t
        ref = (z.clip(min=0) @ W.T + v).argmax(1)
        assert (ref[labels >= 0] == labels[labels >= 0]).all()
        fast = original(src, z, W, v, "fast")
        precise = original(src, z, W, v, "precise")
        print(
            ds,
            seed,
            role,
            "accepted",
            sum(labels >= 0),
            "ms",
            round(te * 1000 / len(x), 4),
            "baseline",
            fast.sum(),
            precise.sum(),
            "rescued",
            ((labels < 0) & precise).sum(),
        )
        for r in rows:
            if r["dataset"] == ds and int(r["seed"]) == seed and r["role"] == role:
                r["fast_old"] = int(fast.sum())
                r["precise_old"] = int(precise.sum())
