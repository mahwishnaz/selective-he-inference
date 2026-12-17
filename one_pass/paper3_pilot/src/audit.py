from pathlib import Path
import csv, time, statistics
import numpy as np
from prepare import root, make, expected, gate
from gapclient import load_bank, decide
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--folder", default="packed")
ap.add_argument("--seeds", type=int, nargs="+", default=[7])
args = ap.parse_args()
he = root / "results" / "he" / args.folder
allrows = []
for f in he.glob("*.csv"):
    if f.name != "audit.csv":
        allrows.extend(list(csv.DictReader(f.open())))
results = []
for seed in args.seeds:
    for ds in ("optdigits", "pendigits"):
        for name, X, w, b, z, y, h, off in make(ds, seed):
            timed = [
                row for row in allrows if row["case"] == name and int(row["batch"]) >= 0
            ]
            if not timed:
                continue
            assert len(timed) == 8
            ideal = expected(z, h)
            actual = np.loadtxt(he / (name + ".decoded"))
            assert actual.shape == ideal.shape and np.isfinite(actual).all()
            err = np.abs(ideal - actual)
            method = name.split("_")[1]
            eta = 2 ** (-20 if method == "precise" else -16)

            def save(method, run):
                pick, ok = run(actual)
                lab, passed = run(ideal)
                ts = []
                for _ in range(15):
                    st = time.perf_counter()
                    for i in range(0, 128, 16):
                        run(actual[i : i + 16])
                    ts.append((time.perf_counter() - st) / 8)
                warm = statistics.median(ts)
                times = np.array([float(t["total_s"]) for t in timed])
                result = dict(
                    dataset=ds,
                    seed=seed,
                    method=method,
                    n=len(y),
                    accepted=int(ok.sum()),
                    wrong=int((pick[ok] != y[ok]).sum()),
                    different_from_ideal=int(
                        ((ok != passed) | (ok & (pick != lab))).sum()
                    ),
                    outputs=actual.shape[1],
                    eta=eta,
                    max_error=float(err.max()),
                    rows_over_eta=int((err > eta).any(1).sum()),
                    mean_batch_s=round(times.mean(), 6),
                    sd_batch_s=round(times.std(ddof=1), 6),
                    local_gate_ms_batch=round(1000 * warm, 4),
                    bytes_in=int(timed[0]["up_bytes"]),
                    bytes_out=int(timed[0]["down_bytes"]),
                )
                print(
                    ds,
                    seed,
                    method,
                    *[
                        result[k]
                        for k in (
                            "accepted",
                            "wrong",
                            "different_from_ideal",
                            "rows_over_eta",
                            "max_error",
                            "mean_batch_s",
                            "local_gate_ms_batch",
                        )
                    ],
                )
                results.append(result)

            save(method, lambda s: gate(method, s, off))
            if method == "gap20":
                for folder in ("bank", "bank14"):
                    bank = load_bank(
                        root / "results" / folder / f"{ds}-seed{seed}.npz", eta=eta
                    )

                    def run(s):
                        sel, _ = decide(s, bank)
                        return sel, sel >= 0

                    save(folder, run)
assert results
with (he / "audit.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)
