"""Run in an expendable folder. Never use Python -O: the exact checks are assertions."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import argparse
import csv
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PILOT = (
    Path(os.environ.get("MH_PILOT", HERE.parents[1] / "paper3_pilot"))
    .expanduser()
    .resolve()
)
TASKS = ("optdigits", "pendigits")
SEEDS = (7, 8, 9)
METHODS = (
    "learned_replay",
    "analytic",
    "rival",
    "random",
    "block",
    "energy",
    "svd",
    "weighted",
    "fast10",
    "fast20",
)


def run(dataset, seed, method):
    program = "logits.py" if method in ("fast10", "fast20") else "controls.py"
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    subprocess.run(
        [sys.executable, "-B", str(HERE / program), dataset, str(seed), method],
        check=True,
        env=env,
    )


def save(name, rows):
    with (HERE / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize():
    bank_path = PILOT / "results" / "bank" / "counts.csv"
    per_cell = []
    with bank_path.open() as file:
        for row in csv.DictReader(file):
            if row["role"] == "val":
                per_cell.append(
                    dict(
                        dataset=row["dataset"],
                        seed=row["seed"],
                        method="learned",
                        scalar_outputs="20",
                        witnesses=row["witnesses"],
                        val_n=row["n"],
                        certified=row["accepted"],
                        disagreements=row["disagreements"],
                        solver_not_success="",
                        elapsed="",
                    )
                )
    for method in METHODS:
        for ds in TASKS:
            for seed in SEEDS:
                with (HERE / f"{ds}-{seed}-{method}.csv").open() as stream:
                    per_cell.extend(csv.DictReader(stream))
    save("all_cells.csv", per_cell)
    aggregate = []
    for ds in TASKS:
        for method in ("learned", *METHODS):
            group = [
                r for r in per_cell if r["dataset"] == ds and r["method"] == method
            ]
            assert len(group) == 30
            for layer in (1, 2, 10):
                rows = [r for r in group if int(r["witnesses"]) == layer]
                assert len(rows) == 3
                certified = sum(int(r["certified"]) for r in rows)
                total = sum(int(r["val_n"]) for r in rows)
                wrong = sum(int(r["disagreements"]) for r in rows)
                assert wrong == 0
                aggregate.append(
                    dict(
                        dataset=ds,
                        method=method,
                        scalar_outputs=rows[0]["scalar_outputs"],
                        rules_per_gap=layer,
                        certified=certified,
                        validation=total,
                        pct=round(certified * 100 / total, 4),
                        wrong=wrong,
                        solver_not_success_cumulative=""
                        if method == "learned"
                        else sum(
                            int(r["solver_not_success"])
                            for r in group
                            if int(r["witnesses"]) <= layer
                        ),
                    )
                )
    save("summary.csv", aggregate)
    for row in aggregate:
        if row["rules_per_gap"] == 10:
            print(
                row["dataset"],
                row["method"],
                row["certified"],
                row["pct"],
                row["solver_not_success_cumulative"],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not args.summarize:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = [
                pool.submit(run, d, s, m) for m in METHODS for d in TASKS for s in SEEDS
            ]
            for job in as_completed(jobs):
                job.result()
    summarize()
