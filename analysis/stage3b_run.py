#!/usr/bin/env python3
"""Stage 3b — full-reserve lookahead (OptDigits/PenDigits) and synthetic positive control.

Pre-registration: notes/stage03b_preregistration.md. The grids below are that
declaration and are not edited after results are seen.

Reuses analysis/stage3_run.py::run_job unchanged (starter compiler, Arm A,
owner rechecks, pointwise audit, rescue accounting). Adds a wrapper on
_VerifierBudget.get that counts budget skips per phase (main / lookahead), so a
lookahead-on compile can be shown to have completed its expansion. Starter
files are not modified.

Output: runs/guide/stage3b/<ds>/A/<setting>/b<bytes>_c<calls>/<method>[__nolook]/ (same files as Stage 3,
plus budget_phases.json).
Run from SelectiveHE/:
  python ../analysis/stage3b_run.py --workers 20 [--dry]
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage3_run as S3  # noqa: E402
from selective_he.exact import load_json, save_json  # noqa: E402

C = S3.C
FIXED = {"bound_bits": 20, "subdivisions": 1, "thresholds_per_feature": 1, "seed": 0}
GREEDY = ["dense_greedy", "sparse_single", "sparse_bundle"]
NINE = ["global_uniform", "global_coordinate", "global_pair_abs", "global_pair_interval",
        "uniform", "width", "dense_greedy", "sparse_single", "sparse_bundle"]
GRID = {
    "part1_lookahead": {
        "datasets": ["optdigits", "pendigits"], "arm": "A",
        "cells": [("pilot_la", b, 129) for b in (8192, 32768, 131072)]
                 + [("deep_la", b, 1153) for b in (8192, 32768, 131072)],
        "methods_on": GREEDY, "methods_off": GREEDY, "root_reference": ["global_pair_abs"]},
    "part2_synthetic": {
        "datasets": ["synthetic"], "arm": "A",
        "cells": [("pilot", b, c) for b in (8192, 32768, 131072) for c in (33, 129)] + [("handbook", 16384, 65)],
        "methods_on": NINE, "methods_off": GREEDY},
    "settings": {
        "pilot_la": {"max_depth": 4, "max_features": 4, "lookahead_fraction": "9/10"},
        "deep_la": {"max_depth": 10, "max_features": 16, "lookahead_fraction": "9/10"},
        "pilot": {"max_depth": 4, "max_features": 4},
        "handbook": {"max_depth": 5, "max_features": 2},
    },
    "fixed": FIXED,
    "lookahead_need_bound": "1+2f main, 4f^2 lookahead (f = features, one threshold each)",
}
OUT = Path("runs/guide/stage3b")
SKIPS = {"main": 0, "lookahead": 0}


def _install_budget_wrapper():
    orig = C._VerifierBudget.get

    def get(self, lo, hi, phase="main"):
        out = orig(self, lo, hi, phase)
        if out is None and self.key(lo, hi) not in self.cache:
            SKIPS[phase] += 1
        return out
    C._VerifierBudget.get = get


def jobs():
    for part in ("part1_lookahead", "part2_synthetic"):
        g = GRID[part]
        for ds in g["datasets"]:
            for setting, b, c in g["cells"]:
                for m in g["methods_on"] + g.get("root_reference", []):
                    yield (ds, g["arm"], setting, b, c, m, m in C.GREEDY_METHODS)
                for m in g["methods_off"]:
                    yield (ds, g["arm"], setting, b, c, m, False)


def run_job(job):
    out = S3.job_dir(job)
    if (out / "budget_phases.json").exists():
        return load_json(out / "summary.json")
    SKIPS.update(main=0, lookahead=0)
    s = S3.run_job(job)
    if "failed" in s:
        return s
    setting = job[2]; f = GRID["settings"][setting]["max_features"]
    phases = {"main_budget_skips": SKIPS["main"], "lookahead_budget_skips": SKIPS["lookahead"],
              "features": f, "main_need_root_level": 1 + 2 * f, "lookahead_need_upper_bound": 4 * f * f,
              "lookahead_complete": (SKIPS["lookahead"] == 0) if job[6] else None}
    save_json(out / "budget_phases.json", phases)
    s.update(phases); save_json(out / "summary.json", s)
    return s


def _init(out):
    S3.OUT = out
    S3.GRID = {"fixed": FIXED, "settings": GRID["settings"]}
    S3._install_wrappers()
    _install_budget_wrapper()


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--dry", action="store_true")
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    todo = list(jobs())
    print(f"{len(todo)} jobs", flush=True)
    if a.dry:
        return
    a.out.mkdir(parents=True, exist_ok=True)
    save_json(a.out / "grid.json", json.loads(json.dumps(GRID)))
    todo.sort(key=lambda j: (j[2] != "deep_la", j[6] is False, -j[4], -j[3]))
    failed = 0
    with Pool(a.workers, initializer=_init, initargs=(a.out,)) as pool:
        for i, s in enumerate(pool.imap_unordered(run_job, todo), 1):
            if "failed" in s:
                failed += 1; print("FAILED", s, flush=True)
            elif i % 20 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} done", flush=True)
    print(f"finished, {failed} failed", flush=True)


if __name__ == "__main__":
    main()
