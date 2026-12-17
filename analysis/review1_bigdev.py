#!/usr/bin/env python3
"""Review round 1, X5: the Stage 3 compiler job with the full development role (571 OptDigits / 1,120 PenDigits
rows) instead of the 64-row subset (notes/review_round_1_preregistration.md). Everything else is the Stage 3
job (unmodified starter compiler, Arm A, pilot setting, owner recheck, rescue accounting); validation on the frozen
128-row cache.
Run from SelectiveHE/:  python ../analysis/review1_bigdev.py --workers 12 --out runs/guide/review1/bigdev
"""
from __future__ import annotations
import argparse, sys
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path.cwd()))
import stage3_run as S  # noqa: E402
from stage1_lib import load_run  # noqa: E402
from selective_he.data import load_role  # noqa: E402
from selective_he.exact import F, save_json  # noqa: E402
from selective_he.experiments import score_cache  # noqa: E402

METHODS = ["global_pair_interval", "uniform", "dense_greedy", "sparse_single", "sparse_bundle"]
BUDGETS = [(32768, 33), (131072, 129)]


def _ctx_full(ds):
    if ds not in S.CTX:
        run = Path("runs/guide") / ds
        ctx = load_run(run)
        x, y, _ = load_role(run / "dataset", "dev")
        ctx["dev"] = [tuple(F(v) for v in r) for r in x.tolist()]
        ctx["dev_labels"] = [int(v) for v in y.tolist()]
        ctx["dev_ids"] = list(range(len(ctx["dev"])))
        ctx["dev_cache"] = score_cache(ctx["model"], ctx["fast"], ctx["dev"], ctx["dev_labels"], "ideal",
                                       provenance={"role": "dev", "indices_within_role": ctx["dev_ids"]})
        S.CTX[ds] = ctx
    return S.CTX[ds]


def _init(out):
    S._init(out)
    S._ctx = _ctx_full


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit("refusing to overwrite")
    jobs = [(ds, "A", "pilot", b, c, m, m in S.C.GREEDY_METHODS)
            for ds in ("optdigits", "pendigits") for b, c in BUDGETS for m in METHODS]
    with Pool(a.workers, initializer=_init, initargs=(a.out,)) as pool:
        res = pool.map(S.run_job, jobs, chunksize=1)
    keep = ("dataset", "method", "max_bytes", "max_verify_calls", "dev_n", "dev_accepted", "val_accepted",
            "public_bytes", "nodes", "verify_calls", "candidates_generated", "installed_actions",
            "installed_dev_rows_rescued", "installed_dev_blocker_pairs_removed", "stop_reason", "recheck_starter",
            "val_accepted_wrong_reference", "failed", "job")
    rows = [{k: r[k] for k in keep if k in r} for r in res]
    save_json(a.out / "bigdev_summary.json", {"evidence": "VERIFIED_APPROXIMATION; ideal scores; full dev role",
                                              "rows": rows})
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
