#!/usr/bin/env python3
"""Stage 3 — what the compiler adds (nine methods, two verifier arms, budget grid).

Pre-registration: notes/stage03_preregistration.md. The grid below is that
declaration and is not edited after results are seen.

Each job compiles one artifact with the UNMODIFIED starter compiler on the
frozen pilot dev rows, then reports on the frozen pilot val cache (ideal
scores, the pilot's `scores_fast.private.json`). Arm B replaces the
compiler's `verify_box` (wrapper from analysis/, starter files unchanged) with
the starter certificate whose signed class-gap intervals are intersected with
the linear class-gap bound of Stage 1 B5.

Per job it writes, under runs/guide/stage3/<ds>/<arm>/<setting>/b<bytes>_c<calls>/<method>[__nolook]/:
  artifact.json                public artifact
  compile.private.json         starter compiler log (stop reason, calls, installed actions)
  rescue.private.json          per installed action: dev blockers removed / rows rescued
  val.evaluation.private.json  evaluate_artifact on val (pointwise audit included)
  dev.evaluation.private.json  evaluate_artifact on dev (ideal cache)
  recheck_starter.private.json owner recheck, starter verifier
  recheck_arm.private.json     owner recheck, the arm's verifier (Arm B only; A == starter)
  same_tree_dense.private.json sparse_* with >1 node: dense publication on the same topology
  summary.json                 one row of aggregates
Run from SelectiveHE/:
  python ../analysis/stage3_run.py --workers 20 [--only optdigits] [--dry]
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import itertools
import json
import sys
import time
import traceback
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path.cwd()))
from stage1_lib import load_run, certify, dense_tree_artifact, node_boxes, nbytes  # noqa: E402
from selective_he.exact import load_json, save_json  # noqa: E402
from selective_he.experiments import evaluate_artifact, score_cache  # noqa: E402
from selective_he.verify import verify_box as STARTER_VERIFY  # noqa: E402
import selective_he.compiler as C  # noqa: E402

GRID = {
    "datasets": ["optdigits", "pendigits"],
    "arms": ["A", "B"],
    "settings": {"pilot": {"max_depth": 4, "max_features": 4}, "deep": {"max_depth": 10, "max_features": 16}},
    "max_bytes": [8192, 32768, 131072],
    "max_verify_calls": [33, 129],
    "methods": ["global_uniform", "global_coordinate", "global_pair_abs", "global_pair_interval",
                "uniform", "width", "dense_greedy", "sparse_single", "sparse_bundle"],
    "lookahead_off_variants": ["dense_greedy", "sparse_single", "sparse_bundle"],
    "fixed": {"bound_bits": 20, "subdivisions": 1, "thresholds_per_feature": 1, "seed": 0},
}
OUT = Path("runs/guide/stage3")


# ------------------------------------------------------------------ verifiers
def verify_box_linear(model, profile, lower=None, upper=None, subdivisions=1):
    """Arm B: starter certificate with pair intervals intersected with the linear class-gap bound."""
    cert = STARTER_VERIFY(model, profile, lower, upper, subdivisions=subdivisions)
    pl, pu, _ = certify(model, profile, cert.lower, cert.upper, "linear", subdivisions)
    k = model.n_classes
    pabs = tuple(tuple(max(-pl[i][j], pu[i][j], Fraction(0)) if i != j else cert.pair_abs[i][j] for j in range(k))
                 for i in range(k))
    return dataclasses.replace(cert, pair_lower=tuple(map(tuple, pl)), pair_upper=tuple(map(tuple, pu)),
                               pair_abs=pabs)


ARM_VERIFY = {"A": STARTER_VERIFY, "B": verify_box_linear}
ARM_CERTIFY = {"A": "interval", "B": "linear"}


def _load_recheck():
    spec = importlib.util.spec_from_file_location("recheck_public", Path("scripts/recheck_public.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------ installed-action stats
REC: list = []


def _stats(before, after, desc):
    rescued = sum((not b.accepted) and a.accepted for b, a in zip(before, after))
    lost = sum(b.accepted and not a.accepted for b, a in zip(before, after))
    removed = sum(len(set(b.blockers) - set(a.blockers)) for b, a in zip(before, after))
    added = sum(len(set(a.blockers) - set(b.blockers)) for b, a in zip(before, after))
    return {"kind": desc.get("kind"), "publication": desc.get("publication", desc.get("second", {}).get("publication")),
            "dev_rows_blocked_before": sum(not b.accepted for b in before),
            "dev_blocker_pairs_before": sum(len(b.blockers) for b in before),
            "dev_blocker_pairs_removed": removed, "dev_blocker_pairs_added": added,
            "dev_rows_rescued": rescued, "dev_rows_lost": lost}


def _install_wrappers():
    for name in ("greedy", "look_ahead", "structural"):
        orig = getattr(C._Search, name)

        def wrapped(self, artifact, traces, *rest, _orig=orig, _name=name):
            out = _orig(self, artifact, traces, *rest)
            action = out[0] if _name == "greedy" else out
            if action is not None:
                REC.append(_stats(traces, action.traces, action.description))
            return out
        setattr(C._Search, name, wrapped)


# ---------------------------------------------------------------------- jobs
CTX: dict = {}


def _ctx(ds):
    if ds not in CTX:
        ctx = load_run(Path("runs/guide") / ds)
        ctx["dev_cache"] = score_cache(ctx["model"], ctx["fast"], ctx["dev"], ctx["dev_labels"], "ideal",
                                       provenance={"role": "dev", "indices_within_role": ctx["dev_ids"]})
        CTX[ds] = ctx
    return CTX[ds]


def jobs():
    g = GRID
    for ds, arm, setting, b, c in itertools.product(g["datasets"], g["arms"], g["settings"], g["max_bytes"],
                                                     g["max_verify_calls"]):
        for m in g["methods"]:
            yield (ds, arm, setting, b, c, m, m in C.GREEDY_METHODS)
        for m in g["lookahead_off_variants"]:
            yield (ds, arm, setting, b, c, m, False)


def job_dir(job):
    ds, arm, setting, b, c, m, look = job
    name = m if (look or m not in C.GREEDY_METHODS) else m + "__nolook"
    return OUT / ds / arm / setting / f"b{b}_c{c}" / name


def run_job(job):
    ds, arm, setting, b, c, m, look = job
    out = job_dir(job)
    if (out / "summary.json").exists():
        return load_json(out / "summary.json")
    out.mkdir(parents=True, exist_ok=True)
    try:
        ctx = _ctx(ds); model, fast = ctx["model"], ctx["fast"]
        C.verify_box = ARM_VERIFY[arm]
        opts = {**GRID["fixed"], **GRID["settings"][setting], "max_bytes": b, "max_verify_calls": c,
                "method": m, "lookahead": look}
        REC.clear()
        t0 = time.perf_counter()
        art, log = C.compile_artifact(model, fast, ctx["dev"], opts)
        wall = time.perf_counter() - t0
        rescue = list(REC)
        if len(rescue) != len(log["installed_actions"]):
            raise AssertionError("rescue records do not match installed actions")
        for r, a in zip(rescue, log["installed_actions"]):
            if r["dev_rows_rescued"] - r["dev_rows_lost"] != a["accepted_gain"]:
                raise AssertionError("rescue accounting disagrees with compiler accepted_gain")
        save_json(out / "artifact.json", art); save_json(out / "compile.private.json", log)
        save_json(out / "rescue.private.json", {"actions": rescue})
        val = evaluate_artifact(art, ctx["cache"]); dev = evaluate_artifact(art, ctx["dev_cache"])
        save_json(out / "val.evaluation.private.json", val); save_json(out / "dev.evaluation.private.json", dev)
        rc = _load_recheck()
        rc.verify_box = STARTER_VERIFY
        rs = rc.recheck_public(model, fast, art, 1); save_json(out / "recheck_starter.private.json", rs)
        if arm == "A":
            ra = rs
        else:
            rc.verify_box = ARM_VERIFY[arm]
            ra = rc.recheck_public(model, fast, art, 1); save_json(out / "recheck_arm.private.json", ra)
        if ra["status"] != "REESTABLISHED":
            save_json(out / "COUNTEREXAMPLE_candidate.private.json", ra)
            raise AssertionError(f"arm-matched owner recheck failed: {out}")
        same_tree = None
        if m.startswith("sparse_") and len(art["nodes"]) > 1:
            nb = {n: certify(model, fast, lo, hi, ARM_CERTIFY[arm], 1)[:2] for n, (lo, hi) in node_boxes(art).items()}
            dense = dense_tree_artifact(model, fast, art, nb, "symmetric")
            dv = evaluate_artifact(dense, ctx["cache"])
            same_tree = {"dense_bytes": nbytes(dense), "dense_val_accepted": dv["n_accepted"],
                         "dense_fits_budget": nbytes(dense) <= b}
            save_json(out / "same_tree_dense.private.json", {**same_tree, "artifact": dense})
        acc = sorted(o["index"] for o in val["outcomes"] if o["accepted"])
        summary = {
            "dataset": ds, "arm": arm, "setting": setting, "max_bytes": b, "max_verify_calls": c,
            "method": m, "lookahead": look, "options": log["options"],
            "val_n": val["n_attempted"], "val_accepted": val["n_accepted"], "val_accepted_indices": acc,
            "val_accepted_wrong_reference": val["accepted_wrong_reference"],
            "val_point_violations": val["approximation_point_violations"],
            "dev_n": dev["n_attempted"], "dev_accepted": dev["n_accepted"],
            "dev_forecast_initial": log["initial_forecast_accepted"], "dev_forecast_final": log["final_forecast_accepted"],
            "dev_point_violations": dev["approximation_point_violations"],
            "public_bytes": log["final_bytes"], "nodes": log["nodes"], "leaves": log["leaves"],
            "stored_override_entries": log["stored_override_entries"],
            "verify_calls": log["verify_calls"], "main_verify_calls": log["main_verify_calls"],
            "lookahead_verify_calls": log["lookahead_verify_calls"], "verify_budget_skips": log["verify_budget_skips"],
            "verify_failures": log["verify_failures"], "verifier_seconds": log["verifier_seconds"],
            "compile_wall_seconds": wall,
            "candidates_generated": log["candidate_actions_generated"],
            "candidates_over_bytes": log["candidate_actions_over_byte_budget"],
            "installed_actions": len(log["installed_actions"]),
            "installed_dev_rows_rescued": sum(r["dev_rows_rescued"] for r in rescue),
            "installed_dev_blocker_pairs_removed": sum(r["dev_blocker_pairs_removed"] for r in rescue),
            "stop_reason": log["stop_reason"],
            "recheck_starter": rs["status"], "recheck_arm": ra["status"],
            "same_tree_dense": same_tree,
            "evidence": "VERIFIED_APPROXIMATION" + (" (extension verifier, Arm B)" if arm == "B" else "")
                        + "; acceptance on ideal polynomial scores (no CKKS)",
        }
        save_json(out / "summary.json", summary)
        return summary
    except Exception as exc:  # recorded, never silently skipped
        save_json(out / "FAILED.private.json", {"job": list(job), "error": repr(exc), "trace": traceback.format_exc()})
        return {"job": list(job), "failed": repr(exc)}


def _init(out):
    global OUT
    OUT = out
    _install_wrappers()


def main():
    global OUT
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--only", choices=GRID["datasets"])
    p.add_argument("--dry", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    OUT = a.out
    todo = [j for j in jobs() if a.only is None or j[0] == a.only]
    if a.limit: todo = todo[:a.limit]
    print(f"{len(todo)} jobs", flush=True)
    if a.dry:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    save_json(OUT / "grid.json", GRID)
    # slow jobs (deep, large budgets) first for load balance
    todo.sort(key=lambda j: (j[2] != "deep", -j[4], -j[3]))
    failed = 0
    with Pool(a.workers, initializer=_init, initargs=(OUT,)) as pool:
        for i, s in enumerate(pool.imap_unordered(run_job, todo), 1):
            if "failed" in s:
                failed += 1; print("FAILED", s, flush=True)
            elif i % 20 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} done", flush=True)
    print(f"finished, {failed} failed", flush=True)


if __name__ == "__main__":
    main()
