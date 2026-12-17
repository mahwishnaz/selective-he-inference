#!/usr/bin/env python3
"""Aggregate Stage 3 job summaries and check the pre-registered expectations.

Reads runs/guide/stage3/**/summary.json (one per compile) and writes
  stage3/stage3_rows.csv        one row per compile (aggregates only)
  stage3/stage3_summary.json    Q1-Q4 aggregates and the E1-E4 verdicts
Run from SelectiveHE/:
  python ../analysis/stage3_summary.py --root runs/guide/stage3
Evidence: VERIFIED_APPROXIMATION bounds (Arm B: extension verifier); acceptance
on ideal polynomial scores; no HE execution.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path

TREE = ["uniform", "width", "dense_greedy", "sparse_single", "sparse_bundle"]
GREEDY = ["dense_greedy", "sparse_single", "sparse_bundle"]


def key(r):
    return r["method"] + ("" if r["lookahead"] or r["method"] not in GREEDY else "__nolook")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); a = ap.parse_args()
    root = Path(a.root)
    rows = [json.loads(p.read_text()) for p in sorted(root.glob("*/*/*/*/*/summary.json"))]
    failed = sorted(str(p) for p in root.glob("*/*/*/*/*/FAILED.private.json"))
    grid = json.loads((root / "grid.json").read_text())
    fields = ["dataset", "arm", "setting", "max_bytes", "max_verify_calls", "variant", "val_accepted", "val_n",
              "dev_accepted", "dev_forecast_final", "dev_n", "public_bytes", "nodes", "leaves", "stored_override_entries",
              "verify_calls", "main_verify_calls", "lookahead_verify_calls", "verify_budget_skips",
              "installed_actions", "installed_dev_rows_rescued", "installed_dev_blocker_pairs_removed",
              "candidates_generated", "candidates_over_bytes", "stop_reason", "recheck_starter", "recheck_arm",
              "val_accepted_wrong_reference", "val_point_violations", "dev_point_violations",
              "verifier_seconds", "compile_wall_seconds"]
    with (root / "stage3_rows.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader()
        for r in rows:
            w.writerow({f: (key(r) if f == "variant" else r[f]) for f in fields})

    cells = collections.defaultdict(dict)  # (ds, arm, setting, b, c) -> variant -> row
    for r in rows:
        cells[(r["dataset"], r["arm"], r["setting"], r["max_bytes"], r["max_verify_calls"])][key(r)] = r
    expected_per_cell = len(grid["methods"]) + len(grid["lookahead_off_variants"])
    incomplete = [list(k) for k, v in cells.items() if len(v) != expected_per_cell]

    # Q4: tree vs root (global_pair_abs, same symmetric kind)
    q4 = []
    for k, v in sorted(cells.items()):
        root_set = set(v["global_pair_abs"]["val_accepted_indices"])
        for m in TREE + [g + "__nolook" for g in GREEDY]:
            r = v[m]; s = set(r["val_accepted_indices"])
            q4.append({"cell": list(k), "variant": m, "val_accepted": r["val_accepted"],
                       "root_val_accepted": len(root_set), "delta_vs_root": r["val_accepted"] - len(root_set),
                       "rows_gained_vs_root": sorted(s - root_set), "rows_lost_vs_root": sorted(root_set - s),
                       "dev_delta_vs_root": r["dev_accepted"] - v["global_pair_abs"]["dev_accepted"],
                       "public_bytes": r["public_bytes"], "nodes": r["nodes"]})
    # Q1-Q3 pairwise
    def pair(a_, b_):
        out = []
        for k, v in sorted(cells.items()):
            out.append({"cell": list(k), "a": a_, "b": b_, "val_a": v[a_]["val_accepted"], "val_b": v[b_]["val_accepted"],
                        "bytes_a": v[a_]["public_bytes"], "bytes_b": v[b_]["public_bytes"],
                        "calls_a": v[a_]["verify_calls"], "calls_b": v[b_]["verify_calls"],
                        "same_artifact": v[a_]["public_bytes"] == v[b_]["public_bytes"] and v[a_]["nodes"] == v[b_]["nodes"]
                                         and v[a_]["val_accepted_indices"] == v[b_]["val_accepted_indices"]})
        return out
    q1 = {"dense_greedy_vs_sparse_bundle": pair("dense_greedy", "sparse_bundle"),
          "width_vs_sparse_bundle": pair("width", "sparse_bundle")}
    q1_same_tree = [{"cell": list(k), "variant": m, **v[m]["same_tree_dense"], "sparse_bytes": v[m]["public_bytes"],
                     "sparse_val": v[m]["val_accepted"]}
                    for k, v in sorted(cells.items()) for m in v if v[m].get("same_tree_dense")]
    q2 = pair("sparse_single", "sparse_bundle")
    q3 = {m: pair(m, m + "__nolook") for m in GREEDY}

    # pre-registered verdicts
    def max_delta(pred):
        d = [x["delta_vs_root"] for x in q4 if pred(x)]
        return (max(d), min(d)) if d else (None, None)
    E = {}
    for name, pred in [("E1_armA_pilot", lambda x: x["cell"][1] == "A" and x["cell"][2] == "pilot"),
                       ("E2_armA_deep", lambda x: x["cell"][1] == "A" and x["cell"][2] == "deep"),
                       ("E3_armB_pilot", lambda x: x["cell"][1] == "B" and x["cell"][2] == "pilot"),
                       ("E3_armB_deep", lambda x: x["cell"][1] == "B" and x["cell"][2] == "deep")]:
        hi, lo = max_delta(pred)
        E[name] = {"max_delta_vs_root": hi, "min_delta_vs_root": lo,
                   "falsified": hi is not None and hi >= 2, "within_expected_0": hi == 0 and lo == 0}
    greedy_installs = [{"cell": list(k), "variant": m, "installed": v[m]["installed_actions"],
                        "dev_rows_rescued": v[m]["installed_dev_rows_rescued"]}
                       for k, v in sorted(cells.items()) for m in v
                       if m.split("__")[0] in GREEDY and v[m]["installed_actions"] > 0]
    E["E4_greedy_no_positive_action"] = {"cells_with_greedy_installs": len(greedy_installs),
                                         "falsified": bool(greedy_installs), "installs": greedy_installs}
    A_B = []  # arm B vs arm A on the same cell/variant
    for k, v in sorted(cells.items()):
        if k[1] != "B": continue
        va = cells[(k[0], "A") + k[2:]]
        for m in v:
            A_B.append({"cell": [k[0]] + list(k[2:]), "variant": m, "val_A": va[m]["val_accepted"], "val_B": v[m]["val_accepted"],
                        "dev_A": va[m]["dev_accepted"], "dev_B": v[m]["dev_accepted"],
                        "bytes_A": va[m]["public_bytes"], "bytes_B": v[m]["public_bytes"],
                        "verifier_s_A": va[m]["verifier_seconds"], "verifier_s_B": v[m]["verifier_seconds"]})
    ident = [json.loads(p_.read_text())["artifact_id"] == json.loads(Path(str(p_).replace("/B/", "/A/")).read_text())["artifact_id"]
             for p_ in sorted(root.glob("*/B/*/*/*/artifact.json"))]
    stops = collections.Counter((r["dataset"], r["arm"], r["setting"], key(r), r["stop_reason"]) for r in rows)
    audits = {"n_compiles": len(rows), "failed_jobs": failed, "incomplete_cells": incomplete,
              "recheck_starter": dict(collections.Counter(r["recheck_starter"] for r in rows)),
              "recheck_starter_by_arm": {arm: dict(collections.Counter(r["recheck_starter"] for r in rows if r["arm"] == arm))
                                         for arm in ("A", "B")},
              "recheck_arm": dict(collections.Counter(r["recheck_arm"] for r in rows)),
              "val_accepted_wrong_reference": sum(r["val_accepted_wrong_reference"] for r in rows),
              "arm_A_B_identical_artifacts": sum(ident), "arm_A_B_pairs": len(ident),
              "point_violations": sum(r["val_point_violations"] + r["dev_point_violations"] for r in rows)}
    out = {"schema": "stage3-summary-v1", "grid": grid, "audits": audits, "expectations": E,
           "q4_tree_vs_root": q4, "q1_dense_vs_sparse": q1, "q1_same_tree_dense": q1_same_tree,
           "q2_single_vs_bundle": q2, "q3_lookahead_vs_greedy": q3, "arm_B_vs_A": A_B,
           "stop_reasons": [{"cell": list(k[:4]), "stop_reason": k[4], "count": n} for k, n in sorted(stops.items())],
           "evidence": "VERIFIED_APPROXIMATION bounds (Arm B: extension verifier); acceptance on ideal polynomial "
                       "scores of the frozen pilot val subset; no HE execution"}
    (root / "stage3_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"audits": audits, "expectations": {k: {kk: vv for kk, vv in v.items() if kk != "installs"}
                                                         for k, v in E.items()}}, indent=1))


if __name__ == "__main__":
    main()
