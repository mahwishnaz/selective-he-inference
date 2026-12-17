#!/usr/bin/env python3
"""Aggregate Stage 3b and check the pre-registered expectations (notes/stage03b_preregistration.md).

Reads runs/guide/stage3b/**/summary.json and writes
  stage3b/stage3b_rows.csv      one row per compile
  stage3b/stage3b_summary.json  part 1 (lookahead) and part 2 (synthetic control) aggregates, verdicts,
                                and the synthetic node/root bound-ratio diagnostic [DIAG]
Run from SelectiveHE/:
  python ../analysis/stage3b_summary.py --root runs/guide/stage3b
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import statistics
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path.cwd()))
from stage1_lib import load_run, certify, node_boxes  # noqa: E402
from selective_he.exact import load_json  # noqa: E402

GREEDY = ["dense_greedy", "sparse_single", "sparse_bundle"]
TREE = ["uniform", "width"] + GREEDY
HANDBOOK = {"global_uniform": 57, "global_coordinate": 68, "global_pair_abs": 82, "global_pair_interval": 88,
            "uniform": 102, "width": 102, "dense_greedy": 86, "sparse_single": 86, "sparse_bundle": 86}
Z = Fraction(0)


def variant(r):
    return r["method"] + ("" if r["lookahead"] or r["method"] not in GREEDY else "__nolook")


def art_id(root, k, name):
    return load_json(root / k[0] / "A" / k[1] / f"b{k[2]}_c{k[3]}" / name / "artifact.json")["artifact_id"]


def depth_of(art, n):
    d = 0
    while art["nodes"][n]["parent"] is not None:
        n = art["nodes"][n]["parent"]; d += 1
    return d


def ratio_diag(art_path):
    """Node/root |d_ij| bound ratios on a compiled tree, interval verifier (Arm A). PROVED bounds; DIAG use."""
    ctx = load_run(Path("runs/guide/synthetic")); m, p = ctx["model"], ctx["fast"]
    art = load_json(art_path); boxes = node_boxes(art); k = m.n_classes
    pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
    cert = {n: certify(m, p, lo, hi, "interval", 1)[:2] for n, (lo, hi) in boxes.items()}
    absb = lambda n, i, j: max(-cert[n][0][i][j], cert[n][1][i][j], Z)
    by_depth = collections.defaultdict(list)
    for n in boxes:
        if n == 0: continue
        for i, j in pairs:
            r0 = absb(0, i, j)
            by_depth[depth_of(art, n)].append(float(absb(n, i, j) / r0) if r0 else 1.0)
    q = lambda v: {"min": min(v), "p50": statistics.median(v), "max": max(v), "n": len(v),
                   "share_below_1": sum(x < 1 for x in v) / len(v)}
    allv = [x for v in by_depth.values() for x in v]
    return {"artifact": str(art_path), "nodes": len(art["nodes"]), "all": q(allv),
            "by_depth": {d: q(v) for d, v in sorted(by_depth.items())}}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); a = ap.parse_args()
    root = Path(a.root)
    rows = [json.loads(p.read_text()) for p in sorted(root.glob("*/*/*/*/*/summary.json"))]
    failed = sorted(str(p) for p in root.glob("*/*/*/*/*/FAILED.private.json"))
    fields = ["dataset", "setting", "max_bytes", "max_verify_calls", "variant", "val_accepted", "val_n", "dev_accepted",
              "public_bytes", "nodes", "verify_calls", "main_verify_calls", "lookahead_verify_calls",
              "main_budget_skips", "lookahead_budget_skips", "lookahead_complete", "installed_actions",
              "installed_dev_rows_rescued", "installed_dev_blocker_pairs_removed", "candidates_generated",
              "stop_reason", "recheck_starter", "val_accepted_wrong_reference", "val_point_violations",
              "dev_point_violations", "verifier_seconds", "compile_wall_seconds"]
    with (root / "stage3b_rows.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader()
        for r in rows:
            w.writerow({f: (variant(r) if f == "variant" else r.get(f)) for f in fields})
    cells = collections.defaultdict(dict)
    for r in rows:
        cells[(r["dataset"], r["setting"], r["max_bytes"], r["max_verify_calls"])][variant(r)] = r

    audits = {"n_compiles": len(rows), "failed_jobs": failed,
              "recheck_starter": dict(collections.Counter(r["recheck_starter"] for r in rows)),
              "val_accepted_wrong_reference": sum(r["val_accepted_wrong_reference"] for r in rows),
              "point_violations": sum(r["val_point_violations"] + r["dev_point_violations"] for r in rows)}

    # ---- part 1: lookahead
    p1 = []
    for k, v in sorted(cells.items()):
        if k[0] == "synthetic": continue
        root_val = v["global_pair_abs"]["val_accepted"]
        for m in GREEDY:
            on, off = v[m], v[m + "__nolook"]
            p1.append({"cell": list(k), "method": m, "root_val": root_val,
                       "val_on": on["val_accepted"], "val_off": off["val_accepted"],
                       "installed_on": on["installed_actions"], "installed_off": off["installed_actions"],
                       "calls_on_main": on["main_verify_calls"], "calls_on_lookahead": on["lookahead_verify_calls"],
                       "calls_off": off["verify_calls"], "lookahead_need_upper_bound": on["lookahead_need_upper_bound"],
                       "lookahead_skips_on": on["lookahead_budget_skips"], "main_skips_on": on["main_budget_skips"],
                       "lookahead_complete": on["lookahead_complete"],
                       "stop_on": on["stop_reason"], "stop_off": off["stop_reason"],
                       "bytes_on": on["public_bytes"], "bytes_off": off["public_bytes"],
                       "same_artifact": art_id(root, k, m) == art_id(root, k, m + "__nolook"),
                       "verifier_s_on": on["verifier_seconds"], "verifier_s_off": off["verifier_seconds"]})
    E1 = {"compiles_on": len(p1), "complete": sum(x["lookahead_complete"] for x in p1),
          "installs_on": sum(x["installed_on"] for x in p1), "on_ne_off": sum(x["val_on"] != x["val_off"] for x in p1),
          "on_ne_root": sum(x["val_on"] != x["root_val"] for x in p1),
          "stop_on": dict(collections.Counter(x["stop_on"] for x in p1)),
          "same_artifact_on_off": sum(x["same_artifact"] for x in p1)}
    E1["falsified"] = E1["installs_on"] > 0 or E1["on_ne_off"] > 0
    E1["declaration_failed_incomplete"] = E1["complete"] != E1["compiles_on"]

    # ---- part 2: synthetic control
    p2 = []
    for k, v in sorted(cells.items()):
        if k[0] != "synthetic": continue
        root_val = v["global_pair_abs"]["val_accepted"]
        for m, r in sorted(v.items()):
            p2.append({"cell": list(k), "variant": m, "val_accepted": r["val_accepted"], "root_val": root_val,
                       "delta_vs_root": r["val_accepted"] - root_val, "dev_accepted": r["dev_accepted"],
                       "public_bytes": r["public_bytes"], "nodes": r["nodes"], "verify_calls": r["verify_calls"],
                       "installed_actions": r["installed_actions"],
                       "installed_dev_rows_rescued": r["installed_dev_rows_rescued"],
                       "installed_dev_blocker_pairs_removed": r["installed_dev_blocker_pairs_removed"],
                       "stop_reason": r["stop_reason"]})
    hb = {x["variant"]: x["val_accepted"] for x in p2 if x["cell"][1] == "handbook" and "__" not in x["variant"]}
    gridA = [x for x in p2 if x["cell"][1] == "pilot"]
    trees = [x for x in gridA if x["variant"].split("__")[0] in TREE]
    E2 = {"handbook_counts": hb, "handbook_expected": HANDBOOK, "handbook_reproduced": hb == HANDBOOK,
          "gridA_max_delta_tree": max(x["delta_vs_root"] for x in trees),
          "gridA_min_delta_tree": min(x["delta_vs_root"] for x in trees),
          "gridA_greedy_installs_with_positive_rescue": sum(1 for x in trees if x["variant"].split("__")[0] in GREEDY
                                                            and x["installed_actions"] > 0 and x["installed_dev_rows_rescued"] > 0),
          "gridA_greedy_compiles": sum(1 for x in trees if x["variant"].split("__")[0] in GREEDY)}
    diag = ratio_diag(root / "synthetic/A/pilot/b131072_c129/uniform/artifact.json")
    E2["diag_share_ratio_below_1"] = diag["all"]["share_below_1"]
    E2["control_passed"] = (E2["handbook_reproduced"] and E2["gridA_max_delta_tree"] >= 2
                            and E2["gridA_greedy_installs_with_positive_rescue"] > 0 and diag["all"]["min"] < 1)

    out = {"schema": "stage3b-summary-v1", "grid": load_json(root / "grid.json"), "audits": audits,
           "expectations": {"part1_lookahead": E1, "part2_synthetic_control": E2},
           "part1_lookahead": p1, "part2_synthetic": p2, "part2_ratio_diag": diag,
           "evidence": "VERIFIED_APPROXIMATION bounds (Arm A); OptDigits/PenDigits acceptance on ideal polynomial "
                       "scores of the frozen pilot val subset; synthetic acceptance on the pilot's frozen bounded-backend "
                       "val cache (simulated, not CKKS); no HE execution"}
    (root / "stage3b_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"audits": audits, "E1": E1, "E2": E2, "diag_all": diag["all"]}, indent=1))


if __name__ == "__main__":
    main()
