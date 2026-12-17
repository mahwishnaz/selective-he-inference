#!/usr/bin/env python3
"""Stage 4b aggregates: wait limit W = 10 (Stage 4) vs 30 vs 90 s at b = 16 (notes/stage04b_preregistration.md).

Inputs: <stage4>/des/des_grid.json (W = 10, b = 16 rows), <root>/des/des_grid_W30.json, des_grid_W90.json,
<root>/des/des_validation.json, <root>/live/live_runs.json.
Writes <root>/stage4b_summary.json and <root>/stage4b_rows.csv.
Run from SelectiveHE/:
  python ../analysis/stage4b_summary.py --root runs/guide/stage4b --stage4 runs/guide/stage4
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import statistics
from pathlib import Path

POLICIES = ["P1", "P2", "P3", "ORACLE_P3"]
KEYS = ["work_seconds_per_request", "server_seconds_per_request", "latency_mean", "latency_p95", "throughput",
        "mean_rows_per_batch", "accepted", "retried", "bytes_per_request"]


def st(v):
    v = list(v)
    return {"mean": statistics.mean(v), "sd": statistics.stdev(v) if len(v) > 1 else 0.0, "n": len(v)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True); ap.add_argument("--stage4", type=Path, required=True)
    a = ap.parse_args()
    grids = {10: [r for r in json.loads((a.stage4 / "des/des_grid.json").read_text())["rows"]
                  if r["b"] == 16 and r["policy"] in POLICIES]}
    for w in (30, 90):
        grids[w] = json.loads((a.root / f"des/des_grid_W{w}.json").read_text())["rows"]
    rhos = sorted({r["rho"] for r in grids[10]})
    agg, rel = {}, {}
    for w, rows in grids.items():
        by = {(r["policy"], r["rho"], r["seed"]): r for r in rows}
        g = collections.defaultdict(list)
        for r in rows: g[(r["policy"], r["rho"])].append(r)
        for (pol, rho), rs in g.items():
            agg[f"{w}|{pol}|{rho}"] = {k: st(r[k] for r in rs) for k in KEYS}
            agg[f"{w}|{pol}|{rho}"]["states"] = {s: statistics.mean(r["states"].get(s, 0) for r in rs)
                                                 for s in ("ACCEPT_FAST", "ACCEPT_PRECISE", "INCONCLUSIVE")}
            rel[f"{w}|{pol}|{rho}"] = {k: st(by[(pol, rho, r["seed"])][k] / by[("P1", rho, r["seed"])][k] for r in rs)
                                       for k in ("work_seconds_per_request", "latency_mean", "latency_p95")}
    ratio = lambda w, rho: rel[f"{w}|P3|{rho}"]["work_seconds_per_request"]["mean"]
    adv = {w: [rho for rho in rhos if ratio(w, rho) < 1] for w in grids}
    # E4: above saturation W does not matter (|mean difference| <= 2 sd of the W = 10 seeds, or <= 1%)
    e4 = []
    for w in (30, 90):
        for pol in ("P1", "P2", "P3"):
            for rho in [r for r in rhos if r >= 1.1]:
                for k in ("work_seconds_per_request", "latency_p95", "throughput"):
                    x, y = agg[f"{w}|{pol}|{rho}"][k], agg[f"10|{pol}|{rho}"][k]
                    ok = abs(x["mean"] - y["mean"]) <= max(2 * y["sd"], 0.01 * abs(y["mean"]))
                    e4.append({"W": w, "policy": pol, "rho": rho, "metric": k, "W_mean": x["mean"],
                               "W10_mean": y["mean"], "match": ok})
    lat_up = {w: {pol: [rho for rho in rhos if rho <= 0.5 and agg[f"{w}|{pol}|{rho}"]["latency_p95"]["mean"]
                        > agg[f"10|{pol}|{rho}"]["latency_p95"]["mean"]] for pol in ("P1", "P2", "P3")} for w in (30, 90)}
    val = json.loads((a.root / "des/des_validation.json").read_text())
    live = json.loads((a.root / "live/live_runs.json").read_text())
    live_rows = [{"policy": r["policy"], "rep": r["rep"], "states": r["metrics"]["states"],
                  **{k: r["metrics"][k] for k in ("latency_mean", "latency_p95", "throughput", "work_seconds_per_request",
                                                  "server_seconds_per_request", "mean_rows_per_batch")}}
                 for r in live["runs"]]
    E = {"E1_W90_P3_over_P1_ge_1_all_rho": not adv[90], "E2_W30_advantage_rhos": adv[30],
         "E2_expected_at_most_rho_0.1": all(r <= 0.1 for r in adv[30]),
         "E3_low_load_p95_increase_rhos": lat_up,
         "E4_above_saturation_matches_W10": sum(x["match"] for x in e4), "E4_cells": len(e4),
         "E5_validation_pass": all(x["pass"] for x in val["results"]),
         "P3_work_advantage_rhos_by_W": {str(w): v for w, v in adv.items()},
         "falsified": bool(adv[90])}
    out = {"schema": "stage4b-summary-v1", "W": sorted(grids), "rhos": rhos, "agg": agg, "relative_to_P1": rel,
           "expectations": E, "e4_detail": e4, "validation": val, "live": {"W": live["W"], "rho": live["rho"],
                                                                         "lambda": live["lambda"], "runs": live_rows},
           "evidence": "COST-SIM (trace-driven DES on Stage 4 measured warm batches), validated by COST (live)"}
    (a.root / "stage4b_summary.json").write_text(json.dumps(out, indent=1))
    with (a.root / "stage4b_rows.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["W", "policy", "rho"] + [f"{k}_mean" for k in KEYS] + ["work_ratio_to_P1", "p95_ratio_to_P1"])
        for k, v in sorted(agg.items(), key=lambda kv: (int(kv[0].split("|")[0]), kv[0].split("|")[1], float(kv[0].split("|")[2]))):
            W_, pol, rho = k.split("|")
            w.writerow([W_, pol, rho] + [f"{v[x]['mean']:.6g}" for x in KEYS]
                       + [f"{rel[k]['work_seconds_per_request']['mean']:.6g}", f"{rel[k]['latency_p95']['mean']:.6g}"])
    print(json.dumps(E, indent=1))


if __name__ == "__main__":
    main()
