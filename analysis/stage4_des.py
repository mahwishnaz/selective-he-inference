#!/usr/bin/env python3
"""Stage 4 step 2 — trace-driven discrete-event simulation [COST-SIM] (notes/stage04_preregistration.md).

Service times, phases and bytes are measured warm OpenFHE batch records from the step-1 campaign, drawn
with replacement per executed batch (same profile and batch size). Gate outcomes per row are the measured
CKKS outcomes of campaign repetition s. The scheduler is stage4_lib.run_policy (shared with the live run).

  grid:      python ../analysis/stage4_des.py grid --measure runs/guide/stage4/measure --out runs/guide/stage4/des
  validate:  python ../analysis/stage4_des.py validate --measure ... --live runs/guide/stage4/live --out ...
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import statistics
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage4_lib as L  # noqa: E402
from selective_he.exact import save_json  # noqa: E402

POLICIES = ["P1", "P2", "P3", "ORACLE_P2", "ORACLE_P3"]
RHOS = [0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.5, 2.0, 3.0]
SEEDS = [1, 2, 3, 4, 5]
W = {16: 10.0, 1: 0.0}
N_PERM = 4
CAMP = None


def simulate(policy, b, arrivals, rows, outcomes, draw_seed):
    rng = random.Random(draw_seed)
    clock = L.VirtualClock()
    oracle = L.POLICIES[policy]["gate"] == "oracle"

    def execute(stage, rids):
        rec = rng.choice(CAMP["pools"][(stage, b)])
        clock.advance(rec["service_seconds"])
        outs = [outcomes[stage][rows[rid]] for rid in rids]
        acc = [o["agrees"] if (oracle and stage == "fast") else o["accepted"] for o in outs]
        return acc, {"service_seconds": rec["service_seconds"], "server_seconds": rec["server_seconds"],
                     "bytes": rec["bytes"]["input_ciphertexts_total"] + rec["bytes"]["output_ciphertexts_total"],
                     "detail": [{"candidate": o["candidate"], "agrees": o["agrees"]} for o in outs]}
    final, log, extra = L.run_policy(policy, b, W[b], arrivals, rows, execute, clock)
    return final, log, extra


def metrics(final, log, extra, n):
    s = L.summarize(final, log, n)
    c = L.batch_cost(log)
    s.update({k: c[k] for k in c})
    s.update({"server_seconds_per_request": c["server_seconds"] / n, "work_seconds_per_request": c["service_seconds"] / n,
              "bytes_per_request": c["bytes"] / n, "max_queue_new": extra["max_queue"]["new"],
              "max_queue_retry": extra["max_queue"]["retry"],
              "retry_coordination_mean_s": (statistics.mean(extra["retry_coordination_seconds"])
                                            if extra["retry_coordination_seconds"] else 0.0),
              "accepted_wrong_reference": sum(1 for f in final if f["state"].startswith("ACCEPT") and f.get("agrees") is False),
              "accepted_rows": sorted({f["row"] for f in final if f["state"].startswith("ACCEPT")})})
    return s


def grid_job(job):
    policy, b, rho, seed = job
    lam = rho * b / L.mean_service(CAMP, "precise", b)
    arrivals, rows = L.make_stream(seed, N_PERM, lam)
    final, log, extra = simulate(policy, b, arrivals, rows, CAMP["outcomes"][seed], 10_000 + seed)
    m = metrics(final, log, extra, len(rows))
    return {"policy": policy, "b": b, "rho": rho, "seed": seed, "lambda": lam, "W": W[b], **m}


def _init(measure, w=None):
    global CAMP
    CAMP = L.load_campaign(measure)
    if w:
        W.update(w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["grid", "validate"])
    ap.add_argument("--measure", type=Path, required=True)
    ap.add_argument("--live", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--W16", type=float, default=None, help="wait limit at b=16 (default: Stage 4's 10 s)")
    ap.add_argument("--tag", default="", help="suffix for des_grid_<tag>.json (default: des_grid.json)")
    ap.add_argument("--policies", nargs="+", default=None)
    a = ap.parse_args()
    if a.W16 is not None:
        W[16] = a.W16
    a.out.mkdir(parents=True, exist_ok=True)
    if a.mode == "grid":
        pols = a.policies or POLICIES
        bs = [1, 16] if a.W16 is None else [16]
        jobs = list(itertools.product(pols, bs, RHOS, SEEDS))
        with Pool(a.workers, initializer=_init, initargs=(a.measure, dict(W))) as pool:
            rows = pool.map(grid_job, jobs)
        save_json(a.out / (f"des_grid_{a.tag}.json" if a.tag else "des_grid.json"), {"policies": pols, "rhos": RHOS, "seeds": SEEDS, "W": W,
                                              "n_perm": N_PERM, "rows": rows,
                                              "evidence": "COST-SIM: trace-driven DES on measured warm OpenFHE batch records"})
        print(len(rows), "DES runs")
    else:
        _init(a.measure)
        live = json.loads((a.live / "live_runs.json").read_text())
        bl = live.get("b", 16)
        W[bl] = live["W"]
        out = []
        for pol in sorted({r["policy"] for r in live["runs"]}):
            lr = [r for r in live["runs"] if r["policy"] == pol]
            arrivals, rows = lr[0]["arrivals"], lr[0]["rows"]
            sims = [metrics(*simulate(pol, bl, arrivals, rows, CAMP["outcomes"][1], 20_000 + k), len(rows))
                    for k in range(200)]
            pred = {k: statistics.mean(s[k] for s in sims) for k in ("latency_mean", "latency_p95", "throughput")}
            obs = {k: statistics.mean(r["metrics"][k] for r in lr) for k in pred}
            err = {k: (pred[k] - obs[k]) / obs[k] for k in pred}
            out.append({"policy": pol, "predicted": pred, "observed_live_mean_of_reps": obs, "relative_error": err,
                        "pass": abs(err["latency_mean"]) <= 0.10 and abs(err["latency_p95"]) <= 0.10
                                and abs(err["throughput"]) <= 0.05,
                        "predicted_p5_p95": {k: (sorted(s[k] for s in sims)[9], sorted(s[k] for s in sims)[189])
                                             for k in pred}})
        save_json(a.out / "des_validation.json", {"criterion": "mean/p95 latency within 10%, throughput within 5%",
                                                  "W": W[bl], "b": bl, "rho": live["rho"],
                                                  "replicates": 200, "results": out})
        print(json.dumps([{k: x[k] for k in ("policy", "relative_error", "pass")} for x in out], indent=1))


if __name__ == "__main__":
    main()
