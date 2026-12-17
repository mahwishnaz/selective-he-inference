#!/usr/bin/env python3
"""Stage 4 step 3 — real wall-clock policy runs on the warm OpenFHE server [COST], [EMPIRICAL_HE].

b = 16, rho = 0.5 (lambda = 0.5 * 16 / mean measured precise batch time), the first 128 requests of the
seed-1 stream, W = 10 s. Policies P1, P2, P3, ORACLE_P3; 2 repetitions in orders P1 P2 P3 O / O P3 P2 P1.
Each run: fresh warm server, warm-up 1 fast + 1 precise batch (discarded), then the stream in real time
through stage4_lib.run_policy with a real clock.
Run from SelectiveHE/:  python ../analysis/stage4_live.py --measure runs/guide/stage4/measure --out runs/guide/stage4/live
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage4_lib as L  # noqa: E402
from stage4_des import metrics  # noqa: E402
from selective_he.exact import save_json  # noqa: E402

ORDERS = [["P1", "P2", "P3", "ORACLE_P3"], ["ORACLE_P3", "P3", "P2", "P1"]]
B, RHO, W, SEED = 16, 0.5, 10.0, 1


def live_run(ctx, policy, arrivals, rows, d, W=W):
    srv = L.WarmServer(ctx, 16 if B == 16 else 8, d)
    oracle = L.POLICIES[policy]["gate"] == "oracle"
    try:
        warm = [srv.run(p, list(range(min(B, 16)))) for p in ("fast", "precise")]

        def execute(stage, rids):
            rr = [rows[rid] for rid in rids]
            t0 = time.perf_counter()
            r = srv.run(stage, rr)
            if oracle and stage == "fast":
                g0 = time.perf_counter()
                cand = [L.argmax_exact(s) for s in r["scores"]]
                acc = [c == ctx["val_ref"][row] for c, row in zip(cand, rr)]
                gate_s = time.perf_counter() - g0
            else:
                g, gate_s = L.gate(ctx, stage, rr, r["scores"])
                acc = [x["accepted"] for x in g]; cand = [x["candidate"] for x in g]
            S = time.perf_counter() - t0
            server_s = sum(v for k, v in r["timings_seconds"].items()
                           if k in ("server_deserialize_inputs", "server_evaluate", "server_serialize_outputs"))
            return acc, {"service_seconds": S, "server_seconds": server_s, "gate_seconds": gate_s,
                         "bytes": r["serialized_bytes"]["input_ciphertexts_total"] + r["serialized_bytes"]["output_ciphertexts_total"],
                         "timings": r["timings_seconds"], "rss_kb": r["rss_kb"], "peak_rss_kb": r["peak_rss_kb"],
                         "result_file": r["result_file"], "rows": rr,
                         "detail": [{"candidate": c, "agrees": c == ctx["val_ref"][row]} for c, row in zip(cand, rr)]}
        clock = L.RealClock()
        final, log, extra = L.run_policy(policy, B, W, arrivals, rows, execute, clock)
    finally:
        srv.close()
    return {"policy": policy, "ready": srv.ready, "warmup_service": [w["driver_seconds"] for w in warm],
            "final": final, "log": log, "extra": extra, "metrics": metrics(final, log, extra, len(rows)),
            "arrivals": arrivals, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--measure", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--W", type=float, default=W); ap.add_argument("--rho", type=float, default=RHO)
    ap.add_argument("--policies", nargs="+", default=None, help="run these in order, --reps times (alternating order)")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--b", type=int, default=16, help="batch size (default 16 = Stage 4; 1 uses an 8-slot server as the campaign)")
    ap.add_argument("--n-perm", type=int, default=1, help="stream length in permutations of the 128 val rows (default 1 = Stage 4)")
    a = ap.parse_args()
    global B
    B = a.b
    orders = ORDERS if a.policies is None else [a.policies if r % 2 == 0 else list(reversed(a.policies))
                                                for r in range(a.reps or 1)]
    if (a.out / "live_runs.json").exists():
        raise SystemExit("refusing to overwrite existing live runs")
    ctx = L.load_context(); camp = L.load_campaign(a.measure)
    lam = a.rho * B / L.mean_service(camp, "precise", B)
    arrivals, rows = L.make_stream(SEED, a.n_perm, lam)
    runs = []
    for rep, order in enumerate(orders, 1):
        for pol in order:
            print(time.strftime("%H:%M:%S"), "start", rep, pol, flush=True)
            r = live_run(ctx, pol, arrivals, rows, a.out / f"rep{rep}" / pol, a.W)
            r["rep"] = rep; runs.append(r)
            m = r["metrics"]
            print(time.strftime("%H:%M:%S"), "done", rep, pol, {k: round(m[k], 3) for k in
                  ("latency_mean", "latency_p95", "throughput", "work_seconds_per_request")}, m["states"], flush=True)
    save_json(a.out / "live_runs.json", {"b": B, "rho": a.rho, "lambda": lam, "W": a.W, "seed": SEED, "n_perm": a.n_perm, "orders": orders,
                                         "runs": runs, "evidence": "COST (real wall clock, one host) and EMPIRICAL_HE"})
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
