#!/usr/bin/env python3
"""Stage 4 step 1 — warm measurement campaign on real OpenFHE (notes/stage04_preregistration.md).

5 repetitions; per repetition a fresh warm server for b=16, then one for b=1.
b=16: warm-up fast+precise on val rows 0-15 (discarded), then 8 batches of 16 val rows, fast and precise,
      order alternating by (batch + repetition).
b=1:  warm-up fast+precise on one row (discarded), then val positions 0-15 one at a time (amendment 1).
Writes <out>/b<b>/rep<r>/records.json (+ the server's result files). Evidence: [COST] measured warm batch
times on one host; [EMPIRICAL_HE] observed CKKS scores and errors (eta not validated).
Run from SelectiveHE/:  python ../analysis/stage4_measure.py --out runs/guide/stage4/measure
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage4_lib as L  # noqa: E402
from selective_he.exact import save_json  # noqa: E402

B1_ROWS = list(range(16))  # val-subset positions 0-15 (amendment 1: Stage 2 IDs are not in this subset)
REPS = 5


def batch_record(ctx, srv, profile, rows, phase):
    t0 = time.perf_counter()
    r = srv.run(profile, rows)
    g, gate_s = L.gate(ctx, profile, rows, r["scores"])
    S = time.perf_counter() - t0
    a = L.audit(ctx, profile, rows, r["scores"])
    server_s = sum(v for k, v in r["timings_seconds"].items()
                   if k in ("server_deserialize_inputs", "server_evaluate", "server_serialize_outputs"))
    return {"phase": phase, "profile": profile, "rows": rows, "n": len(rows), "service_seconds": S,
            "server_seconds": server_s, "client_gate_seconds": gate_s, "timings": r["timings_seconds"],
            "driver": r["driver_seconds"], "bytes": r["serialized_bytes"], "rss_kb": r["rss_kb"],
            "peak_rss_kb": r["peak_rss_kb"], "parameters": r["parameters"],
            "accepted": [x["accepted"] for x in g], "candidate": [x["candidate"] for x in g],
            "blocking": [len(x["blocking_pairs"]) for x in g], "reason": [x["reason"] for x in g],
            "agrees": [x["agrees"] for x in a], "obs_error": [x["obs_error"] for x in a],
            "exceeds_eta": [x["exceeds_eta"] for x in a], "result_file": r["result_file"]}


def run_rep(ctx, b, rep, out):
    d = out / f"b{b}" / f"rep{rep}"
    if (d / "records.json").exists():
        print("skip", d, flush=True); return
    srv = L.WarmServer(ctx, 16 if b == 16 else 8, d)
    recs = []
    try:
        if b == 16:
            recs += [batch_record(ctx, srv, p, list(range(16)), "warmup") for p in ("fast", "precise")]
            for j in range(8):
                rows = list(range(16 * j, 16 * j + 16))
                order = ("fast", "precise") if (j + rep) % 2 == 0 else ("precise", "fast")
                recs += [batch_record(ctx, srv, p, rows, "measure") for p in order]
        else:
            pos = B1_ROWS
            recs += [batch_record(ctx, srv, p, [pos[0]], "warmup") for p in ("fast", "precise")]
            for j, row in enumerate(pos):
                order = ("fast", "precise") if (j + rep) % 2 == 0 else ("precise", "fast")
                recs += [batch_record(ctx, srv, p, [row], "measure") for p in order]
    finally:
        srv.close()
    save_json(d / "records.json", {"b": b, "rep": rep, "slots": srv.slots, "ready": srv.ready,
                                   "model_exports": srv.export, "records": recs})
    print(time.strftime("%H:%M:%S"), "done", d, flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--run", type=Path, default=L.RUN, help="pilot run directory (default: Stage 4 OptDigits)")
    ap.add_argument("--fast-artifact", default="sparse_bundle.json")
    ap.add_argument("--reps", type=int, default=REPS, help="b=16 repetitions (default 5)")
    ap.add_argument("--b1-reps", type=int, default=None, help="b=1 repetitions (default: same as --reps)")
    a = ap.parse_args()
    ctx = L.load_context(a.run, a.fast_artifact)
    b1_reps = a.reps if a.b1_reps is None else a.b1_reps
    a.out.mkdir(parents=True, exist_ok=True)
    save_json(a.out / ("protocol.json" if not (a.out / "protocol.json").exists() else "protocol_resume1.json"), {"reps": a.reps, "b1_reps": b1_reps, "run": str(a.run), "fast_artifact": a.fast_artifact,
                                         "order": "per rep: b16 then b1", "b1_rows": B1_ROWS, "amendment": "b1 rows = val positions 0-15",
                                         "binary": str(L.BIN), "settings": L.SETTINGS, "host": platform.node(),
                                         "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    for rep in range(1, a.reps + 1):
        for b in (16, 1):
            if b == 1 and rep > b1_reps:
                continue
            run_rep(ctx, b, rep, a.out)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
