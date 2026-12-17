#!/usr/bin/env python3
"""Review round 1, X1: pass-rate sensitivity sweep [COST-SIM on measured COST]
(notes/review_round_1_preregistration.md).

Scheduler and measured warm batch pools of Stage 4 (OptDigits, b = 1 and 16; b = 128 from the X7 timing run if
given). Only the fast-gate outcomes are synthetic:
  independent: a seeded subset of round(a*128) validation rows passes the fast gate (row-level);
  block:       all arrivals of a block of 16 consecutive arrivals pass or fail together, P(pass) = a.
Precise-gate outcomes are the measured ones of the campaign repetition used as simulation seed.
Run from SelectiveHE/:
  python ../analysis/review1_passrate.py --measure runs/guide/stage4/measure \
      --timing runs/guide/review1/timing/timing.json --out runs/guide/review1/passrate.json
"""
from __future__ import annotations
import argparse, itertools, json, random, statistics, sys
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path.cwd()))
import stage4_lib as L  # noqa: E402
import stage4_des as D  # noqa: E402
from selective_he.exact import save_json  # noqa: E402

AS = [round(0.1 * i, 1) for i in range(11)]
RHOS = [0.3, 0.5, 0.7]
SEEDS = [1, 2, 3, 4, 5]
BW = {16: 30.0, 1: 0.0, 128: 30.0}
N_PERM = 4


def _init(measure, timing):
    D._init(measure, None)
    D.W.clear(); D.W.update(BW)
    if timing:
        t = json.loads(Path(timing).read_text())
        for r in t["parts"]["b128"]["records"]:
            if r["phase"] == "measure":
                rr = dict(r); rr.setdefault("server_seconds", r["server_seconds"])
                D.CAMP["pools"].setdefault((r["profile"], 128), []).append(rr)


def outcomes_for(variant, a, seed, rows, measured):
    """Arrival-indexed outcomes; precise = measured outcome of the arrival's row."""
    rng = random.Random(900_000 + seed * 1000 + int(round(a * 100)))
    n = len(rows)
    if variant == "independent":
        k = round(a * 128)
        passing = set(rng.sample(range(128), k))
        fast = [rows[i] in passing for i in range(n)]
    else:
        blocks = [rng.random() < a for _ in range((n + 15) // 16)]
        fast = [blocks[i // 16] for i in range(n)]
    out = {"fast": {}, "precise": {}}
    for i in range(n):
        m = measured["precise"][rows[i]]
        out["fast"][i] = {"accepted": fast[i], "candidate": m["candidate"], "agrees": True}
        out["precise"][i] = m
    return out


def job(args):
    variant, b, rho, seed, a, policy = args
    if (policy, b) and ("precise", b) not in D.CAMP["pools"]:
        return None
    lam = rho * b / L.mean_service(D.CAMP, "precise", b)
    arrivals, rows = L.make_stream(seed, N_PERM, lam)
    measured = D.CAMP["outcomes"][seed]
    outs = outcomes_for(variant, a, seed, rows, measured)
    ident = list(range(len(rows)))
    final, log, extra = D.simulate(policy, b, arrivals, ident, outs, 10_000 + seed)
    m = D.metrics(final, log, extra, len(rows))
    return {"variant": variant, "b": b, "rho": rho, "seed": seed, "a": a, "policy": policy,
            "work": m["work_seconds_per_request"], "latency_mean": m["latency_mean"], "latency_p95": m["latency_p95"],
            "throughput": m["throughput"], "states": m["states"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--measure", required=True); ap.add_argument("--timing"); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=20)
    a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit("refusing to overwrite")
    bs = [1, 16] + ([128] if a.timing else [])
    jobs = []
    for variant, b, rho, seed in itertools.product(("independent", "block"), bs, RHOS, SEEDS):
        if variant == "block" and b == 1:
            continue
        jobs.append((variant, b, rho, seed, 0.0, "P1"))
        for aa in AS:
            for pol in ("P2", "P3"):
                jobs.append((variant, b, rho, seed, aa, pol))
    _init(a.measure, a.timing)   # parent also needs the pools for the summary
    with Pool(a.workers, initializer=_init, initargs=(a.measure, a.timing)) as pool:
        rows = [r for r in pool.map(job, jobs) if r]
    # aggregate: ratios to P1 of the same variant, b, rho, seed
    p1 = {(r["variant"], r["b"], r["rho"], r["seed"]): r for r in rows if r["policy"] == "P1"}
    agg = {}
    for r in rows:
        if r["policy"] == "P1":
            continue
        base = p1[(r["variant"], r["b"], r["rho"], r["seed"])]
        key = f"{r['variant']}|{r['b']}|{r['rho']}|{r['policy']}|{r['a']}"
        agg.setdefault(key, []).append({k: r[k] / base[k] for k in ("work", "latency_mean", "latency_p95")})
    summary = {}
    for key, v in agg.items():
        summary[key] = {k: {"mean": statistics.mean(x[k] for x in v), "min": min(x[k] for x in v),
                            "max": max(x[k] for x in v)} for k in ("work", "latency_mean", "latency_p95")}
    crossing = {}
    for variant, b, rho, pol in itertools.product(("independent", "block"), bs, RHOS, ("P2", "P3")):
        pts = [(aa, summary.get(f"{variant}|{b}|{rho}|{pol}|{aa}")) for aa in AS]
        pts = [(aa, s) for aa, s in pts if s]
        below = [aa for aa, s in pts if s["work"]["mean"] < 1.0]
        crossing[f"{variant}|{b}|{rho}|{pol}"] = min(below) if below else None
    pools = {f"{p}|{b}": L.mean_service(D.CAMP, p, b) for p in ("fast", "precise") for b in bs
             if (p, b) in D.CAMP["pools"]}
    save_json(a.out, {"evidence": "COST-SIM on measured warm OpenFHE batch records; synthetic fast-gate outcomes",
                      "W": BW, "rhos": RHOS, "seeds": SEEDS, "a_grid": AS, "n_requests": 128 * N_PERM,
                      "mean_service": pools, "summary": summary, "smallest_a_with_work_below_P1": crossing,
                      "rows": rows})
    print(json.dumps(crossing, indent=1)); print(pools)


if __name__ == "__main__":
    main()
