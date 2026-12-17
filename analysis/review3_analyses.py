#!/usr/bin/env python3
"""Review round 3 analyses (notes/review_round_3_preregistration.md). Validation rows or frozen aggregates only.
  z1  break-even with a network transfer term (analytic on measured Stage 4 b = 16 pools)
  z2  retry-bit leakage vs reference class and margin quartile; Miller-Madow MI, bootstrap 95 % intervals
  z4  growth of the maximum CKKS error with the number of executions; per-seed, per-gate soundness counts (Stage 5)
  z5  batch-size sweep of the service (DES; b = 1, 16, 128; 2,048-request streams)
  z6  pass rate needed to beat a tuned always-precise service (X1 simulator over W)
  z7  bursty (two-state MMPP) arrivals (DES)
Run from SelectiveHE/:
  python ../analysis/review3_analyses.py --out runs/guide/review3/analyses.json --parts z1 z2 z4 z5 z6 z7
"""
from __future__ import annotations
import argparse, collections, itertools, json, math, random, statistics, sys
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path.cwd()))
from review1_aggregates import cp  # noqa: E402
import stage4_lib as L  # noqa: E402
import stage4_des as D  # noqa: E402
import review1_passrate as X1  # noqa: E402
from stage1_lib import load_run  # noqa: E402
from selective_he.exact import F, load_json, save_json  # noqa: E402
from selective_he.model import Profile, eval_polynomial, eval_reference  # noqa: E402
from selective_he.data import load_role  # noqa: E402
from selective_he.artifact import check_scores  # noqa: E402

G = Path("runs/guide")
MEASURE = G / "stage4/measure"
TIMING = G / "review1/timing/timing.json"
SEEDS = [1, 2, 3, 4, 5]
RHOS = [0.3, 0.5, 0.7]


# ---------------------------------------------------------------- z1
def z1():
    a = load_json(G / "stage4/stage4_summary.json")["analytic"]
    F16, P16, R = a["F16"], a["P16"], a["R"]
    by = {"fast": [], "precise": []}
    for f in sorted(MEASURE.glob("b16/rep*/records.json")):
        for r in load_json(f)["records"]:
            if r["phase"] == "measure":
                by[r["profile"]].append(r["bytes"]["input_ciphertexts_total"] + r["bytes"]["output_ciphertexts_total"])
    Bf, Bp = statistics.mean(by["fast"]), statistics.mean(by["precise"])
    out = {"F16": F16, "P16": P16, "R": R, "bytes_fast_batch": Bf, "bytes_precise_batch": Bp, "bandwidth": {}}
    for gbps in (None, 10.0, 1.0, 0.1):
        tf = 0.0 if gbps is None else Bf * 8 / (gbps * 1e9)
        tp = 0.0 if gbps is None else Bp * 8 / (gbps * 1e9)
        Fe, Pe = F16 + tf, P16 + tp
        out["bandwidth"]["inf" if gbps is None else str(gbps)] = {
            "transfer_fast_s": tf, "transfer_precise_s": tp, "F_eff": Fe, "P_eff": Pe,
            "pooled": (Fe + R) / Pe, "local_b16": ((Fe + R) / (Pe + R)) ** (1 / 16)}
    return out


# ---------------------------------------------------------------- z2
def _h(counts, n, mm):
    h = -sum(c / n * math.log2(c / n) for c in counts.values() if c)
    if mm:
        h += (sum(1 for c in counts.values() if c) - 1) / (2 * n * math.log(2))
    return h


def mi(xs, ys, mm=False):
    n = len(xs)
    return (_h(collections.Counter(xs), n, mm) + _h(collections.Counter(ys), n, mm)
            - _h(collections.Counter(zip(xs, ys)), n, mm))


def z2():
    res = {}
    for ds in ("optdigits", "pendigits"):
        run = G / ds
        ctx = load_run(run); m = ctx["model"]
        art = load_json(run / "experiment/public/sparse_bundle.json")
        xv, _, _ = load_role(run / "dataset", "val")
        X = [tuple(F(v) for v in r) for r in xv.tolist()]
        ref = [eval_reference(m, x) for x in X]
        refw = [max(range(len(f)), key=f.__getitem__) for f in ref]
        marg = [float(sorted(f)[-1] - sorted(f)[-2]) for f in ref]
        qs = sorted(marg); n = len(qs)
        cuts = [qs[int(n * k / 4)] for k in (1, 2, 3)]
        mq = [sum(v >= c for c in cuts) for v in marg]
        ideal = [eval_polynomial(m, ctx["fast"], x) for x in X]
        fastw = [max(range(len(s)), key=s.__getitem__) for s in ideal]
        gates = {"verifiable_fast_gate": [not check_scores(art, x, s)["accepted"] for x, s in zip(X, ideal)],
                 "oracle_gate": [fw != w for fw, w in zip(fastw, refw)]}
        rng = random.Random(0)
        boots = [[rng.randrange(n) for _ in range(n)] for _ in range(2000)]
        d = {"n": n, "margin_quartile_cuts": cuts}
        for g, rb in gates.items():
            e = {"retry_rate": sum(rb) / n}
            for tgt, ys in (("class", refw), ("margin_quartile", mq)):
                bs = sorted(mi([rb[i] for i in ix], [ys[i] for i in ix], True) for ix in boots)
                e[tgt] = {"plugin": mi(rb, ys), "miller_madow": mi(rb, ys, True),
                          "boot95_mm": [bs[49], bs[1949]]}
            e["retry_rate_by_margin_quartile"] = [sum(b for b, q in zip(rb, mq) if q == k) / max(1, mq.count(k))
                                                  for k in range(4)]
            d[g] = e
        res[ds] = d
    return res


# ---------------------------------------------------------------- z4
def z4():
    res = {"max_growth": {}, "stage5_per_seed_gate": {}}
    camps = {"optdigits": G / "stage4/measure", "pendigits": G / "stage5_step0/pendigits_measure"}
    for ds, camp in camps.items():
        ctx = load_run(G / ds); m = ctx["model"]
        prof = {"fast": ctx["fast"], "precise": Profile.from_dict(load_json(G / ds / "model/precise.json"))}
        X = [tuple(F(v) for v in r["x"]) for r in ctx["cache"]["records"]]
        ideal = {p: {} for p in prof}; rowmax = {"fast": [], "precise": []}
        for f in sorted(camp.glob("b*/rep*/records.json")):
            for r in load_json(f)["records"]:
                if r["phase"] != "measure":
                    continue
                p = r["profile"]; sc = load_json(Path(r["result_file"]))["scores"]
                for row, s in zip(r["rows"], sc):
                    if row not in ideal[p]:
                        ideal[p][row] = [float(v) for v in eval_polynomial(m, prof[p], X[row])]
                    rowmax[p].append(max(abs(a - b) for a, b in zip(s, ideal[p][row])) / float(prof[p].eta))
        rng = random.Random(0); d = {}
        for p, v in rowmax.items():
            sizes = [16 * 2 ** k for k in range(20) if 16 * 2 ** k < len(v)] + [len(v)]
            d[p] = {str(s): statistics.median(max(rng.sample(v, s)) for _ in range(1000 if s < len(v) else 1))
                    for s in sizes}
        res["max_growth"][ds] = d
    s5 = load_json(Path("runs/stage5/stage5_summary.json"))
    for ds in ("optdigits", "pendigits"):
        for sd in map(str, s5["seeds"]):
            c = s5["per_seed"][ds][sd]["ckks"]
            fw, pw = c["accepted_wrong_reference"].get("sparse_bundle", 0), c["accepted_wrong_reference"].get("precise_global", 0)
            res["stage5_per_seed_gate"][f"{ds}|{sd}"] = {
                "fast": [fw, c["fast_accepted"], *cp(fw, c["fast_accepted"])] if c["fast_accepted"] else [0, 0, None, None],
                "precise": [pw, c["precise_accepted"], *cp(pw, c["precise_accepted"])]}
    return res


# ---------------------------------------------------------------- DES helpers (z5, z6, z7)
def _init():
    X1._init(str(MEASURE), str(TIMING))


def mmpp(seed, n, lam):
    rng = random.Random(seed * 1000 + 7)
    rates, t, out, state = (1.8 * lam, 0.2 * lam), 0.0, [], 0
    end_state = rng.expovariate(1 / 60.0)
    while len(out) < n:
        dt = rng.expovariate(rates[state])
        if t + dt > end_state:
            t = end_state; state = 1 - state; end_state = t + rng.expovariate(1 / 60.0)
            continue
        t += dt; out.append(t)
    return out


def des_job(job):
    kind, policy, b, W, rho, seed, n_perm, a = job
    D.W[b] = W
    lam = rho * b / L.mean_service(D.CAMP, "precise", b)
    arrivals, rows = L.make_stream(seed, n_perm, lam)
    if kind == "z7":
        arrivals = mmpp(seed, len(rows), lam)
    if kind == "z6":
        outs = X1.outcomes_for("independent", a, seed, rows, D.CAMP["outcomes"][seed])
        final, log, extra = D.simulate(policy, b, arrivals, list(range(len(rows))), outs, 10_000 + seed)
    else:
        final, log, extra = D.simulate(policy, b, arrivals, rows, D.CAMP["outcomes"][seed], 10_000 + seed)
    mm = D.metrics(final, log, extra, len(rows))
    return {"kind": kind, "policy": policy, "b": b, "W": W, "rho": rho, "seed": seed, "a": a,
            "work": mm["work_seconds_per_request"], "p95": mm["latency_p95"], "mean": mm["latency_mean"],
            "throughput": mm["throughput"]}


def jobs_for(parts):
    J = []
    if "z5" in parts:
        for (b, W), pol, rho, s in itertools.product([(1, 0.0), (16, 10.0), (16, 30.0), (128, 30.0), (128, 90.0)],
                                                     ("P1", "P3", "ORACLE_P3"), RHOS, SEEDS):
            J.append(("z5", pol, b, W, rho, s, 16, None))
    if "z6" in parts:
        for W, rho, s in itertools.product((5.0, 10.0, 30.0, 90.0), RHOS, SEEDS):
            J.append(("z6", "P1", 16, W, rho, s, 4, 0.0))
            for a in X1.AS:
                J.append(("z6", "P3", 16, W, rho, s, 4, a))
    if "z7" in parts:
        for W, pol, rho, s in itertools.product((10.0, 30.0), ("P1", "P3", "ORACLE_P3"), RHOS, SEEDS):
            J.append(("z7", pol, 16, W, rho, s, 4, None))
    return J


def mean_by(rows, keys):
    g = collections.defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r)
    return {k: {m: statistics.mean(x[m] for x in v) for m in ("work", "p95", "mean", "throughput")} | {"n": len(v)}
            for k, v in g.items()}


def summarize_des(rows):
    out = {}
    z5 = [r for r in rows if r["kind"] == "z5"]
    if z5:
        M = mean_by(z5, ("policy", "b", "W", "rho"))
        cells = {f"{p}|{b}|{W}|{rho}": v for (p, b, W, rho), v in M.items()}
        least = {}
        for rho in RHOS:
            p1 = [v["work"] for (p, b, W, r), v in M.items() if p == "P1" and r == rho]
            p3 = [v["work"] for (p, b, W, r), v in M.items() if p == "P3" and r == rho]
            least[str(rho)] = {"least_work_P1": min(p1), "least_work_P3": min(p3), "P3_below_least_P1": min(p3) < min(p1)}
        ratio = {f"{b}|{W}|{rho}": M[("P3", b, W, rho)]["work"] / M[("P1", b, W, rho)]["work"]
                 for (p, b, W, rho) in M if p == "P1"}
        out["z5"] = {"cells": cells, "least": least, "P3_over_P1_work_same_bW": ratio}
    z6 = [r for r in rows if r["kind"] == "z6"]
    if z6:
        M = mean_by(z6, ("policy", "W", "rho", "a"))
        res = {}
        for rho in RHOS:
            p1 = [v for (p, W, r, a), v in M.items() if p == "P1" and r == rho]
            lw1 = min(v["work"] for v in p1)
            dom_all, below_least = None, None
            for a in X1.AS:
                p3 = [v for (p, W, r, aa), v in M.items() if p == "P3" and r == rho and aa == a]
                if dom_all is None and any(all(q["work"] < u["work"] and q["p95"] < u["p95"] for u in p1) for q in p3):
                    dom_all = a
                if below_least is None and any(q["work"] < lw1 for q in p3):
                    below_least = a
            res[str(rho)] = {"smallest_a_P3_dominates_every_P1": dom_all, "smallest_a_P3_below_least_P1_work": below_least,
                             "least_work_P1": lw1}
        out["z6"] = res
    z7 = [r for r in rows if r["kind"] == "z7"]
    if z7:
        M = mean_by(z7, ("policy", "W", "rho"))
        out["z7"] = {"cells": {f"{p}|{W}|{rho}": v for (p, W, rho), v in M.items()},
                     "P3_over_P1": {f"{W}|{rho}": {"work": M[("P3", W, rho)]["work"] / M[("P1", W, rho)]["work"],
                                                   "p95": M[("P3", W, rho)]["p95"] / M[("P1", W, rho)]["p95"]}
                                    for (p, W, rho) in M if p == "P1"},
                     "ORACLE_over_P1_work": {f"{W}|{rho}": M[("ORACLE_P3", W, rho)]["work"] / M[("P1", W, rho)]["work"]
                                             for (p, W, rho) in M if p == "P1"}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--parts", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=20)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit("refusing to overwrite")
    res = {"evidence": "validation rows or frozen aggregates only; see notes/review_round_3_preregistration.md"}
    for p, fn in (("z1", z1), ("z2", z2), ("z4", z4)):
        if p in a.parts:
            res[p] = fn(); print(p, json.dumps(res[p])[:600], flush=True)
    J = jobs_for(a.parts)
    if J:
        with Pool(a.workers, initializer=_init) as pool:
            rows = pool.map(des_job, J, chunksize=4)
        res.update(summarize_des(rows)); res["des_rows"] = rows
        for k in ("z5", "z6", "z7"):
            if k in res:
                print(k, json.dumps({x: y for x, y in res[k].items() if x != "cells"})[:1500], flush=True)
    save_json(a.out, res)


if __name__ == "__main__":
    main()
