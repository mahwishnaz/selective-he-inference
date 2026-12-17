#!/usr/bin/env python3
"""Review round 1: uncertainty and service metrics from frozen aggregates (no new runs, test splits not opened).
- Clopper-Pearson 95% intervals for the Stage 5 headline proportions (frozen counts in stage5_summary.json).
- Exact two-sided McNemar (binomial) tests on the frozen discordant counts of the paired method comparisons.
- Break-even pass rates with 95% bootstrap intervals over the measured warm Stage 4 batch records (b = 1, 16).
- Work per accepted label, INCONCLUSIVE share, saturation throughput and capacity marks (Stage 5 DES aggregates).
Run from SelectiveHE/:  python ../analysis/review1_aggregates.py --out runs/guide/review1/aggregates.json
"""
from __future__ import annotations
import argparse, json, math, random, statistics, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path.cwd()))
from selective_he.exact import save_json  # noqa: E402


def _cdf(k, n, p):
    if p <= 0: return 1.0
    if p >= 1: return 0.0 if k < n else 1.0
    return sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                        + i * math.log(p) + (n - i) * math.log1p(-p)) for i in range(k + 1))


def cp(k, n, alpha=0.05):
    """Clopper-Pearson interval by bisection on the exact binomial CDF."""
    lower = 0.0 if k == 0 else _bisect_lower(k, n, alpha)
    upper = 1.0 if k == n else _bisect_upper(k, n, alpha)
    return lower, upper


def _bisect_upper(k, n, alpha):
    lo, hi = k / n, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if _cdf(k, n, mid) > alpha / 2: lo = mid
        else: hi = mid
    return hi


def _bisect_lower(k, n, alpha):
    lo, hi = 0.0, k / n
    for _ in range(80):
        mid = (lo + hi) / 2
        if 1 - _cdf(k - 1, n, mid) < alpha / 2: lo = mid
        else: hi = mid
    return lo


def mcnemar(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    return min(1.0, 2 * _cdf(k, n, 0.5))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit("refusing to overwrite")
    s5 = json.loads(Path("runs/stage5/stage5_summary.json").read_text())
    out = {"scope": "frozen aggregates only", "proportions": {}, "mcnemar": {}, "break_even": {}, "service": {}}
    for ds in ("optdigits", "pendigits", "optdigits_cnn"):
        for sd in map(str, s5["seeds"]):
            ps = s5["per_seed"][ds][sd]; n = ps["n"]
            src = ps.get("ckks") or {}
            fast = src.get("fast_accepted", ps["ideal"]["sparse_bundle"]["accepted"] if "sparse_bundle" in ps["ideal"] else None)
            agree = round(ps["agreement_ceiling_ideal"] * n)
            rec = {"n": n, "fast_pass": [fast, *cp(fast, n)], "agreement": [agree, *cp(agree, n)],
                   "evidence": "EMPIRICAL_HE decoded" if ps.get("ckks") else "ideal only"}
            if ps.get("ckks"):
                pa = src["precise_accepted"]; rec["precise_pass"] = [pa, *cp(pa, n)]
            out["proportions"][f"{ds}|{sd}"] = rec
            for key, v in ps["paired"].items():
                b_, c_ = v["discordant_base_only"], v["discordant_method_only"]
                if b_ + c_:
                    out["mcnemar"][f"{ds}|{sd}|{key}"] = {"base_only": b_, "method_only": c_, "p_exact": mcnemar(b_, c_)}
    # break-even with bootstrap over measured Stage 4 warm batches (validation rows)
    pools = {}
    for f in sorted(Path("runs/guide/stage4/measure").glob("b*/rep*/records.json")):
        d = json.loads(f.read_text())
        for r in d["records"]:
            if r["phase"] == "measure":
                pools.setdefault((r["profile"], d["b"]), []).append(r["service_seconds"])
    R = json.loads(Path("runs/guide/stage4/stage4_summary.json").read_text())["analytic"]["R"]
    rng = random.Random(20261202)

    def be(F, P):
        return {"single": (F + R) / (P + R), "pooled": (F + R) / P, "batch_local_16": ((F + R) / (P + R)) ** (1 / 16)}
    for b in (1, 16):
        Fm, Pm = statistics.mean(pools[("fast", b)]), statistics.mean(pools[("precise", b)])
        point = be(Fm, Pm)
        boots = []
        for _ in range(10000):
            F_ = statistics.fmean(rng.choices(pools[("fast", b)], k=len(pools[("fast", b)])))
            P_ = statistics.fmean(rng.choices(pools[("precise", b)], k=len(pools[("precise", b)])))
            boots.append(be(F_, P_))
        out["break_even"][f"b{b}"] = {"F": Fm, "P": Pm, "R": R, "n_fast": len(pools[("fast", b)]),
                                      "n_precise": len(pools[("precise", b)]),
                                      **{k: {"point": point[k], "ci95": [sorted(x[k] for x in boots)[249],
                                                                          sorted(x[k] for x in boots)[9749]]}
                                         for k in point}}
    out["break_even"]["sensitivity_F_over_P"] = {f"{r:.1f}": {"pooled": r, "batch_local_16": r ** (1 / 16)}
                                                 for r in [i / 10 for i in range(1, 10)]}
    # service metrics, b = 16, W = 30 s, Stage 5 DES aggregates (mean over seeds)
    for ds in ("optdigits", "pendigits"):
        seeds = list(map(str, s5["seeds"]))
        agg = [s5["per_seed"][ds][sd]["des"]["agg"] for sd in seeds]
        n = [s5["per_seed"][ds][sd]["n"] for sd in seeds]
        rhos = sorted({float(k.split("|")[3]) for k in agg[0]})
        sv = {}
        for pol in ("P1", "P2", "P3", "ORACLE_P3"):
            rows = {}
            for r in rhos:
                cells = [x[f"{pol}|16|30.0|{r}"] for x in agg]
                rows[str(r)] = {
                    "work_per_request": statistics.mean(c["work_seconds_per_request"] for c in cells),
                    "work_per_accepted_label": statistics.mean(c["work_seconds_per_request"] * nn / c["accepted"]
                                                               for c, nn in zip(cells, n)),
                    "inconclusive_share": statistics.mean(c["states"].get("INCONCLUSIVE", 0) / nn for c, nn in zip(cells, n)),
                    "accepted_share": statistics.mean(c["accepted"] / nn for c, nn in zip(cells, n)),
                    "throughput": statistics.mean(c["throughput"] for c in cells),
                    "throughput_range": [min(c["throughput"] for c in cells), max(c["throughput"] for c in cells)],
                    "p95_range": [min(c["latency_p95"] for c in cells), max(c["latency_p95"] for c in cells)]}
            sv[pol] = {"by_rho": rows, "saturation_throughput": max(v["throughput"] for v in rows.values())}
        # capacity of a policy relative to P1 = P1 work / policy work (per request) at low load
        p1w = sv["P1"]["by_rho"]["0.3"]["work_per_request"]
        for pol in sv:
            sv[pol]["capacity_rho"] = p1w / sv[pol]["by_rho"]["0.3"]["work_per_request"]
        out["service"][ds] = sv
    save_json(a.out, out)
    print(json.dumps({k: out[k] for k in ("break_even",)}, indent=1)[:2500])
    for ds in out["service"]:
        print(ds, {p: (round(v["saturation_throughput"], 3), round(v["capacity_rho"], 3)) for p, v in out["service"][ds].items()})


if __name__ == "__main__":
    main()
