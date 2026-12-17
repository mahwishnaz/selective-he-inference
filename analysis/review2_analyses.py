#!/usr/bin/env python3
"""Review round 2 analyses (notes/review_round_2_preregistration.md). Validation rows or frozen aggregates only.
  y1  frontier over W (needs des_grid_W0 / W5 from stage4_des.py grid in runs/guide/review2/des)
  y2  break-even sensitivity map; dual-upload retry priced from measured phases
  y3  CKKS execution-error distribution on validation executions (+ normal tail model, DIAG)
  y4  equivalence of compiler methods vs root with the predeclared 1-point margin (frozen Stage 5 paired intervals)
  y6  data-derived supported domain (training per-feature min/max), root bounds and acceptance
  ci  Clopper-Pearson intervals for validation counts, upper bounds for zero accepted disagreements,
      server-only vs total work ratios and cost per accepted label for every policy (Stage 5 aggregates)
Run from SelectiveHE/:  python ../analysis/review2_analyses.py --out runs/guide/review2/analyses.json
"""
from __future__ import annotations
import argparse, json, math, statistics, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path.cwd()))
from review1_aggregates import cp  # noqa: E402
from stage1_lib import load_run  # noqa: E402
from selective_he.exact import F, load_json, save_json  # noqa: E402
from selective_he.model import Profile, eval_polynomial, eval_reference  # noqa: E402
from selective_he.verify import verify_box  # noqa: E402
from selective_he.data import load_role  # noqa: E402
from selective_he.artifact import check_scores  # noqa: E402
from stage1_lib import global_artifact  # noqa: E402

G = Path("runs/guide")


def rows_of(path):
    return load_json(path)["rows"]


def y1():
    grids = {0.0: G / "review2/des/des_grid_W0.json", 5.0: G / "review2/des/des_grid_W5.json",
             10.0: G / "stage4/des/des_grid.json", 30.0: G / "stage4b/des/des_grid_W30.json",
             90.0: G / "stage4b/des/des_grid_W90.json"}
    # mean client gate time per precise b=16 batch (Stage 4 campaign)
    gates = []
    for f in sorted((G / "stage4/measure").glob("b16/rep*/records.json")):
        gates += [r["client_gate_seconds"] for r in load_json(f)["records"] if r["phase"] == "measure" and r["profile"] == "precise"]
    gate = statistics.mean(gates)
    pts = {}
    for W, path in grids.items():
        for r in rows_of(path):
            if r["b"] != 16:
                continue
            key = (r["policy"], W, r["rho"])
            pts.setdefault(key, []).append(r)
    out = {"gate_seconds_per_precise_batch": gate, "points": {}, "pareto": {}}
    for (pol, W, rho), rs in pts.items():
        n = rs[0]["n_attempted"]
        work = statistics.mean(x["work_seconds_per_request"] for x in rs)
        p95 = statistics.mean(x["latency_p95"] for x in rs)
        acc = statistics.mean(x["accepted"] for x in rs)
        out["points"][f"{pol}|{W}|{rho}"] = {"work": work, "p95": p95, "work_per_label": work * n / acc if acc else None,
                                             "server": statistics.mean(x["server_seconds_per_request"] for x in rs)}
        if pol == "P1":
            nb = statistics.mean(x["batches"].get("precise:first", 0) for x in rs)
            out["points"][f"P0|{W}|{rho}"] = {"work": work - nb * gate / n, "p95": p95 - gate, "work_per_label": None,
                                              "server": statistics.mean(x["server_seconds_per_request"] for x in rs)}
    for rho in sorted({k[2] for k in pts}):
        if rho > 0.7:
            continue
        p1 = [out["points"][f"P1|{W}|{rho}"] for W in grids if f"P1|{W}|{rho}" in out["points"]]
        p3 = {W: out["points"][f"P3|{W}|{rho}"] for W in grids if f"P3|{W}|{rho}" in out["points"]}
        dom = [W for W, q in p3.items() if all(q["work"] < a["work"] and q["p95"] < a["p95"] for a in p1)]
        better_than_some = [W for W, q in p3.items() if any(q["work"] < a["work"] and q["p95"] < a["p95"] for a in p1)]
        out["pareto"][str(rho)] = {"P3_W_dominating_all_P1": dom, "P3_W_dominating_some_P1": better_than_some,
                                   "min_work_P1": min(a["work"] for a in p1), "min_work_P3": min(q["work"] for q in p3.values()),
                                   "min_p95_P1": min(a["p95"] for a in p1), "min_p95_P3": min(q["p95"] for q in p3.values())}
    out["P0_vs_P1_gate_share"] = gate / statistics.mean(
        r["service_seconds"] for f in sorted((G / "stage4/measure").glob("b16/rep*/records.json"))
        for r in load_json(f)["records"] if r["phase"] == "measure" and r["profile"] == "precise")
    return out


def y2():
    a = load_json(G / "stage4/stage4_summary.json")["analytic"]
    F16, P16, R = a["F16"], a["P16"], a["R"]
    # measured phase means (b=16 campaign): client encode+encrypt per profile
    enc = {"fast": [], "precise": []}
    for f in sorted((G / "stage4/measure").glob("b16/rep*/records.json")):
        for r in load_json(f)["records"]:
            if r["phase"] == "measure":
                enc[r["profile"]].append(r["timings"]["client_encode_encrypt"] + r["timings"].get("client_serialize_inputs", 0))
    E = {k: statistics.mean(v) for k, v in enc.items()}
    grid = {}
    for i in range(1, 20):
        fp = i / 20
        for rp in (0.0, 0.05, 0.10):
            grid[f"{fp:.2f}|{rp:.2f}"] = {"pooled": fp + rp, "local_b1": (fp + rp) / (1 + rp),
                                         "local_b16": ((fp + rp) / (1 + rp)) ** (1 / 16),
                                         "local_b128": ((fp + rp) / (1 + rp)) ** (1 / 128)}
    # dual upload: client sends both encryptions with the first request; retry skips the precise encryption
    Fd, Pd = F16 + E["precise"], P16 - E["precise"]
    # pooled: per input  Fd + (1-a) Pd + R  < P16  <=>  a > (Fd + Pd + R - P16) / Pd
    dual = {"F": Fd, "P_retry": Pd, "pooled": (Fd + Pd + R - P16) / Pd}
    return {"F16": F16, "P16": P16, "R": R, "F_over_P": F16 / P16, "encrypt_serialize_mean": E,
            "measured_pooled": (F16 + R) / P16, "measured_local_b16": ((F16 + R) / (P16 + R)) ** (1 / 16),
            "measured_local_b128": ((F16 + R) / (P16 + R)) ** (1 / 128),
            "dual_upload": dual, "grid": grid,
            "observed_val_pass": [2, 128, *cp(2, 128)], "ceiling_val": 121 / 128}


def y3():
    res = {}
    camps = {"optdigits": G / "stage4/measure", "pendigits": G / "stage5_step0/pendigits_measure"}
    for ds, camp in camps.items():
        ctx = load_run(G / ds); m = ctx["model"]
        prof = {"fast": ctx["fast"], "precise": Profile.from_dict(load_json(G / ds / "model/precise.json"))}
        X = [tuple(F(v) for v in r["x"]) for r in ctx["cache"]["records"]]
        ideal = {p: {} for p in prof}
        errs = {"fast": [], "precise": []}; rowmax = {"fast": [], "precise": []}
        for f in sorted(camp.glob("b*/rep*/records.json")):
            for r in load_json(f)["records"]:
                if r["phase"] != "measure":
                    continue
                p = r["profile"]; sc = load_json(Path(r["result_file"]))["scores"]
                for row, s in zip(r["rows"], sc):
                    if row not in ideal[p]:
                        ideal[p][row] = [float(v) for v in eval_polynomial(m, prof[p], X[row])]
                    e = [a - b for a, b in zip(s, ideal[p][row])]
                    errs[p] += e; rowmax[p].append(max(abs(v) for v in e))
        d = {}
        for p in prof:
            eta = float(prof[p].eta); rm = sorted(rowmax[p]); e = errs[p]
            q = lambda v: rm[min(len(rm) - 1, int(math.ceil(v * len(rm))) - 1)] / eta
            sd = statistics.pstdev(e); mu = statistics.mean(e)
            z = (eta - abs(mu)) / sd
            p_exceed = math.erfc(z / math.sqrt(2))   # two-sided, per score, normal model
            d[p] = {"executions": len(rm), "scores": len(e), "eta": eta,
                    "rowmax_over_eta": {"p50": q(.5), "p90": q(.9), "p99": q(.99), "p999": q(.999), "max": rm[-1] / eta},
                    "signed_mean": mu, "signed_sd": sd, "sd_over_eta": sd / eta,
                    "normal_model_p_exceed_per_score": p_exceed, "z": z}
        res[ds] = d
    return res


def y4():
    s5 = load_json(Path("runs/stage5/stage5_summary.json"))
    out = {"margin_pp": 1.0, "cells": {}}
    n_pass = n_all = 0
    for ds in ("optdigits", "pendigits", "optdigits_cnn"):
        for sd in map(str, s5["seeds"]):
            pr = s5["per_seed"][ds][sd]["paired"]
            root = "global_pair_abs"
            for key, v in pr.items():
                kind, meth, base = key.split("|")
                if base != root or meth == root or kind != ("ideal" if ds == "optdigits_cnn" else "decoded"):
                    continue
                lo, hi = v["row_bootstrap_95_interval"]
                ok = -0.01 <= lo and hi <= 0.01
                out["cells"][f"{ds}|{sd}|{meth}"] = {"diff": v["coverage_a_minus_b"], "ci95": [lo, hi], "equivalent": ok}
                n_all += 1; n_pass += ok
    out["n_comparisons"] = n_all; out["n_equivalent"] = n_pass
    out["not_equivalent"] = {k: v for k, v in out["cells"].items() if not v["equivalent"]}
    return out


def y6():
    res = {}
    for ds in ("optdigits", "pendigits"):
        run = G / ds; ctx = load_run(run); m, p = ctx["model"], ctx["fast"]
        xt, _, _ = load_role(run / "dataset", "train")
        lo = tuple(F(v) for v in xt.min(axis=0).tolist()); hi = tuple(F(v) for v in xt.max(axis=0).tolist())
        cert = verify_box(m, p, lo, hi)
        art = global_artifact(m, p, cert.pair_lower, cert.pair_upper, "directional")
        c0 = verify_box(m, p)
        art0 = global_artifact(m, p, c0.pair_lower, c0.pair_upper, "directional")
        xv, _, _ = load_role(run / "dataset", "val")
        sets = {"val128": [tuple(F(v) for v in r["x"]) for r in ctx["cache"]["records"]],
                "val_all": [tuple(F(v) for v in r) for r in xv.tolist()]}
        d = {"features_narrowed": sum(1 for a, b, a0, b0 in zip(lo, hi, m.lower, m.upper) if a > a0 or b < b0),
             "root_abs_median_full": float(sorted(c0.pair_abs[i][j] for i in range(10) for j in range(i + 1, 10))[22]),
             "root_abs_median_data": float(sorted(cert.pair_abs[i][j] for i in range(10) for j in range(i + 1, 10))[22])}
        for name, X in sets.items():
            inside = [all(a <= t <= b for t, a, b in zip(x, lo, hi)) for x in X]
            g = [eval_polynomial(m, p, x) for x in X]
            acc = sum(check_scores(art, x, s)["accepted"] for x, s, ins in zip(X, g, inside) if ins)
            acc0 = sum(check_scores(art0, x, s)["accepted"] for x, s in zip(X, g))
            d[name] = {"n": len(X), "unsupported": len(X) - sum(inside), "accepted_data_domain": acc,
                       "accepted_full_domain_directional": acc0}
        res[ds] = d
    return res


def ci():
    s5 = load_json(Path("runs/stage5/stage5_summary.json"))
    out = {"val_counts": {}, "zero_disagreement_upper95": {}, "work_ratios": {}}
    for label, k, n in (("optd_fast_agree", 121, 128), ("pend_fast_agree", 111, 128), ("cnn_fast_agree", 32, 32),
                        ("optd_pass", 2, 128), ("pend_pass", 0, 128), ("cnn_pass", 0, 32),
                        ("optd_signed_pointwise", 121, 128), ("optd_symmetric", 67, 128), ("pend_symmetric", 33, 128),
                        ("cnn_symmetric", 28, 32), ("dev_r116_interval", 45, 64), ("dev_r116_linear", 58, 64),
                        ("dev_r18_interval", 23, 64), ("dev_r18_linear", 39, 64), ("p1_val_cov", 67, 128)):
        out["val_counts"][label] = [k, n, *cp(k, n)]
    tot = 0
    for ds in ("optdigits", "pendigits"):
        for sd in map(str, s5["seeds"]):
            c = s5["per_seed"][ds][sd]["ckks"]; tot += c["fast_accepted"] + c["precise_accepted"]
    out["zero_disagreement_upper95"]["stage5_mlp_accepted_labels"] = [0, tot, *cp(0, tot)]
    for ds in ("optdigits", "pendigits"):
        seeds = list(map(str, s5["seeds"])); agg = [s5["per_seed"][ds][sd]["des"]["agg"] for sd in seeds]
        n = [s5["per_seed"][ds][sd]["n"] for sd in seeds]
        rhos = sorted({float(k.split("|")[3]) for k in agg[0]})
        for pol in ("P2", "P3", "ORACLE_P3"):
            tw = [x[f"{pol}|16|30.0|{r}"]["work_seconds_per_request"] / x[f"P1|16|30.0|{r}"]["work_seconds_per_request"] for x in agg for r in rhos]
            sw = [x[f"{pol}|16|30.0|{r}"]["server_seconds_per_request"] / x[f"P1|16|30.0|{r}"]["server_seconds_per_request"] for x in agg for r in rhos]
            out["work_ratios"][f"{ds}|{pol}"] = {"total": [min(tw), max(tw)], "server_only": [min(sw), max(sw)]}
        for pol in ("P1", "P2", "P3", "ORACLE_P3"):
            wl = [x[f"{pol}|16|30.0|{r}"]["work_seconds_per_request"] * nn / x[f"{pol}|16|30.0|{r}"]["accepted"]
                  for x, nn in zip(agg, n) for r in rhos if r <= 0.7]
            out["work_ratios"][f"{ds}|{pol}|work_per_label_rho_le_0.7"] = [min(wl), max(wl)]
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    ap.add_argument("--parts", nargs="+", default=["y1", "y2", "y3", "y4", "y6", "ci"])
    a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit("refusing to overwrite")
    fns = {"y1": y1, "y2": y2, "y3": y3, "y4": y4, "y6": y6, "ci": ci}
    res = {"evidence": "see each part; validation rows or frozen aggregates only"}
    for k in a.parts:
        res[k] = fns[k](); print(k, json.dumps(res[k])[:1500], flush=True)
    save_json(a.out, res)


if __name__ == "__main__":
    main()
