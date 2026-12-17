#!/usr/bin/env python3
"""Stage 5 aggregates and pre-registered expectation checks (notes/stage05_preregistration.md, Amendments 1-2).

Reads runs/stage5/<ds>/seed<s>/{stage5/*, model/training.json} and runs/stage5/thresholds.json.
Writes <root>/stage5_summary.json, <root>/stage5_coverage.csv and <root>/stage5_des.csv.
Run from SelectiveHE/:
  python ../analysis/stage5_summary.py --root runs/stage5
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
from selective_he.exact import F, load_json  # noqa: E402

DATASETS = ["optdigits", "pendigits", "optdigits_cnn"]
HE = ["optdigits", "pendigits"]
TREE = ["uniform", "width", "dense_greedy", "sparse_single", "sparse_bundle"]
POL = ["P1", "P2", "P3", "ORACLE_P2", "ORACLE_P3"]
CEIL = {"optdigits": 0.85, "pendigits": 0.80, "optdigits_cnn": 0.85}       # Amendment 2: PenDigits 80 %
FAST_MAX = {"optdigits": 0.05, "pendigits": 0.02, "optdigits_cnn": 0.05}
PRECISE_RANGE = {"optdigits": (0.40, 0.65), "pendigits": (0.10, 0.35)}


def st(v):
    v = list(v)
    return {"mean": statistics.mean(v), "min": min(v), "max": max(v), "n": len(v),
            "sd": statistics.stdev(v) if len(v) > 1 else 0.0}


def per_row(ev):
    return {o["index"]: o for o in ev["outcomes"]}


def seed_block(root, ds, s, thr):
    d = root / ds / f"seed{s}"
    ideal = load_json(d / "stage5/ideal/summary.json")
    cache = load_json(d / "stage5/ideal/scores_fast.private.json")
    n = ideal["n"]
    tr = load_json(d / "model/training.json")["metrics"]
    margins = []
    for r in cache["records"]:
        f = sorted((F(v) for v in r["reference"]), reverse=True); margins.append(f[0] - f[1])
    low = {i for i, m in enumerate(margins) if m < F(thr["low_margin_threshold"])}
    B = {"n": n, "reference_accuracy": ideal["reference_accuracy"], "val_accuracy": tr["val"]["floating_reference_accuracy"],
         "reference_ties": ideal["reference_ties"], "agreement_ceiling_ideal": ideal["fast_agreement_ceiling"],
         "low_margin_rows": len(low), "low_margin_threshold": thr["float"]}
    # ideal: every method
    B["ideal"] = {}
    for m, x in ideal["methods"].items():
        B["ideal"][m] = {"accepted": x["n_accepted"], "coverage_all": x["n_accepted"] / n,
                         "coverage_eligible": x["n_accepted"] / x["n_supported"] if x["n_supported"] else None,
                         "n_supported": x["n_supported"], "accepted_wrong_reference": x["accepted_wrong_reference"],
                         "point_violations": x["approximation_point_violations"], "public_bytes": x["public_bytes"],
                         "nodes": x["tree_nodes"]}
    ev_root = per_row(load_json(d / "stage5/ideal/eval_global_pair_abs.private.json"))
    ev_prec = per_row(load_json(d / "stage5/ideal/eval_precise_global.private.json"))
    B["ideal_final_selective"] = sum(ev_root[i]["accepted"] or ev_prec[i]["accepted"] for i in range(n)) / n
    B["low_margin_ideal"] = {"fast_root": sum(ev_root[i]["accepted"] for i in low),
                             "precise": sum(ev_prec[i]["accepted"] for i in low), "rows": len(low)}
    if ds in HE:
        full = load_json(d / "stage5/he_full/records.json")
        rec = [r for r in full["records"] if r["phase"] == "measure"]
        oc = {"fast": {}, "precise": {}}
        for r in rec:
            for i, row in enumerate(r["rows"]):
                oc[r["profile"]][row] = (r["accepted"][i], r["agrees"][i], r["obs_error"][i], r["exceeds_eta"][i])
        fa = [oc["fast"][i][0] for i in range(n)]; pa = [oc["precise"][i][0] for i in range(n)]
        gd = load_json(d / "stage5/gates_decoded/summary.json")["methods"]
        B["ckks"] = {"fast_accepted": sum(fa), "fast_coverage_all": sum(fa) / n,
                     "fast_coverage_eligible": sum(fa) / gd["global_pair_abs"]["n_supported"],
                     "agreement_ceiling": sum(oc["fast"][i][1] for i in range(n)) / n,
                     "precise_accepted": sum(pa), "final_P1": sum(pa) / n,
                     "final_selective": sum(a or b for a, b in zip(fa, pa)) / n,
                     "fast_only_not_precise": sum(a and not b for a, b in zip(fa, pa)),
                     "accepted_wrong_reference": {m: x["accepted_wrong_reference"] for m, x in gd.items()},
                     "methods": {m: {"accepted": x["n_accepted"], "coverage_all": x["n_accepted"] / n} for m, x in gd.items()},
                     "max_obs_error": {p: max(v[2] for v in oc[p].values()) for p in oc},
                     "eta_exceedances": {p: sum(v[3] for v in oc[p].values()) for p in oc},
                     "low_margin": {"fast": sum(fa[i] for i in low), "final_selective": sum(fa[i] or pa[i] for i in low),
                                    "rows": len(low)}}
        # timing campaign + live errors (EMPIRICAL_HE scopes)
        pools = collections.defaultdict(list)
        for f in sorted((d / "stage5/timing").glob("b*/rep*/records.json")):
            dd = load_json(f)
            for r in dd["records"]:
                if r["phase"] == "measure": pools[(r["profile"], dd["b"])].append(r)
        B["timing"] = {f"{p}_b{b}": {**st(r["service_seconds"] for r in v),
                                     "server": statistics.mean(r["server_seconds"] for r in v),
                                     "max_obs_error": max(e for r in v for e in r["obs_error"]),
                                     "eta_exceedances": sum(sum(r["exceeds_eta"]) for r in v)}
                       for (p, b), v in sorted(pools.items())}
        # simulation
        des = load_json(d / "stage5/des/des_rows.json")
        g = collections.defaultdict(list)
        for r in des["rows"]: g[(r["policy"], r["b"], r["W"], r["rho"])].append(r)
        by = {(r["policy"], r["b"], r["W"], r["rho"], r["seed"]): r for r in des["rows"]}
        agg = {}
        for (p, b, W, rho), rs in g.items():
            a = {k: statistics.mean(r[k] for r in rs) for k in ("work_seconds_per_request", "server_seconds_per_request",
                                                                  "latency_mean", "latency_p95", "throughput",
                                                                  "bytes_per_request", "accepted", "retried")}
            a["work_ratio_P1"] = statistics.mean(r["work_seconds_per_request"] / by[("P1", b, W, rho, r["seed"])]["work_seconds_per_request"] for r in rs)
            a["p95_ratio_P1"] = statistics.mean(r["latency_p95"] / by[("P1", b, W, rho, r["seed"])]["latency_p95"] for r in rs)
            a["states"] = {k: statistics.mean(r["states"].get(k, 0) for r in rs) for k in
                           ("ACCEPT_FAST", "ACCEPT_PRECISE", "INCONCLUSIVE", "UNSUPPORTED", "EXECUTION_FAILURE")}
            a["accepted_wrong_reference"] = max(r["accepted_wrong_reference"] for r in rs)
            a["p95_sample_count"] = rs[0]["n_attempted"]; a["sim_seeds"] = len(rs)
            agg[f"{p}|{b}|{W}|{rho}"] = a
        B["des"] = {"Pbar": des["Pbar"], "agg": agg}
        lv = d / "stage5/live/des_validation.json"
        if lv.exists():
            B["live_validation"] = load_json(lv)["results"]
    if (d / "stage5/paired.json").exists():
        B["paired"] = load_json(d / "stage5/paired.json")
    return B


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", type=Path, required=True); a = ap.parse_args()
    root = a.root
    thr = load_json(root / "thresholds.json")
    seeds = sorted({int(k.split("|")[1]) for k in thr})
    S = {ds: {s: seed_block(root, ds, s, thr[f"{ds}|{s}"]) for s in seeds} for ds in DATASETS}

    E = {}
    E["E1_accuracy_within_4pp"] = {f"{ds}|{s}": {"test": b["reference_accuracy"], "val": b["val_accuracy"],
                                                  "ok": b["reference_accuracy"] >= b["val_accuracy"] - 0.04}
                                   for ds in DATASETS for s, b in S[ds].items()}
    e2 = {}
    for ds in DATASETS:
        for s, b in S[ds].items():
            fc = b["ckks"]["fast_coverage_all"] if ds in HE else b["ideal"]["global_pair_abs"]["coverage_all"]
            ce = b["ckks"]["agreement_ceiling"] if ds in HE else b["agreement_ceiling_ideal"]
            e2[f"{ds}|{s}"] = {"fast_coverage": fc, "max": FAST_MAX[ds], "ceiling": ce, "ceiling_min": CEIL[ds],
                               "ok": fc <= FAST_MAX[ds] and ce >= CEIL[ds],
                               "basis": "CKKS decoded" if ds in HE else "ideal polynomial only (CNN, no HE execution)"}
    E["E2_fast_coverage_and_ceiling"] = e2
    e3 = {}
    for ds in HE:
        for s, b in S[ds].items():
            root_acc = b["ideal"]["global_pair_abs"]["accepted"]
            gain = max(b["ideal"][m]["accepted"] - root_acc for m in TREE if m in b["ideal"])
            same = len({b["ideal"][m]["accepted"] for m in ("sparse_bundle", "sparse_single", "dense_greedy")}) == 1
            e3[f"{ds}|{s}"] = {"max_tree_gain_rows": gain, "limit_rows": 0.01 * b["n"], "sparse_eq_dense": same,
                               "ok": gain <= 0.01 * b["n"] and same}
    E["E3_compiler"] = e3
    E["E4_precise_final"] = {f"{ds}|{s}": {"final_P1": b["ckks"]["final_P1"], "range": PRECISE_RANGE[ds],
                                            "ok": PRECISE_RANGE[ds][0] <= b["ckks"]["final_P1"] <= PRECISE_RANGE[ds][1]}
                             for ds in HE for s, b in S[ds].items()}
    wrong = sum(b["ideal"][m]["accepted_wrong_reference"] for ds in DATASETS for b in S[ds].values() for m in b["ideal"])
    wrong += sum(v for ds in HE for b in S[ds].values() for v in b["ckks"]["accepted_wrong_reference"].values())
    wrong += sum(a_["accepted_wrong_reference"] for ds in HE for b in S[ds].values()
                 for k, a_ in b["des"]["agg"].items() if not k.startswith("ORACLE"))
    E["E5_accepted_disagreement"] = {"total": wrong, "ok": wrong == 0}
    errs = {p: max(b["ckks"]["max_obs_error"][p] for ds in HE for b in S[ds].values()) for p in ("fast", "precise")}
    exc = {p: sum(b["ckks"]["eta_exceedances"][p] for ds in HE for b in S[ds].values()) for p in ("fast", "precise")}
    eta = {"fast": 2 ** -16, "precise": 2 ** -20}
    E["E6_eta"] = {"max_error_full_pass": errs, "share_of_eta": {p: errs[p] / eta[p] for p in errs}, "exceedances": exc,
                   "ok": all(exc[p] == 0 and errs[p] <= 0.05 * eta[p] for p in errs),
                   "scope": "full HE pass, all reporting rows, all seeds; empirical only"}
    e7 = {}
    for ds in HE:
        for s, b in S[ds].items():
            A = b["des"]["agg"]
            hi = [A[f"{p}|16|30.0|{r}"]["work_ratio_P1"] for p in ("P2", "P3") for r in (0.9, 1.1, 1.5, 2.0, 3.0)
                  if f"{p}|16|30.0|{r}" in A]
            p3 = [A[f"P3|16|30.0|{r}"]["work_ratio_P1"] for r in sorted({float(k.split("|")[3]) for k in A})
                  if f"P3|16|30.0|{r}" in A]
            orc = [A[f"ORACLE_P3|16|30.0|{r}"]["work_ratio_P1"] for r in sorted({float(k.split("|")[3]) for k in A})
                   if f"ORACLE_P3|16|30.0|{r}" in A]
            e7[f"{ds}|{s}"] = {"P2P3_ratio_min_at_rho_ge_0.9": min(hi), "P3_ratio_min_all_rho": min(p3),
                               "oracle_P3_ratio_max": max(orc),
                               "ok": min(hi) >= 1.25 and min(p3) >= 1 and (ds != "optdigits" or max(orc) < 1),
                               "P3_below_P1_somewhere": min(p3) < 1}
    E["E7_value_of_selection"] = e7
    supported = {ds: sum(e7[f"{ds}|{s}"]["P3_below_P1_somewhere"] for s in seeds) >= 2 for ds in HE}
    E["headline_selection_saves_work_supported"] = supported
    lv = {ds: S[ds][7].get("live_validation") for ds in HE if 7 in S[ds]}
    E["E8_live_validation"] = {ds: (all(x["pass"] for x in v) if v else None) for ds, v in lv.items()}

    cross = {}
    for ds in DATASETS:
        bs = list(S[ds].values())
        cross[ds] = {"reference_accuracy": st(b["reference_accuracy"] for b in bs),
                     "agreement_ceiling_ideal": st(b["agreement_ceiling_ideal"] for b in bs),
                     "root_fast_ideal": st(b["ideal"]["global_pair_abs"]["coverage_all"] for b in bs)}
        if ds in HE:
            cross[ds].update({k: st(b["ckks"][k] for b in bs) for k in ("fast_coverage_all", "agreement_ceiling",
                                                                         "final_P1", "final_selective")})
    out = {"schema": "stage5-summary-v1", "seeds": seeds, "per_seed": {ds: {str(s): b for s, b in S[ds].items()} for ds in DATASETS},
           "cross_seed": cross, "expectations": E,
           "evidence": {"ideal": "VERIFIED_APPROXIMATION bounds on ideal polynomial scores (CNN: ideal polynomial "
                                 "evaluation only, no HE execution)",
                        "ckks": "EMPIRICAL_HE decoded scores; CONDITIONAL_AGREEMENT under the eta premise",
                        "des": "COST-SIM (validated by COST live runs, seed 7)", "timing": "COST"}}
    (root / "stage5_summary.json").write_text(json.dumps(out, indent=1))
    with (root / "stage5_coverage.csv").open("w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["dataset", "seed", "basis", "method", "accepted", "n", "coverage_all", "accepted_wrong_reference"])
        for ds in DATASETS:
            for s, b in S[ds].items():
                for m, x in b["ideal"].items():
                    w.writerow([ds, s, "ideal", m, x["accepted"], b["n"], f"{x['coverage_all']:.6g}", x["accepted_wrong_reference"]])
                if ds in HE:
                    for m, x in b["ckks"]["methods"].items():
                        w.writerow([ds, s, "ckks", m, x["accepted"], b["n"], f"{x['coverage_all']:.6g}",
                                    b["ckks"]["accepted_wrong_reference"][m]])
    with (root / "stage5_des.csv").open("w", newline="") as fh:
        w = csv.writer(fh); keys = ["work_seconds_per_request", "work_ratio_P1", "latency_mean", "latency_p95", "p95_ratio_P1", "throughput"]
        w.writerow(["dataset", "seed", "policy", "b", "W", "rho"] + keys)
        for ds in HE:
            for s, b in S[ds].items():
                for k, a_ in sorted(b["des"]["agg"].items()):
                    w.writerow([ds, s] + k.split("|") + [f"{a_[x]:.6g}" for x in keys])
    print(json.dumps({k: v for k, v in E.items()}, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
