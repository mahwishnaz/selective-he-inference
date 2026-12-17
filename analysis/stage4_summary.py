#!/usr/bin/env python3
"""Stage 4 aggregates from raw run files (notes/stage04_preregistration.md).

Inputs (under --root = runs/guide/stage4):
  measure/b*/rep*/records.json   warm campaign [COST], [EMPIRICAL_HE]
  live/live_runs.json            real wall-clock policy runs [COST]
  des/des_grid.json              trace-driven DES grid [COST-SIM]
  des/des_validation.json        DES vs live
Writes stage4_summary.json and stage4_des_rows.csv under --root.
Run from SelectiveHE/:  python ../analysis/stage4_summary.py --root runs/guide/stage4
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage4_lib as L  # noqa: E402

PHASES = ["client_read_pack", "client_encode_encrypt", "client_serialize_inputs", "server_deserialize_inputs",
          "server_first_affine", "server_activation_polynomial", "server_output_affine",
          "server_serialize_outputs", "client_deserialize_outputs", "client_decrypt_decode"]
HORIZONS = [1, 16, 128, 1024, 10000]
CEILING_IDEAL = (121, 128)   # Stage 1 / Document 4, ideal fast-polynomial agreement on the val subset


def st(v):
    v = list(v)
    return {"mean": statistics.mean(v), "sd": statistics.stdev(v) if len(v) > 1 else 0.0,
            "min": min(v), "max": max(v), "n": len(v)}


def campaign(root):
    camp = L.load_campaign(root / "measure")
    out = {"service": {}, "phases": {}, "bytes": {}, "rss": {}}
    for (prof, b), recs in sorted(camp["pools"].items()):
        k = f"{prof}_b{b}"
        out["service"][k] = {"S": st(r["service_seconds"] for r in recs),
                             "server": st(r["server_seconds"] for r in recs),
                             "gate": st(r["client_gate_seconds"] for r in recs),
                             "driver_export": st(r["driver"]["export_inputs"] for r in recs),
                             "driver_parse": st(r["driver"]["parse_result"] for r in recs)}
        S = statistics.mean(r["service_seconds"] for r in recs)
        ph = {p: statistics.mean(r["timings"][p] for r in recs) for p in PHASES}
        ph["driver_export_parse"] = statistics.mean(r["driver"]["export_inputs"] + r["driver"]["parse_result"]
                                                    for r in recs)
        ph["client_gate"] = statistics.mean(r["client_gate_seconds"] for r in recs)
        ph["unattributed"] = S - sum(ph.values())
        out["phases"][k] = {"seconds": ph, "share_of_S": {p: v / S for p, v in ph.items()}}
        out["bytes"][k] = {"input": recs[0]["bytes"]["input_ciphertexts_total"],
                           "output": st(r["bytes"]["output_ciphertexts_total"] for r in recs)["mean"]}
        out["rss"][k] = {"rss_kb_max": max(r["rss_kb"] for r in recs), "peak_rss_kb_max": max(r["peak_rss_kb"] for r in recs)}
    rd = list(camp["ready"].values())
    out["setup"] = {p: {"context": st(r["setup_seconds"][p]["context"] for r in rd),
                        "key_generation": st(r["setup_seconds"][p]["key_generation"] for r in rd),
                        "key_serialization": st(r["setup_seconds"][p]["key_serialization"] for r in rd),
                        "total_mean": statistics.mean(sum(r["setup_seconds"][p].values()) for r in rd),
                        "key_bytes": rd[0]["key_bytes"][p]} for p in ("fast", "precise")}
    out["setup"]["process_start_to_ready"] = st(r["driver_process_start_to_ready_seconds"] for r in rd
                                                if "driver_process_start_to_ready_seconds" in r)
    out["setup"]["rss_kb_after_setup"] = st(r["rss_kb"]["after_both_setups"] for r in rd)
    out["parameters"] = rd[0]["parameters"]
    # outcomes (b = 16, all 128 rows per repetition)
    oc = camp["outcomes"]
    reps = sorted(oc)
    per_rep = {r: {"fast_accepted": sum(v["accepted"] for v in oc[r]["fast"].values()),
                   "fast_agrees": sum(v["agrees"] for v in oc[r]["fast"].values()),
                   "precise_accepted": sum(v["accepted"] for v in oc[r]["precise"].values()),
                   "precise_agrees": sum(v["agrees"] for v in oc[r]["precise"].values()),
                   "fast_accepted_rows": sorted(i for i, v in oc[r]["fast"].items() if v["accepted"]),
                   "rows": len(oc[r]["fast"])} for r in reps}
    flips = {p: sum(1 for i in oc[reps[0]][p] if len({oc[r][p][i]["accepted"] for r in reps}) > 1)
             for p in ("fast", "precise")}
    # b = 1 vs b = 16 outcome consistency (same repetition, same rows)
    mism, checked = 0, 0
    for f in sorted((root / "measure").glob("b1/rep*/records.json")):
        d = json.loads(f.read_text())
        for rec in d["records"]:
            if rec["phase"] != "measure": continue
            row = rec["rows"][0]
            checked += 1
            mism += rec["accepted"][0] != oc[d["rep"]][rec["profile"]][row]["accepted"]
    allrec = [r for recs in camp["pools"].values() for r in recs]
    err = {p: {"max_obs_error": max(e for r in allrec if r["profile"] == p for e in r["obs_error"]),
               "eta_exceedances": sum(x for r in allrec if r["profile"] == p for x in r["exceeds_eta"]),
               "rows_executed": sum(r["n"] for r in allrec if r["profile"] == p)} for p in ("fast", "precise")}
    out["outcomes"] = {"per_rep": per_rep, "rows_with_flips_across_reps": flips,
                       "b1_vs_b16_checked": checked, "b1_vs_b16_mismatches": mism, "observed_error": err}
    return out, camp


def analytic(c, R):
    F, P = c["service"]["fast_b16"]["S"]["mean"], c["service"]["precise_b16"]["S"]["mean"]
    F1, P1 = c["service"]["fast_b1"]["S"]["mean"], c["service"]["precise_b1"]["S"]["mean"]
    grid = [i / 200 for i in range(201)]
    pr = c["outcomes"]["per_rep"]
    obs = statistics.mean(v["fast_accepted"] / v["rows"] for v in pr.values())
    ceil_ckks = statistics.mean(v["fast_agrees"] / v["rows"] for v in pr.values())
    return {"F16": F, "P16": P, "R": R, "F1": F1, "P1": P1,
            "a": grid,
            "always_precise_per16": P,
            "whole_batch_per16": [F + (1 - a ** 16) * (P + R) for a in grid],
            "pooled_per16": [F + (1 - a) * (P + R) for a in grid],
            "break_even_whole_batch": ((F + R) / (P + R)) ** (1 / 16),
            "break_even_pooled": (F + R) / (P + R),
            "break_even_per_request_b1": (F1 + R) / (P1 + R),
            "observed_pass_rate_ckks": obs, "agreement_ceiling_ideal": CEILING_IDEAL[0] / CEILING_IDEAL[1],
            "agreement_ceiling_ckks": ceil_ckks,
            "cost_at_observed": {"whole_batch": F + (1 - obs ** 16) * (P + R), "pooled": F + (1 - obs) * (P + R)},
            "cost_at_ceiling": {"whole_batch": F + (1 - ceil_ckks ** 16) * (P + R),
                                "pooled": F + (1 - ceil_ckks) * (P + R)},
            "scope": "MODEL: independent rows, constant measured warm costs, R once per retry batch, full precise "
                     "batches (pooled), gate cost inside F and P"}


def des(root):
    g = json.loads((root / "des/des_grid.json").read_text())
    rows = g["rows"]
    keys = ["latency_mean", "latency_p95", "throughput", "server_seconds_per_request", "work_seconds_per_request",
            "bytes_per_request", "accepted", "retried", "max_queue_new", "max_queue_retry", "accepted_wrong_reference",
            "fast_batches", "precise_batches", "precise_retry_batches", "mean_rows_per_batch", "makespan",
            "retry_coordination_mean_s"]
    agg = {}
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["policy"], r["b"], r["rho"])].append(r)
    for (pol, b, rho), rs in sorted(groups.items()):
        a = {k: st(r[k] for r in rs) for k in keys}
        a["states"] = {s: st(r["states"].get(s, 0) for r in rs)["mean"] for s in
                       ("ACCEPT_FAST", "ACCEPT_PRECISE", "INCONCLUSIVE", "UNSUPPORTED", "EXECUTION_FAILURE")}
        a["lambda"] = rs[0]["lambda"]
        agg[f"{pol}|{b}|{rho}"] = a
    # relative to P1 (same b, rho, seed) and accepted-set overlap
    by = {(r["policy"], r["b"], r["rho"], r["seed"]): r for r in rows}
    rel, overlap = {}, {}
    for (pol, b, rho, seed), r in by.items():
        p1 = by[("P1", b, rho, seed)]
        A, A1 = set(r["accepted_rows"]), set(p1["accepted_rows"])
        overlap.setdefault(f"{pol}|{b}", []).append({"both": len(A & A1), "only_policy": len(A - A1),
                                                     "only_P1": len(A1 - A)})
        for k in ("work_seconds_per_request", "server_seconds_per_request", "latency_mean", "latency_p95", "throughput"):
            rel.setdefault(f"{pol}|{b}|{rho}", {}).setdefault(k, []).append(r[k] / p1[k])
    rel = {k: {kk: st(vv) for kk, vv in v.items()} for k, v in rel.items()}
    overlap = {k: {kk: (min(x[kk] for x in v), max(x[kk] for x in v)) for kk in v[0]} for k, v in overlap.items()}
    regime = {}
    for pol in g["policies"]:
        if pol == "P1": continue
        for b in (1, 16):
            rr = [(rho, rel[f"{pol}|{b}|{rho}"]) for rho in g["rhos"]]
            regime[f"{pol}|{b}"] = {
                "rho_work_below_P1": [rho for rho, x in rr if x["work_seconds_per_request"]["mean"] < 1],
                "rho_mean_latency_below_P1": [rho for rho, x in rr if x["latency_mean"]["mean"] < 1],
                "rho_p95_latency_below_P1": [rho for rho, x in rr if x["latency_p95"]["mean"] < 1],
                "rho_throughput_above_P1": [rho for rho, x in rr if x["throughput"]["mean"] > 1.001]}
    with (root / "stage4_des_rows.csv").open("w", newline="") as fh:
        f = ["policy", "b", "rho", "seed", "lambda", "W"] + keys
        w = csv.DictWriter(fh, fieldnames=f, extrasaction="ignore"); w.writeheader()
        for r in rows: w.writerow(r)
    return {"grid": {k: g[k] for k in ("policies", "rhos", "seeds", "W", "n_perm")}, "agg": agg,
            "relative_to_P1": rel, "accepted_overlap_vs_P1": overlap, "regime": regime}


def live(root):
    d = json.loads((root / "live/live_runs.json").read_text())
    runs = []
    p1_sets = {r["rep"]: {f["row"] for f in r["final"] if f["state"].startswith("ACCEPT")}
               for r in d["runs"] if r["policy"] == "P1"}
    for r in d["runs"]:
        m = r["metrics"]
        A = {f["row"] for f in r["final"] if f["state"].startswith("ACCEPT")}
        A1 = p1_sets[r["rep"]]
        coord = r["extra"]["retry_coordination_seconds"]
        runs.append({"policy": r["policy"], "rep": r["rep"], "states": m["states"], "retried": m["retried"],
                     "direct_precise": m["direct_precise"], "latency_mean": m["latency_mean"],
                     "latency_p95": m["latency_p95"], "throughput": m["throughput"],
                     "work_seconds_per_request": m["work_seconds_per_request"],
                     "server_seconds_per_request": m["server_seconds_per_request"],
                     "bytes_per_request": m["bytes_per_request"], "max_queue_new": m["max_queue_new"],
                     "max_queue_retry": m["max_queue_retry"], "accepted_wrong_reference": m["accepted_wrong_reference"],
                     "overlap_vs_P1": {"both": len(A & A1), "only_policy": len(A - A1), "only_P1": len(A1 - A)},
                     "retry_coordination_s": st(coord) if coord else None,
                     "peak_rss_kb": max(x.get("peak_rss_kb", 0) for x in r["log"]),
                     "batches": m["batches"], "batch_rows": m["batch_rows"]})
    val = json.loads((root / "des/des_validation.json").read_text())
    return {"lambda": d["lambda"], "rho": d["rho"], "W": d["W"], "n_requests": len(d["runs"][0]["rows"]),
            "runs": runs, "des_validation": val}


def amortized(c, d):
    out = {}
    s = c["setup"]
    for pol in ("P1", "P2", "P3", "ORACLE_P3"):
        for b in (1, 16):
            setup = s["precise"]["total_mean"] + (0 if pol == "P1" else s["fast"]["total_mean"])
            keyb = sum(s["precise"]["key_bytes"][k] for k in ("public_key", "evaluation_mult_keys")) + (
                0 if pol == "P1" else sum(s["fast"]["key_bytes"][k] for k in ("public_key", "evaluation_mult_keys")))
            a = d["agg"][f"{pol}|{b}|0.5"]
            out[f"{pol}|{b}"] = {"setup_seconds": setup, "key_bytes": keyb,
                                 "warm_work_per_request": a["work_seconds_per_request"]["mean"],
                                 "warm_bytes_per_request": a["bytes_per_request"]["mean"],
                                 "work_per_request_at_H": {H: a["work_seconds_per_request"]["mean"] + setup / H for H in HORIZONS},
                                 "bytes_per_request_at_H": {H: a["bytes_per_request"]["mean"] + keyb / H for H in HORIZONS}}
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", type=Path, required=True); a = ap.parse_args()
    c, camp = campaign(a.root)
    lv = live(a.root)
    coords = [x for r in lv["runs"] if r["policy"] in ("P2", "P3") and r["retry_coordination_s"]
              for x in [r["retry_coordination_s"]["mean"]]]
    R = max(coords) if coords else 0.0
    d = des(a.root)
    out = {"schema": "stage4-summary-v1", "campaign": c, "analytic": analytic(c, R), "des": d, "live": lv,
           "amortized": amortized(c, d),
           "R_measured": {"by_run": {f"{r['policy']}|rep{r['rep']}": r["retry_coordination_s"] for r in lv["runs"]},
                          "used_in_model": R, "rule": "largest per-run mean over live P2/P3 runs"},
           "evidence": {"campaign": "COST (measured warm batches, one host) + EMPIRICAL_HE (observed CKKS scores)",
                        "des": "COST-SIM (trace-driven DES on measured warm batch records)",
                        "live": "COST (real wall clock, one host)", "analytic": "MODEL",
                        "oracle": "reference arm, not client-verifiable"}}
    (a.root / "stage4_summary.json").write_text(json.dumps(out, indent=1))
    an = out["analytic"]
    print(json.dumps({"F16": an["F16"], "P16": an["P16"], "R": R, "be_whole": an["break_even_whole_batch"],
                      "be_pooled": an["break_even_pooled"], "be_b1": an["break_even_per_request_b1"],
                      "obs": an["observed_pass_rate_ckks"], "ceil_ckks": an["agreement_ceiling_ckks"],
                      "outcomes": {k: v for k, v in c["outcomes"].items() if k != "per_rep"},
                      "validation": [(x["policy"], x["relative_error"], x["pass"]) for x in lv["des_validation"]["results"]],
                      "regime": d["regime"]}, indent=1))


if __name__ == "__main__":
    main()
