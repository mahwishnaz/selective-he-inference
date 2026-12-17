#!/usr/bin/env python3
"""Summarize the Stage 2 OpenFHE runs and compute the break-even (Document 4 p.4).

Cost unit: seconds of C++ process work in a single-threaded OpenFHE build
(OpenMP off), plus the Python client-gate time. Measured cost tier.
  cold setup S(profile) = context + key_generation      (reported separately)
  warm route work       = process_work_total - S       (encode/encrypt, evaluate,
                          decrypt/decode, in-memory serialization measurement)
  F = warm fast work + fast gate      P = warm precise work + precise gate
  R = he-policy driver wall - fast attempt wall - precise attempt wall
      (orchestration unique to coordinating a retry; network not measured)
Break-even (single request, every request eligible, one retry):
  a > (F + R) / (P + R)
Batch of n: one precise batch runs whenever >= 1 row retries, and its cost
does not shrink with the number of retried rows (SIMD slots), so selective
work = F_n + 1[retries>0] * (P_n + R).

Run from SelectiveHE/:
  python ../analysis/stage2_summary.py --root runs/guide/stage2 --out runs/guide/stage2/stage2_summary.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from selective_he.exact import F, load_json, save_json  # noqa: E402
from selective_he.model import Model, Profile, eval_reference, eval_polynomial  # noqa: E402


def audited(d):
    runs = sorted(Path(d).glob("openfhe-*/audited_result.json"))
    if len(runs) != 1:
        raise SystemExit(f"expected exactly one HE invocation in {d}, found {len(runs)}")
    return load_json(runs[0])


def route_costs(r):
    t = r["timings_seconds"]
    setup = t["context"] + t["key_generation"]
    return {"setup": setup, "warm": t["process_work_total"] - setup, "total": t["process_work_total"],
            "evaluate": t["evaluate"], "encode_encrypt": t["encode_encrypt"], "decrypt_decode": t["decrypt_decode"],
            "subprocess_wall": r["adapter"]["subprocess_wall_seconds"]}


def ledger(r):
    p = r["parameters"]
    return {"requested": {"depth": p["requested_multiplicative_depth"], "scale_bits": p["requested_scaling_modulus_bits"],
                          "first_mod_bits": p["requested_first_modulus_bits"], "security": p["security_level"]},
            "resolved": {"ring_dimension": p["ring_dimension"], "ciphertext_modulus_bits": p["ciphertext_modulus_bits"],
                         "rns_moduli_bits": p["actual_rns_modulus_bits"], "maximum_slots": p["maximum_slots"],
                         "batch_size": p["batch_size"], "scaling_technique": p["scaling_technique"]},
            "packing": r["packing"], "serialized_bytes": {k: v for k, v in r["serialized_bytes"].items() if not k.endswith("_each")},
            "observed_max_abs_error": r["observed_execution_error"]["max_abs_error_float"],
            "rows_exceeding_eta": r["observed_execution_error"]["rows_exceeding_profile_eta"],
            "profile_eta": r["observed_execution_error"]["profile_eta"]}


def mean_sd(v):
    return {"mean": statistics.mean(v), "sd": statistics.stdev(v) if len(v) > 1 else None,
            "min": min(v), "max": max(v), "n": len(v)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--run", default="runs/guide/optdigits")
    a = ap.parse_args(); root = Path(a.root); run = Path(a.run)
    model = Model.from_dict(load_json(run / "model/model.json"))
    fast = Profile.from_dict(load_json(run / "model/fast.json"))
    from selective_he.cli import _select
    out = {"model_id": model.model_id, "evidence": "measured cost (local single-process OpenFHE, cold processes); "
           "observed CKKS errors are EMPIRICAL_HE, not proved", "batches": {}}
    for bdir in sorted(root.glob("b*"), key=lambda p: int(p.name[1:])):
        n = int(bdir.name[1:])
        _, y, _, ids = _select(run / "dataset", "val", n)
        reps = sorted(bdir.glob("rep*"))
        per = {"fast_only": [], "precise_only": [], "policy": []}
        states, ledgers = [], {}
        for rep in reps:
            fo, po = audited(rep / "fast_only"), audited(rep / "precise_only")
            pol = load_json(rep / "policy/policy.private.json")
            fg = load_json(rep / "fast_only/evaluation.private.json")["gate_seconds"]["mean"] * n
            pg = load_json(rep / "precise_only/evaluation.private.json")["gate_seconds"]["mean"] * n
            per["fast_only"].append({**route_costs(fo), "gate": fg})
            per["precise_only"].append({**route_costs(po), "gate": pg,
                                        "accepted": load_json(rep / "precise_only/evaluation.private.json")["n_accepted"]})
            pf = audited(rep / "policy/fast")
            pp = audited(rep / "policy/precise") if (rep / "policy/precise").exists() else None
            R = pol["driver_wall_seconds_including_oracle_audits"] - pol["fast_attempt_wall_seconds_including_oracle_audits"] \
                - pol["precise_attempt_wall_seconds_including_oracle_audits"]
            pfg = load_json(rep / "policy/fast.evaluation.private.json")["gate_seconds"]["mean"] * n
            ppg = (load_json(rep / "policy/precise.evaluation.private.json")["gate_seconds"]["mean"] * pol["precise_attempted_rows"]) if pp else 0.0
            per["policy"].append({"fast": route_costs(pf), "precise": route_costs(pp) if pp else None, "R": R,
                                  "fast_gate": pfg, "precise_gate": ppg, "states": pol["states"],
                                  "precise_batches_executed": int(pp is not None),
                                  "precise_rows": pol["precise_attempted_rows"],
                                  "precise_padded_slots": pp["packing"]["padding_slots"] if pp else None,
                                  "selective_warm": route_costs(pf)["warm"] + pfg + ((route_costs(pp)["warm"] + ppg + R) if pp else 0.0),
                                  "selective_setup": route_costs(pf)["setup"] + (route_costs(pp)["setup"] if pp else 0.0)})
            states.append(pol["states"])
            if not ledgers:
                ledgers = {"fast": ledger(fo), "precise": ledger(po)}
        # ideal agreement (optimistic ceiling) on the same input IDs
        xs, _, _, _ = _select(run / "dataset", "val", n)
        agree = 0
        for x in xs.tolist():
            x = [F(v) for v in x]; f = eval_reference(model, x); g = eval_polynomial(model, fast, x)
            w = max(range(len(g)), key=g.__getitem__); rw = max(range(len(f)), key=f.__getitem__)
            agree += (w == rw and all(f[rw] > f[j] for j in range(len(f)) if j != rw))
        Fv = [r["warm"] + r["gate"] for r in per["fast_only"]]
        Pv = [r["warm"] + r["gate"] for r in per["precise_only"]]
        Rv = [r["R"] for r in per["policy"]]
        Fm, Pm, Rm = statistics.mean(Fv), statistics.mean(Pv), statistics.mean(Rv)
        a_star = (Fm + Rm) / (Pm + Rm)
        fast_acc = [s.get("ACCEPT_FAST", 0) for s in states]
        b = {"n": n, "input_ids_within_val_role": ids, "repetitions": len(reps), "ledger": ledgers,
             "F_seconds": mean_sd(Fv), "P_seconds": mean_sd(Pv), "R_seconds": mean_sd(Rv),
             "cold_setup_fast_seconds": mean_sd([r["setup"] for r in per["fast_only"]]),
             "cold_setup_precise_seconds": mean_sd([r["setup"] for r in per["precise_only"]]),
             "selective_warm_seconds": mean_sd([r["selective_warm"] for r in per["policy"]]),
             "always_precise_warm_seconds": mean_sd(Pv),
             "selective_cold_total_seconds": mean_sd([r["selective_warm"] + r["selective_setup"] for r in per["policy"]]),
             "always_precise_cold_total_seconds": mean_sd([r["warm"] + r["gate"] + r["setup"] for r in per["precise_only"]]),
             "policy_states_per_rep": states, "precise_batches_executed_per_rep": [r["precise_batches_executed"] for r in per["policy"]],
             "precise_rows_per_rep": [r["precise_rows"] for r in per["policy"]],
             "precise_only_accepted_per_rep": [r["accepted"] for r in per["precise_only"]],
             "observed_fast_acceptance": sum(fast_acc) / (n * len(reps)),
             "optimistic_ceiling_reference_agreement": agree / n, "agree_count": agree,
             "break_even_single_request_a_gt": a_star,
             "break_even_scope": "first estimate: every request eligible, every rejection retries once, constant route costs"}
        if n > 1:
            # batch: saving only if no row retries; P_n is (near) constant in retried rows
            b["break_even_batch_all_rows_fast_a_gt"] = (Fm / Pm) ** (1 / n) if Pm > 0 else None
            b["break_even_batch_scope"] = ("independent rows; saving requires all n rows to pass fast "
                                           "(a^n > F_n/P_n) because a partial precise batch costs a full batch")
        out["batches"][str(n)] = b
    save_json(a.out, out)
    for n, b in out["batches"].items():
        print(n, {k: (round(v["mean"], 3) if isinstance(v, dict) and "mean" in v else v) for k, v in b.items()
                  if k.endswith("seconds") or k.startswith(("break", "observed", "optimistic", "precise_batches", "precise_rows"))})


if __name__ == "__main__":
    main()
