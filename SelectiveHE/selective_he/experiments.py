"""Reproducible score replay, selective policy, and explicitly assumed cost models.

The exact evaluator is an oracle for small research experiments, not an HE
runtime. A replay of precomputed precise scores is never timed as a selective
service. Returned CKKS floats are converted to their exact binary values before
the gate compares them with public rational bounds.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
import math
import numbers
import platform
import random
import statistics
import time

from .exact import F, fs, fingerprint, save_json
from .model import argmax_exact, eval_reference, eval_polynomial, validate_profile
from .artifact import validate_artifact, check_scores, lookup_bounds, artifact_bytes


def percentile(values, q):
    if not math.isfinite(q) or not 0 <= q <= 1:
        raise ValueError("Percentile fraction must lie in [0,1]")
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered)-1)*q
    left = math.floor(position); right = math.ceil(position)
    return ordered[left]+(ordered[right]-ordered[left])*(position-left)


def ratio(n, d):
    return n/d if d else None


_BACKEND_EVIDENCE = {
    "ideal": "EXACT_IDEAL_POLYNOMIAL", "bounded": "SYNTHETIC_BOUNDED_DISTURBANCE",
    "float": "EMPIRICAL_FLOAT_EXECUTION", "decoded": "EMPIRICAL_DECODED_EXECUTION",
}


def _label(value, classes):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or not 0 <= value < classes:
        raise ValueError("Labels must be integer class indices or null")
    return int(value)


def score_cache(model, profile, inputs, labels=None, backend="ideal", seed=11,
                decoded_scores=None, provenance=None):
    """Freeze one common score realization for paired baseline comparisons.

    ``bounded`` adds rational noise in [-eta,eta] and tests gate logic only.
    ``decoded`` accepts actual externally returned values; the caller must supply
    their provenance. An observed maximum is never promoted to a uniform bound.
    """
    validate_profile(model, profile)
    if backend not in _BACKEND_EVIDENCE:
        raise ValueError("Unknown score backend")
    if provenance is not None and not isinstance(provenance, dict):
        raise ValueError("Score provenance must be a JSON object")
    rows = [tuple(F(v) for v in x) for x in inputs]
    if not rows or any(len(x) != model.input_dim for x in rows):
        raise ValueError("Need nonempty input rows with the model input dimension")
    labels = [None]*len(rows) if labels is None else [_label(y, model.n_classes) for y in labels]
    if len(labels) != len(rows):
        raise ValueError("Labels must be valid class indices")
    if backend == "decoded":
        if decoded_scores is None or len(decoded_scores) != len(rows) or not provenance:
            raise ValueError("Decoded execution requires one score vector per input and provenance")
        returned = [tuple(F(v) for v in r) for r in decoded_scores]
    elif backend == "float":
        from .training import polynomial_float
        returned = [tuple(F(v) for v in r.tolist()) for r in polynomial_float(model, profile, rows)]
    else:
        returned = None
    if returned is not None and any(len(r) != model.n_classes for r in returned):
        raise ValueError("Wrong returned score dimension")
    rng = random.Random(seed)
    records = []; start = time.perf_counter()
    for index, (x, label) in enumerate(zip(rows, labels)):
        f = tuple(eval_reference(model, x)); g = tuple(eval_polynomial(model, profile, x))
        if backend == "ideal":
            decoded = g
        elif backend == "bounded":
            decoded = tuple(v+profile.eta*Fraction(rng.randint(-1024,1024),1024) for v in g)
        else:
            decoded = returned[index]
        a = argmax_exact(decoded); winner = argmax_exact(f)
        reference_unique = all(f[winner] > f[j] for j in range(model.n_classes) if j != winner)
        error = max(abs(v-w) for v,w in zip(decoded,g))
        records.append({"index":index,"x":[fs(v) for v in x],"label":label,
                        "reference":[fs(v) for v in f],"ideal_polynomial":[fs(v) for v in g],
                        "returned":[fs(v) for v in decoded],"reference_winner":winner,
                        "reference_unique":reference_unique,"returned_winner":a,
                        "execution_error":fs(error),"execution_premise_holds_on_row":error <= profile.eta})
    payload = {"schema":"selective-he/score-cache-v1","model_id":model.model_id,
               "profile_id":profile.profile_id,"preprocess_id":model.preprocess_id,
               "input_set_id":fingerprint([[fs(v) for v in x] for x in rows]),
               "backend":backend,"seed":seed,"eta":fs(profile.eta),
               "evidence": _BACKEND_EVIDENCE[backend],
               "whole_domain_execution_bound_proved":backend in {"ideal","bounded"},
               "is_ckks_execution":backend=="decoded" and (provenance or {}).get("backend")=="OpenFHE",
               "provenance":provenance or {},"records":records}
    payload["cache_id"] = fingerprint(payload)
    # Runtime is outside the identity: identical score records remain identifiable.
    payload["oracle_seconds"] = time.perf_counter()-start
    return payload


def validate_cache(cache, artifact):
    """Validate identity and internal arithmetic; private oracle truth is trusted.

    A cache hash is a content binding, not proof that its reference scores were
    generated by the model. Recompute all inexpensive derived flags so stale or
    mixed row metadata cannot silently corrupt coverage, pairing, or eta audits.
    """
    required = {"schema", "cache_id", "model_id", "profile_id", "preprocess_id",
                "input_set_id", "backend", "seed", "eta", "evidence",
                "whole_domain_execution_bound_proved", "is_ckks_execution", "provenance", "records"}
    if not isinstance(cache, dict) or not required <= cache.keys() or cache["schema"] != "selective-he/score-cache-v1":
        raise ValueError("Malformed or unsupported score cache")
    validate_artifact(artifact, expected_model_id=cache["model_id"], expected_profile_id=cache["profile_id"])
    if artifact["preprocess_id"] != cache["preprocess_id"] or F(artifact["eta"]) != F(cache["eta"]):
        raise ValueError("Cache and artifact preprocessing/eta disagree")
    payload = {k:v for k,v in cache.items() if k not in {"cache_id","oracle_seconds"}}
    if fingerprint(payload) != cache["cache_id"]:
        raise ValueError("Score cache identity mismatch")
    backend = cache["backend"]
    if backend not in _BACKEND_EVIDENCE or cache["evidence"] != _BACKEND_EVIDENCE[backend]:
        raise ValueError("Cache backend and evidence label disagree")
    if not isinstance(cache["provenance"], dict) or (backend == "decoded" and not cache["provenance"]):
        raise ValueError("Decoded cache requires object-valued provenance")
    if cache["whole_domain_execution_bound_proved"] is not (backend in {"ideal", "bounded"}):
        raise ValueError("Empirical execution cannot claim a whole-domain execution bound")
    expected_ckks = backend == "decoded" and cache["provenance"].get("backend") == "OpenFHE"
    if cache["is_ckks_execution"] is not expected_ckks:
        raise ValueError("CKKS execution flag disagrees with the recorded provenance")
    if not isinstance(cache["records"], list) or not cache["records"]:
        raise ValueError("Evaluation requires at least one record")
    eta = F(cache["eta"])
    input_rows = []
    row_keys = {"index", "x", "label", "reference", "ideal_polynomial", "returned",
                "reference_winner", "reference_unique", "returned_winner", "execution_error",
                "execution_premise_holds_on_row"}

    def vector(value, size, name):
        if not isinstance(value, list) or len(value) != size:
            raise ValueError(f"Cache {name} has the wrong dimension")
        result = tuple(F(v) for v in value)
        if any(not isinstance(v, str) or fs(q) != v for v, q in zip(value, result)):
            raise ValueError(f"Cache {name} must contain canonical exact rational strings")
        return result

    for index, row in enumerate(cache["records"]):
        if not isinstance(row, dict) or set(row) != row_keys or type(row["index"]) is not int or row["index"] != index:
            raise ValueError("Cache records must have sequential indices and complete fields")
        vector(row["x"], artifact["n_features"], "input")
        input_rows.append(row["x"])
        _label(row["label"], artifact["n_classes"])
        f = vector(row["reference"], artifact["n_classes"], "reference scores")
        g = vector(row["ideal_polynomial"], artifact["n_classes"], "polynomial scores")
        returned = vector(row["returned"], artifact["n_classes"], "returned scores")
        winner, candidate = argmax_exact(f), argmax_exact(returned)
        unique = all(f[winner] > f[j] for j in range(len(f)) if j != winner)
        error = max(abs(a - b) for a, b in zip(returned, g))
        if type(row["reference_winner"]) is not int or row["reference_winner"] != winner or \
                type(row["returned_winner"]) is not int or row["returned_winner"] != candidate:
            raise ValueError("Cached winners disagree with cached scores")
        if row["reference_unique"] is not unique or row["execution_premise_holds_on_row"] is not (error <= eta):
            raise ValueError("Cached uniqueness/execution flags disagree with cached scores")
        if row["execution_error"] != fs(error):
            raise ValueError("Cached execution-error diagnostic is inconsistent")
        if backend == "ideal" and error != 0:
            raise ValueError("Ideal backend cannot contain execution error")
        if backend == "bounded" and error > eta:
            raise ValueError("Synthetic bounded disturbance exceeds its defining allowance")
    if fingerprint(input_rows) != cache["input_set_id"]:
        raise ValueError("Cache input identity does not match its ordered input rows")


def evaluate_artifact(artifact, cache, audit_points=True):
    """Evaluate every row, including nonacceptance; audit pointwise consequences.

    The audit supplements the verifier, not replaces it. Timings include Python
    metadata validation on every call and are not optimized-client predictions.
    """
    validate_cache(cache, artifact)
    outcomes=[]; timings=[]; execution_exceedances=0; approximation_violations=0
    for row in cache["records"]:
        x = [F(v) for v in row["x"]]
        start=time.perf_counter(); result=check_scores(artifact,x,row["returned"])
        timings.append(time.perf_counter()-start)
        accepted=result["accepted"]; a=result["candidate"]
        f=[F(v) for v in row["reference"]]; g=[F(v) for v in row["ideal_polynomial"]]
        unique_correct = a is not None and all(f[a]>f[j] for j in range(len(f)) if j!=a)
        execution_exceedances += not row["execution_premise_holds_on_row"]
        violations=[]
        if audit_points and result["reason"] != "UNSUPPORTED_INPUT":
            bounds=lookup_bounds(artifact,x)
            for i in range(len(f)):
                for j in range(i+1,len(f)):
                    discrepancy=(f[i]-f[j])-(g[i]-g[j])
                    if not bounds["pair_lower"][i][j] <= discrepancy <= bounds["pair_upper"][i][j]:
                        violations.append([i,j])
            approximation_violations += len(violations)
        outcomes.append({"index":row["index"],"accepted":accepted,"candidate":a,
            "reason":result["reason"],"path":result["path"],"blocking_pairs":result["blocking_pairs"],
            "reference_unique":row["reference_unique"],"agrees_with_unique_reference":unique_correct,
            "label":row["label"],"correct_ground_truth":None if row["label"] is None or a is None else a==row["label"],
            "execution_premise_holds_on_row":row["execution_premise_holds_on_row"],
            "pointwise_approximation_violations":violations})
    n=len(outcomes); accepted=[r for r in outcomes if r["accepted"]]
    supported=[r for r in outcomes if r["reason"]!="UNSUPPORTED_INPUT"]
    labelled=[r for r in accepted if r["label"] is not None]
    wrong=sum(not r["agrees_with_unique_reference"] for r in accepted)
    conditional_wrong=sum(not r["agrees_with_unique_reference"] and r["execution_premise_holds_on_row"] for r in accepted)
    if approximation_violations or conditional_wrong:
        raise AssertionError("A verified approximation or conditional gate invariant failed; stop and inspect")
    raw_wrong=sum(r["returned_winner"]!=r["reference_winner"] for r in cache["records"] if r["reference_unique"])
    max_error=max(F(r["execution_error"]) for r in cache["records"])
    report={"schema":"selective-he/evaluation-v1","artifact_id":artifact["artifact_id"],
            "cache_id":cache["cache_id"],"profile_id":artifact["profile_id"],"model_id":artifact["model_id"],
            "backend":cache["backend"],"evidence":cache["evidence"],"n_attempted":n,
            "execution_evidence":artifact["execution_evidence"],
            "is_ckks_execution":cache["is_ckks_execution"],
            "whole_domain_execution_bound_proved":cache["whole_domain_execution_bound_proved"],
            "coverage_scope":"gate acceptance under the recorded premises; empirical decoded/float runs do not establish agreement-certified coverage",
            "execution_proof_scope":"ideal/synthetic construction only" if cache["whole_domain_execution_bound_proved"] else "no whole-domain execution proof",
            "n_supported":len(supported),"n_accepted":len(accepted),"coverage_all":len(accepted)/n,
            "coverage_supported":ratio(len(accepted),len(supported)),
            "accepted_wrong_reference":wrong,"accepted_reference_disagreement_rate":ratio(wrong,len(accepted)),
            "accepted_ground_truth_accuracy":ratio(sum(r["correct_ground_truth"] for r in labelled),len(labelled)),
            "reference_ties":sum(not r["reference_unique"] for r in cache["records"]),
            "unfiltered_unique_reference_disagreements":raw_wrong,
            "execution_eta_exceedances":execution_exceedances,"observed_max_execution_error":fs(max_error),
            "observed_max_execution_error_float":float(max_error),"approximation_point_violations":approximation_violations,
            "public_bytes":len(artifact_bytes(artifact)),"tree_nodes":len(artifact["nodes"]),
            "reason_counts":dict(Counter(r["reason"] for r in outcomes)),
            "gate_seconds":{"mean":statistics.mean(timings),"p50":percentile(timings,.5),"p95":percentile(timings,.95),
                            "scope":"Python full artifact validation + exact gate; excludes HE, oracle, and point audit"},
            "outcomes":outcomes}
    return report


def policy_replay(fast_artifact, precise_artifact, fast_cache, precise_cache):
    """Replay F -> check -> P -> check, without claiming runtime savings."""
    if fast_cache["input_set_id"]!=precise_cache["input_set_id"] or fast_cache["model_id"]!=precise_cache["model_id"]:
        raise ValueError("Both routes must use the same model and input order")
    fast=evaluate_artifact(fast_artifact,fast_cache)
    precise=evaluate_artifact(precise_artifact,precise_cache)
    if len(fast_cache["records"]) != len(precise_cache["records"]):
        raise ValueError("Both routes must contain the same number of input rows")
    for f, p in zip(fast_cache["records"], precise_cache["records"]):
        if any(f[key] != p[key] for key in ("index", "x", "label", "reference")):
            raise ValueError("Route caches disagree on input order, labels, or reference scores")
    rows=[]
    for f,p in zip(fast["outcomes"],precise["outcomes"]):
        fast_eligible = f["reason"] != "UNSUPPORTED_INPUT"
        precise_eligible = p["reason"] != "UNSUPPORTED_INPUT"
        retried = False
        if f["accepted"]:
            state="ACCEPT_FAST"; chosen=f; reason="fast_gate_passed"
        elif precise_eligible:
            retried=fast_eligible;chosen=p
            state="ACCEPT_PRECISE" if p["accepted"] else "INCONCLUSIVE"
            reason="precise_gate_passed" if p["accepted"] else "precise_gate_inconclusive"
        elif not fast_eligible:
            state="UNSUPPORTED";chosen=f;reason="outside_all_profile_domains"
        else:
            state="INCONCLUSIVE";chosen=f;reason="precise_profile_unavailable"
        rows.append({"index":f["index"],"state":state,"reason":reason,"retried":retried,
                     "fast_eligible":fast_eligible,"precise_eligible":precise_eligible,
                     "direct_precise":not fast_eligible and precise_eligible,
                     "candidate":chosen["candidate"] if state.startswith("ACCEPT") else None,
                     "agrees_with_unique_reference":chosen["agrees_with_unique_reference"] if state.startswith("ACCEPT") else None,
                     "label":chosen["label"],"correct_ground_truth":chosen["correct_ground_truth"] if state.startswith("ACCEPT") else None})
    counts=dict(Counter(r["state"] for r in rows)); n=len(rows)
    accepted=[r for r in rows if r["state"].startswith("ACCEPT")]
    labelled=[r for r in accepted if r["label"] is not None]
    return {"schema":"selective-he/policy-replay-v1","n_attempted":n,"states":counts,
            "fast_coverage_all":counts.get("ACCEPT_FAST",0)/n,"final_coverage_all":len(accepted)/n,
            "fast_eligibility_fraction":sum(r["fast_eligible"] for r in rows)/n,
            "fast_coverage_eligible":ratio(counts.get("ACCEPT_FAST",0),sum(r["fast_eligible"] for r in rows)),
            "direct_precise_fraction":sum(r["direct_precise"] for r in rows)/n,
            "retry_fraction":sum(r["retried"] for r in rows)/n,
            "accepted_wrong_reference":sum(not r["agrees_with_unique_reference"] for r in accepted),
            "accepted_ground_truth_accuracy":ratio(sum(r["correct_ground_truth"] for r in labelled),len(labelled)),
            "fast_artifact_id":fast_artifact["artifact_id"],"precise_artifact_id":precise_artifact["artifact_id"],
            "measurement_scope":"score replay; all precise scores precomputed; not selective-service timing",
            "rows":rows}


def work_model(alpha, cf=2, cc=.1, cp=10, cr=.4, setup=0.2, eligibility=1, domain_check=0):
    """All costs use one declared hypothetical work unit; setup means S/H."""
    alpha,cf,cc,cp,cr,setup,s,cd=map(float,(alpha,cf,cc,cp,cr,setup,eligibility,domain_check))
    if not all(math.isfinite(x) for x in (alpha,cf,cc,cp,cr,setup,s,cd)):
        raise ValueError("All model inputs must be finite")
    if not 0<=alpha<=1 or not 0<=s<=1 or min(cf,cc,cp,cr,setup,cd)<0 or cp<=0:
        raise ValueError("Invalid coverage, eligibility, or work inputs")
    selective=cd+s*(cf+cc+(1-alpha)*(cp+cr))+(1-s)*cp+setup
    threshold=(cf+cc+cr+(setup+cd)/s)/(cp+cr) if s else None
    return {"units":"user-supplied hypothetical work units; not measured latency",
        "inputs":{"alpha_conditional_on_fast_eligibility":alpha,"eligibility":s,"cf":cf,"cc":cc,"cp":cp,"cr":cr,"setup_S_over_H":setup,"domain_check":cd},
        "selective_mean_work":selective,"always_precise_work":cp,"modeled_speedup":cp/selective if selective else None,
        "overall_fast_coverage":s*alpha,"break_even_alpha_strictly_greater_than":threshold,
        "scope":"constant precise availability/cost; precise score is not automatically accepted; matched evidence/coverage required",
        "setup_is_amortized_work_not_request_latency":True}


def paired_coverage_bootstrap(report_a, report_b, seed=123, repetitions=2000):
    """Exploratory paired CI across rows, conditional on fixed trained models.

    It does not account for training seed, writer clustering, or selection bias.
    """
    if report_a["cache_id"]!=report_b["cache_id"]:
        raise ValueError("Paired comparison requires the identical frozen score cache")
    if type(repetitions) is not int or repetitions<100:
        raise ValueError("At least 100 bootstrap repetitions required")
    rows_a, rows_b = report_a["outcomes"], report_b["outcomes"]
    if not rows_a or len(rows_a) != len(rows_b):
        raise ValueError("Paired comparison requires equal nonempty outcome rows")
    if any(a["index"] != b["index"] or type(a["accepted"]) is not bool or type(b["accepted"]) is not bool
           for a, b in zip(rows_a, rows_b)):
        raise ValueError("Paired comparison requires aligned row identities and boolean decisions")
    differences=[int(a["accepted"])-int(b["accepted"]) for a,b in zip(report_a["outcomes"],report_b["outcomes"])]
    rng=random.Random(seed); n=len(differences)
    draws=[sum(differences[rng.randrange(n)] for _ in range(n))/n for _ in range(repetitions)]
    return {"coverage_a_minus_b":sum(differences)/n,"row_bootstrap_95_interval":[percentile(draws,.025),percentile(draws,.975)],
            "seed":seed,"repetitions":repetitions,"scope":"exploratory paired row bootstrap; trained models fixed; no writer/seed clustering"}


def environment_record():
    import numpy
    return {"python":platform.python_version(),"numpy":numpy.__version__,"platform":platform.platform(),
            "processor":platform.processor(),"timing_warning":"local machine and process load affect wall-clock results"}
