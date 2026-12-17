#!/usr/bin/env python3
"""Re-establish a public artifact's approximation bounds using the private model.

This is a model-owner research audit. It separately re-runs the exact verifier;
it is not a proof a client can check without weights, an independent verifier
implementation, or a CKKS execution-error proof. A NOT_ESTABLISHED result means
the selected enclosures did not justify the publication. A looser enclosure can
cause that result even when the publication is mathematically sound.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

# Permit `python /absolute/path/scripts/recheck_public.py ...` as well as running
# from the repository root. No package installation or NumPy is needed.
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from selective_he.artifact import artifact_bytes, validate_artifact
from selective_he.exact import F, fs, load_json, save_json
from selective_he.model import Model, Profile, validate_profile
from selective_he.verify import verify_box


def _metadata_matches(model, profile, artifact):
    """A hash identifies the record but is not a semantic consistency proof."""
    validate_profile(model, profile)
    validate_artifact(artifact, model.model_id, profile.profile_id)
    expected = {
        "n_features": model.input_dim,
        "n_classes": model.n_classes,
        "class_labels": list(model.class_labels),
        "preprocess_id": model.preprocess_id,
        "eta": fs(profile.eta),
        "execution_evidence": profile.execution_evidence,
        "execution_model_id": profile.execution_model_id,
    }
    for field, value in expected.items():
        if artifact[field] != value:
            raise ValueError(f"Public {field} does not match the supplied model/profile")
    lower = tuple(map(F, artifact["domain"]["lower"]))
    upper = tuple(map(F, artifact["domain"]["upper"]))
    if any(not a0 <= a <= b <= b0 for a0, a, b, b0 in zip(
            model.lower, lower, upper, model.upper)):
        raise ValueError("Public root domain is not contained in the model domain")
    return lower, upper


def _root_publication_failures(artifact, certificate):
    """Check the declared base family, not only its eventual gap implication."""
    kind, values = artifact["base"]["kind"], artifact["base"]["values"]
    failures = []
    if kind == "uniform":
        required = max(certificate.coordinate_abs)
        if F(values[0]) < required:
            failures.append({"node": 0, "publication": "base", "kind": kind,
                             "published": values[0], "required_coordinate_bound": fs(required)})
    elif kind == "coordinate":
        for i, (published, required) in enumerate(zip(values, certificate.coordinate_abs)):
            if F(published) < required:
                failures.append({"node": 0, "publication": "base", "kind": kind,
                                 "coordinate": i, "published": published,
                                 "required_coordinate_bound": fs(required)})
    else:
        for key, published in values.items():
            i, j = map(int, key.split(","))
            lo, hi = certificate.pair_lower[i][j], certificate.pair_upper[i][j]
            if kind == "pair_abs":
                ok = F(published) >= max(-lo, hi, F(0))
            else:
                ok = F(published[0]) <= lo and hi <= F(published[1])
            if not ok:
                failures.append({"node": 0, "publication": "base", "kind": kind,
                                 "pair": key, "published": published,
                                 "reverified_interval": [fs(lo), fs(hi)]})
    return failures


def recheck_public(model: Model, profile: Profile, artifact: dict, subdivisions: int = 1) -> dict:
    """Return a private report without using the compiler's choices or its log.

    All node boxes are independently derived from the public root and splits.
    Even an internal node with no remaining entries is reverified: its former
    certificate may have justified tighter bounds that dense publication copied
    to descendants before deleting the redundant internal table.

    Each proof state is the intersection of the freshly verified signed class-
    gap intervals at *all* ancestor boxes and the current box. Every point in
    the current box belongs to those ancestor boxes, so this intersection is
    sound even if a fresh child enclosure is wider than an ancestor enclosure.
    The state is not formed from unchecked public numbers.
    """
    started = time.perf_counter()
    if isinstance(subdivisions, bool) or not isinstance(subdivisions, int) or not 0 <= subdivisions <= 12:
        raise ValueError("subdivisions must be an integer from 0 through 12")
    root_lower, root_upper = _metadata_matches(model, profile, artifact)
    pairs = [(i, j, f"{i},{j}") for i in range(model.n_classes) for j in range(i + 1, model.n_classes)]
    report = {
        "schema": "selective-he/owner-recheck-v1",
        "private_diagnostic": True,
        "status": "NOT_ESTABLISHED",
        "artifact_id": artifact["artifact_id"],
        "model_id": model.model_id,
        "profile_id": profile.profile_id,
        "subdivisions": subdivisions,
        "public_bytes": len(artifact_bytes(artifact)),
        "public_nodes": len(artifact["nodes"]),
        "restricted_root_domain": root_lower != tuple(model.lower) or root_upper != tuple(model.upper),
        "verify_calls": 0,
        "verifier_seconds": 0.0,
        "node_checks": [],
        "failures": [],
        "scope": "model_owner_reexecution_of_whole_box_approximation_verifier",
        "execution_evidence": profile.execution_evidence,
        "execution_allowance_proved": False,
        "client_can_run_without_private_model": False,
        "interpretation": "NOT_ESTABLISHED can reflect a loose enclosure; it does not prove a bound false.",
    }
    # Stack entries carry proof information, never a presumed-valid publication.
    stack = [(0, root_lower, root_upper, None)]
    while stack:
        node_id, lower, upper, parent_proof = stack.pop()
        node = artifact["nodes"][node_id]
        report["verify_calls"] += 1
        proof_started = time.perf_counter()
        try:
            certificate = verify_box(model, profile, lower, upper, subdivisions=subdivisions)
        except Exception as exc:
            report["verifier_seconds"] += time.perf_counter() - proof_started
            report["failures"].append({"node": node_id, "publication": "whole_box_proof",
                                       "error_type": type(exc).__name__, "error": str(exc)})
            # This subtree was not completely audited. Do not return a success
            # merely because a still-valid ancestor table might be available.
            continue
        elapsed = time.perf_counter() - proof_started
        report["verifier_seconds"] += elapsed
        if node_id == 0:
            report["failures"].extend(_root_publication_failures(artifact, certificate))
        proof = {}
        contradictory = False
        for i, j, key in pairs:
            lo, hi = certificate.pair_lower[i][j], certificate.pair_upper[i][j]
            if parent_proof is not None:
                lo, hi = max(lo, parent_proof[key][0]), min(hi, parent_proof[key][1])
            if lo > hi:
                contradictory = True
                report["failures"].append({"node": node_id, "publication": "whole_box_proof",
                                           "pair": key, "error": "empty intersection of purported sound enclosures"})
            proof[key] = (lo, hi)
        if contradictory:
            continue
        for key, published in node["bounds"].items():
            lo, hi = proof[key]
            if artifact["bound_kind"] == "absolute":
                ok = F(published) >= max(-lo, hi, F(0))
            else:
                ok = F(published[0]) <= lo and hi <= F(published[1])
            if not ok:
                report["failures"].append({"node": node_id, "publication": "node_override",
                                           "pair": key, "published": published,
                                           "reverified_ancestor_intersection": [fs(lo), fs(hi)]})
        report["node_checks"].append({
            "node": node_id,
            "lower": list(map(fs, lower)),
            "upper": list(map(fs, upper)),
            "override_entries_checked": len(node["bounds"]),
            "seconds": elapsed,
        })
        split = node["split"]
        if split is not None:
            feature, threshold = split["feature"], F(split["threshold"])
            left_upper = list(upper); left_upper[feature] = threshold
            right_lower = list(lower); right_lower[feature] = threshold
            stack.append((split["right"], tuple(right_lower), upper, proof))
            stack.append((split["left"], lower, tuple(left_upper), proof))
    report["all_nodes_reverified"] = len(report["node_checks"]) == len(artifact["nodes"])
    report["checked_override_entries"] = sum(item["override_entries_checked"] for item in report["node_checks"])
    report["audit_seconds"] = time.perf_counter() - started
    if report["all_nodes_reverified"] and not report["failures"]:
        report["status"] = "REESTABLISHED"
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="private frozen model JSON")
    parser.add_argument("--profile", required=True, type=Path, help="private fixed profile JSON")
    parser.add_argument("--artifact", required=True, type=Path, help="public artifact JSON")
    parser.add_argument("--subdivisions", type=int, default=1, help="exact verifier subdivision depth, default 1")
    parser.add_argument("--output", type=Path, help="optional path for a separate private audit JSON")
    args = parser.parse_args(argv)
    try:
        model = Model.from_dict(load_json(args.model))
        profile = Profile.from_dict(load_json(args.profile))
        report = recheck_public(model, profile, load_json(args.artifact), args.subdivisions)
        code = 0 if report["status"] == "REESTABLISHED" else 1
    except (ValueError, TypeError, OSError) as exc:
        report = {"schema": "selective-he/owner-recheck-v1", "private_diagnostic": True,
                  "status": "ERROR", "error_type": type(exc).__name__, "error": str(exc),
                  "execution_allowance_proved": False}
        code = 2
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        save_json(args.output, report)
    print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
