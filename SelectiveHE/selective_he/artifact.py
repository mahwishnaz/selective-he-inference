"""Public bounds, structural validation, exact routing, and the client gate.

The publisher is trusted to compute sound bounds for the hidden model. A hash
binds a record's contents and catches accidental identity mismatch; it is not a
proof that a malicious publisher verified the model or that a server evaluated
the claimed circuit. Validation here checks the public format and invariants.
"""

from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
import re

from .exact import F, fs, canonical_bytes, fingerprint, ceil_dyadic, floor_dyadic
from .model import Model, Profile, argmax_exact, validate_profile, _vector
from .verify import BoxCertificate


SCHEMA = "selective-he/public-v1"
_TOP_KEYS = {
    "schema", "artifact_id", "model_id", "profile_id", "preprocess_id",
    "n_features", "n_classes", "class_labels", "domain", "eta",
    "execution_evidence", "execution_model_id", "approximation_evidence",
    "bound_kind", "base", "nodes",
}


def seal_artifact(artifact: dict) -> dict:
    """Return a deep copy with its content hash updated; do not imply proof."""
    if not isinstance(artifact, dict):
        raise ValueError("Artifact must be a JSON object")
    result = deepcopy(artifact)
    result.pop("artifact_id", None)
    result["artifact_id"] = fingerprint(result)
    return result


def artifact_bytes(artifact: dict) -> bytes:
    """Canonical bytes of a sealed copy, suitable for exact candidate budgets."""
    return canonical_bytes(seal_artifact(artifact))


def make_global_artifact(model: Model, profile: Profile, certificate: BoxCertificate,
                         kind="pair_abs", bound_bits=20) -> dict:
    validate_profile(model, profile)
    if certificate.model_id != model.model_id or certificate.profile_id != profile.profile_id:
        raise ValueError("Certificate identity does not match model and profile")
    if len(certificate.lower) != model.input_dim or len(certificate.upper) != model.input_dim:
        raise ValueError("Certificate domain has the wrong dimension")
    if any(not a0 <= a <= b <= b0 for a0, a, b, b0 in zip(
            model.lower, certificate.lower, certificate.upper, model.upper)):
        raise ValueError("Certificate domain is outside the model domain")
    if kind == "uniform":
        values = [fs(ceil_dyadic(max(certificate.coordinate_abs), bound_bits))]
    elif kind == "coordinate":
        values = [fs(ceil_dyadic(v, bound_bits)) for v in certificate.coordinate_abs]
    elif kind == "pair_abs":
        values = {f"{i},{j}": fs(ceil_dyadic(certificate.pair_abs[i][j], bound_bits))
                  for i in range(model.n_classes) for j in range(i + 1, model.n_classes)}
    elif kind == "pair_interval":
        values = {f"{i},{j}": [fs(floor_dyadic(certificate.pair_lower[i][j], bound_bits)),
                                fs(ceil_dyadic(certificate.pair_upper[i][j], bound_bits))]
                  for i in range(model.n_classes) for j in range(i + 1, model.n_classes)}
    else:
        raise ValueError(f"Unsupported global bound kind: {kind!r}")
    artifact = {
        "schema": SCHEMA, "model_id": model.model_id, "profile_id": profile.profile_id,
        "preprocess_id": model.preprocess_id, "n_features": model.input_dim,
        "n_classes": model.n_classes, "class_labels": list(model.class_labels),
        "domain": {"lower": [fs(v) for v in certificate.lower],
                   "upper": [fs(v) for v in certificate.upper]},
        "eta": fs(profile.eta), "execution_evidence": profile.execution_evidence,
        "execution_model_id": profile.execution_model_id,
        "approximation_evidence": "VERIFIED_APPROXIMATION",
        "bound_kind": "directional" if kind == "pair_interval" else "absolute",
        "base": {"kind": kind, "values": values},
        "nodes": [{"id": 0, "parent": None, "split": None, "bounds": {}}],
    }
    result = seal_artifact(artifact)
    validate_artifact(result, model.model_id, profile.profile_id)
    return result


def _keys(obj, expected, label):
    if not isinstance(obj, dict) or set(obj) != set(expected):
        raise ValueError(f"{label} must contain exactly {sorted(expected)}")


def _int(value, label, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def _q(value, label):
    """The public format requires canonical rationals, not ambiguous floats."""
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a canonical rational string")
    result = F(value)
    if fs(result) != value:
        raise ValueError(f"{label} must use canonical numerator/denominator form")
    return result


def _list(value, length, label):
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{label} must be a list of length {length}")
    return value


def _pair_keys(k):
    return {f"{i},{j}" for i in range(k) for j in range(i + 1, k)}


def _interval_value(value, label):
    _list(value, 2, label)
    a, b = _q(value[0], label), _q(value[1], label)
    if a > b:
        raise ValueError(f"Reversed directional bound at {label}")
    return a, b


def _absolute_value(value, label):
    bound = _q(value, label)
    if bound < 0:
        raise ValueError(f"Negative absolute error bound at {label}")
    return bound


def _base_intervals(artifact):
    """Return an unordered pair -> interval mapping after basic validation."""
    k = artifact["n_classes"]
    base = artifact["base"]
    _keys(base, {"kind", "values"}, "base")
    kind, values = base["kind"], base["values"]
    pairs = _pair_keys(k)
    if kind == "uniform":
        _list(values, 1, "uniform values")
        q = _absolute_value(values[0], "uniform coordinate bound")
        result = {pair: (-2 * q, 2 * q) for pair in pairs}
    elif kind == "coordinate":
        _list(values, k, "coordinate values")
        q = [_absolute_value(v, "coordinate bound") for v in values]
        result = {f"{i},{j}": (-q[i] - q[j], q[i] + q[j])
                  for i in range(k) for j in range(i + 1, k)}
    elif kind in ("pair_abs", "pair_interval"):
        if not isinstance(values, dict) or set(values) != pairs:
            raise ValueError("Global pair defaults must cover every unordered pair exactly once")
        if kind == "pair_abs":
            bounds = {pair: _absolute_value(v, pair) for pair, v in values.items()}
            result = {pair: (-b, b) for pair, b in bounds.items()}
        else:
            result = {pair: _interval_value(v, pair) for pair, v in values.items()}
    else:
        raise ValueError("Unknown global bound kind")
    expected_kind = "directional" if kind == "pair_interval" else "absolute"
    if artifact["bound_kind"] != expected_kind:
        raise ValueError("bound_kind does not match its base representation")
    return result


def _apply_overrides(intervals, bounds, kind, pair_keys):
    if not isinstance(bounds, dict) or set(bounds) - pair_keys:
        raise ValueError("Node contains an invalid unordered pair key")
    result = dict(intervals)
    for pair, value in bounds.items():
        if kind == "absolute":
            b = _absolute_value(value, pair)
            a, c = -b, b
        else:
            a, c = _interval_value(value, pair)
        old_a, old_c = result[pair]
        a, c = max(a, old_a), min(c, old_c)
        if a > c:
            raise ValueError("Directional child and ancestor intervals have empty intersection")
        result[pair] = (a, c)
    return result


def validate_artifact(artifact, expected_model_id=None, expected_profile_id=None) -> None:
    """Check the entire format, hash, topology, support, and inherited bounds.

    The proof of each bound still belongs to the trusted offline publisher.
    Re-signing a false bound with ``seal_artifact`` cannot turn it into a proof.
    """
    _keys(artifact, _TOP_KEYS, "artifact")
    if artifact["schema"] != SCHEMA:
        raise ValueError("Unsupported public artifact schema")
    for key in ("artifact_id", "model_id", "profile_id"):
        if not isinstance(artifact[key], str) or not re.fullmatch(r"[0-9a-f]{64}", artifact[key]):
            raise ValueError(f"Invalid {key}")
    if seal_artifact(artifact)["artifact_id"] != artifact["artifact_id"]:
        raise ValueError("Artifact content hash mismatch")
    if expected_model_id is not None and artifact["model_id"] != expected_model_id:
        raise ValueError("Unexpected reference model identity")
    if expected_profile_id is not None and artifact["profile_id"] != expected_profile_id:
        raise ValueError("Unexpected execution/profile identity")
    for key in ("preprocess_id", "execution_evidence", "execution_model_id"):
        if not isinstance(artifact[key], str) or not artifact[key]:
            raise ValueError(f"Invalid {key}")
    if artifact["approximation_evidence"] != "VERIFIED_APPROXIMATION":
        raise ValueError("This public schema requires verified-approximation provenance")
    d = _int(artifact["n_features"], "n_features", 1)
    k = _int(artifact["n_classes"], "n_classes", 2)
    labels = _list(artifact["class_labels"], k, "class_labels")
    if any(not isinstance(v, str) or not v for v in labels) or len(set(labels)) != k:
        raise ValueError("Class labels must be distinct nonempty strings")
    _keys(artifact["domain"], {"lower", "upper"}, "domain")
    lower = tuple(_q(v, "domain lower") for v in _list(artifact["domain"]["lower"], d, "domain lower"))
    upper = tuple(_q(v, "domain upper") for v in _list(artifact["domain"]["upper"], d, "domain upper"))
    if any(a > b for a, b in zip(lower, upper)):
        raise ValueError("Invalid root domain")
    if _q(artifact["eta"], "eta") < 0:
        raise ValueError("eta must be nonnegative")
    intervals = _base_intervals(artifact)
    pairs = _pair_keys(k)
    nodes = artifact["nodes"]
    if not isinstance(nodes, list) or not nodes:
        raise ValueError("A nonempty node list is required")
    for index, node in enumerate(nodes):
        _keys(node, {"id", "parent", "split", "bounds"}, "node")
        if _int(node["id"], "node id") != index:
            raise ValueError("Node identifiers must equal their sequential list indices")
        if index == 0:
            if node["parent"] is not None:
                raise ValueError("Root parent must be null")
        elif _int(node["parent"], "node parent") >= len(nodes):
            raise ValueError("Parent index is outside the node list")
    seen = set()
    stack = [(0, lower, upper, intervals)]
    while stack:
        index, lo, hi, inherited = stack.pop()
        if index in seen:
            raise ValueError("Tree contains a cycle or a multiply referenced child")
        seen.add(index)
        node = nodes[index]
        current = _apply_overrides(inherited, node["bounds"], artifact["bound_kind"], pairs)
        split = node["split"]
        if split is None:
            continue
        _keys(split, {"feature", "threshold", "left", "right"}, "split")
        feature = _int(split["feature"], "split feature")
        if feature >= d:
            raise ValueError("Split feature is outside the input dimension")
        threshold = _q(split["threshold"], "split threshold")
        if not lo[feature] < threshold < hi[feature]:
            raise ValueError("Split threshold must be strictly inside its node box")
        left, right = _int(split["left"], "left child"), _int(split["right"], "right child")
        if left == right or left >= len(nodes) or right >= len(nodes):
            raise ValueError("Invalid split children")
        for child in (left, right):
            if nodes[child]["parent"] != index:
                raise ValueError("Child parent does not match its referencing split")
        left_hi, right_lo = list(hi), list(lo)
        left_hi[feature], right_lo[feature] = threshold, threshold
        stack.append((right, tuple(right_lo), hi, current))
        stack.append((left, lo, tuple(left_hi), current))
    if len(seen) != len(nodes):
        raise ValueError("Artifact contains unreachable/orphaned nodes")


def _lookup_validated(artifact, x):
    """Internal lookup for callers that already validated this exact artifact."""
    point = _vector(x, "input")
    if len(point) != artifact["n_features"]:
        raise ValueError("Unsupported input dimension")
    lower = tuple(F(v) for v in artifact["domain"]["lower"])
    upper = tuple(F(v) for v in artifact["domain"]["upper"])
    if any(not a <= value <= b for a, value, b in zip(lower, point, upper)):
        raise ValueError("Input outside the public artifact domain")
    intervals = _base_intervals(artifact)
    pairs = _pair_keys(artifact["n_classes"])
    path, index = [], 0
    while True:
        path.append(index)
        node = artifact["nodes"][index]
        intervals = _apply_overrides(intervals, node["bounds"], artifact["bound_kind"], pairs)
        split = node["split"]
        if split is None:
            break
        index = split["left"] if point[split["feature"]] <= F(split["threshold"]) else split["right"]
    k = artifact["n_classes"]
    lows = [[F(0) for _ in range(k)] for _ in range(k)]
    highs = [[F(0) for _ in range(k)] for _ in range(k)]
    absolute = [[F(0) for _ in range(k)] for _ in range(k)]
    for key, (a, b) in intervals.items():
        i, j = (int(v) for v in key.split(","))
        lows[i][j], highs[i][j] = a, b
        lows[j][i], highs[j][i] = -b, -a
        absolute[i][j] = absolute[j][i] = max(-a, b, F(0))
    return {"path": path, "pair_lower": tuple(tuple(r) for r in lows),
            "pair_upper": tuple(tuple(r) for r in highs),
            "pair_abs": tuple(tuple(r) for r in absolute),
            "bound_kind": artifact["bound_kind"]}


def lookup_bounds(artifact, x) -> dict:
    validate_artifact(artifact)
    return _lookup_validated(artifact, x)


def check_scores(artifact, x, scores, expected_profile_id=None) -> dict:
    """Evaluate the exact all-competitor gate on finite returned scores.

    A PASS means that the mathematical implication applies *if* the published
    approximation bounds and execution premise are valid. In this starter,
    actual CKKS execution allowances remain assumed/empirical. This function
    deliberately does not return an unconditional ``certified=True`` flag.
    """
    validate_artifact(artifact, expected_profile_id=expected_profile_id)
    base = {"accepted": False, "candidate": None, "reason": None,
            "blocking_pairs": [], "path": []}
    try:
        bounds = _lookup_validated(artifact, x)
    except (ValueError, TypeError) as exc:
        return {**base, "reason": "UNSUPPORTED_INPUT", "detail": str(exc)}
    base["path"] = bounds["path"]
    try:
        values = _vector(scores, "scores")
        if len(values) != artifact["n_classes"]:
            raise ValueError("Returned score count differs from class count")
    except (ValueError, TypeError) as exc:
        return {**base, "reason": "INVALID_OUTPUT", "detail": str(exc)}
    candidate = argmax_exact(values)
    eta = F(artifact["eta"])
    blockers = []
    for j in range(len(values)):
        if j == candidate:
            continue
        # For an absolute interval, L=-B and this is exactly gap > B+2 eta.
        if values[candidate] - values[j] + bounds["pair_lower"][candidate][j] <= 2 * eta:
            blockers.append([candidate, j])
    accepted = not blockers
    return {
        **base, "accepted": accepted, "candidate": candidate,
        "candidate_label": artifact["class_labels"][candidate],
        "reason": "PASS" if accepted else "GAP_INCONCLUSIVE",
        "blocking_pairs": blockers, "checked_competitors": len(values) - 1,
        "execution_evidence": artifact["execution_evidence"],
    }
