"""Budgeted publication of *verified* regional class-gap bounds.

Read this module as two separate mechanisms:

1. ``verify_box`` establishes a whole-box approximation statement. Development
   samples never replace that proof.
2. This module chooses which already established statements to publish. Its
   development objective is a performance forecast, not a correctness proof.

The first implementation uses absolute class-pair bounds. Global directional
bounds are available as a strong comparator. Dense baselines publish all pairs
at every leaf and remove redundant internal dense entries. Sparse methods retain
ancestor entries and publish only selected refinements. Thus the dense baseline
does not pay an avoidable all-pairs table at every internal node.

The optional lookahead is deliberately bounded: after a myopic search finds no
positive action, it examines two-split actions starting from already verified
first splits. A separate fraction of the verification-call budget is reserved
for this search. It is neither an optimal tree search nor a global impossibility
test when it finds no improvement.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from fractions import Fraction
import random
import time
from typing import Any, Iterable, Sequence

from .exact import F, fs, ceil_dyadic
from .model import Model, Profile, argmax_exact, eval_polynomial
from .verify import verify_box
from .artifact import (
    artifact_bytes,
    make_global_artifact,
    seal_artifact,
    validate_artifact,
)


GLOBAL_METHODS = {
    "global_uniform": "uniform",
    "global_coordinate": "coordinate",
    "global_pair_abs": "pair_abs",
    "global_pair_interval": "pair_interval",
}
TREE_METHODS = {"uniform", "width", "dense_greedy", "sparse_single", "sparse_bundle"}
GREEDY_METHODS = {"dense_greedy", "sparse_single", "sparse_bundle"}


@dataclass(frozen=True)
class CompileOptions:
    """All construction settings that can change a public artifact.

    ``max_verify_calls`` includes the root and every *new* attempted box,
    including discarded and failed candidates. Cache hits are counted separately.
    The limit is exact and deterministic; elapsed verifier time is measured but
    is not advertised as a hard time deadline.

    Costs use one user-declared work unit. Their defaults make the objective
    acceptance-equivalent. They are not automatically measured milliseconds.
    Node/entry work is charged on every development input affected by an action,
    including inputs that were already accepted.

    ``threshold_bits`` is separate from ``bound_bits``: changing bound-storage
    precision must not silently change the permitted split family.
    """

    method: str = "sparse_bundle"
    max_bytes: int = 65536
    max_verify_calls: int = 129
    max_depth: int = 5
    bound_bits: int = 20
    subdivisions: int = 1
    max_features: int | None = None
    thresholds_per_feature: int = 1
    lookahead: bool = False
    seed: int = 0
    threshold_bits: int = 24
    lookahead_fraction: str = "1/10"
    retry_work: str = "1/1"
    node_lookup_work: str = "0/1"
    entry_lookup_work: str = "0/1"

    def validate(self) -> None:
        if self.method not in TREE_METHODS | set(GLOBAL_METHODS):
            raise ValueError(f"unknown compiler method: {self.method!r}")
        for name in ("max_bytes", "max_verify_calls", "thresholds_per_feature"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("max_depth", "bound_bits", "subdivisions", "threshold_bits"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.subdivisions > 12:
            raise ValueError("subdivisions must be at most 12, matching the exact verifier")
        if self.bound_bits > 4096 or self.threshold_bits > 4096:
            raise ValueError("bound_bits and threshold_bits must be at most 4096")
        if self.max_features is not None and (
            isinstance(self.max_features, bool)
            or not isinstance(self.max_features, int)
            or self.max_features < 1
        ):
            raise ValueError("max_features must be None or a positive integer")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")
        if not isinstance(self.lookahead, bool):
            raise ValueError("lookahead must be true or false, not a depth integer")
        if self.lookahead and self.method not in GREEDY_METHODS:
            raise ValueError("lookahead is supported only by the three greedy methods")
        if not F(0) < F(self.lookahead_fraction) <= F(1):
            raise ValueError("lookahead_fraction must be in (0,1]")
        if F(self.retry_work) <= 0:
            raise ValueError("retry_work must be positive")
        if F(self.node_lookup_work) < 0 or F(self.entry_lookup_work) < 0:
            raise ValueError("lookup work estimates must be nonnegative")

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        for key in ("lookahead_fraction", "retry_work", "node_lookup_work", "entry_lookup_work"):
            result[key] = fs(F(result[key]))
        return result


def _pairs(k: int) -> tuple[tuple[int, int], ...]:
    return tuple((i, j) for i in range(k) for j in range(i + 1, k))


def _pair_key(i: int, j: int) -> str:
    return f"{min(i,j)},{max(i,j)}"


def _inside(x: Sequence[Fraction], lo: Sequence[Fraction], hi: Sequence[Fraction]) -> bool:
    return len(x) == len(lo) and all(a <= t <= b for t, a, b in zip(x, lo, hi))


def _canonical_inputs(inputs: Iterable[Sequence[Any]], d: int) -> tuple[tuple[Fraction, ...], ...]:
    rows = tuple(tuple(F(v) for v in row) for row in inputs)
    if any(len(row) != d for row in rows):
        raise ValueError(f"every development input must have {d} coordinates")
    return rows


def _decode(artifact: dict[str, Any]) -> dict[str, Any]:
    """Decode once per candidate, after the trusted compiler constructed it.

    Public callers go through ``validate_artifact`` first. This helper avoids
    revalidating or reparsing an entire artifact for each development example.
    It does not bypass validation at the external loader or final compiler exit.
    """
    k = artifact["n_classes"]
    base = artifact["base"]
    values = base["values"]
    kind = base["kind"]
    lower = [[F(0) for _ in range(k)] for _ in range(k)]
    upper = [[F(0) for _ in range(k)] for _ in range(k)]
    for i, j in _pairs(k):
        if kind == "uniform":
            b = 2 * F(values[0]); lo, hi = -b, b
        elif kind == "coordinate":
            b = F(values[i]) + F(values[j]); lo, hi = -b, b
        elif kind == "pair_abs":
            b = F(values[_pair_key(i, j)]); lo, hi = -b, b
        elif kind == "pair_interval":
            lo, hi = map(F, values[_pair_key(i, j)])
        else:
            raise ValueError(f"unsupported base kind {kind}")
        lower[i][j], upper[i][j] = lo, hi
        lower[j][i], upper[j][i] = -hi, -lo
    nodes = []
    for node in artifact["nodes"]:
        entries = []
        for key, value in sorted(node["bounds"].items()):
            i, j = map(int, key.split(","))
            if artifact["bound_kind"] == "directional":
                lo, hi = map(F, value)
            else:
                b = F(value); lo, hi = -b, b
            entries.append((i, j, lo, hi))
        split = node["split"]
        if split is not None:
            split = dict(split, threshold=F(split["threshold"]))
        nodes.append({"entries": entries, "split": split})
    return {"lower": lower, "upper": upper, "nodes": nodes,
            "eta": F(artifact["eta"]), "directional": artifact["bound_kind"] == "directional"}


@dataclass(frozen=True)
class _Trace:
    accepted: bool
    leaf: int
    path: tuple[int, ...]
    entry_visits: int
    # Only the row for the fixed ideal winner is needed by the compiler.
    pair_abs: tuple[Fraction, ...]
    pair_lower: tuple[Fraction, ...]
    blockers: tuple[str, ...]


def _trace(decoded: dict[str, Any], x: Sequence[Fraction], scores: Sequence[Fraction]) -> _Trace:
    a = argmax_exact(scores)
    lo = list(decoded["lower"][a])
    hi = list(decoded["upper"][a])
    path = []
    visits = 0
    node_id = 0
    while True:
        node = decoded["nodes"][node_id]
        path.append(node_id)
        visits += len(node["entries"])
        for i, j, ell, u in node["entries"]:
            if i == a:
                lo[j] = max(lo[j], ell); hi[j] = min(hi[j], u)
            elif j == a:
                lo[i] = max(lo[i], -u); hi[i] = min(hi[i], -ell)
        split = node["split"]
        if split is None:
            break
        node_id = split["left"] if x[split["feature"]] <= split["threshold"] else split["right"]
    b = tuple(max(-ell, u, F(0)) for ell, u in zip(lo, hi))
    eta = decoded["eta"]
    blockers = []
    for j in range(len(scores)):
        if j == a:
            continue
        gap = scores[a] - scores[j]
        if decoded["directional"]:
            # A positive directional correction can make a gap test pass even
            # when the ideal winner is unstable under allowed execution noise.
            # For a guaranteed *runtime acceptance* forecast, also establish
            # that the decoded argmax remains a. This is conservative at eta=0.
            passed = gap > 2 * eta and gap + lo[j] > 4 * eta
        else:
            passed = gap > b[j] + 4 * eta
        if not passed:
            blockers.append(_pair_key(a, j))
    return _Trace(not blockers, node_id, tuple(path), visits, b, tuple(lo), tuple(sorted(blockers)))


def _all_traces(artifact: dict[str, Any], inputs: Sequence[Sequence[Fraction]],
                scores: Sequence[Sequence[Fraction]]) -> tuple[_Trace, ...]:
    decoded = _decode(artifact)
    return tuple(_trace(decoded, x, s) for x, s in zip(inputs, scores))


def forecast_acceptance(artifact: dict[str, Any], inputs: Iterable[Sequence[Any]],
                        scores: Iterable[Sequence[Any]]) -> dict[str, Any]:
    """A conservative exact-checker forecast, not measured CKKS acceptance.

    ``scores`` must be ideal polynomial scores with exact or validated values.
    The compiler supplies exact Fraction evaluations. Passing ordinary floats
    merely interprets those floats exactly; it does not validate the evaluation
    that produced them. Out-of-domain examples count in the denominator and are
    marked unsupported rather than silently discarded.

    For absolute bounds the criterion is ideal gap > B + 4 eta. Directional
    forecasts additionally require winner stability (gap > 2 eta).
    """
    validate_artifact(artifact)
    xrows = _canonical_inputs(inputs, artifact["n_features"])
    srows = tuple(tuple(F(v) for v in row) for row in scores)
    if len(srows) != len(xrows) or any(len(row) != artifact["n_classes"] for row in srows):
        raise ValueError("score matrix must have one K-coordinate row per input")
    lower = tuple(map(F, artifact["domain"]["lower"]))
    upper = tuple(map(F, artifact["domain"]["upper"]))
    decoded = _decode(artifact)
    mask, unsupported = [], 0
    for x, s in zip(xrows, srows):
        if not _inside(x, lower, upper):
            unsupported += 1; mask.append(False)
        else:
            mask.append(_trace(decoded, x, s).accepted)
    n = len(mask); count = sum(mask)
    return {"accepted_count": count, "n": n, "acceptance": count / n if n else None,
            "mask": mask, "unsupported_count": unsupported,
            "scope": "exact_checker_forecast_conditional_on_joint_execution_allowance"}


class _VerifierBudget:
    """Cumulative proof accounting with a cache and a separate lookahead pool."""

    def __init__(self, model: Model, profile: Profile, options: CompileOptions):
        self.model, self.profile, self.options = model, profile, options
        reserve = int(options.max_verify_calls * F(options.lookahead_fraction)) if options.lookahead else 0
        self.reserve = min(reserve, options.max_verify_calls - 1)  # always permit the root proof
        self.main_limit = options.max_verify_calls - self.reserve
        self.calls = self.main_calls = self.lookahead_calls = 0
        self.cache_hits = self.budget_skips = self.failures = 0
        self.seconds = 0.0
        self.cache: dict[tuple, Any] = {}
        self.events: list[dict[str, Any]] = []

    @staticmethod
    def key(lo: Sequence[Fraction], hi: Sequence[Fraction]) -> tuple:
        return tuple(lo), tuple(hi)

    def peek(self, lo: Sequence[Fraction], hi: Sequence[Fraction]):
        return self.cache.get(self.key(lo, hi))

    def get(self, lo: Sequence[Fraction], hi: Sequence[Fraction], phase: str = "main"):
        key = self.key(lo, hi)
        if key in self.cache:
            self.cache_hits += 1
            return self.cache[key]
        allowed = self.main_calls < self.main_limit if phase == "main" else self.lookahead_calls < self.reserve
        if not allowed or self.calls >= self.options.max_verify_calls:
            self.budget_skips += 1
            return None
        self.calls += 1
        if phase == "main": self.main_calls += 1
        else: self.lookahead_calls += 1
        started = time.perf_counter()
        event = {"call": self.calls, "phase": phase,
                 "lower": list(map(fs, lo)), "upper": list(map(fs, hi))}
        try:
            cert = verify_box(self.model, self.profile, lo, hi,
                              subdivisions=self.options.subdivisions)
            event["status"] = "VERIFIED_APPROXIMATION"
        except Exception as exc:
            # No estimated substitute is installed. Keeping a valid ancestor
            # remains safe. The diagnostic is private and the failure is visible.
            cert = None
            self.failures += 1
            event.update(status="VERIFICATION_FAILED", error_type=type(exc).__name__, error=str(exc))
        elapsed = time.perf_counter() - started
        self.seconds += elapsed
        event["seconds"] = elapsed
        self.events.append(event)
        self.cache[key] = cert
        return cert


@dataclass(frozen=True)
class _Leaf:
    node_id: int
    lower: tuple[Fraction, ...]
    upper: tuple[Fraction, ...]
    depth: int


def _leaves(artifact: dict[str, Any]) -> list[_Leaf]:
    lo = tuple(map(F, artifact["domain"]["lower"]))
    hi = tuple(map(F, artifact["domain"]["upper"]))
    result = []
    stack = [(0, lo, hi, 0)]
    while stack:
        node_id, lower, upper, depth = stack.pop()
        split = artifact["nodes"][node_id]["split"]
        if split is None:
            result.append(_Leaf(node_id, lower, upper, depth)); continue
        k, t = split["feature"], F(split["threshold"])
        left_hi = list(upper); left_hi[k] = t
        right_lo = list(lower); right_lo[k] = t
        stack.append((split["right"], tuple(right_lo), upper, depth + 1))
        stack.append((split["left"], lower, tuple(left_hi), depth + 1))
    return result


def _effective_pairs(artifact: dict[str, Any], leaf_id: int) -> dict[str, Fraction]:
    """Absolute pair bounds inherited at a node (no development input needed)."""
    if artifact["bound_kind"] != "absolute":
        raise ValueError("regional compilation currently uses absolute bounds")
    base = artifact["base"]
    if base["kind"] != "pair_abs":
        raise ValueError("regional compilation starts from direct global pair bounds")
    result = {key: F(v) for key, v in base["values"].items()}
    path = []
    node_id = leaf_id
    while node_id is not None:
        path.append(node_id); node_id = artifact["nodes"][node_id]["parent"]
    for node_id in reversed(path):
        for key, val in artifact["nodes"][node_id]["bounds"].items():
            result[key] = min(result[key], F(val))
    return result


def _child_box(leaf: _Leaf, feature: int, threshold: Fraction) -> tuple[_Leaf, _Leaf]:
    left_hi = list(leaf.upper); left_hi[feature] = threshold
    right_lo = list(leaf.lower); right_lo[feature] = threshold
    # Temporary IDs are replaced when the nodes are appended to an artifact.
    return (_Leaf(-1, leaf.lower, tuple(left_hi), leaf.depth + 1),
            _Leaf(-1, tuple(right_lo), leaf.upper, leaf.depth + 1))


def _snap(value: Fraction, lo: Fraction, hi: Fraction, bits: int) -> Fraction | None:
    scale = 1 << bits
    integer = (value * scale).numerator // (value * scale).denominator
    candidates = [Fraction(integer, scale), Fraction(integer + 1, scale)]
    candidates = [x for x in candidates if lo < x < hi]
    return min(candidates, key=lambda x: (abs(x - value), x)) if candidates else None


def _thresholds(leaf: _Leaf, feature: int, indices: Sequence[int], inputs: Sequence[Sequence[Fraction]],
                options: CompileOptions) -> list[Fraction]:
    lo, hi = leaf.lower[feature], leaf.upper[feature]
    if lo == hi: return []
    raw = [(lo + hi) / 2]
    values = sorted(inputs[n][feature] for n in indices)
    if values:
        for q in range(1, options.thresholds_per_feature):
            k = min(len(values) - 1, (q * len(values)) // options.thresholds_per_feature)
            raw.append((values[max(0, k - 1)] + values[k]) / 2)
    result = []
    for value in raw:
        t = _snap(value, lo, hi, options.threshold_bits)
        if t is not None and t not in result:
            result.append(t)
    return result[:options.thresholds_per_feature]


def _certificate_pairs(cert: Any, inherited: dict[str, Fraction], bits: int) -> dict[str, Fraction]:
    result = {}
    for key, parent in inherited.items():
        i, j = map(int, key.split(","))
        result[key] = min(parent, ceil_dyadic(cert.pair_abs[i][j], bits))
    return result


def _split_artifact(artifact: dict[str, Any], leaf: _Leaf, feature: int, threshold: Fraction,
                    left: dict[str, Fraction], right: dict[str, Fraction], dense: bool) -> dict[str, Any]:
    result = deepcopy(artifact)
    left_id = len(result["nodes"]); right_id = left_id + 1
    parent = result["nodes"][leaf.node_id]
    parent["split"] = {"feature": feature, "threshold": fs(threshold), "left": left_id, "right": right_id}
    if dense:
        # Each child contains complete effective bounds, so these old entries
        # are redundant. Sparse inheritance intentionally keeps them instead.
        parent["bounds"] = {}
    for node_id, bounds in ((left_id, left), (right_id, right)):
        result["nodes"].append({"id": node_id, "parent": leaf.node_id,
                                "split": None, "bounds": {k: fs(v) for k, v in sorted(bounds.items())}})
    return seal_artifact(result)


def _publish_artifact(artifact: dict[str, Any], leaf: _Leaf, bounds: dict[str, Fraction]) -> dict[str, Any]:
    result = deepcopy(artifact)
    node = result["nodes"][leaf.node_id]
    for key, value in bounds.items():
        if key in node["bounds"]: value = min(value, F(node["bounds"][key]))
        node["bounds"][key] = fs(value)
    return seal_artifact(result)


def _publication_choices(method: str, indices: Sequence[int], traces: Sequence[_Trace],
                         scores: Sequence[Sequence[Fraction]], new_bounds: dict[str, Fraction],
                         inherited: dict[str, Fraction], eta: Fraction) -> list[dict[str, Fraction]]:
    """Generate single entries or complete witness bundles, never sample bounds.

    Identical blocking sets keep all witnesses. A bundle is retained if it can
    rescue at least one witness; a harder example with the same set must not
    incorrectly veto it. The eventual objective is evaluated over *all* affected
    examples, not only its witnesses.
    """
    improved = {key: v for key, v in new_bounds.items() if v < inherited[key]}
    if not improved: return []
    witness_sets: dict[tuple[str, ...], list[int]] = {}
    for n in indices:
        blockers = traces[n].blockers
        if blockers:
            witness_sets.setdefault(blockers, []).append(n)
    if method == "sparse_single":
        active = sorted(set().union(*(set(s) for s in witness_sets))) if witness_sets else []
        return [{key: improved[key]} for key in active if key in improved]
    choices: dict[tuple[str, ...], dict[str, Fraction]] = {}
    for keys, witnesses in sorted(witness_sets.items()):
        if any(key not in improved for key in keys): continue
        rescued = False
        for n in witnesses:
            a = argmax_exact(scores[n])
            if all(scores[n][a] - scores[n][j] > improved[_pair_key(a, j)] + 4 * eta
                   for j in range(len(scores[n])) if j != a and _pair_key(a, j) in keys):
                rescued = True; break
        if rescued:
            choices[keys] = {key: improved[key] for key in keys}
    # The union is another explicit heuristic action, not an optimal set cover.
    if choices:
        union = tuple(sorted(set().union(*(set(keys) for keys in choices))))
        choices[union] = {key: improved[key] for key in union}
    return [choices[keys] for keys in sorted(choices)]


@dataclass
class _Action:
    artifact: dict[str, Any]
    description: dict[str, Any]
    size: int
    gain: Fraction
    accepted_gain: int
    traces: tuple[_Trace, ...]


class _Search:
    def __init__(self, model: Model, profile: Profile, inputs: tuple,
                 scores: tuple, options: CompileOptions, budget: _VerifierBudget):
        self.model, self.profile, self.inputs, self.scores = model, profile, inputs, scores
        self.options, self.budget = options, budget
        self.features = list(range(model.input_dim))
        random.Random(options.seed).shuffle(self.features)
        if options.max_features is not None: self.features = self.features[:options.max_features]
        self.generated = self.over_budget = self.scored = 0
        self.retry_work = F(options.retry_work)
        self.node_work = F(options.node_lookup_work)
        self.entry_work = F(options.entry_lookup_work)

    def _consider(self, artifact: dict[str, Any], description: dict[str, Any],
                  current: tuple[_Trace, ...], indices: Sequence[int]) -> _Action | None:
        self.generated += 1
        size = len(artifact_bytes(artifact))
        if size > self.options.max_bytes:
            self.over_budget += 1; return None
        self.scored += 1
        decoded = _decode(artifact)
        traces = list(current)
        gain = F(0); accepted_gain = 0
        for n in indices:
            old = current[n]
            new = _trace(decoded, self.inputs[n], self.scores[n])
            delta = int(new.accepted) - int(old.accepted)
            accepted_gain += delta
            gain += delta * self.retry_work
            gain -= (len(new.path) - len(old.path)) * self.node_work
            gain -= (new.entry_visits - old.entry_visits) * self.entry_work
            traces[n] = new
        # Dividing by n changes the numerical objective, not any ranking.
        if self.inputs: gain /= len(self.inputs)
        return _Action(artifact, description, size, gain, accepted_gain, tuple(traces))

    @staticmethod
    def _better(a: _Action | None, b: _Action | None, old_size: int) -> _Action | None:
        """Choose positive work gain per complete additional serialized byte."""
        if a is None or a.gain <= 0: return b
        if b is None: return a
        def rank(action: _Action):
            extra = action.size - old_size
            return (extra <= 0, action.gain / max(extra, 1), action.gain,
                    action.accepted_gain, -action.size)
        # Equal ranks retain the earlier deterministic enumeration choice.
        return a if rank(a) > rank(b) else b

    def _split_choices(self, artifact: dict[str, Any], leaf: _Leaf, feature: int, threshold: Fraction,
                       left_cert: Any, right_cert: Any, traces: tuple[_Trace, ...], indices: Sequence[int]):
        inherited = _effective_pairs(artifact, leaf.node_id)
        left = _certificate_pairs(left_cert, inherited, self.options.bound_bits)
        right = _certificate_pairs(right_cert, inherited, self.options.bound_bits)
        desc = {"kind": "split", "leaf": leaf.node_id, "feature": feature, "threshold": fs(threshold)}
        if self.options.method == "dense_greedy":
            result = _split_artifact(artifact, leaf, feature, threshold, left, right, dense=True)
            yield result, dict(desc, publication="dense_all_pairs")
            return
        li = [n for n in indices if self.inputs[n][feature] <= threshold]
        ri = [n for n in indices if self.inputs[n][feature] > threshold]
        lc = _publication_choices(self.options.method, li, traces, self.scores, left, inherited, self.profile.eta)
        rc = _publication_choices(self.options.method, ri, traces, self.scores, right, inherited, self.profile.eta)
        seen = set()
        for side, choices in (("left", lc), ("right", rc)):
            for choice in choices:
                lb, rb = (choice, {}) if side == "left" else ({}, choice)
                key = (tuple(lb), tuple(rb))
                if key in seen: continue
                seen.add(key)
                result = _split_artifact(artifact, leaf, feature, threshold, lb, rb, dense=False)
                yield result, dict(desc, publication=side, pairs=sorted(choice))
        if self.options.method == "sparse_bundle" and lc and rc:
            # Include the joint union on both children, so shared routing cost
            # cannot hide a useful action whose two sides are weak separately.
            lb = {key: value for choice in lc for key, value in choice.items()}
            rb = {key: value for choice in rc for key, value in choice.items()}
            key = (tuple(sorted(lb)), tuple(sorted(rb)))
            if key not in seen:
                result = _split_artifact(artifact, leaf, feature, threshold, lb, rb, dense=False)
                yield result, dict(desc, publication="joint_child_unions", left_pairs=sorted(lb), right_pairs=sorted(rb))

    def greedy(self, artifact: dict[str, Any], traces: tuple[_Trace, ...]) -> tuple[_Action | None, list]:
        best = None
        first_splits = []
        old_size = len(artifact_bytes(artifact))
        leaves = _leaves(artifact)
        cohorts = {leaf.node_id: [n for n, trace in enumerate(traces) if trace.leaf == leaf.node_id] for leaf in leaves}
        leaves.sort(key=lambda leaf: (-len(cohorts[leaf.node_id]), leaf.node_id))
        for leaf in leaves:
            indices = cohorts[leaf.node_id]
            if not indices: continue  # no positive development objective is possible here
            inherited = _effective_pairs(artifact, leaf.node_id)
            # A previously installed split can leave useful verified entries
            # unpublished. They can be added without another split or proof.
            cert = self.budget.peek(leaf.lower, leaf.upper)
            if self.options.method.startswith("sparse_") and cert is not None:
                new = _certificate_pairs(cert, inherited, self.options.bound_bits)
                for choice in _publication_choices(self.options.method, indices, traces, self.scores,
                                                   new, inherited, self.profile.eta):
                    candidate = _publish_artifact(artifact, leaf, choice)
                    desc = {"kind": "publish", "leaf": leaf.node_id, "pairs": sorted(choice)}
                    action = self._consider(candidate, desc, traces, indices)
                    best = self._better(action, best, old_size)
            if leaf.depth >= self.options.max_depth: continue
            for feature in self.features:
                for threshold in _thresholds(leaf, feature, indices, self.inputs, self.options):
                    lb, rb = _child_box(leaf, feature, threshold)
                    lc = self.budget.get(lb.lower, lb.upper)
                    rc = self.budget.get(rb.lower, rb.upper)
                    if lc is None or rc is None: continue
                    first_splits.append((leaf, feature, threshold, lc, rc, indices))
                    for candidate, desc in self._split_choices(artifact, leaf, feature, threshold, lc, rc, traces, indices):
                        best = self._better(self._consider(candidate, desc, traces, indices), best, old_size)
        return best, first_splits

    def look_ahead(self, artifact: dict[str, Any], traces: tuple[_Trace, ...], first_splits: list) -> _Action | None:
        best = None
        old_size = len(artifact_bytes(artifact))
        for leaf, feature, threshold, lc, rc, original_indices in first_splits:
            if leaf.depth + 2 > self.options.max_depth: continue
            inherited = _effective_pairs(artifact, leaf.node_id)
            dense = self.options.method == "dense_greedy"
            left = _certificate_pairs(lc, inherited, self.options.bound_bits) if dense else {}
            right = _certificate_pairs(rc, inherited, self.options.bound_bits) if dense else {}
            intermediate = _split_artifact(artifact, leaf, feature, threshold, left, right, dense=dense)
            if len(artifact_bytes(intermediate)) > self.options.max_bytes: continue
            mid_traces = _all_traces(intermediate, self.inputs, self.scores)
            split = intermediate["nodes"][leaf.node_id]["split"]
            children = {split["left"], split["right"]}
            for child in _leaves(intermediate):
                if child.node_id not in children: continue
                indices = [n for n in original_indices if mid_traces[n].leaf == child.node_id]
                if not indices: continue
                for feature2 in self.features:
                    for threshold2 in _thresholds(child, feature2, indices, self.inputs, self.options):
                        lb, rb = _child_box(child, feature2, threshold2)
                        lc2 = self.budget.get(lb.lower, lb.upper, "lookahead")
                        rc2 = self.budget.get(rb.lower, rb.upper, "lookahead")
                        if lc2 is None or rc2 is None: continue
                        for candidate, desc in self._split_choices(intermediate, child, feature2, threshold2,
                                                                   lc2, rc2, mid_traces, indices):
                            combined = {"kind": "lookahead_two_splits",
                                        "first": {"leaf": leaf.node_id, "feature": feature, "threshold": fs(threshold)},
                                        "second": desc}
                            # Charge the WHOLE action against the original
                            # artifact and every original-cohort request.
                            action = self._consider(candidate, combined, traces, original_indices)
                            best = self._better(action, best, old_size)
        return best

    def structural(self, artifact: dict[str, Any], traces: tuple[_Trace, ...]) -> _Action | None:
        leaves = [leaf for leaf in _leaves(artifact) if leaf.depth < self.options.max_depth]
        if self.options.method == "uniform":
            leaves.sort(key=lambda leaf: (leaf.depth, leaf.node_id))
        else:
            leaves.sort(key=lambda leaf: (-max(_effective_pairs(artifact, leaf.node_id).values(), default=F(0)),
                                          leaf.depth, leaf.node_id))
        root_lo, root_hi = tuple(self.model.lower), tuple(self.model.upper)
        for leaf in leaves:
            indices = [n for n, trace in enumerate(traces) if trace.leaf == leaf.node_id]
            if self.options.method == "uniform":
                # Breadth-first dyadic subdivision; rotate through the same
                # seeded feature pool used by the adaptive comparators.
                start = leaf.depth % len(self.features)
                features = self.features[start:] + self.features[:start]
            else:
                # Largest-bound-first region, longest normalized side within
                # that region, midpoint threshold. This is a transparent
                # ordinary refinement, independent of development acceptance.
                features = sorted(self.features, key=lambda k: (
                    -(leaf.upper[k] - leaf.lower[k]) / (root_hi[k] - root_lo[k])
                    if root_hi[k] != root_lo[k] else F(0), self.features.index(k)))
            for feature in features:
                thresholds = _thresholds(leaf, feature, indices, self.inputs, self.options)
                if not thresholds: continue
                threshold = thresholds[0]  # midpoint, not acceptance-selected quantile
                lb, rb = _child_box(leaf, feature, threshold)
                lc = self.budget.get(lb.lower, lb.upper)
                rc = self.budget.get(rb.lower, rb.upper)
                if lc is None or rc is None: continue
                inherited = _effective_pairs(artifact, leaf.node_id)
                left = _certificate_pairs(lc, inherited, self.options.bound_bits)
                right = _certificate_pairs(rc, inherited, self.options.bound_bits)
                candidate = _split_artifact(artifact, leaf, feature, threshold, left, right, dense=True)
                desc = {"kind": "split", "leaf": leaf.node_id, "feature": feature,
                        "threshold": fs(threshold), "publication": "dense_all_pairs",
                        "rule": "breadth_first_midpoint" if self.options.method == "uniform" else "largest_bound_longest_side_midpoint"}
                action = self._consider(candidate, desc, traces, indices)
                if action is not None: return action
                # Try another leaf if this full dense split does not fit. A
                # different dimension can change serialized numeral sizes, so
                # it is also a legitimate remaining candidate.
        return None


def compile_artifact(model: Model, profile: Profile, development_inputs: Iterable[Sequence[Any]],
                     options: CompileOptions | dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compile a public artifact and a separate, private construction log.

    The bound compiler does not create a cryptographic execution proof. Profile
    evidence and eta are copied as declared premises. The resulting acceptance
    forecasts concern the exact checker under that joint numerical event.

    A byte budget smaller than the sound global artifact raises ValueError.
    There is no fallback to an incomplete public table. A root proof failure is
    fatal; a child proof failure preserves the previously valid artifact.

    Global convenience methods return after one proof. For ``uniform`` and
    ``width``, zero-immediate-gain splits are allowed. The three greedy methods
    require positive development objective, optionally after bounded lookahead.
    """
    if options is None: options = CompileOptions()
    if isinstance(options, dict): options = CompileOptions(**options)
    if not isinstance(options, CompileOptions): raise TypeError("options must be CompileOptions or a dict")
    options.validate()
    if profile.model_id != model.model_id: raise ValueError("profile belongs to a different reference model")
    inputs = _canonical_inputs(development_inputs, model.input_dim)
    if any(not _inside(x, model.lower, model.upper) for x in inputs):
        raise ValueError("development inputs must be inside the declared model domain; do not silently filter them")
    started = time.perf_counter()
    scores = tuple(tuple(eval_polynomial(model, profile, x)) for x in inputs)
    budget = _VerifierBudget(model, profile, options)
    root_cert = budget.get(model.lower, model.upper)
    if root_cert is None:
        diagnostic = budget.events[-1] if budget.events else {"status": "NO_ROOT_PROOF"}
        raise RuntimeError(f"cannot publish an artifact without a verified root: {diagnostic}")
    kind = GLOBAL_METHODS.get(options.method, "pair_abs")
    artifact = make_global_artifact(model, profile, root_cert, kind=kind, bound_bits=options.bound_bits)
    artifact = seal_artifact(artifact)
    validate_artifact(artifact, expected_model_id=model.model_id, expected_profile_id=profile.profile_id)
    initial_size = len(artifact_bytes(artifact))
    if initial_size > options.max_bytes:
        raise ValueError(f"max_bytes={options.max_bytes} cannot fit the sound global artifact ({initial_size} bytes)")
    traces = _all_traces(artifact, inputs, scores)
    initial_accepted = sum(t.accepted for t in traces)
    search = _Search(model, profile, inputs, scores, options, budget)
    installed = []
    stop_reason = "global_only" if options.method in GLOBAL_METHODS else "no_profitable_action"
    if options.method not in GLOBAL_METHODS:
        if not inputs and options.method in GREEDY_METHODS:
            stop_reason = "empty_development_set"
        else:
            while True:
                if options.method in {"uniform", "width"}:
                    action = search.structural(artifact, traces)
                else:
                    action, first_splits = search.greedy(artifact, traces)
                    if action is None and options.lookahead:
                        action = search.look_ahead(artifact, traces, first_splits)
                if action is None:
                    if all(leaf.depth >= options.max_depth for leaf in _leaves(artifact)):
                        stop_reason = "max_depth_reached"
                    elif budget.budget_skips:
                        stop_reason = "no_admissible_action_with_remaining_verification_budget"
                    elif search.over_budget:
                        stop_reason = "no_admissible_action_with_remaining_byte_budget"
                    else:
                        stop_reason = "no_positive_action_found" if options.method in GREEDY_METHODS else "no_splittable_region"
                    break
                previous_size = len(artifact_bytes(artifact))
                artifact, traces = action.artifact, action.traces
                installed.append({"iteration": len(installed) + 1, **action.description,
                                  "bytes_before": previous_size, "bytes_after": action.size,
                                  "objective_gain": fs(action.gain), "accepted_gain": action.accepted_gain,
                                  "accepted_after": sum(t.accepted for t in traces),
                                  "verify_calls_so_far": budget.calls})
    # External validation is mandatory even though action scoring uses a faster
    # trusted traversal. Private verification logs never enter the public JSON.
    artifact = seal_artifact(artifact)
    validate_artifact(artifact, expected_model_id=model.model_id, expected_profile_id=profile.profile_id)
    final_size = len(artifact_bytes(artifact))
    if final_size > options.max_bytes: raise AssertionError("compiler violated exact public-byte budget")
    if budget.calls > options.max_verify_calls: raise AssertionError("compiler violated cumulative proof-call budget")
    accepted = sum(t.accepted for t in traces)
    log = {
        "schema": "selective-he/compiler-log-v1", "private_diagnostic": True,
        "model_id": model.model_id, "profile_id": profile.profile_id, "artifact_id": artifact["artifact_id"],
        "options": options.to_dict(), "feature_order": search.features,
        "objective": {"name": "forecast_retry_work_saved_minus_added_lookup_work",
                      "unit": "user_defined_common_work_unit; defaults_are_acceptance_equivalent",
                      "forecast": ("exact_ideal_gap_gt_2_eta_AND_gap_plus_L_gt_4_eta"
                                   if artifact["bound_kind"] == "directional"
                                   else "exact_ideal_gap_gt_B_plus_4_eta"),
                      "costs_are_measured_latency": False},
        "candidate_policy": {"threshold_grid_bits": options.threshold_bits,
                             "family": "midpoint_then_snapped_development_quantile_proposals",
                             "structural_methods_use": "midpoint_with_fixed_region_and_feature_priority",
                             "adaptive_methods_use": "all_proposals_permitted_by_the_call_budget",
                             "thresholds_per_feature": options.thresholds_per_feature},
        "development_count": len(inputs), "initial_forecast_accepted": initial_accepted,
        "final_forecast_accepted": accepted,
        "initial_forecast_acceptance": initial_accepted / len(inputs) if inputs else None,
        "final_forecast_acceptance": accepted / len(inputs) if inputs else None,
        "initial_bytes": initial_size, "final_bytes": final_size,
        "byte_accounting": "sealed_canonical_UTF8_JSON_without_trailing_newline",
        "nodes": len(artifact["nodes"]), "leaves": len(_leaves(artifact)),
        "stored_override_entries": sum(len(node["bounds"]) for node in artifact["nodes"]),
        "verify_calls": budget.calls, "main_verify_calls": budget.main_calls,
        "lookahead_verify_calls": budget.lookahead_calls,
        "main_call_limit": budget.main_limit, "reserved_lookahead_calls": budget.reserve,
        "verify_cache_hits": budget.cache_hits, "verify_budget_skips": budget.budget_skips,
        "verify_failures": budget.failures, "verifier_seconds": budget.seconds,
        "compiler_seconds": time.perf_counter() - started,
        "candidate_actions_generated": search.generated, "candidate_actions_scored": search.scored,
        "candidate_actions_over_byte_budget": search.over_budget,
        "verification_events": budget.events, "installed_actions": installed,
        "stop_reason": stop_reason,
        "limits": ["No new CKKS execution-error proof is produced.",
                   "Development forecasts are not held-out performance results.",
                   "Greedy and bounded-lookahead search have no optimality guarantee.",
                   "Proof-call budget is deterministic; elapsed proof time is measured, not capped.",
                   "Regional compiler uses symmetric pair bounds; directional comparison is global."],
    }
    return artifact, log
