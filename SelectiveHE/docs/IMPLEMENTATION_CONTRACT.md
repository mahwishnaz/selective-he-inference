# Implementation contract, version 1

This contract coordinates the research starter. It is not a claim that an end-to-end CKKS error bound has been established. The package lives directly under `selective_he/`; run commands from the repository root with `python -m selective_he`.

## Scope

One-hidden-ReLU-layer reference, identical affine maps in polynomial profiles, exact `fractions.Fraction` offline verifier and reference checker, public coordinate tree with inherited bounds, and an optional local OpenFHE C++ functional harness. NumPy is used for training, fitting, and plots, never as the proof arithmetic. A run with actual HE uses assumed or empirical execution allowances and reports conditional gate acceptance, never silently certified coverage.

## Core API (owned by the core implementer)

`selective_he/exact.py`:
- `F(value) -> Fraction`: integers, finite floats (their exact binary value), or rational strings. Reject bool, NaN, infinity.
- `fs(value) -> str`: canonical `numerator/denominator`.
- `canonical_bytes(obj) -> bytes`: UTF-8 JSON, sorted keys, compact separators, `allow_nan=False`.
- `fingerprint(obj) -> str`: SHA256 of canonical bytes.
- `save_json(path, obj)` and `load_json(path)`.
- `ceil_dyadic(value, bits=20)`, `floor_dyadic(value, bits=20)` return Fractions rounded outward.

`selective_he/model.py`:
- `Model(w1, b1, w2, b2, lower, upper, class_labels=None, preprocess_id="identity-v1", name="model")`; canonicalizes numbers to Fractions and validates shapes. `w1` shape hidden x input; `w2` classes x hidden; domain bounds length input.
- Properties `input_dim`, `hidden_dim`, `n_classes`, `model_id`.
- `model.to_dict()`, `Model.from_dict(obj)`; model ID is canonical and checked on load if supplied.
- `Profile(model_id, coefficients, eta, name="profile", execution_evidence="ASSUMED", execution_model_id="uninstantiated")`; coefficients shape hidden x (degree+1), ascending order; rows may have different degree. Nonnegative finite eta. Evidence is a recorded premise, not independently validated truth.
- Properties `profile_id`; `profile.to_dict()`, `Profile.from_dict(obj)`.
- `eval_reference(model, x) -> list[Fraction]` and `eval_polynomial(model, profile, x) -> list[Fraction]` use exact arithmetic and validate dimensions/profile identity.
- `argmax_exact(scores) -> int`: first index on tie.

`selective_he/verify.py`:
- `bernstein_range(coefficients, lower, upper, subdivisions=0) -> (Fraction, Fraction)`: exact rational enclosures, zero-width supported, subdivisions means binary subdivision depth.
- `verify_box(model, profile, lower=None, upper=None, subdivisions=1) -> BoxCertificate`.
- Certificate properties: `lower`, `upper`, `preactivation_lower`, `preactivation_upper`, `residual_lower`, `residual_upper`, `coordinate_abs`, `pair_lower`, `pair_upper`, `pair_abs`; all Fractions/tuples, pair arrays K x K; `to_dict()` JSON-safe and method/evidence annotated.
- Child box must be inside model domain. Proof is whole continuous box, a safe superset of any fixed input grid. Bound computation includes stored exact coefficients; actual HE encoding belongs to eta.

`selective_he/artifact.py`:
- `make_global_artifact(model, profile, certificate, kind="pair_abs", bound_bits=20) -> dict`.
- `seal_artifact(artifact) -> dict`: deep-copy, assign `artifact_id` hash excluding that field.
- `validate_artifact(artifact, expected_model_id=None, expected_profile_id=None) -> None`; reject invalid hash, incomplete pairs, invalid bounds/intervals, invalid topology, duplicate/unreachable/cyclic nodes, unsupported schema, domain/threshold/shape/identity issues.
- `artifact_bytes(artifact) -> bytes`: exact bytes of sealed compact public JSON; budget uses these bytes, without trailing newline.
- `lookup_bounds(artifact, x) -> dict` with `path`, `pair_abs`, `pair_lower`, `pair_upper`; return Fractions; unsupported input raises `ValueError`.
- `check_scores(artifact, x, scores, expected_profile_id=None) -> dict` with `accepted` bool, `candidate` int or null, `reason`, `blocking_pairs`, `path`. Correct gate for absolute or directional family; all competitors; exact finite-score interpretation; no unexplained tolerance. Distinguish unsupported input and invalid output. Malformed artifact is an error rather than a permissive result.

Public artifact shape (normative):

```json
{
  "schema": "selective-he/public-v1",
  "artifact_id": "computed by seal_artifact",
  "model_id": "model.model_id",
  "profile_id": "profile.profile_id",
  "preprocess_id": "model.preprocess_id",
  "n_features": 1,
  "n_classes": 2,
  "class_labels": ["0", "1"],
  "domain": {"lower": ["-1/1"], "upper": ["1/1"]},
  "eta": "1/65536",
  "execution_evidence": "ASSUMED",
  "execution_model_id": "uninstantiated",
  "approximation_evidence": "VERIFIED_APPROXIMATION",
  "bound_kind": "absolute",
  "base": {"kind": "pair_abs", "values": {"0,1": "1/1"}},
  "nodes": [{"id": 0, "parent": null, "split": null, "bounds": {}}]
}
```

Base kinds: `uniform` values `[q]` interpreted as 2q for every pair; `coordinate` values `[q_i]` interpreted as q_i+q_j; `pair_abs` unordered `"i,j"` with i<j and nonnegative upper bound; `pair_interval` unordered key mapping `[L_ij,U_ij]`. `bound_kind` is `directional` only for `pair_interval`, otherwise `absolute`. Root defaults are complete. Node `bounds` are sparse unordered pairs, containing upper bounds for absolute family or intervals for directional family. Absent entries inherit. Bounds combine by min (absolute) or interval intersection (directional). No input vectors, weights, or private proof logs belong in public artifact.

Nodes have sequential IDs equal to list indices; root is ID0. A split is `{"feature": integer, "threshold": rational string, "left": child_id, "right": child_id}`. Every child has matching parent. At runtime equality goes left; offline both children have closed boxes sharing the threshold. Threshold is strictly interior to the current box. Boxes are derived from the root and path, not redundantly stored in public nodes. All nodes reachable, no cycles/orphans. A failed/unknown verification retains valid inherited defaults.

## Compiler API (owned by compiler implementer)

`selective_he/compiler.py`:
- `CompileOptions` dataclass, with defaults and fields: `method`, `max_bytes`, `max_verify_calls`, `max_depth`, `bound_bits`, `subdivisions`, `max_features`, `thresholds_per_feature`, `lookahead`, `seed`. Methods include `uniform`, `width`, `dense_greedy`, `sparse_single`, `sparse_bundle`; optional bounded lookahead must be honestly marked if not implemented.
- `compile_artifact(model, profile, development_inputs, options) -> (artifact, private_log)`.
- Initial global pair bound; exact conservative development forecast g gaps > bound+4eta (exact rational checker). Same fixed profiles for all methods. Deterministic midpoints/quantiles on exact permitted thresholds. Count ALL verifier calls/time including discarded candidates; cache explicit; exact serialized byte budget. Unknown cannot install small bounds.
- Sparse actions use complete blocking-pair sets, deduplicated with witnesses retained; objective counts all affected development inputs. Dense/ordinary controls use same candidate family. Parent inheritance remains sound. No optimality/submodularity claim.
- Log method/options, every verification attempt or summary sufficient to audit calls, initial/final bytes, elapsed verifier/compiler times, nodes/entries, development forecast acceptance, stops, and private diagnostics. Do not put this log inside public artifact.
- `forecast_acceptance(artifact, inputs, scores)` helper returning count/ratio is useful but optional; report actual API if changed.

## Optional C++ OpenFHE harness (owned by HE implementer)

Use a pinned official release, preferably v1.5.1 for a known small baseline or v1.6.1 if successfully built; report exact commit and tested status. Local functional harness, not an isolated two-host service. Input features may be packed across the sample axis: one input ciphertext per feature, one output per class, no rotations required for this simple algebraic implementation. Report this packing, actual batch size, setup/encrypt/eval/decrypt times and serialized sizes if feasible. Never claim WAN or deployed protocol measurements.

Model text interchange:
1. Magic `SELECTIVE_HE_MLP_V1`.
2. Integers `d h K degree`.
3. W1 as h rows of d finite decimal numbers.
4. b1 as h numbers.
5. W2 as K rows of h numbers.
6. b2 as K numbers.
7. Polynomial coefficients as h rows of degree+1 numbers, ascending powers, padded with zeros.

Input text interchange: first line `n d`; then n rows of d finite decimals. Exporter uses round-trip-safe float formatting of stored values and records the conversion semantics. Harness CLI accepts explicit paths, scale/depth/security-related parameters, never disables security to get a success. Outputs JSON containing decoded scores n x K, timers, actual selected parameters and failure status. Exact CLI is to be coordinated once implemented.

## Root-owned integration

Root writes CLI, NumPy training/data/fitting, experiment orchestration, metrics/plots, configuration files, documentation/PDF, run evidence, and final packaging. Tests use standard-library unittest so the core route works without pytest. Subagents own only their named modules/tests and may add narrowly scoped helper files after messaging root. Preserve doc0/doc1 source; do not edit them.
