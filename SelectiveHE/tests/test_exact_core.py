"""Regression tests for exact arithmetic, enclosures, public format, and gates.

The grid checks below are implementation regression checks. They are not the
proof of continuous-box coverage: that proof uses the Bernstein convex-hull
property and signed interval arithmetic documented in ``verify.py``.
"""

from copy import deepcopy
from fractions import Fraction
from itertools import product
from pathlib import Path
import random
import tempfile
import unittest

from selective_he.exact import (
    F, fs, canonical_bytes, fingerprint, save_json, load_json,
    ceil_dyadic, floor_dyadic,
)
from selective_he.model import (
    Model, Profile, eval_reference, eval_polynomial, argmax_exact,
    polynomial_value,
)
from selective_he.verify import bernstein_range, verify_box
from selective_he.artifact import (
    make_global_artifact, seal_artifact, artifact_bytes,
    validate_artifact, lookup_bounds, check_scores,
)


def toy(eta="1/200"):
    """f=(2 ReLU(x)-1/5, ReLU(x)); p=(1+x)^2/4 on [-1,1]."""
    model = Model([[1]], [0], [[2], [1]], ["-1/5", 0], [-1], [1],
                  class_labels=["first", "second"], name="analytic-toy")
    profile = Profile(model.model_id, [["1/4", "1/2", "1/4"]], eta,
                      name="quadratic", execution_evidence="ASSUMED")
    return model, profile


def toy_artifact(kind="pair_abs", eta="1/200"):
    model, profile = toy(eta)
    certificate = verify_box(model, profile, subdivisions=0)
    return model, profile, make_global_artifact(model, profile, certificate, kind)


def tree_artifact(kind="pair_abs"):
    model, profile, artifact = toy_artifact(kind)
    # Both proof boxes include -1/2; runtime equality routes to the left child.
    artifact["nodes"] = [
        {"id": 0, "parent": None, "bounds": {},
         "split": {"feature": 0, "threshold": "-1/2", "left": 1, "right": 2}},
        {"id": 1, "parent": 0, "split": None,
         "bounds": {"0,1": ["-1/16", "0/1"] if kind == "pair_interval" else "1/16"}},
        {"id": 2, "parent": 0, "split": None, "bounds": {}},
    ]
    return model, profile, seal_artifact(artifact)


class ExactPrimitivesTests(unittest.TestCase):
    def test_float_means_exact_represented_binary_value(self):
        self.assertEqual(F(0.1), Fraction.from_float(0.1))
        self.assertNotEqual(F(0.1), F("1/10"))
        self.assertEqual(fs("2/4"), "1/2")
        self.assertEqual(fs(0), "0/1")
        self.assertEqual(fs("1e-3"), "1/1000")

    def test_nonfinite_and_non_numeric_values_are_rejected(self):
        for value in [True, False, float("nan"), float("inf"), -float("inf"),
                      "nan", "Infinity", "1/0", None, 1j, object()]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                F(value)
        with self.assertRaises(ValueError):
            canonical_bytes({"bad": float("nan")})

    def test_signed_dyadic_rounding_is_outward_and_exact(self):
        self.assertEqual(floor_dyadic("1/3", 2), F("1/4"))
        self.assertEqual(ceil_dyadic("1/3", 2), F("1/2"))
        self.assertEqual(floor_dyadic("-1/3", 2), F("-1/2"))
        self.assertEqual(ceil_dyadic("-1/3", 2), F("-1/4"))
        for bits in [0, 3, 20]:
            quantum = F(1) / (1 << bits)
            for value in [F("-100/7"), F("-1/3"), F(0), F("1/3"), F(2)]:
                lo, hi = floor_dyadic(value, bits), ceil_dyadic(value, bits)
                self.assertLessEqual(lo, value)
                self.assertLessEqual(value, hi)
                self.assertLessEqual(hi - lo, quantum)
                self.assertEqual((lo / quantum).denominator, 1)
                self.assertEqual((hi / quantum).denominator, 1)
        for bits in [-1, 1.5, True, 4097]:
            with self.assertRaises(ValueError):
                ceil_dyadic(0, bits)

    def test_canonical_json_and_hash_ignore_dictionary_order(self):
        a = {"z": ["한글", 1], "a": 2}
        b = {"a": 2, "z": ["한글", 1]}
        self.assertEqual(canonical_bytes(a), canonical_bytes(b))
        self.assertEqual(fingerprint(a), fingerprint(b))
        self.assertIn("한글".encode(), canonical_bytes(a))

    def test_json_loader_rejects_duplicate_keys_and_nonfinite_constants(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "record.json"
            for payload in ['{"a":1,"a":2}', '{"a":NaN}', '{"a":Infinity}', '{"a":1e999}']:
                path.write_text(payload, encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_json(path)
            save_json(path, {"a": "1/3"})
            self.assertEqual(load_json(path), {"a": "1/3"})
            self.assertEqual(path.read_bytes(), b'{"a":"1/3"}')


class ModelAndProfileTests(unittest.TestCase):
    def test_exact_reference_and_polynomial_evaluation(self):
        model, profile = toy()
        self.assertEqual(eval_reference(model, ["-4/5"]), [F("-1/5"), F(0)])
        self.assertEqual(eval_polynomial(model, profile, ["-4/5"]),
                         [F("-9/50"), F("1/100")])
        self.assertEqual(eval_reference(model, ["4/5"]), [F("7/5"), F("4/5")])
        self.assertEqual(argmax_exact([1, 1, 0]), 0)
        with self.assertRaises(ValueError):
            argmax_exact([])
        with self.assertRaises(ValueError):
            argmax_exact([1, float("nan")])

    def test_roundtrip_identity_and_tampering_detection(self):
        model, profile = toy()
        self.assertEqual(Model.from_dict(model.to_dict()), model)
        self.assertEqual(Profile.from_dict(profile.to_dict()), profile)
        changed_model = model.to_dict()
        changed_model["w1"][0][0] = "2/1"
        with self.assertRaises(ValueError):
            Model.from_dict(changed_model)
        changed_profile = profile.to_dict()
        changed_profile["eta"] = "1/100"
        with self.assertRaises(ValueError):
            Profile.from_dict(changed_profile)
        for changed in [dict(model.to_dict(), private_extra=True), {"schema": "unknown"}]:
            with self.assertRaises(ValueError):
                Model.from_dict(changed)

    def test_model_shapes_metadata_and_values_are_checked(self):
        defaults = dict(w1=[[1]], b1=[0], w2=[[1], [0]], b2=[0, 0], lower=[-1], upper=[1])
        cases = [
            {"w1": [[1, 2]]}, {"b1": []}, {"w2": [[1, 2], [0, 1]]},
            {"b2": [0]}, {"lower": [2]}, {"upper": []}, {"w1": [[float("nan")]]},
            {"class_labels": ["same", "same"]}, {"class_labels": "ab"},
            {"class_labels": 4}, {"class_labels": ["ok", ""]},
            {"preprocess_id": ""}, {"name": None},
        ]
        for update in cases:
            with self.subTest(update=update), self.assertRaises(ValueError):
                Model(**{**defaults, **update})

    def test_profiles_bind_all_coefficients_and_execution_premises(self):
        model, profile = toy()
        for coefficients, eta in [([], 0), ([[]], 0), ([[1]], -1), ([[1]], float("inf"))]:
            with self.assertRaises(ValueError):
                Profile(model.model_id, coefficients, eta)
        for changes in [{"eta": "1/100"}, {"execution_model_id": "different-layout"},
                        {"coefficients": [[0]]}, {"execution_evidence": "EMPIRICAL"}]:
            parameters = dict(model_id=model.model_id, coefficients=profile.coefficients,
                              eta=profile.eta, name=profile.name,
                              execution_evidence=profile.execution_evidence,
                              execution_model_id=profile.execution_model_id)
            self.assertNotEqual(Profile(**{**parameters, **changes}).profile_id, profile.profile_id)

    def test_mismatched_model_and_input_dimensions_are_rejected(self):
        model, profile = toy()
        other = Model([[1]], [0], [[2], [1]], ["-1/4", 0], [-1], [1])
        with self.assertRaises(ValueError):
            eval_polynomial(other, profile, [0])
        wrong_count = Profile(model.model_id, [[0], [0]], 0)
        with self.assertRaises(ValueError):
            eval_polynomial(model, wrong_count, [0])
        for value in [[], [0, 0], [float("nan")], "0"]:
            with self.assertRaises(ValueError):
                eval_reference(model, value)


class EnclosureTests(unittest.TestCase):
    def test_bernstein_conservative_then_tighter_after_subdivision(self):
        # t^2-t has exact extrema [-1/4,0], whereas one degree-2 hull is [-1/2,0].
        self.assertEqual(bernstein_range([0, -1, 1], 0, 1), (F("-1/2"), F(0)))
        self.assertEqual(bernstein_range([0, -1, 1], 0, 1, 1), (F("-1/4"), F(0)))
        self.assertEqual(bernstein_range([0, 0, 1], -2, -1), (F(1), F(4)))

    def test_zero_width_constant_and_linear_polynomials(self):
        self.assertEqual(bernstein_range([7], -2, 4, 4), (F(7), F(7)))
        self.assertEqual(bernstein_range([2, -3], -1, 2), (F(-4), F(5)))
        self.assertEqual(bernstein_range([1, 2, 3], "1/3", "1/3"), (F(2), F(2)))
        self.assertEqual(bernstein_range([7, 0, 0], -2, 4), (F(7), F(7)))
        for coefficients, lo, hi, depth in [([], 0, 1, 0), ([0], 2, 1, 0),
                                             ([0], 0, 1, -1), ([0], 0, 1, True),
                                             ([0], 0, 1, 13)]:
            with self.assertRaises(ValueError):
                bernstein_range(coefficients, lo, hi, depth)

    def test_random_polynomial_grid_regression(self):
        rng = random.Random(781)
        for _ in range(24):
            coefficients = [Fraction(rng.randint(-5, 5), 3) for _ in range(rng.randint(1, 6))]
            lo = Fraction(rng.randint(-6, 0), 4)
            hi = lo + Fraction(rng.randint(1, 8), 4)
            bound_lo, bound_hi = bernstein_range(coefficients, lo, hi, subdivisions=2)
            for t in range(17):
                value = polynomial_value(coefficients, lo + (hi - lo) * t / 16)
                self.assertLessEqual(bound_lo, value)
                self.assertLessEqual(value, bound_hi)

    def test_signed_relu_residual_and_pair_orientation(self):
        model, profile = toy()
        certificate = verify_box(model, profile, subdivisions=0)
        self.assertEqual(certificate.preactivation_lower, (F(-1),))
        self.assertEqual(certificate.preactivation_upper, (F(1),))
        self.assertEqual(certificate.residual_lower, (F("-1/4"),))
        self.assertEqual(certificate.residual_upper, (F(0),))
        self.assertEqual(certificate.coordinate_abs, (F("1/2"), F("1/4")))
        self.assertEqual((certificate.pair_lower[0][1], certificate.pair_upper[0][1]),
                         (F("-1/4"), F(0)))
        self.assertEqual((certificate.pair_lower[1][0], certificate.pair_upper[1][0]),
                         (F(0), F("1/4")))
        self.assertEqual(certificate.pair_abs[0][1], F("1/4"))
        local = verify_box(model, profile, [-1], ["-1/2"], subdivisions=0)
        self.assertEqual(local.residual_lower, (F("-1/16"),))
        self.assertEqual(local.pair_abs[0][1], F("1/16"))

    def test_zero_preactivation_and_constant_polynomial(self):
        model = Model([[0]], [0], [[2], [-3]], [0, 0], [-1], [1])
        profile = Profile(model.model_id, [["1/3"]], 0)
        certificate = verify_box(model, profile)
        self.assertEqual(certificate.residual_lower, (F("-1/3"),))
        self.assertEqual(certificate.residual_upper, (F("-1/3"),))
        self.assertEqual(certificate.coordinate_abs, (F("2/3"), F(1)))
        self.assertEqual(certificate.pair_lower[0][1], F("-5/3"))
        self.assertEqual(certificate.pair_upper[0][1], F("-5/3"))

    def test_affine_negative_weights_and_multi_unit_regression(self):
        model = Model([[2, -3], [-1, 2]], ["1/2", "-1/3"],
                      [[2, -1], [-3, 2], [1, 1]], [0, 1, -1], [-1, -2], [2, 1])
        profile = Profile(model.model_id, [["1/4", "1/2", "1/4"], [0, "2/3", 0, "1/9"]], 0)
        certificate = verify_box(model, profile)
        self.assertEqual(certificate.preactivation_lower[0], F("-9/2"))
        self.assertEqual(certificate.preactivation_upper[0], F("21/2"))
        for x in product([F(-1), F(0), F(2)], [F(-2), F(0), F(1)]):
            reference, polynomial = eval_reference(model, x), eval_polynomial(model, profile, x)
            residual = [f - g for f, g in zip(reference, polynomial)]
            for i in range(model.n_classes):
                self.assertLessEqual(abs(residual[i]), certificate.coordinate_abs[i])
                for j in range(model.n_classes):
                    pair = residual[i] - residual[j]
                    self.assertLessEqual(certificate.pair_lower[i][j], pair)
                    self.assertLessEqual(pair, certificate.pair_upper[i][j])

    def test_direct_pair_projection_preserves_shared_row_cancellation(self):
        model = Model([[1]], [0], [[2], [2]], [0, 1], [-1], [1])
        profile = Profile(model.model_id, [["1/4", "1/2", "1/4"]], 0)
        certificate = verify_box(model, profile)
        self.assertEqual(certificate.coordinate_abs, (F("1/2"), F("1/2")))
        self.assertEqual(certificate.pair_abs[0][1], 0)
        artifact = make_global_artifact(model, profile, certificate)
        self.assertTrue(check_scores(artifact, [0], eval_polynomial(model, profile, [0]))["accepted"])

    def test_box_support_and_certificate_provenance(self):
        model, profile = toy()
        for lo, hi in [([-2], [0]), ([0], [2]), ([1], [-1]), ([], []), ([0, 0], [1, 1])]:
            with self.assertRaises(ValueError):
                verify_box(model, profile, lo, hi)
        record = verify_box(model, profile, [0], [0]).to_dict()
        self.assertEqual(record["evidence"], "VERIFIED_APPROXIMATION")
        self.assertFalse(record["execution_error_included"])
        canonical_bytes(record)


class ArtifactTests(unittest.TestCase):
    def test_four_baseline_representations_have_correct_pair_semantics(self):
        expected = {"uniform": F(1), "coordinate": F("3/4"),
                    "pair_abs": F("1/4"), "pair_interval": F("1/4")}
        for kind, bound in expected.items():
            with self.subTest(kind=kind):
                model, profile, artifact = toy_artifact(kind)
                validate_artifact(artifact, model.model_id, profile.profile_id)
                result = lookup_bounds(artifact, [0])
                self.assertEqual(result["pair_abs"][0][1], bound)
                self.assertEqual(result["pair_lower"][0][1], -bound)
                self.assertEqual(result["pair_upper"][0][1], 0 if kind == "pair_interval" else bound)

    def test_outward_public_rounding_preserves_negative_intervals(self):
        model = Model([[0]], [0], [[1], [0]], [0, 0], [-1], [1])
        profile = Profile(model.model_id, [["1/3"]], 0)
        certificate = verify_box(model, profile)
        absolute = make_global_artifact(model, profile, certificate, bound_bits=2)
        directional = make_global_artifact(model, profile, certificate, "pair_interval", bound_bits=2)
        self.assertEqual(absolute["base"]["values"]["0,1"], "1/2")
        self.assertEqual(directional["base"]["values"]["0,1"], ["-1/2", "-1/4"])

    def test_inherited_defaults_and_threshold_equality_route(self):
        _, _, artifact = tree_artifact()
        validate_artifact(artifact)
        left = lookup_bounds(artifact, ["-1/2"])
        right = lookup_bounds(artifact, [0])
        self.assertEqual(left["path"], [0, 1])
        self.assertEqual(left["pair_abs"][0][1], F("1/16"))
        self.assertEqual(right["path"], [0, 2])
        self.assertEqual(right["pair_abs"][0][1], F("1/4"))
        looser = deepcopy(artifact)
        looser["nodes"][1]["bounds"]["0,1"] = "2/1"
        self.assertEqual(lookup_bounds(seal_artifact(looser), [-1])["pair_abs"][0][1], F("1/4"))

    def test_directional_intersection_and_reverse_orientation(self):
        _, _, artifact = tree_artifact("pair_interval")
        artifact["nodes"][1]["bounds"]["0,1"] = ["-1/8", "1/16"]
        result = lookup_bounds(seal_artifact(artifact), [-1])
        self.assertEqual((result["pair_lower"][0][1], result["pair_upper"][0][1]),
                         (F("-1/8"), F(0)))
        self.assertEqual((result["pair_lower"][1][0], result["pair_upper"][1][0]),
                         (F(0), F("1/8")))
        artifact["nodes"][1]["bounds"]["0,1"] = ["1/8", "1/4"]
        with self.assertRaises(ValueError):
            validate_artifact(seal_artifact(artifact))

    def test_bytes_match_saved_file_exactly_and_sealing_does_not_mutate(self):
        _, _, artifact = tree_artifact()
        original = deepcopy(artifact)
        payload = artifact_bytes(artifact)
        self.assertEqual(original, artifact)
        self.assertEqual(payload, canonical_bytes(artifact))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "public.json"
            save_json(path, artifact)
            self.assertEqual(path.stat().st_size, len(payload))
            self.assertEqual(path.read_bytes(), payload)
            validate_artifact(load_json(path))

    def test_invalid_hash_schema_identity_and_metadata_are_rejected(self):
        model, profile, artifact = toy_artifact()
        changed = deepcopy(artifact)
        changed["eta"] = "0/1"
        with self.assertRaises(ValueError):
            validate_artifact(changed)
        with self.assertRaises(ValueError):
            validate_artifact(artifact, expected_model_id="0" * 64)
        with self.assertRaises(ValueError):
            validate_artifact(artifact, expected_profile_id="0" * 64)
        cases = [
            {"schema": "unknown"}, {"artifact_id": "not-a-hash"},
            {"model_id": "x"}, {"profile_id": "x"}, {"eta": "-1/1"},
            {"eta": "0.01"}, {"eta": 0.01}, {"eta": "NaN"},
            {"n_features": True}, {"n_classes": 1}, {"preprocess_id": ""},
            {"execution_model_id": ""}, {"execution_evidence": None},
            {"approximation_evidence": "EMPIRICAL"}, {"class_labels": ["a", "a"]},
            {"bound_kind": "directional"}, {"private_inputs": [[0]]},
            {"domain": {"lower": ["1/1"], "upper": ["0/1"]}},
        ]
        for update in cases:
            with self.subTest(update=update), self.assertRaises(ValueError):
                candidate = {**deepcopy(artifact), **update}
                # Preserve intentionally malformed hash; reseal other structural faults.
                validate_artifact(candidate if "artifact_id" in update else seal_artifact(candidate))

    def test_incomplete_pairs_negative_bounds_and_unknown_pairs_are_rejected(self):
        _, _, artifact = toy_artifact()
        for values in [{}, {"0,1": "-1/1"}, {"1,0": "1/1"},
                       {"0,1": "1/1", "0,0": "0/1"}, {"00,1": "1/1"},
                       {"0,1": "2/2"}, {"0,1": ["0/1", "1/1"]}]:
            candidate = deepcopy(artifact)
            candidate["base"]["values"] = values
            with self.subTest(values=values), self.assertRaises(ValueError):
                validate_artifact(seal_artifact(candidate))
        candidate = deepcopy(artifact)
        candidate["nodes"][0]["bounds"] = {"0,2": "0/1"}
        with self.assertRaises(ValueError):
            validate_artifact(seal_artifact(candidate))

    def test_invalid_tree_topology_and_thresholds_are_rejected(self):
        _, _, artifact = tree_artifact()
        changes = [
            lambda a: a["nodes"][0].update(parent=1),
            lambda a: a["nodes"][1].update(id=2),
            lambda a: a["nodes"][2].update(parent=1),
            lambda a: a["nodes"][0]["split"].update(left=2),
            lambda a: a["nodes"][0]["split"].update(left=0),
            lambda a: a["nodes"][0]["split"].update(right=10),
            lambda a: a["nodes"][0]["split"].update(feature=1),
            lambda a: a["nodes"][0]["split"].update(feature=True),
            lambda a: a["nodes"][0]["split"].update(threshold="-1/1"),
            lambda a: a["nodes"][0]["split"].update(threshold="2/1"),
            lambda a: a["nodes"][0]["split"].update(threshold="-2/4"),
            lambda a: a["nodes"].append({"id": 3, "parent": 0, "split": None, "bounds": {}}),
            lambda a: a["nodes"][1].update(split={"feature": 0, "threshold": "-3/4", "left": 1, "right": 2}),
            lambda a: a["nodes"][1].update(bounds={"1,0": "1/1"}),
        ]
        for index, change in enumerate(changes):
            candidate = deepcopy(artifact)
            change(candidate)
            with self.subTest(case=index), self.assertRaises(ValueError):
                validate_artifact(seal_artifact(candidate))

    def test_nested_threshold_is_checked_against_derived_box(self):
        _, _, artifact = tree_artifact()
        artifact["nodes"][1]["split"] = {"feature": 0, "threshold": "0/1", "left": 3, "right": 4}
        artifact["nodes"].extend([
            {"id": 3, "parent": 1, "split": None, "bounds": {}},
            {"id": 4, "parent": 1, "split": None, "bounds": {}},
        ])
        # Zero lies in the root box but outside the left child's [-1,-1/2] box.
        with self.assertRaises(ValueError):
            validate_artifact(seal_artifact(artifact))


class GateTests(unittest.TestCase):
    def test_all_competitor_counterexample_is_an_actual_network(self):
        # The returned runner-up is class 1, while class 2 is the true winner.
        model = Model([[1]], [0], [[0], [0], ["11/5"]], [3, 2, 1], [1], [1])
        profile = Profile(model.model_id, [[0]], 0)
        scores = eval_polynomial(model, profile, [1])
        reference = eval_reference(model, [1])
        artifact = make_global_artifact(model, profile, verify_box(model, profile))
        bounds = lookup_bounds(artifact, [1])
        self.assertEqual(scores, [F(3), F(2), F(1)])
        self.assertEqual(argmax_exact(reference), 2)
        self.assertGreater(scores[0] - scores[1], bounds["pair_abs"][0][1])
        result = check_scores(artifact, [1], scores)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["candidate"], 0)
        self.assertEqual(result["blocking_pairs"], [[0, 2]])
        self.assertEqual(result["checked_competitors"], 2)

    def test_exact_strict_boundary_and_returned_tie(self):
        _, _, artifact = toy_artifact(eta="1/8")
        # B=1/4 and 2 eta=1/4; equality at gap 1/2 must not pass.
        self.assertFalse(check_scores(artifact, [0], ["1/2", 0])["accepted"])
        self.assertTrue(check_scores(artifact, [0], [F("1/2") + F("1/10") ** 80, 0])["accepted"])
        self.assertFalse(check_scores(artifact, [0], [1, 1])["accepted"])
        result = check_scores(artifact, [0], [1, 1])
        self.assertEqual(result["candidate"], 0)
        self.assertEqual(result["reason"], "GAP_INCONCLUSIVE")

    def test_directional_bound_uses_correct_candidate_orientation(self):
        model, profile, absolute = toy_artifact()
        _, _, directional = toy_artifact("pair_interval")
        x = ["-3/10"]
        scores = eval_polynomial(model, profile, x)
        self.assertEqual(argmax_exact(scores), 1)
        self.assertFalse(check_scores(absolute, x, scores)["accepted"])
        self.assertTrue(check_scores(directional, x, scores)["accepted"])
        self.assertEqual(argmax_exact(eval_reference(model, x)), 1)

    def test_directional_proof_can_resolve_a_returned_tie(self):
        model = Model([[1]], [0], [[1], [0]], [0, 0], [1], [1])
        profile = Profile(model.model_id, [[0]], 0)
        certificate = verify_box(model, profile)
        absolute = make_global_artifact(model, profile, certificate)
        directional = make_global_artifact(model, profile, certificate, "pair_interval")
        scores = eval_polynomial(model, profile, [1])
        self.assertEqual(scores, [F(0), F(0)])
        self.assertFalse(check_scores(absolute, [1], scores)["accepted"])
        self.assertTrue(check_scores(directional, [1], scores)["accepted"])
        self.assertEqual(eval_reference(model, [1]), [F(1), F(0)])

    def test_unsupported_inputs_and_invalid_outputs_are_distinct(self):
        _, profile, artifact = toy_artifact()
        for point in [[2], [], [0, 0], [float("nan")], None]:
            with self.subTest(point=point):
                result = check_scores(artifact, point, [1, 0])
                self.assertFalse(result["accepted"])
                self.assertEqual(result["reason"], "UNSUPPORTED_INPUT")
        for scores in [[float("nan"), 0], [float("inf"), 0], [True, 0], [], [1], [1, 0, 0], None]:
            with self.subTest(scores=scores):
                result = check_scores(artifact, [0], scores)
                self.assertFalse(result["accepted"])
                self.assertEqual(result["reason"], "INVALID_OUTPUT")
                self.assertEqual(result["path"], [0])
        with self.assertRaises(ValueError):
            check_scores(artifact, [0], [1, 0], expected_profile_id="0" * 64)
        malformed = deepcopy(artifact)
        malformed["base"]["values"] = {}
        with self.assertRaises(ValueError):
            check_scores(seal_artifact(malformed), [0], [1, 0])

    def test_every_accepted_bounded_noise_grid_example_agrees(self):
        # Exhaustive on this finite regression grid, not a replacement for the theorem.
        accepted = 0
        for kind in ["uniform", "coordinate", "pair_abs", "pair_interval"]:
            model, profile, artifact = toy_artifact(kind)
            for n in range(-20, 21):
                x = [Fraction(n, 20)]
                reference = eval_reference(model, x)
                polynomial = eval_polynomial(model, profile, x)
                for noise in product([-profile.eta, F(0), profile.eta], repeat=2):
                    returned = [g + error for g, error in zip(polynomial, noise)]
                    result = check_scores(artifact, x, returned)
                    if result["accepted"]:
                        accepted += 1
                        self.assertEqual(result["candidate"], argmax_exact(reference))
                        other = 1 - result["candidate"]
                        self.assertGreater(reference[result["candidate"]], reference[other])
        self.assertGreater(accepted, 0)


if __name__ == "__main__":
    unittest.main()
