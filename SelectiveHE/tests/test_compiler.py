"""Compiler regressions: proof provenance, budgets, bundles, and forecasts.

These tests exercise the actual exact verifier. Pointwise checks below detect
implementation errors; they do not establish continuous-domain certificates.
Only the whole-box verifier supplies those certificates. The deliberately crude
analytic profiles make compiler decisions inspectable, not empirically useful.
"""

from fractions import Fraction as Q
from itertools import product
import unittest
from unittest.mock import patch

from selective_he.exact import F, ceil_dyadic
from selective_he.model import Model, Profile, eval_polynomial, eval_reference, argmax_exact
from selective_he.verify import verify_box
from selective_he.artifact import (
    artifact_bytes, check_scores, lookup_bounds, validate_artifact,
)
from selective_he.compiler import (
    CompileOptions, GLOBAL_METHODS, TREE_METHODS, compile_artifact,
    forecast_acceptance, _Leaf, _Trace, _publication_choices, _thresholds,
)


def quadratic_fixture():
    """A first midpoint has no gain; a second split can tighten its child."""
    model = Model([[1]], [0], [[2], [1]], ["-1/4", 0], [-1], [1],
                  name="compiler-quadratic")
    profile = Profile(model.model_id, [["1/4", "1/2", "1/4"]], "1/1024",
                      name="quadratic", execution_evidence="ASSUMED")
    inputs = [[Q(j, 32)] for j in range(-32, 33)]
    return model, profile, inputs


def bundle_fixture():
    """An actual shared-map model with the Appendix-A blocker pattern.

    On [0,1], reference logits are (2, 8/5+3x/5, 3/2+7x/10).
    Replacing ReLU(x) by the deliberately bad polynomial p(x)=0 gives
    ideal logits (2,8/5,3/2). The proof therefore concerns a real instance
    of the implemented model class, without substituting fake bounds.
    """
    model = Model([[1]], [0], [[0], ["3/5"], ["7/10"]],
                  [2, "8/5", "3/2"], [0], [1], name="bundle-witness")
    profile = Profile(model.model_id, [[0]], "1/100",
                      name="deliberately-crude-constant", execution_evidence="ASSUMED")
    return model, profile, [[0], [Q(1, 4)], [Q(1, 2)], [Q(3, 4)], [1]]


class CompilerApiTests(unittest.TestCase):
    def test_all_public_methods_run_and_return_a_separate_private_log(self):
        model, profile, inputs = bundle_fixture()
        for method in sorted(TREE_METHODS | set(GLOBAL_METHODS)):
            with self.subTest(method=method):
                artifact, log = compile_artifact(model, profile, inputs, {
                    "method": method, "max_verify_calls": 11, "max_depth": 2,
                })
                validate_artifact(artifact, model.model_id, profile.profile_id)
                self.assertEqual(log["artifact_id"], artifact["artifact_id"])
                self.assertTrue(log["private_diagnostic"])
                self.assertNotIn("verification_events", artifact)
                self.assertNotIn("development_inputs", artifact)
                self.assertNotIn("w1", artifact)
                self.assertEqual(artifact["execution_evidence"], "ASSUMED")
                self.assertLessEqual(log["verify_calls"], 11)
                self.assertEqual(log["final_bytes"], len(artifact_bytes(artifact)))
                if method in GLOBAL_METHODS:
                    self.assertEqual(log["verify_calls"], 1)
                    self.assertEqual(len(artifact["nodes"]), 1)
                    self.assertEqual(artifact["base"]["kind"], GLOBAL_METHODS[method])

    def test_artifact_determinism_and_logged_candidate_family(self):
        model, profile, inputs = quadratic_fixture()
        options = CompileOptions(method="sparse_bundle", max_verify_calls=31,
                                 max_depth=3, thresholds_per_feature=3, seed=19)
        first, a = compile_artifact(model, profile, inputs, options)
        second, b = compile_artifact(model, profile, inputs, options)
        self.assertEqual(artifact_bytes(first), artifact_bytes(second))
        self.assertEqual(a["installed_actions"], b["installed_actions"])
        self.assertEqual(a["verify_calls"], b["verify_calls"])
        self.assertEqual(a["candidate_policy"]["threshold_grid_bits"], 24)
        self.assertEqual(a["feature_order"], b["feature_order"])

    def test_input_validation_and_no_silent_domain_filtering(self):
        model, profile, _ = bundle_fixture()
        for inputs in ([[2]], [[0, 1]], [[float("nan")]], [[True]]):
            with self.subTest(inputs=inputs), self.assertRaises(ValueError):
                compile_artifact(model, profile, inputs)
        other = Model([[1]], [0], [[0], [1], [2]], [2, 1, 0], [0], [1])
        with self.assertRaises(ValueError):
            compile_artifact(other, profile, [[0]])

    def test_invalid_options_are_rejected_before_verification(self):
        model, profile, inputs = bundle_fixture()
        cases = [
            {"method": "fictional"}, {"max_bytes": 0}, {"max_verify_calls": True},
            {"max_depth": -1}, {"bound_bits": 4097}, {"threshold_bits": -1},
            {"subdivisions": 13}, {"max_features": 0}, {"thresholds_per_feature": 0},
            {"lookahead": 2}, {"lookahead_fraction": "0/1"},
            {"retry_work": 0}, {"node_lookup_work": "-1/1"},
            {"entry_lookup_work": "-1/1"}, {"seed": False},
            {"method": "uniform", "lookahead": True},
        ]
        for settings in cases:
            with self.subTest(settings=settings), patch("selective_he.compiler.verify_box") as verifier:
                with self.assertRaises(ValueError):
                    compile_artifact(model, profile, inputs, settings)
                verifier.assert_not_called()

    def test_empty_development_set_does_not_invent_acceptance(self):
        model, profile, _ = bundle_fixture()
        artifact, log = compile_artifact(model, profile, [], CompileOptions(method="sparse_bundle"))
        self.assertEqual(len(artifact["nodes"]), 1)
        self.assertEqual(log["stop_reason"], "empty_development_set")
        self.assertIsNone(log["final_forecast_acceptance"])
        self.assertEqual(forecast_acceptance(artifact, [], [])["n"], 0)

    def test_threshold_grid_does_not_depend_on_bound_rounding(self):
        leaf = _Leaf(0, (F(0),), (F(1),), 0)
        xs = [(F("1/10"),), (F("3/10"),), (F("7/10"),), (F("9/10"),)]
        a = CompileOptions(bound_bits=3, threshold_bits=8, thresholds_per_feature=4)
        b = CompileOptions(bound_bits=20, threshold_bits=8, thresholds_per_feature=4)
        values_a = _thresholds(leaf, 0, list(range(4)), xs, a)
        values_b = _thresholds(leaf, 0, list(range(4)), xs, b)
        self.assertEqual(values_a, values_b)
        self.assertEqual(values_a[0], F("1/2"))
        self.assertEqual(len(values_a), len(set(values_a)))
        for t in values_a:
            self.assertTrue(0 < t < 1)
            self.assertEqual((t * 256).denominator, 1)


class BudgetAndFailureTests(unittest.TestCase):
    def test_actual_canonical_bytes_are_the_admission_constraint(self):
        model, profile, inputs = bundle_fixture()
        root, root_log = compile_artifact(model, profile, inputs, {"method": "global_pair_abs"})
        minimum = len(artifact_bytes(root))
        with self.assertRaisesRegex(ValueError, "cannot fit the sound global artifact"):
            compile_artifact(model, profile, inputs, {"max_bytes": minimum - 1})
        limited, log = compile_artifact(model, profile, inputs, {
            "method": "sparse_bundle", "max_bytes": minimum, "max_verify_calls": 9,
        })
        self.assertEqual(artifact_bytes(limited), artifact_bytes(root))
        self.assertEqual(log["initial_bytes"], minimum)
        self.assertEqual(log["final_bytes"], minimum)
        self.assertGreater(log["candidate_actions_over_byte_budget"], 0)
        self.assertEqual(root_log["verify_calls"], 1)

    def test_equal_byte_and_proof_budgets_include_dense_overhead(self):
        model, profile, inputs = bundle_fixture()
        sparse, _ = compile_artifact(model, profile, inputs, {
            "method": "sparse_bundle", "max_depth": 1, "max_verify_calls": 3,
        })
        budget = len(artifact_bytes(sparse))
        accepted = {}
        for method in ("sparse_bundle", "sparse_single", "dense_greedy", "uniform", "width"):
            artifact, log = compile_artifact(model, profile, inputs, {
                "method": method, "max_bytes": budget, "max_depth": 1,
                "max_verify_calls": 3,
            })
            self.assertLessEqual(len(artifact_bytes(artifact)), budget)
            self.assertEqual(log["verify_calls"], 3)
            accepted[method] = log["final_forecast_accepted"]
        self.assertEqual(accepted["sparse_bundle"], 3)
        self.assertEqual(accepted["dense_greedy"], 0)
        self.assertEqual(accepted["sparse_single"], 0)
        # This tiny analytic example checks byte admission, not superiority on
        # trained models. With sufficient bytes, the dense comparator also wins.
        _, dense_log = compile_artifact(model, profile, inputs, {
            "method": "dense_greedy", "max_depth": 1, "max_verify_calls": 3,
        })
        self.assertEqual(dense_log["final_forecast_accepted"], 3)

    def test_discarded_candidates_and_all_verifier_seconds_are_counted(self):
        model, profile, inputs = quadratic_fixture()
        artifact, log = compile_artifact(model, profile, inputs, {
            "method": "sparse_bundle", "max_depth": 3, "max_verify_calls": 7,
        })
        self.assertEqual(len(artifact["nodes"]), 1)  # first midpoint has no gain
        self.assertEqual(log["verify_calls"], 3)     # root and both discarded children
        self.assertEqual(len(log["verification_events"]), 3)
        self.assertEqual(log["verifier_seconds"], sum(e["seconds"] for e in log["verification_events"]))
        self.assertTrue(all(e["status"] == "VERIFIED_APPROXIMATION" for e in log["verification_events"]))
        self.assertGreaterEqual(log["compiler_seconds"], log["verifier_seconds"])

    def test_hard_call_budget_even_when_candidate_is_only_partly_verified(self):
        model, profile, inputs = bundle_fixture()
        for calls in (1, 2, 3, 4, 7):
            with self.subTest(calls=calls), patch("selective_he.compiler.verify_box", wraps=verify_box) as verifier:
                artifact, log = compile_artifact(model, profile, inputs, {
                    "method": "uniform", "max_verify_calls": calls, "max_depth": 4,
                })
                self.assertEqual(verifier.call_count, log["verify_calls"])
                self.assertLessEqual(log["verify_calls"], calls)
                self.assertEqual(len(log["verification_events"]), log["verify_calls"])
                validate_artifact(artifact)
                if calls < 3:
                    self.assertEqual(len(artifact["nodes"]), 1)

    def test_child_proof_failure_retains_verified_ancestor(self):
        model, profile, inputs = bundle_fixture()
        def fail_children(m, p, lower, upper, subdivisions):
            if tuple(lower) != tuple(m.lower) or tuple(upper) != tuple(m.upper):
                raise ArithmeticError("injected unsupported child")
            return verify_box(m, p, lower, upper, subdivisions)
        with patch("selective_he.compiler.verify_box", side_effect=fail_children):
            artifact, log = compile_artifact(model, profile, inputs, {
                "method": "sparse_bundle", "max_verify_calls": 9,
            })
        self.assertEqual(len(artifact["nodes"]), 1)
        self.assertEqual(log["verify_failures"], 2)
        self.assertEqual(log["verify_calls"], 3)
        self.assertEqual(log["final_forecast_accepted"], 0)
        validate_artifact(artifact)

    def test_root_failure_never_falls_back_to_sample_maxima(self):
        model, profile, inputs = bundle_fixture()
        with patch("selective_he.compiler.verify_box", side_effect=ArithmeticError("no proof")):
            with self.assertRaisesRegex(RuntimeError, "without a verified root"):
                compile_artifact(model, profile, inputs)


class PublicationAndSoundnessTests(unittest.TestCase):
    def test_complete_blocker_bundle_has_gain_when_each_single_entry_has_none(self):
        model, profile, inputs = bundle_fixture()
        results = {}
        for method in ("sparse_single", "sparse_bundle", "dense_greedy"):
            results[method] = compile_artifact(model, profile, inputs, {
                "method": method, "max_depth": 1, "max_verify_calls": 3,
            })
        single, single_log = results["sparse_single"]
        bundle, bundle_log = results["sparse_bundle"]
        dense, dense_log = results["dense_greedy"]
        self.assertEqual(single_log["final_forecast_accepted"], 0)
        self.assertEqual(len(single["nodes"]), 1)
        self.assertEqual(bundle_log["final_forecast_accepted"], 3)
        self.assertEqual(dense_log["final_forecast_accepted"], 3)
        self.assertEqual(set(bundle["nodes"][1]["bounds"]), {"0,1", "0,2"})
        self.assertEqual(bundle["nodes"][2]["bounds"], {})
        self.assertEqual(set(dense["nodes"][1]["bounds"]), {"0,1", "0,2", "1,2"})
        self.assertLess(len(artifact_bytes(bundle)), len(artifact_bytes(dense)))
        # At an equal split location the dense comparator has at least all the
        # sparse information; sparse only saves publication bytes here.
        for x in inputs:
            sparse_bounds, dense_bounds = lookup_bounds(bundle, x), lookup_bounds(dense, x)
            for i, j in product(range(3), repeat=2):
                self.assertLessEqual(dense_bounds["pair_abs"][i][j], sparse_bounds["pair_abs"][i][j])

    def test_duplicate_blocker_sets_retain_all_witnesses(self):
        # Selection-only fixture. The end-to-end preceding test establishes
        # the same pattern using actual whole-region verification.
        old = {"0,1": F("3/5"), "0,2": F("7/10"), "1,2": F("1/10")}
        new = {"0,1": F("3/10"), "0,2": F("7/20"), "1,2": F("1/20")}
        trace = _Trace(False, 0, (0,), 0, (F(0), F("3/5"), F("7/10")),
                       (F(0), F("-3/5"), F("-7/10")), ("0,1", "0,2"))
        # First witness is too hard; the second is rescued by both entries.
        scores = [(F(2), F("9/5"), F("7/4")), (F(2), F("8/5"), F("3/2"))]
        choices = _publication_choices("sparse_bundle", [0, 1], [trace, trace],
                                       scores, new, old, F("1/100"))
        self.assertEqual(len(choices), 1)
        self.assertEqual(set(choices[0]), {"0,1", "0,2"})
        singles = _publication_choices("sparse_single", [0, 1], [trace, trace],
                                       scores, new, old, F("1/100"))
        self.assertEqual([set(c) for c in singles], [{"0,1"}, {"0,2"}])

    def test_dense_internal_tables_are_removed_and_leaves_remain_complete(self):
        model, profile, inputs = bundle_fixture()
        artifact, log = compile_artifact(model, profile, inputs, {
            "method": "uniform", "max_verify_calls": 15, "max_depth": 3,
        })
        self.assertEqual(log["nodes"], 15)
        for node in artifact["nodes"]:
            if node["split"] is not None:
                self.assertEqual(node["bounds"], {})
            else:
                self.assertEqual(set(node["bounds"]), {"0,1", "0,2", "1,2"})

    def test_published_bounds_enclose_exact_pair_errors_and_never_loosen_defaults(self):
        model, profile, inputs = bundle_fixture()
        root, _ = compile_artifact(model, profile, inputs, {"method": "global_pair_abs"})
        for method in ("uniform", "width", "dense_greedy", "sparse_bundle"):
            artifact, log = compile_artifact(model, profile, inputs, {
                "method": method, "max_depth": 3, "max_verify_calls": 31,
            })
            for step in range(65):
                x = [Q(step, 64)]
                bound, global_bound = lookup_bounds(artifact, x), lookup_bounds(root, x)
                ref, ideal = eval_reference(model, x), eval_polynomial(model, profile, x)
                for i, j in product(range(3), repeat=2):
                    gap_error = (ref[i] - ref[j]) - (ideal[i] - ideal[j])
                    self.assertLessEqual(abs(gap_error), bound["pair_abs"][i][j])
                    self.assertLessEqual(bound["pair_abs"][i][j], global_bound["pair_abs"][i][j])
            self.assertTrue(all(action["accepted_gain"] >= 0 for action in log["installed_actions"]))

    def test_whole_box_proofs_cover_emitted_entries_without_using_samples(self):
        model, profile, inputs = bundle_fixture()
        artifact, _ = compile_artifact(model, profile, inputs, {
            "method": "uniform", "max_depth": 3, "max_verify_calls": 15,
        })
        def visit(node_id, lower, upper, inherited_proof):
            cert = verify_box(model, profile, lower, upper, subdivisions=1)
            proved = {key: min(inherited_proof[key], ceil_dyadic(cert.pair_abs[i][j], 20))
                      for i, j in ((0, 1), (0, 2), (1, 2)) for key in [f"{i},{j}"]}
            node = artifact["nodes"][node_id]
            for key, published in node["bounds"].items():
                self.assertGreaterEqual(F(published), proved[key])
            split = node["split"]
            if split is not None:
                feature, threshold = split["feature"], F(split["threshold"])
                left_upper = list(upper); left_upper[feature] = threshold
                right_lower = list(lower); right_lower[feature] = threshold
                visit(split["left"], lower, left_upper, proved)
                visit(split["right"], right_lower, upper, proved)
        visit(0, model.lower, model.upper, {key: F(value) for key, value in artifact["base"]["values"].items()})

    def test_lookup_work_is_charged_to_previously_accepted_requests(self):
        model, profile, inputs = quadratic_fixture()
        free, free_log = compile_artifact(model, profile, inputs, {
            "method": "dense_greedy", "thresholds_per_feature": 3,
            "max_verify_calls": 31, "max_depth": 2,
        })
        costly, costly_log = compile_artifact(model, profile, inputs, {
            "method": "dense_greedy", "thresholds_per_feature": 3,
            "max_verify_calls": 31, "max_depth": 2,
            "node_lookup_work": "1/1", "retry_work": "1/1",
        })
        self.assertGreater(free_log["final_forecast_accepted"], free_log["initial_forecast_accepted"])
        self.assertGreater(len(free["nodes"]), 1)
        # A split charges 1 work unit to every request in its leaf and can save
        # at most 1 only on a subset, hence cannot have strictly positive gain.
        self.assertEqual(len(costly["nodes"]), 1)
        self.assertEqual(costly_log["initial_forecast_accepted"], costly_log["final_forecast_accepted"])
        self.assertFalse(costly_log["objective"]["costs_are_measured_latency"])


class LookaheadAndForecastTests(unittest.TestCase):
    def test_reserved_two_split_lookahead_escapes_a_myopic_zero_gain_split(self):
        model, profile, inputs = quadratic_fixture()
        for method in ("dense_greedy", "sparse_single", "sparse_bundle"):
            myopic, myopic_log = compile_artifact(model, profile, inputs, {
                "method": method, "max_verify_calls": 31, "max_depth": 3,
            })
            look, look_log = compile_artifact(model, profile, inputs, {
                "method": method, "max_verify_calls": 31, "max_depth": 3,
                "lookahead": True,
            })
            self.assertEqual(len(myopic["nodes"]), 1)
            self.assertGreater(len(look["nodes"]), 1)
            self.assertGreater(look_log["final_forecast_accepted"], myopic_log["final_forecast_accepted"])
            self.assertEqual(look_log["reserved_lookahead_calls"], 3)
            self.assertLessEqual(look_log["lookahead_verify_calls"], 3)
            self.assertLessEqual(look_log["main_verify_calls"], 28)
            self.assertEqual(look_log["verify_calls"], look_log["main_verify_calls"] + look_log["lookahead_verify_calls"])
            self.assertTrue(any(a["kind"] == "lookahead_two_splits" for a in look_log["installed_actions"]))
            self.assertTrue(any(e["phase"] == "lookahead" for e in look_log["verification_events"]))
            self.assertGreater(look_log["verify_cache_hits"], 0)
            boxes = [(tuple(e["lower"]), tuple(e["upper"])) for e in look_log["verification_events"]]
            self.assertEqual(len(boxes), len(set(boxes)))
            for x in inputs:
                self.assertLessEqual(len(lookup_bounds(look, x)["path"]) - 1, 3)

    def test_forecast_implies_runtime_acceptance_under_allowance_corners(self):
        for fixture, options in ((bundle_fixture, {"method": "sparse_bundle"}),
                                 (quadratic_fixture, {"method": "uniform"})):
            model, profile, inputs = fixture()
            artifact, _ = compile_artifact(model, profile, inputs, {
                **options, "max_verify_calls": 15, "max_depth": 3,
            })
            scores = [eval_polynomial(model, profile, x) for x in inputs]
            forecast = forecast_acceptance(artifact, inputs, scores)
            self.assertGreater(forecast["accepted_count"], 0)
            for x, ideal, accepted in zip(inputs, scores, forecast["mask"]):
                if not accepted: continue
                ref = eval_reference(model, x)
                for signs in product((-1, 1), repeat=model.n_classes):
                    returned = [s + sign * profile.eta for s, sign in zip(ideal, signs)]
                    result = check_scores(artifact, x, returned)
                    self.assertTrue(result["accepted"])
                    self.assertEqual(result["candidate"], argmax_exact(ref))

    def test_directional_forecast_needs_stability_of_returned_winner(self):
        # Reference logits (0,-1), ideal logits (0,0). Positive d_01=1 alone
        # would make gap+L>4 eta pass, while noise can select the wrong class.
        model = Model([[0]], [0], [[0], [1]], [0, -1], [0], [1])
        profile = Profile(model.model_id, [[1]], "1/100")
        artifact, _ = compile_artifact(model, profile, [[0]], {"method": "global_pair_interval"})
        scores = [eval_polynomial(model, profile, [0])]
        self.assertEqual(scores, [[F(0), F(0)]])
        self.assertGreater(F(artifact["base"]["values"]["0,1"][0]), 4 * profile.eta)
        forecast = forecast_acceptance(artifact, [[0]], scores)
        self.assertEqual(forecast["mask"], [False])
        self.assertFalse(check_scores(artifact, [0], [-profile.eta, profile.eta])["accepted"])

    def test_forecast_unsupported_inputs_remain_in_denominator(self):
        model, profile, inputs = bundle_fixture()
        artifact, _ = compile_artifact(model, profile, inputs, {"method": "sparse_bundle", "max_depth": 1})
        rows = [[0], [2]]
        forecast = forecast_acceptance(artifact, rows, [[2, "8/5", "3/2"]] * 2)
        self.assertEqual(forecast["mask"], [True, False])
        self.assertEqual(forecast["unsupported_count"], 1)
        self.assertEqual(forecast["n"], 2)
        self.assertEqual(forecast["acceptance"], 0.5)
        with self.assertRaises(ValueError):
            forecast_acceptance(artifact, rows, [[1, 2]])

    def test_strict_threshold_is_inconclusive_at_equality(self):
        model, profile, inputs = bundle_fixture()
        artifact, _ = compile_artifact(model, profile, inputs, {"method": "global_pair_abs"})
        b01 = F(artifact["base"]["values"]["0,1"])
        b02 = F(artifact["base"]["values"]["0,2"])
        # An explicit ideal score vector isolates > versus >= in the helper.
        scores = [[F(2), F(2) - b01 - 4 * profile.eta, F(2) - b02 - 4 * profile.eta]]
        self.assertEqual(forecast_acceptance(artifact, [[0]], scores)["mask"], [False])
        scores[0][1] -= F("1/1000"); scores[0][2] -= F("1/1000")
        self.assertEqual(forecast_acceptance(artifact, [[0]], scores)["mask"], [True])


if __name__ == "__main__":
    unittest.main()
