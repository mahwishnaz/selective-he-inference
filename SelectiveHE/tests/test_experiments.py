"""Integration regressions for score identity, terminal states, and cost formulas.

OpenFHE calls in these tests are mocked. They exercise policy routing and failed
invocation accounting, never establish HE performance or an HE error bound.
"""

from contextlib import redirect_stderr
from copy import deepcopy
from fractions import Fraction
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from selective_he.artifact import make_global_artifact, seal_artifact
from selective_he.cli import compare, he_policy, main
from selective_he.exact import F, fingerprint, load_json, save_json
from selective_he.experiments import (
    score_cache, validate_cache, evaluate_artifact, policy_replay,
    work_model, paired_coverage_bootstrap, percentile,
)
from selective_he.model import Model, Profile, eval_polynomial
from selective_he.openfhe import OpenFHEExecutionError
from selective_he.verify import verify_box


def routing_fixture():
    # ReLU is identity on the model domain. Fast p(z)=z-1/4 has a constant
    # approximation discrepancy; precise p(z)=z is exact. Domains differ.
    model = Model([[1]], [0], [[2], [1]], ["-1/4", 0], [0], [2])
    fast = Profile(model.model_id, [["-1/4", 1]], 0, name="fast")
    precise = Profile(model.model_id, [[0, 1]], 0, name="precise")
    fa = make_global_artifact(model, fast, verify_box(model, fast, [0], [1]))
    pa = make_global_artifact(model, precise, verify_box(model, precise, ["1/2"], [2]))
    # Neither; F inconclusive/P unavailable; retry; fast accept; direct P.
    points = [[F(-1)], [F("3/8")], [F("1/2")], [F("7/8")], [F("3/2")]]
    labels = [1, 0, 0, 0, 0]
    return model, fast, precise, fa, pa, points, labels


def reseal_cache(cache):
    result = deepcopy(cache)
    result["cache_id"] = fingerprint({k: v for k, v in result.items() if k not in {"cache_id", "oracle_seconds"}})
    return result


def fake_openfhe(model, profile, inputs, binary, workdir, settings=None):
    """Deterministic fake executor for control-flow tests; no cryptography."""
    return {
        "scores": [[float(v) for v in eval_polynomial(model, profile, row)] for row in inputs],
        "adapter": {"model_id": model.model_id, "profile_id": profile.profile_id, "test_fixture": True},
        "observed_execution_error": {"max_abs_error": "0/1", "uniform_bound_proved": False},
        "timings_seconds": {"evaluate": .001, "process_work_total": .002},
        "serialized_bytes": {"input_ciphertexts_total": 20, "output_ciphertexts_total": 30},
    }


class ScoreCacheTests(unittest.TestCase):
    def setUp(self):
        self.model, self.fast, self.precise, self.fa, self.pa, self.points, self.labels = routing_fixture()

    def test_score_realization_identity_excludes_wall_clock(self):
        one = score_cache(self.model, self.fast, self.points, self.labels, backend="bounded", seed=11)
        two = score_cache(self.model, self.fast, self.points, self.labels, backend="bounded", seed=11)
        self.assertEqual(one["cache_id"], two["cache_id"])
        one["oracle_seconds"] += 999
        validate_cache(one, self.fa)
        three = score_cache(self.model, self.fast, self.points, self.labels, backend="bounded", seed=12)
        self.assertNotEqual(one["cache_id"], three["cache_id"])

    def test_noninteger_labels_empty_rows_and_missing_provenance_rejected(self):
        for labels in [[1.8], [True], [-1], [2]]:
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                score_cache(self.model, self.fast, [[0]], labels)
        with self.assertRaises(ValueError):
            score_cache(self.model, self.fast, [])
        with self.assertRaises(ValueError):
            score_cache(self.model, self.fast, [[0]], backend="decoded", decoded_scores=[[0, 1]])
        with self.assertRaises(ValueError):
            score_cache(self.model, self.fast, [[0]], backend="decoded", decoded_scores=[[0, 1]], provenance="claim")

    def test_derived_cache_metadata_is_recomputed_even_after_rehashing(self):
        original = score_cache(self.model, self.fast, self.points, self.labels)
        changes = [
            lambda c: c.update(input_set_id="0" * 64),
            lambda c: c.update(schema="unsupported"),
            lambda c: c.update(evidence="EMPIRICAL_DECODED_EXECUTION"),
            lambda c: c["records"][0].update(index=5),
            lambda c: c["records"][0].update(reference_winner=0),
            lambda c: c["records"][0].update(returned_winner=0),
            lambda c: c["records"][0].update(reference_unique=False),
            lambda c: c["records"][0].update(execution_error="1/1"),
            lambda c: c["records"][0].update(execution_premise_holds_on_row=False),
            lambda c: c["records"][0]["returned"].pop(),
            lambda c: c["records"][0].update(x=["-2/2"]),
            lambda c: c["records"][0].update(label=True),
        ]
        for number, change in enumerate(changes):
            cache = deepcopy(original)
            change(cache)
            with self.subTest(number=number), self.assertRaises(ValueError):
                validate_cache(reseal_cache(cache), self.fa)

    def test_cache_hash_tampering_is_rejected(self):
        cache = score_cache(self.model, self.fast, self.points, self.labels)
        cache["records"][0]["label"] = 0
        with self.assertRaises(ValueError):
            validate_cache(cache, self.fa)

    def test_empirical_error_exceedance_is_not_promoted_to_a_proof(self):
        cache = score_cache(self.model, self.fast, [[F("7/8")]], [0], backend="decoded",
                            decoded_scores=[[0, 2]], provenance={"backend": "test-fixture"})
        report = evaluate_artifact(self.fa, cache)
        self.assertEqual(report["execution_eta_exceedances"], 1)
        self.assertEqual(report["n_accepted"], 1)
        self.assertEqual(report["accepted_wrong_reference"], 1)
        self.assertFalse(report["whole_domain_execution_bound_proved"])
        self.assertFalse(report["is_ckks_execution"])
        self.assertIn("empirical", report["coverage_scope"])
        altered = deepcopy(cache)
        altered["whole_domain_execution_bound_proved"] = True
        with self.assertRaises(ValueError):
            validate_cache(reseal_cache(altered), self.fa)

    def test_point_audit_stops_an_unsound_artifact(self):
        wrong = deepcopy(self.fa)
        wrong["base"]["values"]["0,1"] = "0/1"
        cache = score_cache(self.model, self.fast, [[F("3/8")]], [0])
        with self.assertRaises(AssertionError):
            evaluate_artifact(seal_artifact(wrong), cache)


class PolicyAndCoverageTests(unittest.TestCase):
    def setUp(self):
        self.model, self.fast, self.precise, self.fa, self.pa, self.points, self.labels = routing_fixture()
        self.fc = score_cache(self.model, self.fast, self.points, self.labels)
        self.pc = score_cache(self.model, self.precise, self.points, self.labels)

    def test_unsupported_rows_remain_in_overall_coverage_denominator(self):
        report = evaluate_artifact(self.fa, self.fc)
        self.assertEqual(report["n_attempted"], 5)
        self.assertEqual(report["n_supported"], 3)
        self.assertEqual(report["n_accepted"], 1)
        self.assertEqual(report["coverage_all"], 1 / 5)
        self.assertEqual(report["coverage_supported"], 1 / 3)
        self.assertEqual(report["accepted_reference_disagreement_rate"], 0)

    def test_replay_distinguishes_direct_precise_retry_and_unavailable_profile(self):
        report = policy_replay(self.fa, self.pa, self.fc, self.pc)
        self.assertEqual([r["state"] for r in report["rows"]],
                         ["UNSUPPORTED", "INCONCLUSIVE", "ACCEPT_PRECISE", "ACCEPT_FAST", "ACCEPT_PRECISE"])
        self.assertEqual([r["retried"] for r in report["rows"]], [False, False, True, False, False])
        self.assertEqual(report["rows"][1]["reason"], "precise_profile_unavailable")
        self.assertTrue(report["rows"][4]["direct_precise"])
        self.assertEqual(report["retry_fraction"], 1 / 5)
        self.assertEqual(report["direct_precise_fraction"], 1 / 5)
        self.assertEqual(report["fast_eligibility_fraction"], 3 / 5)
        self.assertEqual(report["fast_coverage_eligible"], 1 / 3)
        self.assertEqual(report["final_coverage_all"], 3 / 5)

    def test_different_labels_cannot_be_silently_combined_across_routes(self):
        altered = deepcopy(self.pc)
        altered["records"][2]["label"] = 1
        with self.assertRaises(ValueError):
            policy_replay(self.fa, self.pa, self.fc, reseal_cache(altered))

    def test_empty_acceptance_has_undefined_accuracy_not_zero_or_one(self):
        cache = score_cache(self.model, self.fast, [[F("3/8")]], [0])
        report = evaluate_artifact(self.fa, cache)
        self.assertEqual(report["n_accepted"], 0)
        self.assertIsNone(report["accepted_reference_disagreement_rate"])
        self.assertIsNone(report["accepted_ground_truth_accuracy"])

    def test_paired_bootstrap_requires_the_same_cache_and_aligned_rows(self):
        tighter = evaluate_artifact(self.fa, self.fc)
        loose = deepcopy(self.fa)
        loose["base"]["values"]["0,1"] = "2/1"
        looser = evaluate_artifact(seal_artifact(loose), self.fc)
        interval = paired_coverage_bootstrap(tighter, looser, repetitions=100)
        self.assertEqual(interval["coverage_a_minus_b"], 1 / 5)
        for modified in [dict(looser, cache_id="other"), dict(looser, outcomes=looser["outcomes"][:-1]),
                         dict(looser, outcomes=list(reversed(looser["outcomes"])) )]:
            with self.assertRaises(ValueError):
                paired_coverage_bootstrap(tighter, modified, repetitions=100)


class ActualPolicyRoutingTests(unittest.TestCase):
    def setUp(self):
        self.model, self.fast, self.precise, self.fa, self.pa, self.points, self.labels = routing_fixture()
        self.temporary = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temporary.cleanup()

    def invoke(self, points=None):
        return he_policy(self.model, self.fast, self.precise, self.fa, self.pa,
                         self.points if points is None else points,
                         self.labels if points is None else None,
                         "mock-binary", self.temporary.name)

    def test_actual_calls_exclude_unsupported_and_already_accepted_inputs(self):
        with patch("selective_he.openfhe.run_openfhe", side_effect=fake_openfhe) as executor:
            report = self.invoke()
        self.assertEqual(executor.call_count, 2)
        self.assertEqual(executor.call_args_list[0].args[2], self.points[1:4])
        self.assertEqual(executor.call_args_list[1].args[2], [self.points[2], self.points[4]])
        self.assertEqual([r["state"] for r in report["rows"]],
                         ["UNSUPPORTED", "INCONCLUSIVE", "ACCEPT_PRECISE", "ACCEPT_FAST", "ACCEPT_PRECISE"])
        self.assertEqual(report["fast_executed_rows"], 3)
        self.assertEqual(report["precise_executed_rows"], 2)
        self.assertEqual(report["retry_rows"], 1)
        self.assertEqual(report["direct_precise_rows"], 1)
        self.assertEqual(report["final_coverage_all"], 3 / 5)
        self.assertFalse(report["whole_domain_execution_bound_proved"])
        saved = load_json(Path(self.temporary.name) / "precise.cache.private.json")
        self.assertEqual(saved["provenance"]["original_request_indices"], [2, 4])

    def test_fast_failure_does_not_erase_independent_direct_precise_requests(self):
        def execute(model, profile, *args, **kwargs):
            if profile.profile_id == self.fast.profile_id:
                raise OpenFHEExecutionError("intentional fast test failure")
            return fake_openfhe(model, profile, *args, **kwargs)

        with patch("selective_he.openfhe.run_openfhe", side_effect=execute) as executor:
            report = self.invoke()
        self.assertEqual(report["states"], {"UNSUPPORTED": 1, "EXECUTION_FAILURE": 3, "ACCEPT_PRECISE": 1})
        self.assertEqual(executor.call_args_list[1].args[2], [self.points[4]])
        self.assertEqual(report["fast_attempted_rows"], 3)
        self.assertEqual(report["fast_executed_rows"], 0)
        self.assertEqual(report["retry_rows"], 0)
        self.assertGreaterEqual(report["fast_execution_failure"]["attempt_wall_seconds"], 0)

    def test_precise_failure_preserves_fast_accept_and_fast_only_inconclusive(self):
        def execute(model, profile, *args, **kwargs):
            if profile.profile_id == self.precise.profile_id:
                raise OpenFHEExecutionError("intentional precise test failure")
            return fake_openfhe(model, profile, *args, **kwargs)

        with patch("selective_he.openfhe.run_openfhe", side_effect=execute):
            report = self.invoke()
        self.assertEqual([r["state"] for r in report["rows"]],
                         ["UNSUPPORTED", "INCONCLUSIVE", "EXECUTION_FAILURE", "ACCEPT_FAST", "EXECUTION_FAILURE"])
        self.assertEqual(report["precise_attempted_rows"], 2)
        self.assertEqual(report["precise_executed_rows"], 0)
        self.assertIsNotNone(report["precise_execution_failure"])

    def test_all_unsupported_inputs_do_not_invoke_he(self):
        with patch("selective_he.openfhe.run_openfhe") as executor:
            report = self.invoke([[-1], [3], [float("nan")]])
        executor.assert_not_called()
        self.assertEqual(report["states"], {"UNSUPPORTED": 3})
        self.assertEqual(report["fast_attempted_rows"], 0)
        self.assertEqual(report["precise_attempted_rows"], 0)
        self.assertEqual(report["execution_evidence"], "NO_VALID_HE_OUTPUT")

    def test_missing_binary_is_recorded_as_failed_supported_work(self):
        with patch("selective_he.openfhe.run_openfhe", side_effect=FileNotFoundError("missing binary")):
            report = self.invoke()
        self.assertEqual(report["states"], {"UNSUPPORTED": 1, "EXECUTION_FAILURE": 4})
        self.assertEqual(report["fast_executed_rows"], 0)
        self.assertEqual(report["precise_executed_rows"], 0)


class CostAndCLIIntegrationTests(unittest.TestCase):
    def test_documented_cost_examples_and_break_even_boundary(self):
        self.assertAlmostEqual(work_model(.8)["selective_mean_work"], 4.38)
        self.assertAlmostEqual(work_model(.2)["selective_mean_work"], 10.62)
        self.assertAlmostEqual(work_model(.8)["break_even_alpha_strictly_greater_than"], 2.7 / 10.4)
        partial = work_model(.8, eligibility=.4, domain_check=.01)
        self.assertAlmostEqual(partial["selective_mean_work"], 7.882)
        self.assertAlmostEqual(partial["overall_fast_coverage"], .32)
        threshold = partial["break_even_alpha_strictly_greater_than"]
        self.assertAlmostEqual(work_model(threshold, eligibility=.4, domain_check=.01)["selective_mean_work"], 10)
        self.assertLess(work_model(threshold + 1e-6, eligibility=.4, domain_check=.01)["selective_mean_work"], 10)

    def test_zero_eligibility_and_invalid_costs(self):
        report = work_model(.8, eligibility=0, domain_check=.1)
        self.assertAlmostEqual(report["selective_mean_work"], 10.3)
        self.assertEqual(report["overall_fast_coverage"], 0)
        self.assertIsNone(report["break_even_alpha_strictly_greater_than"])
        for changes in [{"alpha": 1.1}, {"alpha": -.1}, {"cp": 0}, {"cf": -1},
                        {"eligibility": float("nan")}, {"setup": float("inf")}]:
            with self.assertRaises(ValueError):
                work_model(**{"alpha": .5, **changes})
        self.assertIsNone(percentile([], .5))
        self.assertEqual(percentile([0, 10], .95), 9.5)

    def test_compare_runs_shared_cache_real_compiler_and_policy(self):
        model, fast, precise, _, _, points, labels = routing_fixture()
        with tempfile.TemporaryDirectory() as directory, redirect_stderr(io.StringIO()):
            result = compare(model, fast, points[1:], points, labels, directory,
                             {"max_bytes": 4096, "max_verify_calls": 2, "subdivisions": 0},
                             ["global_pair_abs", "global_pair_interval"], precise=precise)
            reports = result["methods"]
            self.assertEqual(reports["global_pair_abs"]["cache_id"], reports["global_pair_interval"]["cache_id"])
            for method, report in reports.items():
                self.assertEqual(report["public_bytes"], (Path(directory) / "public" / (method + ".json")).stat().st_size)
            self.assertEqual(result["model_id"], model.model_id)
            self.assertEqual(set(result["policies"]), {"global_pair_abs", "global_pair_interval"})
            self.assertTrue((Path(directory) / "comparison.csv").is_file())

    def test_he_cli_checks_artifact_identity_before_running_executor(self):
        model, fast, _, artifact, _, _, _ = routing_fixture()
        artifact["eta"] = "1/1"  # Stale hash must fail during local preflight.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            save_json(path / "model.json", model.to_dict())
            save_json(path / "profile.json", fast.to_dict())
            save_json(path / "public.json", artifact)
            with patch("selective_he.openfhe.run_openfhe") as executor, self.assertRaises(ValueError):
                main(["he", "--model", str(path / "model.json"), "--profile", str(path / "profile.json"),
                      "--artifact", str(path / "public.json"), "--data", "not-read", "--binary", "not-run",
                      "--out", str(path / "run")])
            executor.assert_not_called()

    def test_compile_cli_rejects_dataset_preprocessing_mismatch(self):
        model, fast, _, _, _, _, _ = routing_fixture()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            save_json(path / "model.json", model.to_dict())
            save_json(path / "profile.json", fast.to_dict())
            with patch("selective_he.cli._select", return_value=([[0]], [0], {"preprocess_id": "different"}, [0])), \
                    patch("selective_he.cli._compile_one") as compiler, self.assertRaises(ValueError):
                main(["compile", "--model", str(path / "model.json"), "--profile", str(path / "profile.json"),
                      "--data", "fixture", "--out", str(path / "public.json")])
            compiler.assert_not_called()


if __name__ == "__main__":
    unittest.main()
