"""I/O failures are tested without HE; optional real integration is separate."""
from fractions import Fraction
import json
import os
from pathlib import Path
import tempfile
import unittest

from selective_he.exact import load_json, save_json
from selective_he.model import Model, Profile
from selective_he.openfhe import (OpenFHEExecutionError, OpenFHESettings,
                                  export_inputs, export_model, parse_result, run_openfhe)


def sample_model():
    model = Model([[1, 0], [0, 1], [0, 0]], [0, 0, "1/4"],
                  [[1, "1/2", 0], [-1, 0, 1], [0, 0, 0]],
                  ["1/10", "1/5", "-3/10"], [-1, -1], [1, 1])
    profile = Profile(model.model_id, [["1/4", "1/2", "1/4"],
                                      ["1/4", "1/2", "1/4"], ["1/8"]], "1/10000")
    return model, profile


def parser_fixture():
    """Synthetic parser fixture; emphatically not an observed HE run."""
    return {
        "schema": "selective-he/openfhe-v1", "status": "ok", "openfhe_version": "1.5.1",
        "execution_scope": "single_process_local_functional_harness",
        "execution_evidence": "EMPIRICAL_HE", "formal_eta_validated": False,
        "n_samples": 2, "n_features": 2, "hidden_units": 3, "polynomial_degree": 2,
        "n_classes": 2, "scores": [[0.1, 0.2], [0.3, 0.4]],
        "parameters": {"security_level": "HEStd_128_classic", "scaling_technique": "FLEXIBLEAUTO",
                       "ring_dimension_source": "OpenFHE_automatic", "ring_dimension": 32768, "batch_size": 8,
                       "maximum_slots": 16384, "requested_multiplicative_depth": 6,
                       "requested_scaling_modulus_bits": 40, "requested_first_modulus_bits": 60,
                       "ciphertext_modulus_bits": 301, "actual_rns_modulus_bits": [60, 41, 41, 41, 41, 40, 41]},
        "packing": {"layout": "feature_major_samples_in_slots", "input_ciphertexts": 2,
                    "output_ciphertexts": 2, "used_slots": 2, "padding_slots": 6, "rotation_keys": 0, "rotations": 0},
        "output_ciphertext_state": [{"level": 3, "noise_scale_degree": 2, "log2_scaling_factor": 80.0}] * 2,
        "max_decoded_imaginary_abs": 0.0,
        "timings_seconds": dict.fromkeys(("context", "key_generation", "encode_encrypt", "first_affine",
            "activation_polynomial", "output_affine", "evaluate", "decrypt_decode",
            "serialization_measurement", "process_work_total"), 0.1),
        "serialized_bytes": {"secret_key_saved": False, "network_measured": False,
            "context": 1, "public_key": 2, "evaluation_mult_keys": 3,
            "input_ciphertexts_total": 4, "output_ciphertexts_total": 5,
            "input_each": [2, 2], "output_each": [2, 3]},
    }


class OpenFHEIOTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)
        self.model, self.profile = sample_model()

    def tearDown(self):
        self.tmp.cleanup()

    def test_export_padding_and_conversion_accounting(self):
        meta = export_model(self.model, self.profile, self.path / "model.txt")
        lines = (self.path / "model.txt").read_text().splitlines()
        self.assertEqual(lines[0], "SELECTIVE_HE_MLP_V1")
        self.assertEqual(lines[1], "2 3 3 2")
        self.assertEqual(lines[-1], "0.125 0 0")
        self.assertGreater(meta["nonexact_binary64_conversions"], 0)
        self.assertGreater(Fraction(meta["max_abs_conversion_error"]), 0)
        self.assertEqual(meta["model_id"], self.model.model_id)
        self.assertEqual(len(meta["exported_sha256"]), 64)

    def test_exact_dyadic_input_export(self):
        meta = export_inputs(self.model, [["1/2", "-3/4"], [0, 1]], self.path / "inputs.txt")
        self.assertEqual(meta["nonexact_binary64_conversions"], 0)
        self.assertEqual((self.path / "inputs.txt").read_text(), "2 2\n0.5 -0.75\n0 1\n")

    def test_input_export_rejects_bad_dimensions_and_nonfinite(self):
        for points in ([], [[0]], [[0, float("nan")]], [[True, 0]], [[0, float("inf")]]):
            with self.subTest(points=points), self.assertRaises(ValueError):
                export_inputs(self.model, points, self.path / "inputs.txt")

    def test_model_binding_is_required(self):
        wrong = Profile("0" * 64, self.profile.coefficients, self.profile.eta)
        with self.assertRaises(ValueError):
            export_model(self.model, wrong, self.path / "model.txt")

    def test_result_parser_success(self):
        save_json(self.path / "result.json", parser_fixture())
        result = parse_result(self.path / "result.json", 2, 2)
        self.assertEqual(result["scores"][1], [0.3, 0.4])

    def test_result_parser_rejects_shape_errors(self):
        for key, replacement in (("n_samples", 3), ("n_classes", 3), ("scores", [[1, 2]])):
            result = parser_fixture()
            result[key] = replacement
            save_json(self.path / "result.json", result)
            with self.subTest(key=key), self.assertRaises(OpenFHEExecutionError):
                parse_result(self.path / "result.json", 2, 2)

    def test_result_parser_rejects_security_and_evidence_changes(self):
        for mutation in (lambda x: x["parameters"].update(security_level="HEStd_NotSet"),
                         lambda x: x.update(formal_eta_validated=True),
                         lambda x: x["parameters"].update(batch_size=3),
                         lambda x: x["serialized_bytes"].update(network_measured=True),
                         lambda x: x["serialized_bytes"].update(input_ciphertexts_total=99),
                         lambda x: x["packing"].update(padding_slots=0),
                         lambda x: x["timings_seconds"].update(evaluate=-1)):
            result = parser_fixture()
            mutation(result)
            save_json(self.path / "result.json", result)
            with self.assertRaises(OpenFHEExecutionError):
                parse_result(self.path / "result.json")

    def test_result_parser_rejects_nan_infinity_and_duplicate_keys(self):
        for text in ('{"schema":"selective-he/openfhe-v1","status":"ok","x":NaN}',
                     '{"status":"ok","status":"error"}',
                     json.dumps(parser_fixture()).replace("0.3", "1e999")):
            (self.path / "result.json").write_text(text)
            with self.subTest(text=text), self.assertRaises(OpenFHEExecutionError):
                parse_result(self.path / "result.json")

    def test_result_parser_propagates_execution_failure(self):
        save_json(self.path / "result.json", {"schema": "selective-he/openfhe-v1", "status": "error",
                                                "message": "depth exhausted"})
        with self.assertRaisesRegex(OpenFHEExecutionError, "depth exhausted"):
            parse_result(self.path / "result.json")

    def test_missing_binary_never_falls_back_to_simulation(self):
        with self.assertRaises(FileNotFoundError):
            run_openfhe(self.model, self.profile, [[0, 0]], self.path / "absent", self.path / "runs")

    def test_settings_reject_invalid_ranges(self):
        for settings in ({"batch_size": 3}, {"batch_size": True}, {"depth": 0}, {"scale_bits": 60},
                         {"scale_bits": 40, "first_mod_bits": 30}, {"timeout_seconds": -1}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                OpenFHESettings(**settings)


@unittest.skipUnless(os.environ.get("SELECTIVE_HE_OPENFHE_BINARY"), "optional real OpenFHE binary not configured")
class OpenFHERealIntegrationTests(unittest.TestCase):
    def test_real_ckks_mixed_degrees_and_zero_rows(self):
        model, profile = sample_model()
        with tempfile.TemporaryDirectory() as directory:
            result = run_openfhe(model, profile, [[-1, 0], ["1/2", "-1/2"], [0, 0], [1, 1], ["1/4", "3/4"]],
                                 os.environ["SELECTIVE_HE_OPENFHE_BINARY"], directory,
                                 OpenFHESettings(depth=6))
            self.assertEqual(result["parameters"]["security_level"], "HEStd_128_classic")
            self.assertEqual(result["packing"]["rotations"], 0)
            self.assertEqual(result["packing"]["input_ciphertexts"], model.input_dim)
            self.assertEqual(result["packing"]["output_ciphertexts"], model.n_classes)
            self.assertEqual(result["observed_execution_error"]["rows_exceeding_profile_eta"], 0)
            self.assertFalse(result["observed_execution_error"]["uniform_bound_proved"])
            self.assertFalse(result["adapter"]["profile_execution_binding_validated"])
            self.assertTrue(result["adapter"]["configuration_is_provenance_not_verified_contract"])
            # This is a numerical smoke-test tolerance, not a certified bound.
            self.assertLess(result["observed_execution_error"]["max_abs_error_float"], 1e-4)
            run_dir = Path(result["adapter"]["run_directory"])
            invocation = load_json(run_dir / "invocation.json")
            self.assertEqual(invocation["status"], "ok")
            self.assertEqual(invocation["invocation_binding"]["selected_parameters"], result["parameters"])
            self.assertEqual(invocation["invocation_binding"]["selected_packing"], result["packing"])


if __name__ == "__main__":
    unittest.main()
