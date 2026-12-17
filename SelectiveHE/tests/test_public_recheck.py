"""Independent traversal/reverification tests for the model-owner audit CLI."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from selective_he.artifact import make_global_artifact, seal_artifact, validate_artifact
from selective_he.compiler import compile_artifact, GLOBAL_METHODS, TREE_METHODS
from selective_he.exact import F, save_json
from selective_he.model import Model, Profile
from selective_he.verify import verify_box
from scripts.recheck_public import recheck_public


def bundle_model():
    model = Model([[1]], [0], [[0], ["3/5"], ["7/10"]],
                  [2, "8/5", "3/2"], [0], [1], name="audit-bundle")
    profile = Profile(model.model_id, [[0]], "1/100")
    return model, profile


def inherited_proof_artifact(kind="pair_abs"):
    """A real Bernstein child enclosure is wider than an empty internal node's.

    Residual r(x)=3/4+x-x^2 has these exact subdivisions=1 enclosures:
      root [0,2] : [-5/4,5/4]
      node [0,1] : [3/4,1]
      leaf [0,3/4] : [3/4,33/32].
    The node [0,1] has no stored table after dense propagation. Its proof still
    justifies a descendant bound of 1. Rechecking only nodes with entries, or
    requiring the fresh leaf enclosure alone to fit 1, would falsely reject it.
    """
    model = Model([[1]], [0], [[1], [0]], [0, 0], [0], [2], name="inherited-proof")
    profile = Profile(model.model_id, [["-3/4", 0, 1]], 0)
    artifact = make_global_artifact(model, profile, verify_box(model, profile), kind=kind)
    if kind == "pair_abs":
        left_value, middle_value, right_value = "1/1", "15/16", "5/4"
    else:
        left_value = ["3/4", "1/1"]
        middle_value = ["3/4", "15/16"]
        right_value = ["-5/4", "3/4"]
    artifact["nodes"] = [
        {"id": 0, "parent": None, "bounds": {},
         "split": {"feature": 0, "threshold": "1/1", "left": 1, "right": 2}},
        {"id": 1, "parent": 0, "bounds": {},
         "split": {"feature": 0, "threshold": "3/4", "left": 3, "right": 4}},
        {"id": 2, "parent": 0, "bounds": {"0,1": right_value}, "split": None},
        {"id": 3, "parent": 1, "bounds": {"0,1": left_value}, "split": None},
        {"id": 4, "parent": 1, "bounds": {"0,1": middle_value}, "split": None},
    ]
    return model, profile, seal_artifact(artifact)


class OwnerRecheckTests(unittest.TestCase):
    def test_all_compiler_families_reestablish_without_compiler_log(self):
        model, profile = bundle_model()
        inputs = [[0], ["1/4"], ["1/2"], ["3/4"], [1]]
        for method in sorted(TREE_METHODS | set(GLOBAL_METHODS)):
            with self.subTest(method=method):
                artifact, _ = compile_artifact(model, profile, inputs, {
                    "method": method, "max_depth": 3, "max_verify_calls": 15,
                })
                report = recheck_public(model, profile, artifact)
                self.assertEqual(report["status"], "REESTABLISHED")
                self.assertEqual(report["failures"], [])
                self.assertTrue(report["all_nodes_reverified"])
                self.assertEqual(report["verify_calls"], len(artifact["nodes"]))
                self.assertFalse(report["execution_allowance_proved"])
                self.assertFalse(report["client_can_run_without_private_model"])

    def test_dense_ancestor_proof_survives_removal_of_internal_table(self):
        model, profile, artifact = inherited_proof_artifact()
        parent = verify_box(model, profile, [0], [1])
        child = verify_box(model, profile, [0], ["3/4"])
        self.assertEqual(parent.pair_abs[0][1], F(1))
        self.assertEqual(child.pair_abs[0][1], F("33/32"))
        self.assertEqual(artifact["nodes"][1]["bounds"], {})
        report = recheck_public(model, profile, artifact)
        self.assertEqual(report["status"], "REESTABLISHED")
        self.assertEqual(report["verify_calls"], 5)
        checked = {row["node"]: row for row in report["node_checks"]}
        self.assertEqual(checked[1]["override_entries_checked"], 0)
        self.assertEqual(checked[1]["lower"], ["0/1"])
        self.assertEqual(checked[1]["upper"], ["1/1"])

    def test_directional_bounds_use_intersection_of_ancestor_proofs(self):
        model, profile, artifact = inherited_proof_artifact("pair_interval")
        report = recheck_public(model, profile, artifact)
        self.assertEqual(report["status"], "REESTABLISHED")
        changed = deepcopy(artifact)
        changed["nodes"][3]["bounds"]["0,1"] = ["0/1", "0/1"]
        changed = seal_artifact(changed)
        validate_artifact(changed)  # format and hashing alone cannot prove it
        failed = recheck_public(model, profile, changed)
        self.assertEqual(failed["status"], "NOT_ESTABLISHED")
        self.assertTrue(any(row.get("node") == 3 for row in failed["failures"]))

    def test_hash_valid_but_unjustified_public_bounds_are_not_accepted(self):
        model, profile = bundle_model()
        for method in sorted(GLOBAL_METHODS):
            artifact, _ = compile_artifact(model, profile, [[0]], {"method": method})
            base = artifact["base"]
            if base["kind"] == "uniform":
                base["values"] = ["0/1"]
            elif base["kind"] == "coordinate":
                base["values"] = ["0/1"] * model.n_classes
            elif base["kind"] == "pair_abs":
                base["values"]["0,1"] = "0/1"
            else:
                base["values"]["0,1"] = ["0/1", "0/1"]
            artifact = seal_artifact(artifact)
            validate_artifact(artifact)
            report = recheck_public(model, profile, artifact)
            self.assertEqual(report["status"], "NOT_ESTABLISHED")
            self.assertTrue(any(failure["publication"] == "base" for failure in report["failures"]))

    def test_model_and_execution_metadata_are_checked_even_after_resealing(self):
        model, profile = bundle_model()
        artifact, _ = compile_artifact(model, profile, [[0]], {"method": "global_pair_abs"})
        mutations = {
            "eta": "0/1", "execution_evidence": "EMPIRICAL",
            "execution_model_id": "different-circuit", "preprocess_id": "different-preprocessing",
            "class_labels": ["second", "first", "third"],
        }
        for key, value in mutations.items():
            changed = seal_artifact({**artifact, key: value})
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "does not match"):
                recheck_public(model, profile, changed)
        changed = deepcopy(artifact)
        changed["base"]["values"]["0,1"] = "0/1"
        with self.assertRaises(ValueError):
            recheck_public(model, profile, changed)  # stale content hash

    def test_a_supported_subdomain_is_explicit_and_outside_domain_is_rejected(self):
        model, profile = bundle_model()
        certificate = verify_box(model, profile, [0], ["1/2"])
        artifact = make_global_artifact(model, profile, certificate)
        report = recheck_public(model, profile, artifact)
        self.assertEqual(report["status"], "REESTABLISHED")
        self.assertTrue(report["restricted_root_domain"])
        changed = deepcopy(artifact)
        changed["domain"]["upper"] = ["2/1"]
        with self.assertRaisesRegex(ValueError, "not contained"):
            recheck_public(model, profile, seal_artifact(changed))

    def test_loose_reverification_is_not_reported_as_disproof(self):
        model, profile, artifact = inherited_proof_artifact()
        exact_run = recheck_public(model, profile, artifact, subdivisions=1)
        looser_run = recheck_public(model, profile, artifact, subdivisions=0)
        self.assertEqual(exact_run["status"], "REESTABLISHED")
        self.assertEqual(looser_run["status"], "NOT_ESTABLISHED")
        self.assertIn("does not prove a bound false", looser_run["interpretation"])

    def test_a_verifier_error_cannot_produce_success(self):
        model, profile, artifact = inherited_proof_artifact()
        with patch("scripts.recheck_public.verify_box", side_effect=ArithmeticError("unavailable proof")):
            report = recheck_public(model, profile, artifact)
        self.assertEqual(report["status"], "NOT_ESTABLISHED")
        self.assertFalse(report["all_nodes_reverified"])
        self.assertEqual(report["verify_calls"], 1)
        self.assertEqual(report["failures"][0]["publication"], "whole_box_proof")

    def test_cli_works_from_another_directory_and_has_meaningful_exit_codes(self):
        model, profile, artifact = inherited_proof_artifact()
        script = Path(__file__).resolve().parents[1] / "scripts" / "recheck_public.py"
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            save_json(directory / "model.json", model.to_dict())
            save_json(directory / "profile.json", profile.to_dict())
            save_json(directory / "public.json", artifact)
            args = [sys.executable, str(script), "--model", str(directory / "model.json"),
                    "--profile", str(directory / "profile.json"),
                    "--artifact", str(directory / "public.json")]
            good = subprocess.run(args, cwd=directory, text=True, capture_output=True, check=False)
            self.assertEqual(good.returncode, 0, good.stderr)
            self.assertEqual(json.loads(good.stdout)["status"], "REESTABLISHED")
            looser = subprocess.run(args + ["--subdivisions", "0"], cwd=directory,
                                    text=True, capture_output=True, check=False)
            self.assertEqual(looser.returncode, 1)
            self.assertEqual(json.loads(looser.stdout)["status"], "NOT_ESTABLISHED")
            invalid = subprocess.run(args + ["--subdivisions", "13"], cwd=directory,
                                     text=True, capture_output=True, check=False)
            self.assertEqual(invalid.returncode, 2)
            self.assertEqual(json.loads(invalid.stdout)["status"], "ERROR")


if __name__ == "__main__":
    unittest.main()
