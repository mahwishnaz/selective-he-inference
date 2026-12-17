"""Data-role, frozen-reference, and polynomial-profile invariants.

Official-archive tests check the supplied benchmark partitions and exact
transforms without training. Training tests use tiny local fixtures and never
consult held-out test data. Grid/fitting checks do not certify interpolation;
the existing whole-box verifier establishes approximation bounds afterward.
"""

from copy import deepcopy
from fractions import Fraction
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from selective_he.data import DATASETS, prepare_uci, prepare_synthetic, load_role
from selective_he.exact import F, load_json
from selective_he.model import Model, eval_polynomial, eval_reference
from selective_he.training import train_mlp, fit_profile, polynomial_float
from selective_he.verify import verify_box


ROOT = Path(__file__).resolve().parents[1]


def write_fixture_archive(path, train, test, name="optdigits"):
    info = DATASETS[name]
    with zipfile.ZipFile(path, "w") as archive:
        for member, table in [(info["train"], train), (info["test"], test)]:
            stream = io.StringIO()
            np.savetxt(stream, table, delimiter=",", fmt="%.17g")
            archive.writestr(member, stream.getvalue())


def tiny_roles(seed=5):
    rng = np.random.default_rng(seed)
    meta = {"name": "tiny-fixture", "preprocess_id": "test-dyadic16-v1",
            "class_labels": ["0", "1", "2"], "lower": [-1, -1], "upper": [1, 1]}
    result = {}
    for role, count in [("train", 60), ("dev", 12), ("val", 12)]:
        x = rng.integers(-16, 17, (count, 2)).astype(float) / 16
        scores = np.column_stack((x[:, 0], -x[:, 0], -x[:, 1]))
        result[role] = (x, np.argmax(scores, axis=1), deepcopy(meta))
    return result


class OfficialDataRoleTests(unittest.TestCase):
    def test_official_counts_disjoint_roles_and_exact_preprocessing(self):
        expected = {
            "pendigits": {"original": 7494, "train": 5242, "dev": 1120, "val": 1132, "test": 3498},
            "optdigits": {"original": 3823, "train": 2672, "dev": 571, "val": 580, "test": 1797},
        }
        for name, counts in expected.items():
            with self.subTest(dataset=name), tempfile.TemporaryDirectory() as directory:
                archive_path = ROOT / "data" / "raw" / (name + ".zip")
                self.assertTrue(archive_path.is_file(), "The release must include its declared official archives")
                manifest = prepare_uci(name, archive_path, directory, seed=42)
                info = DATASETS[name]
                self.assertEqual(manifest["original_train_rows"], counts["original"])
                self.assertEqual(manifest["role_counts"], {role: counts[role] for role in ["train", "dev", "val", "test"]})
                self.assertEqual(manifest["archive_sha256"], hashlib.sha256(archive_path.read_bytes()).hexdigest())
                with zipfile.ZipFile(archive_path) as archive:
                    original = np.loadtxt(io.BytesIO(archive.read(info["train"])), delimiter=",")
                    original_test = np.loadtxt(io.BytesIO(archive.read(info["test"])), delimiter=",")
                with np.load(Path(directory) / "dataset.npz", allow_pickle=False) as data:
                    ids = [data[f"original_train_index_{role}"] for role in ["train", "dev", "val"]]
                    merged = np.concatenate(ids)
                    np.testing.assert_array_equal(np.sort(merged), np.arange(counts["original"]))
                    self.assertEqual(len(np.unique(merged)), counts["original"])
                    for i in range(3):
                        for j in range(i):
                            self.assertEqual(len(np.intersect1d(ids[i], ids[j])), 0)
                    for role in ["train", "dev", "val"]:
                        index = data[f"original_train_index_{role}"]
                        self.assertTrue(np.all(index[:-1] < index[1:]))
                        np.testing.assert_array_equal(data[f"y_{role}"], original[index, -1])
                        # Reversing the dyadic transform must recover every raw integer.
                        restored = data[f"x_{role}"] * info["scale"] + info["offset"]
                        np.testing.assert_array_equal(restored, original[index, :-1])
                        # Fractions independently check exact represented values.
                        for selected in [0, len(index) // 2, len(index) - 1]:
                            for feature in range(info["features"]):
                                required = Fraction(int(original[index[selected], feature]) - info["offset"], info["scale"])
                                self.assertEqual(F(data[f"x_{role}"][selected, feature]), required)
                    np.testing.assert_array_equal(data["original_test_index"], np.arange(counts["test"]))
                    np.testing.assert_array_equal(data["y_test"], original_test[:, -1])
                    np.testing.assert_array_equal(data["x_test"] * info["scale"] + info["offset"], original_test[:, :-1])
                # Original train/test indices have separate namespaces; equal
                # integer IDs across those files do not mean row reuse.
                self.assertEqual(manifest["official_train_member"], info["train"])
                self.assertEqual(manifest["official_test_member"], info["test"])

    def test_seed_changes_internal_assignment_but_never_original_test(self):
        rng = np.random.default_rng(3)
        train = np.column_stack((rng.integers(0, 17, (100, 64)), np.arange(100) % 10))
        test = np.column_stack((rng.integers(0, 17, (20, 64)), np.arange(20) % 10))
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            write_fixture_archive(base / "fixture.zip", train, test)
            for output, seed in [("a", 42), ("b", 42), ("c", 43)]:
                prepare_uci("optdigits", base / "fixture.zip", base / output, seed)
            with np.load(base / "a" / "dataset.npz") as a, np.load(base / "b" / "dataset.npz") as b, \
                    np.load(base / "c" / "dataset.npz") as c:
                np.testing.assert_array_equal(a["original_train_index_train"], b["original_train_index_train"])
                self.assertFalse(np.array_equal(a["original_train_index_train"], c["original_train_index_train"]))
                np.testing.assert_array_equal(a["x_test"], c["x_test"])
                np.testing.assert_array_equal(a["y_test"], c["y_test"])
                self.assertEqual(len(a["original_train_index_train"]), 70)
                self.assertEqual(len(a["original_train_index_dev"]), 10)
                self.assertEqual(len(a["original_train_index_val"]), 20)

    def test_raw_ranges_fractional_values_and_nonfinite_values_are_rejected(self):
        good = np.zeros((2, 65))
        good[1, -1] = 1
        cases = [(0, -1), (0, 17), (0, .5), (0, np.nan), (0, np.inf),
                 (-1, -1), (-1, 10), (-1, 1.5), (-1, np.nan)]
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            for number, (column, value) in enumerate(cases):
                bad = good.copy()
                bad[0, column] = value
                for faulty_role in ["train", "test"]:
                    with self.subTest(number=number, role=faulty_role), self.assertRaises(ValueError):
                        write_fixture_archive(base / "bad.zip", bad if faulty_role == "train" else good,
                                              bad if faulty_role == "test" else good)
                        prepare_uci("optdigits", base / "bad.zip", base / "result")
            write_fixture_archive(base / "bad.zip", good[:, :-1], good)
            with self.assertRaises(ValueError):
                prepare_uci("optdigits", base / "bad.zip", base / "result")
            self.assertFalse((base / "result" / "dataset.npz").exists())

    def test_synthetic_roles_are_disjoint_and_stay_on_declared_grid(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = prepare_synthetic(directory, seed=42, n_train=120, n_test=30)
            self.assertEqual(sum(manifest["role_counts"][r] for r in ["train", "dev", "val"]), 120)
            self.assertEqual(manifest["role_counts"]["test"], 30)
            with np.load(Path(directory) / "dataset.npz") as arrays:
                ids = np.concatenate([arrays[f"original_train_index_{r}"] for r in ["train", "dev", "val"]])
                np.testing.assert_array_equal(np.sort(ids), np.arange(120))
            for role in ["train", "dev", "val", "test"]:
                x, _, _ = load_role(directory, role)
                self.assertTrue(np.all(x >= -1) and np.all(x <= 1))
                np.testing.assert_array_equal(x * 256, np.rint(x * 256))


class FrozenMLPTrainingTests(unittest.TestCase):
    def test_invalid_grid_and_training_settings_fail_before_data_access(self):
        # Fractional grid-bit counts previously passed numeric range checks but
        # did not denote the promised integer dyadic precision.
        cases = [
            {"weight_bits": 1.5}, {"weight_bits": True}, {"weight_bits": 41},
            {"hidden": True}, {"hidden": 4.0}, {"hidden": 0},
            {"epochs": 2.5}, {"batch_size": 0}, {"seed": -1}, {"seed": True},
            {"learning_rate": float("nan")}, {"learning_rate": float("inf")},
            {"learning_rate": True}, {"learning_rate": "0.1"},
            {"l2": float("nan")}, {"l2": float("inf")}, {"l2": -1},
        ]
        with patch("selective_he.training.load_role") as loader:
            for update in cases:
                with self.subTest(update=update), self.assertRaises(ValueError):
                    train_mlp("must-not-read", "must-not-write", **update)
            loader.assert_not_called()

    def test_updates_read_train_only_and_reports_follow_freezing(self):
        roles, events = tiny_roles(), []

        def loader(directory, role):
            events.append(role)
            self.assertNotEqual(role, "test")
            if role in {"dev", "val"}:
                self.assertIn("frozen", events)
            x, y, meta = roles[role]
            return x.copy(), y.copy(), deepcopy(meta)

        def freeze_model(*args, **kwargs):
            result = Model(*args, **kwargs)
            events.append("frozen")
            return result

        with tempfile.TemporaryDirectory() as directory:
            with patch("selective_he.training.load_role", side_effect=loader), \
                    patch("selective_he.training.Model", side_effect=freeze_model):
                model, report = train_mlp("fixture", directory, hidden=4, epochs=3, batch_size=13, weight_bits=10)
            self.assertEqual(events, ["train", "frozen", "train", "dev", "val"])
            self.assertEqual(report["history"][-1]["epoch"], 3)
            self.assertFalse(report["test_used"])
            self.assertEqual(set(report["metrics"]), {"train", "dev", "val"})
            for row in model.w1 + model.w2:
                self.assertTrue(all((value * (1 << 10)).denominator == 1 for value in row))
            self.assertTrue(all((value * (1 << 10)).denominator == 1 for value in model.b1 + model.b2))
            saved = Model.from_dict(load_json(Path(directory) / "model.json"))
            self.assertEqual(saved.model_id, model.model_id)
            self.assertEqual(report["model_id"], model.model_id)
            self.assertEqual(load_json(Path(directory) / "training.json"), report)

    def test_same_seed_and_training_rows_freeze_identical_models_despite_changed_holdouts(self):
        roles = tiny_roles()

        def loader(directory, role):
            x, y, meta = roles[role]
            return x.copy(), y.copy(), deepcopy(meta)

        with tempfile.TemporaryDirectory() as directory, patch("selective_he.training.load_role", side_effect=loader):
            base = Path(directory)
            first, _ = train_mlp("fixture", base / "a", hidden=4, epochs=4, seed=22)
            repeated, _ = train_mlp("fixture", base / "b", hidden=4, epochs=4, seed=22)
            self.assertEqual(first.model_id, repeated.model_id)
            for role in ["dev", "val"]:
                x, y, meta = roles[role]
                roles[role] = (-x, (y + 1) % 3, meta)
            changed_holdouts, _ = train_mlp("fixture", base / "c", hidden=4, epochs=4, seed=22)
            self.assertEqual(first.model_id, changed_holdouts.model_id)
            changed_seed, _ = train_mlp("fixture", base / "d", hidden=4, epochs=4, seed=23)
            self.assertNotEqual(first.w1, changed_seed.w1)
            self.assertNotEqual(first.model_id, changed_seed.model_id)


class PolynomialProfileTests(unittest.TestCase):
    def setUp(self):
        self.model = Model(
            [[0, 0], [1, 0], [1, -1], [0, 0], [0, 0]],
            [-2, 2, 0, 0, "1/3"],
            [[1, 1, 1, 1, 1], [0, 0, 0, 0, 0]], [0, 1], [-1, -2], [2, 1],
        )

    def test_positive_negative_zero_and_point_ranges_use_exact_relu_formulas(self):
        profile, report = fit_profile(self.model, degree=3, coefficient_bits=12, grid_points=65)
        zero, identity = (F(0),) * 4, (F(0), F(1), F(0), F(0))
        self.assertEqual(profile.coefficients[0], zero)
        self.assertEqual(profile.coefficients[1], identity)
        self.assertEqual(profile.coefficients[3], zero)
        self.assertEqual(profile.coefficients[4], identity)
        self.assertEqual(report["preactivation_intervals"][2], {"lower": "-2/1", "upper": "4/1"})
        certificate = verify_box(self.model, profile, subdivisions=0)
        for index in [0, 1, 3, 4]:
            self.assertEqual(certificate.residual_lower[index], 0)
            self.assertEqual(certificate.residual_upper[index], 0)

    def test_profile_grid_and_degree_settings_require_valid_integers(self):
        for update in [
            {"coefficient_bits": 12.5}, {"coefficient_bits": True},
            {"coefficient_bits": 0}, {"coefficient_bits": 49},
            {"degree": 2.0}, {"degree": True}, {"degree": 0}, {"degree": 13},
            {"grid_points": 65.5}, {"grid_points": True}, {"grid_points": 2},
        ]:
            with self.subTest(update=update), self.assertRaises(ValueError):
                fit_profile(self.model, **update)

    def test_fitted_coefficients_are_frozen_before_verification_and_keep_identity(self):
        profile, report = fit_profile(self.model, degree=3, coefficient_bits=12, grid_points=65)
        repeated, _ = fit_profile(self.model, degree=3, coefficient_bits=12, grid_points=65)
        self.assertEqual(profile.profile_id, repeated.profile_id)
        self.assertEqual(profile.model_id, self.model.model_id)
        self.assertTrue(all((value * (1 << 12)).denominator == 1
                            for row in profile.coefficients for value in row))
        self.assertTrue(report["fitting_is_not_certification"])
        self.assertEqual(report["profile_id"], profile.profile_id)
        self.assertEqual(report["model_id"], self.model.model_id)
        self.assertEqual(profile.execution_evidence, "ASSUMED")
        certificate = verify_box(self.model, profile, subdivisions=1)
        self.assertEqual(certificate.to_dict()["evidence"], "VERIFIED_APPROXIMATION")
        self.assertFalse(certificate.to_dict()["execution_error_included"])
        points = [[F(-1), F(-2)], [F(0), F(0)], [F(2), F(1)], [F("1/2"), F("-1/2")]]
        floating = polynomial_float(self.model, profile, points)
        for index, point in enumerate(points):
            exact = eval_polynomial(self.model, profile, point)
            np.testing.assert_allclose(floating[index], np.array(exact, dtype=float), rtol=0, atol=1e-12)
            reference = eval_reference(self.model, point)
            discrepancy = (reference[0] - reference[1]) - (exact[0] - exact[1])
            self.assertLessEqual(certificate.pair_lower[0][1], discrepancy)
            self.assertLessEqual(discrepancy, certificate.pair_upper[0][1])


if __name__ == "__main__":
    unittest.main()
