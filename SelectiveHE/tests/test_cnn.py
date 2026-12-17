"""Optional CNN expansion/training tests; NumPy is required for this extension.

The exact equality tests exercise independently indexed native CNN and expanded
MLP evaluators. Finite-difference tests check the shared convolution and pooling
gradients. Neither test style constitutes a CKKS performance/error benchmark.
"""

from copy import deepcopy
from fractions import Fraction
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from selective_he.cnn import (
    FrozenCNN, freeze_cnn, expand_cnn, cnn_reference_float, cnn_reference_exact,
    train_cnn, _patches, _forward_patches, _loss_and_gradients,
)
from selective_he.exact import F, load_json
from selective_he.model import Model, eval_reference
from selective_he.training import reference_float, fit_profile
from selective_he.verify import verify_box


def example_cnn(channels=2, seed=15):
    rng = np.random.default_rng(seed)
    return freeze_cnn(
        rng.normal(0, .3, (channels, 3, 3)), rng.normal(0, .2, channels),
        rng.normal(0, .4, (10, channels * 9)), rng.normal(0, .1, 10),
        weight_bits=8, name=f"test-cnn-{channels}",
    )


def fake_roles(seed=17):
    """Small local fixture using OptDigits' shape/grid, not a benchmark dataset."""
    rng = np.random.default_rng(seed)
    meta = {"schema": "selective-he/dataset-v1", "name": "optdigits",
            "preprocess_id": "optdigits-div16-v1", "lower": [0] * 64,
            "upper": [1] * 64, "class_labels": [str(i) for i in range(10)],
            "test_fixture": True}
    roles = {}
    for role, n in [("train", 40), ("dev", 10), ("val", 10)]:
        x = rng.integers(0, 17, (n, 64)).astype(float) / 16
        y = np.arange(n, dtype=np.int64) % 10
        # A weak trainable pattern is enough to exercise nonzero updates.
        x[:, 0] = y / 16
        roles[role] = (x, y, deepcopy(meta))
    return roles


class CNNExpansionTests(unittest.TestCase):
    def test_default_channel_count_gives_144_relu_units(self):
        cnn = example_cnn(4)
        model = expand_cnn(cnn)
        self.assertEqual(model.input_dim, 64)
        self.assertEqual(model.hidden_dim, 144)
        self.assertEqual(model.n_classes, 10)
        self.assertEqual(model.model_id, cnn.model_id)
        self.assertEqual(model.preprocess_id, "optdigits-div16-v1")
        self.assertEqual(model.lower, (F(0),) * 64)
        self.assertEqual(model.upper, (F(1),) * 64)

    def test_shared_kernel_positions_and_pooling_quarters_are_exact(self):
        cnn = example_cnn(2)
        model = expand_cnn(cnn)
        for channel in range(cnn.channels):
            for row in range(6):
                for col in range(6):
                    unit = channel * 36 + row * 6 + col
                    support = {(row + kr) * 8 + col + kc for kr in range(3) for kc in range(3)}
                    self.assertTrue(all(value == 0 for index, value in enumerate(model.w1[unit])
                                        if index not in support))
                    self.assertEqual(model.b1[unit], cnn.conv_bias[channel])
                    for kr in range(3):
                        for kc in range(3):
                            self.assertEqual(model.w1[unit][(row + kr) * 8 + col + kc],
                                             cnn.kernel[channel][kr][kc])
                    pooled = channel * 9 + (row // 2) * 3 + col // 2
                    for output in range(10):
                        self.assertEqual(model.w2[output][unit], cnn.head[output][pooled] / 4)

    def test_independent_exact_native_and_expanded_evaluators_agree(self):
        cnn = example_cnn(2)
        model = expand_cnn(cnn)
        rng = np.random.default_rng(44)
        vectors = [[F(0)] * 64, [F(1)] * 64]
        vectors += [[Fraction(int(v), 16) for v in rng.integers(0, 17, 64)] for _ in range(4)]
        # A non-pixel rational input checks continuous-box semantics as well.
        vectors += [[Fraction((i * 7) % 19, 19) for i in range(64)]]
        for point in vectors:
            self.assertEqual(cnn_reference_exact(cnn, point), eval_reference(model, point))

    def test_native_float_matches_expansion_and_exact_values(self):
        cnn = example_cnn(3)
        rng = np.random.default_rng(91)
        x = rng.integers(0, 17, (7, 64)).astype(float) / 16
        native = cnn_reference_float(cnn, x)
        expanded = reference_float(expand_cnn(cnn), x)
        np.testing.assert_allclose(native, expanded, rtol=0, atol=1e-12)
        exact = np.array([cnn_reference_exact(cnn, row) for row in x], dtype=float)
        np.testing.assert_allclose(native, exact, rtol=0, atol=1e-12)
        self.assertEqual(cnn_reference_float(cnn, x[0]).shape, (10,))
        self.assertEqual(cnn_reference_float(cnn, np.empty((0, 64))).shape, (0, 10))

    def test_quantization_ties_to_even_and_grid_are_exact(self):
        kernel = np.zeros((1, 3, 3))
        kernel[0, 0] = [.125, .375, -.125]
        cnn = freeze_cnn(kernel, [-.375], np.zeros((10, 9)), np.zeros(10), weight_bits=2)
        self.assertEqual(cnn.kernel[0][0], (F(0), F("1/2"), F(0)))
        self.assertEqual(cnn.conv_bias, (F("-1/2"),))
        model = expand_cnn(cnn)
        self.assertTrue(all((v * 4).denominator == 1 for row in model.w1 for v in row))
        self.assertTrue(all((v * 16).denominator == 1 for row in model.w2 for v in row))

    def test_native_record_roundtrip_and_model_binding(self):
        cnn = example_cnn(1)
        record = cnn.to_dict()
        restored = FrozenCNN.from_dict(record)
        self.assertEqual(restored, cnn)
        self.assertEqual(restored.model_id, cnn.model_id)
        self.assertEqual(Model.from_dict(expand_cnn(cnn).to_dict()).model_id, cnn.model_id)
        changed = deepcopy(record)
        changed["kernel"][0][0][0] = "0/1"
        with self.assertRaises(ValueError):
            FrozenCNN.from_dict(changed)
        changed = deepcopy(record)
        changed["architecture"]["pooling"] = "max"
        with self.assertRaises(ValueError):
            FrozenCNN.from_dict(changed)
        changed = deepcopy(record)
        changed["weight_bits"] = 0
        with self.assertRaises(ValueError):
            FrozenCNN.from_dict(changed)

    def test_invalid_shapes_preprocessing_and_nonfinite_inputs(self):
        parameters = dict(kernel=np.ones((1, 3, 3)), conv_bias=[0],
                          head=np.zeros((10, 9)), head_bias=np.zeros(10))
        for update in [
            {"kernel": np.ones((1, 2, 3))}, {"conv_bias": [0, 0]},
            {"head": np.zeros((9, 9))}, {"head": np.zeros((10, 8))},
            {"head_bias": np.zeros(9)}, {"preprocess_id": "other-normalization"},
            {"lower": [-1] * 64}, {"upper": [1] * 63},
            {"weight_bits": -1}, {"weight_bits": True},
        ]:
            with self.subTest(update=list(update)), self.assertRaises(ValueError):
                freeze_cnn(**{**parameters, **update})
        cnn = freeze_cnn(**parameters)
        for point in [np.zeros(63), np.zeros((2, 8, 8)), np.full((1, 64), np.nan), np.full(64, np.inf)]:
            with self.assertRaises(ValueError):
                cnn_reference_float(cnn, point)
        with self.assertRaises(ValueError):
            cnn_reference_exact(cnn, [0] * 63)

    def test_existing_polynomial_fit_and_verifier_accept_expansion(self):
        cnn = example_cnn(1)
        model = expand_cnn(cnn)
        profile, _ = fit_profile(model, degree=2)
        certificate = verify_box(model, profile, subdivisions=0)
        self.assertEqual(certificate.model_id, cnn.model_id)
        self.assertEqual(certificate.profile_id, profile.profile_id)
        self.assertEqual(len(certificate.residual_lower), 36)
        self.assertEqual(len(certificate.pair_abs), 10)


class CNNGradientTests(unittest.TestCase):
    def test_shared_convolution_and_pooling_gradients_match_finite_differences(self):
        rng = np.random.default_rng(123)
        patches = _patches(rng.uniform(.1, .9, (3, 64)))
        parameters = [rng.normal(0, .08, (2, 3, 3)), np.array([1.0, -1.0]),
                      rng.normal(0, .1, (10, 18)), rng.normal(0, .1, 10)]
        labels = np.array([0, 4, 9])
        _, z, _ = _forward_patches(patches, parameters)
        self.assertGreater(np.min(np.abs(z)), .1)  # Stay away from ReLU kinks.
        loss, gradients, _ = _loss_and_gradients(patches, labels, parameters, l2=.03)
        self.assertTrue(np.isfinite(loss))
        epsilon = 1e-6
        choices = {
            0: [(0, 0, 0), (0, 1, 2), (1, 2, 1)],
            1: [(0,), (1,)],
            2: [(0, 0), (4, 8), (9, 17)],
            3: [(0,), (4,), (9,)],
        }
        for number, indices in choices.items():
            for index in indices:
                original = parameters[number][index]
                parameters[number][index] = original + epsilon
                upper, _, _ = _loss_and_gradients(patches, labels, parameters, l2=.03)
                parameters[number][index] = original - epsilon
                lower, _, _ = _loss_and_gradients(patches, labels, parameters, l2=.03)
                parameters[number][index] = original
                numerical = (upper - lower) / (2 * epsilon)
                with self.subTest(parameter=number, index=index):
                    self.assertAlmostEqual(gradients[number][index], numerical, delta=2e-8)

    def test_loss_is_stable_for_large_finite_logits(self):
        parameters = [np.zeros((1, 3, 3)), np.zeros(1), np.zeros((10, 9)),
                      np.arange(10, dtype=float) * 1000]
        objective, gradients, _ = _loss_and_gradients(_patches(np.zeros((2, 64))),
                                                     np.array([0, 9]), parameters)
        self.assertTrue(np.isfinite(objective))
        self.assertTrue(all(np.isfinite(g).all() for g in gradients))


class CNNTrainingTests(unittest.TestCase):
    def test_train_only_updates_and_post_freeze_reporting(self):
        roles = fake_roles()
        events = []

        def loader(directory, role):
            events.append(role)
            self.assertNotEqual(role, "test")
            if role in {"dev", "val"}:
                self.assertIn("frozen", events)
            x, y, meta = roles[role]
            return x.copy(), y.copy(), deepcopy(meta)

        def freezer(*args, **kwargs):
            result = freeze_cnn(*args, **kwargs)
            events.append("frozen")
            return result

        with tempfile.TemporaryDirectory() as directory:
            with patch("selective_he.cnn.load_role", side_effect=loader), \
                    patch("selective_he.cnn.freeze_cnn", side_effect=freezer):
                model, report = train_cnn("fixture", directory, channels=1, epochs=3,
                                          batch_size=13, seed=8, weight_bits=12)
            self.assertEqual(events, ["train", "frozen", "train", "dev", "val"])
            self.assertFalse(report["test_used"])
            self.assertFalse(report["he_benchmark_performed_by_training"])
            self.assertEqual(report["configuration"]["epochs"], 3)
            self.assertEqual(report["history"][-1]["epoch"], 3)
            self.assertEqual(set(report["metrics"]), {"train", "dev", "val"})
            saved = FrozenCNN.from_dict(load_json(Path(directory) / "cnn.json"))
            self.assertEqual(saved.model_id, model.model_id)
            self.assertEqual(load_json(Path(directory) / "model.json")["model_id"], model.model_id)
            self.assertEqual(load_json(Path(directory) / "training.json"), report)
            for metric in report["metrics"].values():
                self.assertLess(metric["native_expanded_max_abs_logit_difference"], 1e-12)

    def test_dev_and_val_changes_do_not_change_frozen_model(self):
        roles = fake_roles()

        def loader(directory, role):
            x, y, meta = roles[role]
            return x.copy(), y.copy(), deepcopy(meta)

        with tempfile.TemporaryDirectory() as directory, patch("selective_he.cnn.load_role", side_effect=loader):
            first, _ = train_cnn("fixture", Path(directory) / "first", channels=1, epochs=2, seed=9)
            for role in ["dev", "val"]:
                x, y, meta = roles[role]
                roles[role] = (1 - x, (y + 5) % 10, meta)
            second, _ = train_cnn("fixture", Path(directory) / "second", channels=1, epochs=2, seed=9)
            self.assertEqual(first.model_id, second.model_id)

    def test_unsupported_dataset_and_bad_config_are_rejected(self):
        roles = fake_roles()
        bad = deepcopy(roles["train"])
        bad[2]["name"] = "pendigits"
        with tempfile.TemporaryDirectory() as directory, patch("selective_he.cnn.load_role", return_value=bad):
            with self.assertRaises(ValueError):
                train_cnn("fixture", directory)
            for update in [{"channels": 0}, {"epochs": True}, {"batch_size": -1},
                           {"learning_rate": float("nan")}, {"learning_rate": 0},
                           {"l2": float("inf")}, {"l2": -1}, {"weight_bits": 41}, {"seed": -1}]:
                with self.subTest(update=update), self.assertRaises(ValueError):
                    train_cnn("fixture", directory, **update)


if __name__ == "__main__":
    unittest.main()
