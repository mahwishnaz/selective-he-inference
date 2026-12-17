"""Optional small OptDigits CNN, with an exact one-hidden-layer expansion.

Architecture: one 3x3 valid convolution (cross-correlation), ReLU, nonoverlapping
2x2 average pooling, and a ten-class linear head. An 8x8 image produces 6x6
preactivations per channel; four channels therefore produce 144 ReLU units.

Only training rows drive Adam updates. The epoch count and learning-rate schedule
are fixed in advance. Development and validation rows are read only after all
parameters have been frozen to exact dyadics. Official test rows are never read
by ``train_cnn``.

The shared kernels expand into sparse rows of the existing Model.w1. Pooling is
linear, so each head weight contributes exactly one quarter to each of four
Model.w2 entries. This preserves the mathematical function, not an optimized HE
implementation. The generic expanded HE circuit repeats overlapping work and is
inefficient; a CNN HE benchmark is NOT presumed to have been run by this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
import math
import time
from typing import Any

import numpy as np

from .data import load_role
from .exact import F, fs, fingerprint, save_json
from .model import Model, _matrix, _vector
from .training import reference_float


_SIDE = 8
_KERNEL_SIDE = 3
_CONV_SIDE = 6
_POOL_SIDE = 3
_CLASSES = 10
_PREPROCESS_ID = "optdigits-div16-v1"


def _architecture(channels):
    return {
        "input_shape": [1, 8, 8], "convolution_channels": channels,
        "kernel_size": [3, 3], "convolution_stride": 1,
        "convolution_padding": "valid", "convolution_operation": "cross-correlation",
        "activation": "relu", "pooling": "average", "pool_size": [2, 2],
        "pool_stride": [2, 2], "flatten_order": "channel,row,column",
        "head_outputs": 10, "expanded_hidden_units": channels * 36,
    }


def _integer(value, label, minimum=1, maximum=None):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{label} must be <= {maximum}")
    return value


def _kernel_tensor(values):
    if isinstance(values, (str, bytes)):
        raise ValueError("kernel must have shape channels x 3 x 3")
    try:
        result = tuple(_matrix(channel, "kernel") for channel in values)
    except TypeError as exc:
        raise ValueError("kernel must have shape channels x 3 x 3") from exc
    if not result or any(len(channel) != 3 or any(len(row) != 3 for row in channel)
                         for channel in result):
        raise ValueError("kernel must have shape channels x 3 x 3")
    return result


@dataclass(frozen=True)
class FrozenCNN:
    """Immutable exact CNN view of the same function stored in an expanded Model.

    ``kernel`` has shape (channels,3,3); ``head`` has shape (10,channels*9).
    Flattening is channel, then pooled row, then pooled column. All parameters
    must lie on the declared 2**(-weight_bits) grid. ``freeze_cnn`` performs the
    explicit round-to-nearest, ties-to-even step before creating this object.
    """

    kernel: Any
    conv_bias: Any
    head: Any
    head_bias: Any
    lower: Any
    upper: Any
    class_labels: Any = None
    preprocess_id: str = _PREPROCESS_ID
    name: str = "optdigits-cnn"
    weight_bits: int = 16
    _model: Model = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        _integer(self.weight_bits, "weight_bits", minimum=0, maximum=40)
        kernel = _kernel_tensor(self.kernel)
        conv_bias = _vector(self.conv_bias, "conv_bias")
        head = _matrix(self.head, "head")
        head_bias = _vector(self.head_bias, "head_bias")
        lower, upper = _vector(self.lower, "lower"), _vector(self.upper, "upper")
        channels = len(kernel)
        if len(conv_bias) != channels:
            raise ValueError("One convolution bias is required per channel")
        if len(head) != 10 or any(len(row) != channels * 9 for row in head) or len(head_bias) != 10:
            raise ValueError("The head must have shape 10 x (channels*9), with ten biases")
        if len(lower) != 64 or len(upper) != 64:
            raise ValueError("The CNN expects a 64-coordinate 8x8 input")
        if self.preprocess_id != _PREPROCESS_ID or any(v != 0 for v in lower) or any(v != 1 for v in upper):
            raise ValueError("This CNN extension requires OptDigits division-by-16 preprocessing and [0,1]^64")
        scale = 1 << self.weight_bits
        parameters = [v for channel in kernel for row in channel for v in row]
        parameters += list(conv_bias) + [v for row in head for v in row] + list(head_bias)
        if any((v * scale).denominator != 1 for v in parameters):
            raise ValueError("Frozen CNN parameters do not lie on the declared dyadic grid")
        for key, value in [("kernel", kernel), ("conv_bias", conv_bias), ("head", head),
                           ("head_bias", head_bias), ("lower", lower), ("upper", upper)]:
            object.__setattr__(self, key, value)
        # Model performs the shared label/name validation and determines the
        # identity consumed by the existing profile, verifier, and client code.
        model = _expand_parameters(self)
        object.__setattr__(self, "class_labels", model.class_labels)
        object.__setattr__(self, "_model", model)

    @property
    def channels(self):
        return len(self.kernel)

    @property
    def model_id(self):
        return self._model.model_id

    def float_parameters(self):
        """Return fresh float64 arrays; the authoritative parameters stay exact."""
        return [np.array(value, dtype=np.float64) for value in
                (self.kernel, self.conv_bias, self.head, self.head_bias)]

    def to_dict(self):
        return {
            "schema": "selective-he/cnn-v1", "architecture": _architecture(self.channels),
            "model_id": self.model_id, "name": self.name,
            "preprocess_id": self.preprocess_id, "weight_bits": self.weight_bits,
            "class_labels": list(self.class_labels),
            "lower": [fs(v) for v in self.lower], "upper": [fs(v) for v in self.upper],
            "kernel": [[[fs(v) for v in row] for row in channel] for channel in self.kernel],
            "conv_bias": [fs(v) for v in self.conv_bias],
            "head": [[fs(v) for v in row] for row in self.head],
            "head_bias": [fs(v) for v in self.head_bias],
        }

    @classmethod
    def from_dict(cls, obj):
        fields = {"kernel", "conv_bias", "head", "head_bias", "lower", "upper",
                  "class_labels", "preprocess_id", "name", "weight_bits"}
        if not isinstance(obj, dict) or set(obj) != fields | {"schema", "architecture", "model_id"}:
            raise ValueError("Malformed frozen CNN record")
        if obj["schema"] != "selective-he/cnn-v1":
            raise ValueError("Unsupported frozen CNN schema")
        result = cls(**{key: obj[key] for key in fields})
        if obj["architecture"] != _architecture(result.channels):
            raise ValueError("Frozen CNN architecture metadata does not match its parameters")
        if obj["model_id"] != result.model_id:
            raise ValueError("Frozen CNN and expanded model identities do not match")
        return result


def _expand_parameters(cnn):
    """Algebraic expansion; hidden index = channel*36 + conv_row*6 + conv_col."""
    hidden = cnn.channels * 36
    w1 = [[F(0) for _ in range(64)] for _ in range(hidden)]
    b1 = [F(0) for _ in range(hidden)]
    w2 = [[F(0) for _ in range(hidden)] for _ in range(10)]
    for channel in range(cnn.channels):
        for row in range(6):
            for col in range(6):
                unit = channel * 36 + row * 6 + col
                b1[unit] = cnn.conv_bias[channel]
                for kr in range(3):
                    for kc in range(3):
                        feature = (row + kr) * 8 + col + kc
                        w1[unit][feature] = cnn.kernel[channel][kr][kc]
                pooled_feature = channel * 9 + (row // 2) * 3 + col // 2
                for output in range(10):
                    # Average pooling is absorbed exactly, with no new rounding.
                    w2[output][unit] = cnn.head[output][pooled_feature] / 4
    return Model(w1, b1, w2, cnn.head_bias, cnn.lower, cnn.upper,
                 class_labels=cnn.class_labels, preprocess_id=cnn.preprocess_id, name=cnn.name)


def expand_cnn(cnn: FrozenCNN) -> Model:
    """Return the exact frozen expansion consumed by the existing core APIs."""
    if not isinstance(cnn, FrozenCNN):
        raise ValueError("expand_cnn expects a FrozenCNN")
    return cnn._model


def freeze_cnn(kernel, conv_bias, head, head_bias, *, weight_bits=16,
               lower=None, upper=None, class_labels=None,
               preprocess_id=_PREPROCESS_ID, name="optdigits-cnn") -> FrozenCNN:
    """Round shared parameters once, then expand those exact same dyadics.

    Python's round(Fraction) implements nearest integer with ties to even.
    Multiplication by an integer power of two and the subsequent division are
    exact. This freezing step is model definition, not a verifier enclosure.
    """
    _integer(weight_bits, "weight_bits", minimum=0, maximum=40)
    scale = 1 << weight_bits

    def quantize(value):
        return Fraction(round(F(value) * scale), scale)

    kernel = _kernel_tensor(kernel)
    return FrozenCNN(
        kernel=tuple(tuple(tuple(quantize(v) for v in row) for row in channel) for channel in kernel),
        conv_bias=tuple(quantize(v) for v in _vector(conv_bias, "conv_bias")),
        head=tuple(tuple(quantize(v) for v in row) for row in _matrix(head, "head")),
        head_bias=tuple(quantize(v) for v in _vector(head_bias, "head_bias")),
        lower=[0] * 64 if lower is None else lower,
        upper=[1] * 64 if upper is None else upper,
        class_labels=[str(i) for i in range(10)] if class_labels is None else class_labels,
        preprocess_id=preprocess_id, name=name, weight_bits=weight_bits,
    )


def _inputs(x):
    values = np.asarray(x, dtype=np.float64)
    single = values.ndim == 1
    if single:
        values = values.reshape(1, -1)
    if values.ndim != 2 or values.shape[1] != 64 or not np.isfinite(values).all():
        raise ValueError("CNN input must be finite with shape (64,) or (n,64)")
    return values, single


def _patches(x):
    """Extract the 36 row-major 3x3 patches once; shape (n,36,9)."""
    images = x.reshape(len(x), 8, 8)
    windows = np.lib.stride_tricks.sliding_window_view(images, (3, 3), axis=(1, 2))
    return windows.reshape(len(x), 36, 9)


def _forward_patches(patches, parameters):
    kernel, conv_bias, head, head_bias = parameters
    n, channels = len(patches), len(kernel)
    z = (patches @ kernel.reshape(channels, 9).T).transpose(0, 2, 1).reshape(n, channels, 6, 6)
    z = z + conv_bias[None, :, None, None]
    activated = np.maximum(z, 0)
    pooled = activated.reshape(n, channels, 3, 2, 3, 2).mean(axis=(3, 5))
    features = pooled.reshape(n, channels * 9)
    logits = features @ head.T + head_bias
    return logits, z, features


def cnn_reference_float(cnn: FrozenCNN, x):
    """Native frozen-CNN float64 evaluation; not proof arithmetic.

    Input shape (64,) gives (10,); shape (n,64) gives (n,10). The continuous
    box is meaningful too: inputs need not lie on the original pixel grid.
    """
    if not isinstance(cnn, FrozenCNN):
        raise ValueError("cnn_reference_float expects a FrozenCNN")
    values, single = _inputs(x)
    result, _, _ = _forward_patches(_patches(values), cnn.float_parameters())
    return result[0] if single else result


def cnn_reference_exact(cnn: FrozenCNN, x):
    """Direct rational convolution/pooling evaluation of one input, for audits.

    This implementation does not call the expanded model evaluator, allowing
    tests to compare two independently indexed computations of the function.
    """
    point = _vector(x, "CNN input")
    if len(point) != 64:
        raise ValueError("CNN input must have 64 coordinates")
    features = []
    for channel in range(cnn.channels):
        hidden = []
        for row in range(6):
            hidden.append([])
            for col in range(6):
                value = cnn.conv_bias[channel] + sum(
                    (cnn.kernel[channel][kr][kc] * point[(row + kr) * 8 + col + kc]
                     for kr in range(3) for kc in range(3)), F(0))
                hidden[row].append(max(F(0), value))
        for row in range(3):
            for col in range(3):
                features.append(sum((hidden[2 * row + dr][2 * col + dc]
                                     for dr in range(2) for dc in range(2)), F(0)) / 4)
    return [bias + sum((weight * feature for weight, feature in zip(row, features)), F(0))
            for row, bias in zip(cnn.head, cnn.head_bias)]


def _loss_and_gradients(patches, labels, parameters, l2=0.0):
    """Mean cross-entropy + L2 objective and analytical shared-weight gradients."""
    kernel, conv_bias, head, head_bias = parameters
    logits, z, features = _forward_patches(patches, parameters)
    n, channels = len(labels), len(kernel)
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponential = np.exp(shifted)
    normalizer = exponential.sum(axis=1, keepdims=True)
    cross_entropy = float(np.mean(np.log(normalizer[:, 0]) - shifted[np.arange(n), labels]))
    objective = cross_entropy + 0.5 * l2 * float(np.sum(kernel * kernel) + np.sum(head * head))
    dl = exponential / normalizer
    dl[np.arange(n), labels] -= 1
    dl /= n
    dhead = dl.T @ features + l2 * head
    dhead_bias = dl.sum(axis=0)
    dpool = (dl @ head).reshape(n, channels, 3, 3)
    # Every 2x2 average gives each member exactly one quarter of its gradient.
    dh = np.repeat(np.repeat(dpool, 2, axis=2), 2, axis=3) / 4
    dz = dh * (z > 0)  # ReLU's chosen subgradient at zero is zero.
    dkernel = (dz.transpose(0, 2, 3, 1).reshape(n * 36, channels).T
               @ patches.reshape(n * 36, 9)).reshape(channels, 3, 3) + l2 * kernel
    dbias = dz.sum(axis=(0, 2, 3))
    return objective, [dkernel, dbias, dhead, dhead_bias], cross_entropy


def _validate_role(x, y, meta, role):
    if meta.get("name") != "optdigits" or meta.get("preprocess_id") != _PREPROCESS_ID:
        raise ValueError("train_cnn requires a prepared official OptDigits dataset")
    if meta.get("class_labels") != [str(i) for i in range(10)]:
        raise ValueError("OptDigits class labels must be 0 through 9 in order")
    if len(meta.get("lower", [])) != 64 or len(meta.get("upper", [])) != 64:
        raise ValueError("OptDigits manifest must describe 64 input coordinates")
    if any(F(v) != 0 for v in meta["lower"]) or any(F(v) != 1 for v in meta["upper"]):
        raise ValueError("OptDigits preprocessing domain must be [0,1]^64")
    x, single = _inputs(x)
    y = np.asarray(y)
    if single or y.ndim != 1 or len(x) != len(y) or not np.issubdtype(y.dtype, np.integer):
        raise ValueError(f"Malformed {role} features/labels")
    if (x < 0).any() or (x > 1).any() or not np.equal(x * 16, np.rint(x * 16)).all():
        raise ValueError("OptDigits features must be original pixels divided exactly by 16")
    if (y < 0).any() or (y >= 10).any() or (role == "train" and len(y) == 0):
        raise ValueError(f"Invalid {role} label range or empty training role")
    return x, y.astype(np.int64, copy=False)


def train_cnn(dataset_dir, output_dir, channels=4, epochs=100, batch_size=128,
              learning_rate=.01, l2=1e-4, seed=7, weight_bits=16):
    """Train a CPU NumPy CNN, freeze it, and return ``(expanded_model, report)``.

    Files: ``model.json`` for all existing downstream commands; ``cnn.json`` for
    the shared native view; ``training.json`` for configuration/provenance and
    post-freeze train/dev/val metrics. None contains an official-test result.
    """
    for value, label in [(channels, "channels"), (epochs, "epochs"), (batch_size, "batch_size")]:
        _integer(value, label)
    _integer(seed, "seed", minimum=0)
    _integer(weight_bits, "weight_bits", minimum=0, maximum=40)
    if isinstance(learning_rate, bool) or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite")
    if isinstance(l2, bool) or not math.isfinite(l2) or l2 < 0:
        raise ValueError("l2 must be nonnegative and finite")
    x, y, meta = load_role(dataset_dir, "train")
    x, y = _validate_role(x, y, meta, "train")
    patches = _patches(x)
    rng = np.random.default_rng(seed)
    parameters = [rng.normal(0, math.sqrt(2 / 9), (channels, 3, 3)), np.zeros(channels),
                  rng.normal(0, math.sqrt(1 / (channels * 9)), (10, channels * 9)), np.zeros(10)]
    moments = [np.zeros_like(p) for p in parameters]
    variances = [np.zeros_like(p) for p in parameters]
    history, step = [], 0
    start = time.perf_counter()
    for epoch in range(epochs):
        order, total = rng.permutation(len(x)), 0.0
        for offset in range(0, len(x), batch_size):
            ids = order[offset:offset + batch_size]
            objective, gradients, cross_entropy = _loss_and_gradients(patches[ids], y[ids], parameters, l2)
            if not math.isfinite(objective) or not all(np.isfinite(g).all() for g in gradients):
                raise RuntimeError("CNN training produced nonfinite loss or gradients")
            total += cross_entropy * len(ids)
            step += 1
            rate = learning_rate / (1 + .01 * epoch)
            for j, (parameter, gradient) in enumerate(zip(parameters, gradients)):
                moments[j] *= .9
                moments[j] += .1 * gradient
                variances[j] *= .999
                variances[j] += .001 * gradient * gradient
                parameter -= rate * (moments[j] / (1 - .9 ** step)) / (
                    np.sqrt(variances[j] / (1 - .999 ** step)) + 1e-8)
        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch == epochs - 1:
            history.append({"epoch": epoch + 1, "train_cross_entropy": total / len(x)})
    if not all(np.isfinite(p).all() for p in parameters):
        raise RuntimeError("CNN training produced nonfinite parameters")
    # The exact shared parameters are fixed BEFORE any dev/val access.
    cnn = freeze_cnn(*parameters, weight_bits=weight_bits, lower=meta["lower"], upper=meta["upper"],
                     class_labels=meta["class_labels"], preprocess_id=meta["preprocess_id"],
                     name=f'optdigits-cnn-{channels}-seed{seed}')
    model = expand_cnn(cnn)
    metrics = {}
    for role in ["train", "dev", "val"]:
        xr, yr, role_meta = load_role(dataset_dir, role)
        if role_meta != meta:
            raise ValueError("Dataset manifest changed between training and frozen-model reporting")
        xr, yr = _validate_role(xr, yr, role_meta, role)
        native = cnn_reference_float(cnn, xr)
        expanded = reference_float(model, xr)
        metrics[role] = {
            "n": len(yr),
            "floating_reference_accuracy": float(np.mean(np.argmax(native, axis=1) == yr)) if len(yr) else None,
            "expanded_floating_reference_accuracy": float(np.mean(np.argmax(expanded, axis=1) == yr)) if len(yr) else None,
            "native_expanded_max_abs_logit_difference": float(np.max(np.abs(native - expanded))) if len(yr) else None,
        }
    report = {
        "schema": "selective-he/training-v1", "model_id": model.model_id, "dataset": "optdigits",
        "dataset_manifest_sha256": fingerprint(meta), "architecture": _architecture(channels),
        "configuration": {"channels": channels, "epochs": epochs, "batch_size": batch_size,
                          "learning_rate": learning_rate, "l2": l2, "seed": seed, "weight_bits": weight_bits},
        "optimizer": {"name": "Adam", "beta1": .9, "beta2": .999, "epsilon": 1e-8,
                      "learning_rate_schedule": "learning_rate / (1 + 0.01 * zero_based_epoch)",
                      "l2": "0.5*l2*(squared kernel norm + squared head norm); biases unpenalized"},
        "seconds": time.perf_counter() - start, "history": history, "metrics": metrics,
        "reference_semantics": "shared kernel/head rounded once to exact dyadics; pooling absorbed exactly as head/4 in the expanded Model; metrics use NumPy arithmetic",
        "freeze_rounding": "nearest dyadic, ties to even; exact Fraction rounding of represented training values",
        "selection_rule": "fixed epochs; training rows only drive optimization; dev/val reporting occurs after freezing",
        "test_used": False, "numpy_version": np.__version__,
        "he_benchmark_performed_by_training": False,
        "he_caveat": "The generic expanded HE circuit repeats overlapping convolution work and is inefficient; no CNN HE performance or execution-error claim follows from this CPU training run.",
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / "model.json", model.to_dict())
    save_json(output_dir / "cnn.json", cnn.to_dict())
    save_json(output_dir / "training.json", report)
    return model, report
