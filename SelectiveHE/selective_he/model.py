"""Frozen one-hidden-layer mathematical models and exact evaluators.

The reference has shared affine maps around a ReLU layer. A profile replaces
only that layer with fixed per-unit polynomials. These mathematical objects are
different from an actual decoded CKKS execution. The profile's eta field records
an execution premise; this module does not prove that premise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import re
from typing import Any

from .exact import F, fs, fingerprint


def _vector(values, label: str) -> tuple[Fraction, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{label} must be a sequence of numbers")
    try:
        return tuple(F(v) for v in values)
    except TypeError as exc:
        raise ValueError(f"{label} must be a sequence of numbers") from exc


def _matrix(values, label: str) -> tuple[tuple[Fraction, ...], ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{label} must be a matrix")
    try:
        return tuple(_vector(row, label) for row in values)
    except TypeError as exc:
        raise ValueError(f"{label} must be a matrix") from exc


def _nonempty_string(value, label):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a nonempty string")


def _hash(value, label):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"{label} must be a lowercase SHA256 identifier")


@dataclass(frozen=True)
class Model:
    w1: Any
    b1: Any
    w2: Any
    b2: Any
    lower: Any
    upper: Any
    class_labels: Any = None
    preprocess_id: str = "identity-v1"
    name: str = "model"
    _model_id: str = field(init=False, repr=False)

    def __post_init__(self):
        for name in ("w1", "w2"):
            object.__setattr__(self, name, _matrix(getattr(self, name), name))
        for name in ("b1", "b2", "lower", "upper"):
            object.__setattr__(self, name, _vector(getattr(self, name), name))
        _nonempty_string(self.preprocess_id, "preprocess_id")
        _nonempty_string(self.name, "name")
        d, h, k = len(self.lower), len(self.w1), len(self.w2)
        if d < 1 or h < 1 or k < 2:
            raise ValueError("Model needs inputs, hidden units, and at least two classes")
        if len(self.upper) != d or any(a > b for a, b in zip(self.lower, self.upper)):
            raise ValueError("Model lower/upper domain bounds are inconsistent")
        if len(self.b1) != h or any(len(row) != d for row in self.w1):
            raise ValueError("w1 must have shape hidden x input and b1 length hidden")
        if len(self.b2) != k or any(len(row) != h for row in self.w2):
            raise ValueError("w2 must have shape classes x hidden and b2 length classes")
        if isinstance(self.class_labels, (str, bytes)):
            raise ValueError("class_labels must be a sequence of labels, not a string")
        try:
            labels = tuple(str(i) for i in range(k)) if self.class_labels is None else tuple(self.class_labels)
        except TypeError as exc:
            raise ValueError("class_labels must be a sequence of labels") from exc
        if len(labels) != k or any(not isinstance(x, str) or not x for x in labels):
            raise ValueError("class_labels must contain one nonempty string per class")
        if len(set(labels)) != k:
            raise ValueError("Class labels must be unique")
        object.__setattr__(self, "class_labels", labels)
        object.__setattr__(self, "_model_id", fingerprint(self._payload()))

    @property
    def input_dim(self):
        return len(self.lower)

    @property
    def hidden_dim(self):
        return len(self.w1)

    @property
    def n_classes(self):
        return len(self.w2)

    @property
    def model_id(self):
        return self._model_id

    def _payload(self):
        return {
            "schema": "selective-he/model-v1", "name": self.name,
            "preprocess_id": self.preprocess_id, "class_labels": list(self.class_labels),
            "w1": [[fs(v) for v in row] for row in self.w1],
            "b1": [fs(v) for v in self.b1],
            "w2": [[fs(v) for v in row] for row in self.w2],
            "b2": [fs(v) for v in self.b2],
            "lower": [fs(v) for v in self.lower],
            "upper": [fs(v) for v in self.upper],
        }

    def to_dict(self):
        return {**self._payload(), "model_id": self.model_id}

    @classmethod
    def from_dict(cls, obj):
        if not isinstance(obj, dict) or obj.get("schema") != "selective-he/model-v1":
            raise ValueError("Unsupported model schema")
        fields = {"w1", "b1", "w2", "b2", "lower", "upper", "class_labels", "preprocess_id", "name"}
        if set(obj) - fields - {"schema", "model_id"}:
            raise ValueError("Unknown fields in model record")
        try:
            result = cls(**{key: obj[key] for key in fields if key in obj})
        except TypeError as exc:
            raise ValueError("Missing model fields") from exc
        if "model_id" in obj and obj["model_id"] != result.model_id:
            raise ValueError("Model identity does not match its coefficients/contract")
        return result


@dataclass(frozen=True)
class Profile:
    model_id: str
    coefficients: Any
    eta: Any
    name: str = "profile"
    execution_evidence: str = "ASSUMED"
    execution_model_id: str = "uninstantiated"
    _profile_id: str = field(init=False, repr=False)

    def __post_init__(self):
        _hash(self.model_id, "model_id")
        for key in ("name", "execution_evidence", "execution_model_id"):
            _nonempty_string(getattr(self, key), key)
        coefficients = _matrix(self.coefficients, "coefficients")
        if not coefficients or any(not row for row in coefficients):
            raise ValueError("Every hidden unit needs a nonempty polynomial")
        object.__setattr__(self, "coefficients", coefficients)
        object.__setattr__(self, "eta", F(self.eta))
        if self.eta < 0:
            raise ValueError("The execution allowance eta must be nonnegative")
        object.__setattr__(self, "_profile_id", fingerprint(self._payload()))

    @property
    def profile_id(self):
        return self._profile_id

    def _payload(self):
        return {
            "schema": "selective-he/profile-v1", "model_id": self.model_id,
            "name": self.name,
            "coefficients": [[fs(v) for v in row] for row in self.coefficients],
            "eta": fs(self.eta), "execution_evidence": self.execution_evidence,
            "execution_model_id": self.execution_model_id,
        }

    def to_dict(self):
        return {**self._payload(), "profile_id": self.profile_id}

    @classmethod
    def from_dict(cls, obj):
        if not isinstance(obj, dict) or obj.get("schema") != "selective-he/profile-v1":
            raise ValueError("Unsupported profile schema")
        fields = {"model_id", "coefficients", "eta", "name", "execution_evidence", "execution_model_id"}
        if set(obj) - fields - {"schema", "profile_id"}:
            raise ValueError("Unknown fields in profile record")
        try:
            result = cls(**{key: obj[key] for key in fields if key in obj})
        except TypeError as exc:
            raise ValueError("Missing profile fields") from exc
        if "profile_id" in obj and obj["profile_id"] != result.profile_id:
            raise ValueError("Profile identity does not match its coefficients/premises")
        return result


def validate_profile(model: Model, profile: Profile) -> None:
    if model.model_id != profile.model_id:
        raise ValueError("Profile belongs to another reference model")
    if len(profile.coefficients) != model.hidden_dim:
        raise ValueError("Polynomial count does not match hidden-unit count")


def canonical_input(model: Model, x) -> tuple[Fraction, ...]:
    result = _vector(x, "input")
    if len(result) != model.input_dim:
        raise ValueError("Input dimension does not match model")
    return result


def polynomial_value(coefficients, x) -> Fraction:
    value = F(0)
    point = F(x)
    for coefficient in reversed(coefficients):
        value = value * point + F(coefficient)
    return value


def _affine(matrix, bias, vector):
    return [b + sum((w * x for w, x in zip(row, vector)), F(0))
            for row, b in zip(matrix, bias)]


def eval_reference(model: Model, x) -> list[Fraction]:
    point = canonical_input(model, x)
    hidden = [max(F(0), v) for v in _affine(model.w1, model.b1, point)]
    return _affine(model.w2, model.b2, hidden)


def eval_polynomial(model: Model, profile: Profile, x) -> list[Fraction]:
    validate_profile(model, profile)
    point = canonical_input(model, x)
    preactivation = _affine(model.w1, model.b1, point)
    hidden = [polynomial_value(c, z) for c, z in zip(profile.coefficients, preactivation)]
    return _affine(model.w2, model.b2, hidden)


def argmax_exact(scores) -> int:
    values = _vector(scores, "scores")
    if not values:
        raise ValueError("Cannot choose a class from an empty score vector")
    return max(range(len(values)), key=values.__getitem__)
