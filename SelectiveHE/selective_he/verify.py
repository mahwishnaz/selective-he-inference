"""Exact whole-box approximation verification for the restricted starter model.

Soundness comes from affine box extrema, polynomial Bernstein enclosures, and
signed interval projection. Sampling is not used to establish any bound. The
result covers mathematical reference-versus-polynomial discrepancy only; it does
not prove the profile's CKKS execution-error allowance.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import comb

from .exact import F, fs
from .model import Model, Profile, polynomial_value, validate_profile, _vector


def _bernstein_once(coefficients, a, b):
    """Enclose one polynomial on one closed interval without subdivision.

    After z=a+(b-a)t, let c[m] be its power coefficients in t. The degree-d
    Bernstein coefficients are beta[i] = sum_{m<=i} c[m] C(i,m)/C(d,m).
    Nonnegative Bernstein basis functions sum to one on [0,1], so their minimum
    and maximum coefficients enclose the polynomial throughout the interval.
    """
    if a == b:
        value = polynomial_value(coefficients, a)
        return value, value
    d = len(coefficients) - 1
    transformed = []
    for m in range(d + 1):
        coefficient = sum(
            (coefficients[j] * comb(j, m) * a ** (j - m)
             for j in range(m, d + 1)), F(0)
        )
        transformed.append(coefficient * (b - a) ** m)
    beta = [sum((transformed[m] * Fraction(comb(i, m), comb(d, m))
                 for m in range(i + 1)), F(0)) for i in range(d + 1)]
    return min(beta), max(beta)


def bernstein_range(coefficients, lower, upper, subdivisions=0):
    """Return sound rational lower/upper bounds on the entire closed interval.

    ``subdivisions`` is the binary subdivision depth, not a sample count. Exact
    arithmetic means rounding cannot shrink an enclosure; it does not mean the
    enclosure equals the exact extrema. Depth is capped to prevent an accidental
    exponential workload in the introductory implementation.
    """
    coefficients = _vector(coefficients, "polynomial coefficients")
    if not coefficients:
        raise ValueError("A polynomial must have at least one coefficient")
    if isinstance(subdivisions, bool) or not isinstance(subdivisions, int) or not 0 <= subdivisions <= 12:
        raise ValueError("subdivisions must be an integer from 0 through 12")
    a, b = F(lower), F(upper)
    if a > b:
        raise ValueError("Polynomial interval lower endpoint exceeds upper endpoint")
    # Trailing exact zeros do not change the mathematical polynomial.
    while len(coefficients) > 1 and coefficients[-1] == 0:
        coefficients = coefficients[:-1]
    if subdivisions == 0 or a == b or len(coefficients) <= 2:
        return _bernstein_once(coefficients, a, b)
    midpoint = (a + b) / 2
    lo1, hi1 = bernstein_range(coefficients, a, midpoint, subdivisions - 1)
    lo2, hi2 = bernstein_range(coefficients, midpoint, b, subdivisions - 1)
    return min(lo1, lo2), max(hi1, hi2)


def _affine_interval(weights, lower, upper, bias=0):
    lo = hi = F(bias)
    for weight, a, b in zip(weights, lower, upper):
        if weight >= 0:
            lo += weight * a
            hi += weight * b
        else:
            lo += weight * b
            hi += weight * a
    return lo, hi


def _relu_residual_range(coefficients, a, b, subdivisions):
    """Bound ReLU(z)-p(z); each side of zero is a polynomial."""
    negative = tuple(-c for c in coefficients)
    positive = list(negative)
    if len(positive) < 2:
        positive.append(F(0))
    positive[1] += 1
    pieces = []
    if a <= 0:
        pieces.append(bernstein_range(negative, a, min(b, F(0)), subdivisions))
    if b >= 0:
        pieces.append(bernstein_range(positive, max(a, F(0)), b, subdivisions))
    return min(v[0] for v in pieces), max(v[1] for v in pieces)


@dataclass(frozen=True)
class BoxCertificate:
    model_id: str
    profile_id: str
    lower: tuple[Fraction, ...]
    upper: tuple[Fraction, ...]
    preactivation_lower: tuple[Fraction, ...]
    preactivation_upper: tuple[Fraction, ...]
    residual_lower: tuple[Fraction, ...]
    residual_upper: tuple[Fraction, ...]
    coordinate_abs: tuple[Fraction, ...]
    pair_lower: tuple[tuple[Fraction, ...], ...]
    pair_upper: tuple[tuple[Fraction, ...], ...]
    pair_abs: tuple[tuple[Fraction, ...], ...]
    subdivisions: int = 1

    def to_dict(self):
        vectors = ("lower", "upper", "preactivation_lower", "preactivation_upper",
                   "residual_lower", "residual_upper", "coordinate_abs")
        matrices = ("pair_lower", "pair_upper", "pair_abs")
        return {
            "schema": "selective-he/box-certificate-v1",
            "model_id": self.model_id, "profile_id": self.profile_id,
            "method": "rational-bernstein-v1", "subdivisions": self.subdivisions,
            "evidence": "VERIFIED_APPROXIMATION",
            "execution_error_included": False,
            **{key: [fs(v) for v in getattr(self, key)] for key in vectors},
            **{key: [[fs(v) for v in row] for row in getattr(self, key)] for key in matrices},
        }


def verify_box(model: Model, profile: Profile, lower=None, upper=None, subdivisions=1):
    """Verify approximation bounds on an entire box inside the model domain.

    The two networks share hidden preactivations. Their final affine biases
    cancel, and a class gap uses the *difference* of two output-weight rows.
    Dependencies among different hidden residuals are not retained; this can be
    conservative even though every arithmetic operation is exact.
    """
    validate_profile(model, profile)
    if isinstance(subdivisions, bool) or not isinstance(subdivisions, int) or not 0 <= subdivisions <= 12:
        raise ValueError("subdivisions must be an integer from 0 through 12")
    lo = model.lower if lower is None else _vector(lower, "box lower")
    hi = model.upper if upper is None else _vector(upper, "box upper")
    if len(lo) != model.input_dim or len(hi) != model.input_dim:
        raise ValueError("Box dimension does not match the model")
    if any(not a0 <= a <= b <= b0 for a0, a, b, b0 in zip(model.lower, lo, hi, model.upper)):
        raise ValueError("Verification box must be ordered and contained in the model domain")
    preactivation = [_affine_interval(row, lo, hi, bias)
                     for row, bias in zip(model.w1, model.b1)]
    residual = [_relu_residual_range(c, a, b, subdivisions)
                for c, (a, b) in zip(profile.coefficients, preactivation)]
    e_lower = tuple(v[0] for v in residual)
    e_upper = tuple(v[1] for v in residual)
    coordinate_intervals = [_affine_interval(row, e_lower, e_upper) for row in model.w2]
    coordinate_abs = tuple(max(-a, b, F(0)) for a, b in coordinate_intervals)
    k = model.n_classes
    pair_lower = [[F(0) for _ in range(k)] for _ in range(k)]
    pair_upper = [[F(0) for _ in range(k)] for _ in range(k)]
    pair_abs = [[F(0) for _ in range(k)] for _ in range(k)]
    for i in range(k):
        for j in range(i + 1, k):
            difference = tuple(a - b for a, b in zip(model.w2[i], model.w2[j]))
            a, b = _affine_interval(difference, e_lower, e_upper)
            pair_lower[i][j], pair_upper[i][j] = a, b
            pair_lower[j][i], pair_upper[j][i] = -b, -a
            pair_abs[i][j] = pair_abs[j][i] = max(-a, b, F(0))
    return BoxCertificate(
        model.model_id, profile.profile_id, tuple(lo), tuple(hi),
        tuple(v[0] for v in preactivation), tuple(v[1] for v in preactivation),
        e_lower, e_upper, coordinate_abs,
        tuple(tuple(row) for row in pair_lower),
        tuple(tuple(row) for row in pair_upper),
        tuple(tuple(row) for row in pair_abs), subdivisions,
    )
