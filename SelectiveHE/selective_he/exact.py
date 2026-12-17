"""Small exact-arithmetic and canonical-serialization primitives.

The verifier does not use NumPy floating-point arithmetic. A finite Python float
is interpreted as its *exact represented binary value*, not as an ideal decimal
number that happens to print similarly. Use a rational string such as ``"1/10"``
when that exact rational is the intended mathematical value.
"""

from __future__ import annotations

import hashlib
import json
import math
import numbers
import os
from fractions import Fraction
from pathlib import Path
import tempfile
from typing import Any


def F(value: Any) -> Fraction:
    """Parse a finite exact value; reject booleans and nonfinite numbers."""
    if isinstance(value, bool):
        raise ValueError("Boolean values are not numerical coefficients")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, numbers.Integral):
        return Fraction(int(value))
    if isinstance(value, numbers.Rational):
        return Fraction(int(value.numerator), int(value.denominator))
    if isinstance(value, numbers.Real):
        converted = float(value)
        if not math.isfinite(converted):
            raise ValueError("A finite real number is required")
        return Fraction.from_float(converted)
    if isinstance(value, str):
        try:
            return Fraction(value)
        except (ValueError, ZeroDivisionError, OverflowError) as exc:
            raise ValueError(f"Invalid rational number: {value!r}") from exc
    raise ValueError(f"Unsupported exact-number type: {type(value).__name__}")


def fs(value: Any) -> str:
    """Return an unambiguous canonical rational string."""
    q = F(value)
    return f"{q.numerator}/{q.denominator}"


def canonical_bytes(obj: Any) -> bytes:
    """The exact public byte representation used for hashing and budgets."""
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def fingerprint(obj: Any) -> str:
    return hashlib.sha256(canonical_bytes(obj)).hexdigest()


def save_json(path: str | Path, obj: Any) -> None:
    """Atomically write canonical JSON, without an unbudgeted trailing newline.

    A public artifact saved with this function occupies exactly the byte count
    returned by ``artifact_bytes`` when it has already been sealed.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical_bytes(obj)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=destination.parent,
            prefix=destination.name + ".", suffix=".tmp", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
        os.replace(temporary, destination)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON object key: {key!r}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"Nonfinite JSON constant: {value}")


def _finite_json_float(value):
    # JSON's syntactically finite exponent form (for example 1e999) can still
    # overflow a Python float; parse_constant alone does not catch that case.
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"JSON number exceeds the finite float range: {value}")
    return result


def load_json(path: str | Path) -> Any:
    """Load JSON without silently accepting duplicate keys, NaN, or infinity."""
    return json.loads(
        Path(path).read_text(encoding="utf-8"),
        object_pairs_hook=_unique_object, parse_constant=_invalid_constant,
        parse_float=_finite_json_float,
    )


def _quantum(bits: int) -> Fraction:
    if isinstance(bits, bool) or not isinstance(bits, int) or not 0 <= bits <= 4096:
        raise ValueError("bits must be an integer between 0 and 4096")
    return Fraction(1, 1 << bits)


def floor_dyadic(value: Any, bits: int = 20) -> Fraction:
    """Round downward to a multiple of 2**(-bits), including negative values."""
    quantum = _quantum(bits)
    scaled = F(value) / quantum
    return (scaled.numerator // scaled.denominator) * quantum


def ceil_dyadic(value: Any, bits: int = 20) -> Fraction:
    """Round upward to a multiple of 2**(-bits), including negative values."""
    quantum = _quantum(bits)
    scaled = F(value) / quantum
    return -((-scaled.numerator) // scaled.denominator) * quantum
