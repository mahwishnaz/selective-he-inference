"""Export, run, and audit the optional real-CKKS local functional harness.

This module never substitutes a simulation for a missing OpenFHE executable.
Its observed discrepancy is a diagnostic on the executed batch, not a proven
execution allowance. Both client and evaluator live in the C++ process.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
import hashlib
import math
from pathlib import Path
import subprocess
import tempfile
import time

from .exact import F, fs, fingerprint, load_json, save_json
from .model import Model, Profile, eval_polynomial, validate_profile


@dataclass(frozen=True)
class OpenFHESettings:
    depth: int = 8
    scale_bits: int = 40
    first_mod_bits: int = 60
    batch_size: int | None = None
    timeout_seconds: float = 600.0

    def __post_init__(self):
        for name, lo, hi in (("depth", 1, 32), ("scale_bits", 20, 59),
                             ("first_mod_bits", 20, 60)):
            value = getattr(self, name)
            if type(value) is not int or not lo <= value <= hi:
                raise ValueError(f"{name} must be an integer in [{lo}, {hi}]")
        if self.first_mod_bits < self.scale_bits:
            raise ValueError("first_mod_bits must be at least scale_bits")
        if self.batch_size is not None:
            b = self.batch_size
            if type(b) is not int or not 1 <= b <= 65536 or b & (b - 1):
                raise ValueError("batch_size must be a power of two in [1, 65536]")
        if isinstance(self.timeout_seconds, bool) or not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive and finite")


class OpenFHEExecutionError(RuntimeError):
    """Failed/invalid actual HE run. It cannot be used as an accepted result."""


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _decimals(values):
    result, changed, maximum = [], 0, Fraction(0)
    for value in values:
        exact = F(value)
        try:
            floating = float(exact)
        except (OverflowError, ValueError) as exc:
            raise ValueError("A coefficient/input cannot be exported to binary64") from exc
        if not math.isfinite(floating):
            raise ValueError("A coefficient/input cannot be exported to finite binary64")
        difference = abs(F(floating) - exact)
        changed += difference != 0
        maximum = max(maximum, difference)
        result.append(format(floating, ".17g"))
    return " ".join(result), changed, maximum


def export_model(model: Model, profile: Profile, path) -> dict:
    """Write the documented C++ interchange and return private conversion metadata."""
    validate_profile(model, profile)
    degree = max(len(row) - 1 for row in profile.coefficients)
    if max(model.input_dim, model.hidden_dim, model.n_classes) > 4096 or degree > 64:
        raise ValueError("Model exceeds C++ functional-harness dimensions/degree")
    lines = ["SELECTIVE_HE_MLP_V1", f"{model.input_dim} {model.hidden_dim} {model.n_classes} {degree}"]
    rows = list(model.w1) + [model.b1] + list(model.w2) + [model.b2]
    rows += [tuple(row) + (Fraction(0),) * (degree + 1 - len(row)) for row in profile.coefficients]
    changed, maximum = 0, Fraction(0)
    for row in rows:
        line, count, error = _decimals(row)
        lines.append(line)
        changed += count
        maximum = max(maximum, error)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines) + "\n", encoding="ascii")
    return {
        "model_id": model.model_id, "profile_id": profile.profile_id,
        "exported_sha256": _sha(destination), "polynomial_degree": degree,
        "nonexact_binary64_conversions": changed,
        "max_abs_conversion_error": fs(maximum),
        "conversion_semantics": "exact rational to nearest Python binary64, 17 significant decimal digits; conversion discrepancy belongs to execution eta",
    }


def export_inputs(model: Model, inputs, path) -> dict:
    points = [tuple(F(v) for v in row) for row in inputs]
    if not points or len(points) > 65536 or any(len(row) != model.input_dim for row in points):
        raise ValueError("Need 1..65536 input rows, each with the model input dimension")
    if len(points) * model.input_dim > 1 << 24:
        raise ValueError("Inputs exceed C++ allocation limit")
    lines, changed, maximum = [f"{len(points)} {model.input_dim}"], 0, Fraction(0)
    for row in points:
        line, count, error = _decimals(row)
        lines.append(line)
        changed += count
        maximum = max(maximum, error)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines) + "\n", encoding="ascii")
    return {"n_samples": len(points), "n_features": model.input_dim,
            "exported_sha256": _sha(destination),
            "nonexact_binary64_conversions": changed,
            "max_abs_conversion_error": fs(maximum),
            "contains_plaintext_private_inputs": True}


def _finite_number(value, name, nonnegative=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise OpenFHEExecutionError(f"{name} must be a finite JSON number")
    try:
        valid = math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid or (nonnegative and value < 0):
        raise OpenFHEExecutionError(f"Invalid {name}")


def _int(value, name, lower=0):
    if type(value) is not int or value < lower:
        raise OpenFHEExecutionError(f"Invalid nonnegative integer {name}")


def parse_result(path, expected_n=None, expected_classes=None) -> dict:
    """Fail closed on malformed/error/insecure or dimension-inconsistent output."""
    try:
        result = load_json(path)
    except (ValueError, OSError) as exc:
        raise OpenFHEExecutionError(f"Cannot parse OpenFHE result: {exc}") from exc
    if not isinstance(result, dict) or result.get("schema") != "selective-he/openfhe-v1":
        raise OpenFHEExecutionError("Unsupported OpenFHE result schema")
    if result.get("status") != "ok":
        raise OpenFHEExecutionError(str(result.get("message", "OpenFHE returned non-success status")))
    if result.get("execution_scope") != "single_process_local_functional_harness":
        raise OpenFHEExecutionError("Unexpected execution scope")
    if result.get("execution_evidence") != "EMPIRICAL_HE" or result.get("formal_eta_validated") is not False:
        raise OpenFHEExecutionError("Unexpected execution-evidence claim")
    if result.get("openfhe_version") != "1.5.1":
        raise OpenFHEExecutionError("This adapter is pinned to OpenFHE 1.5.1")
    n, k = result.get("n_samples"), result.get("n_classes")
    _int(n, "n_samples", 1)
    _int(k, "n_classes", 2)
    d = result.get("n_features")
    _int(d, "n_features", 1)
    _int(result.get("hidden_units"), "hidden_units", 1)
    _int(result.get("polynomial_degree"), "polynomial_degree")
    if (expected_n is not None and n != expected_n) or (expected_classes is not None and k != expected_classes):
        raise OpenFHEExecutionError("OpenFHE result dimensions do not match invocation")
    scores = result.get("scores")
    if not isinstance(scores, list) or len(scores) != n:
        raise OpenFHEExecutionError("Invalid score row count")
    for row in scores:
        if not isinstance(row, list) or len(row) != k:
            raise OpenFHEExecutionError("Invalid score column count")
        for value in row:
            _finite_number(value, "decoded score")
    params = result.get("parameters")
    if not isinstance(params, dict) or params.get("security_level") != "HEStd_128_classic":
        raise OpenFHEExecutionError("Missing/unsupported security level")
    if params.get("scaling_technique") != "FLEXIBLEAUTO" or params.get("ring_dimension_source") != "OpenFHE_automatic":
        raise OpenFHEExecutionError("Unexpected HE parameter policy")
    ring, batch = params.get("ring_dimension"), params.get("batch_size")
    _int(ring, "ring_dimension", 2)
    _int(batch, "batch_size", 1)
    if ring & (ring - 1) or batch & (batch - 1) or batch < n or batch > ring // 2:
        raise OpenFHEExecutionError("Invalid CKKS dimensions/batch capacity")
    if params.get("maximum_slots") != ring // 2:
        raise OpenFHEExecutionError("Reported CKKS slot capacity is inconsistent")
    try:
        OpenFHESettings(depth=params.get("requested_multiplicative_depth"),
                        scale_bits=params.get("requested_scaling_modulus_bits"),
                        first_mod_bits=params.get("requested_first_modulus_bits"), batch_size=batch)
    except (ValueError, TypeError) as exc:
        raise OpenFHEExecutionError("Invalid requested CKKS parameters") from exc
    _int(params.get("ciphertext_modulus_bits"), "ciphertext_modulus_bits", 1)
    chain = params.get("actual_rns_modulus_bits")
    if not isinstance(chain, list) or not chain:
        raise OpenFHEExecutionError("Missing actual RNS modulus chain")
    for bits in chain:
        _int(bits, "actual RNS modulus bits", 1)
    packing = result.get("packing")
    if not isinstance(packing, dict) or packing.get("layout") != "feature_major_samples_in_slots":
        raise OpenFHEExecutionError("Unsupported packing layout")
    for field, expected in (("input_ciphertexts", d), ("output_ciphertexts", k),
                            ("used_slots", n), ("padding_slots", batch - n),
                            ("rotation_keys", 0), ("rotations", 0)):
        if type(packing.get(field)) is not int or packing[field] != expected:
            raise OpenFHEExecutionError(f"Inconsistent packing field: {field}")
    timings = result.get("timings_seconds")
    required = {"context", "key_generation", "encode_encrypt", "first_affine", "activation_polynomial",
                "output_affine", "evaluate", "decrypt_decode", "serialization_measurement", "process_work_total"}
    if not isinstance(timings, dict) or not required <= timings.keys():
        raise OpenFHEExecutionError("Missing stage timings")
    for key, value in timings.items():
        _finite_number(value, f"timings_seconds.{key}", nonnegative=True)
    sizes = result.get("serialized_bytes")
    if not isinstance(sizes, dict) or sizes.get("secret_key_saved") is not False or sizes.get("network_measured") is not False:
        raise OpenFHEExecutionError("Invalid local serialization scope")
    for key in ("context", "public_key", "evaluation_mult_keys", "input_ciphertexts_total", "output_ciphertexts_total"):
        _int(sizes.get(key), f"serialized_bytes.{key}")
    for name, count in (("input", d), ("output", k)):
        values = sizes.get(f"{name}_each")
        if not isinstance(values, list) or len(values) != count:
            raise OpenFHEExecutionError(f"Invalid {name} serialization-size array")
        for value in values:
            _int(value, f"{name} ciphertext bytes", 1)
        if sum(values) != sizes[f"{name}_ciphertexts_total"]:
            raise OpenFHEExecutionError(f"Inconsistent {name} serialization-size total")
    states = result.get("output_ciphertext_state")
    if not isinstance(states, list) or len(states) != k:
        raise OpenFHEExecutionError("Missing output ciphertext states")
    for state in states:
        if not isinstance(state, dict):
            raise OpenFHEExecutionError("Invalid output ciphertext state")
        _int(state.get("level"), "ciphertext level")
        _int(state.get("noise_scale_degree"), "noise scale degree", 1)
        _finite_number(state.get("log2_scaling_factor"), "log2 scaling factor")
    _finite_number(result.get("max_decoded_imaginary_abs"), "maximum imaginary magnitude", nonnegative=True)
    return result


def run_openfhe(model: Model, profile: Profile, inputs, binary, workdir, settings=None) -> dict:
    """Run real OpenFHE and attach exact *observed* discrepancy diagnostics.

    Each invocation creates a fresh subdirectory. That directory contains
    plaintext input/model exports and belongs with private experimental logs.
    Existing results cannot be mistaken for a new success. No secret key is
    exported. The returned scores can be passed to the conditional gate.
    """
    validate_profile(model, profile)
    configuration = OpenFHESettings() if settings is None else settings
    if isinstance(configuration, dict):
        configuration = OpenFHESettings(**configuration)
    if not isinstance(configuration, OpenFHESettings):
        raise ValueError("settings must be OpenFHESettings or a compatible dictionary")
    executable = Path(binary).expanduser().resolve()
    if not executable.is_file():
        raise FileNotFoundError(f"Real OpenFHE executable is missing: {executable}. Build with scripts/build_openfhe.sh.")
    points = [tuple(F(v) for v in row) for row in inputs]
    base = Path(workdir).expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="openfhe-", dir=base))
    model_path, input_path, result_path = run_dir / "model.txt", run_dir / "inputs.txt", run_dir / "result.json"
    model_metadata = export_model(model, profile, model_path)
    input_metadata = export_inputs(model, points, input_path)
    if configuration.batch_size is not None and configuration.batch_size < len(points):
        raise ValueError("batch_size is smaller than input sample count")
    command = [str(executable), "--model", str(model_path), "--inputs", str(input_path),
               "--output", str(result_path), "--depth", str(configuration.depth),
               "--scale-bits", str(configuration.scale_bits), "--first-mod-bits", str(configuration.first_mod_bits)]
    if configuration.batch_size is not None:
        command += ["--batch-size", str(configuration.batch_size)]
    binding = {"harness": "selective-he/openfhe-v1", "binary_sha256": _sha(executable),
               "model_export_sha256": model_metadata["exported_sha256"],
               "settings": asdict(configuration), "openfhe_version": "1.5.1"}
    manifest = {"schema": "selective-he/openfhe-invocation-v1", "model": model_metadata,
                "inputs": input_metadata, "invocation_binding": binding,
                "diagnostic_execution_id": fingerprint(binding), "command": command,
                "profile_execution_model_id": profile.execution_model_id,
                "profile_execution_binding_validated": False,
                "binding_is_not_remote_attestation": True, "status": "started"}
    save_json(run_dir / "invocation.json", manifest)
    start = time.perf_counter()
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=configuration.timeout_seconds,
                                   check=False, cwd=run_dir)
    except (subprocess.TimeoutExpired, OSError) as exc:
        manifest.update(status="failed", message=str(exc), subprocess_wall_seconds=time.perf_counter() - start)
        save_json(run_dir / "invocation.json", manifest)
        raise OpenFHEExecutionError(f"Actual OpenFHE invocation failed; inspect {run_dir}: {exc}") from exc
    wall_seconds = time.perf_counter() - start
    (run_dir / "stdout.txt").write_text(completed.stdout, encoding="utf-8")
    (run_dir / "stderr.txt").write_text(completed.stderr, encoding="utf-8")
    manifest.update(returncode=completed.returncode, subprocess_wall_seconds=wall_seconds)
    if completed.returncode != 0:
        manifest["status"] = "failed"
        save_json(run_dir / "invocation.json", manifest)
        raise OpenFHEExecutionError(f"OpenFHE exit {completed.returncode}; inspect {run_dir / 'stderr.txt'}: {completed.stderr[-2000:]}")
    try:
        result = parse_result(result_path, expected_n=len(points), expected_classes=model.n_classes)
        if result.get("n_features") != model.input_dim or result.get("hidden_units") != model.hidden_dim:
            raise OpenFHEExecutionError("Result/model shape mismatch")
        params = result["parameters"]
        for field, expected in (("requested_multiplicative_depth", configuration.depth),
                                ("requested_scaling_modulus_bits", configuration.scale_bits),
                                ("requested_first_modulus_bits", configuration.first_mod_bits)):
            if params.get(field) != expected:
                raise OpenFHEExecutionError(f"Result parameter mismatch: {field}")
        if configuration.batch_size is not None and params["batch_size"] != configuration.batch_size:
            raise OpenFHEExecutionError("Result batch size mismatch")
    except OpenFHEExecutionError as exc:
        manifest.update(status="failed", message=str(exc))
        save_json(run_dir / "invocation.json", manifest)
        raise
    # Resolve automatic batch/ring choices in the diagnostic identity. This
    # records provenance; it does not verify the profile's execution contract.
    resolved_binding = {**binding, "selected_parameters": result["parameters"],
                        "selected_packing": result["packing"]}
    manifest.update(invocation_binding=resolved_binding,
                    diagnostic_execution_id=fingerprint(resolved_binding))
    maximum, violating_rows = Fraction(0), 0
    for point, scores in zip(points, result["scores"]):
        exact_scores = eval_polynomial(model, profile, point)
        row_error = max(abs(F(a) - b) for a, b in zip(scores, exact_scores))
        maximum = max(maximum, row_error)
        violating_rows += row_error > profile.eta
    result["observed_execution_error"] = {
        "reference": "exact stored polynomial on original exact inputs",
        "max_abs_error": fs(maximum), "max_abs_error_float": float(maximum),
        "profile_eta": fs(profile.eta), "rows_exceeding_profile_eta": violating_rows,
        "scope": "this_executed_batch_only", "uniform_bound_proved": False,
        "includes_input_and_coefficient_binary64_conversion": True,
    }
    manifest.update(status="ok", output_sha256=_sha(result_path))
    save_json(run_dir / "invocation.json", manifest)
    result["adapter"] = {"run_directory": str(run_dir), "model_id": model.model_id,
                         "profile_id": profile.profile_id, "diagnostic_execution_id": manifest["diagnostic_execution_id"],
                         "profile_execution_model_id": profile.execution_model_id,
                         "profile_execution_binding_validated": False,
                         "configuration_is_provenance_not_verified_contract": True,
                         "subprocess_wall_seconds": wall_seconds,
                         "model_conversion": model_metadata, "input_conversion": input_metadata}
    save_json(run_dir / "audited_result.json", result)
    return result
