# Actual OpenFHE execution guide

This guide takes the student from exact rational evaluation of `g(x)` to executing the same polynomial network on real CKKS ciphertexts. The executable uses **actual OpenFHE 1.5.1 in a single-process functional harness**. Encryption, homomorphic evaluation, and decryption all run, but the client and evaluator are not isolated into different processes or hosts. Its measurements describe local cryptographic work, not an Internet service or a completed private-inference protocol.

Read [HE_EVIDENCE_BOUNDARY.md](HE_EVIDENCE_BOUNDARY.md) before interpreting acceptance results. In particular, this starter does not prove a uniform CKKS execution-error bound or validate the association between a profile's `execution_model_id` and the actual implementation configuration.

## 1. Distinguish three outputs

Three outputs appear in the research:

1. `eval_reference(model, x)` evaluates the ReLU reference `f(x)` using the stored exact rational coefficients.
2. `eval_polynomial(model, profile, x)` evaluates the polynomial network `g(x)` using the stored exact rational coefficients.
3. The harness returns `scores`, the real parts of the decoded CKKS execution `g_tilde(x)`. The decimal JSON representation round-trips the returned binary64 values.

The offline Bernstein verifier bounds the approximation residual `g(x) - f(x)`. The execution discrepancy is `g_tilde(x) - g(x)`. These are separate quantities. Successfully running actual encryption does not prove a whole-domain upper bound on the second quantity.

`observed_execution_error.max_abs_error` records the largest discrepancy observed on this executed batch as an exact rational string. It is a diagnostic for that batch. It is not a guarantee for new inputs, fresh encryption randomness, another compiler, or another CKKS configuration. `uniform_bound_proved` and `formal_eta_validated` remain `false`.

A positive `rows_exceeding_profile_eta` means that the assumed `eta` premise was already violated on those executed rows. Such rows must not be counted as formally guaranteed outcomes. A value of zero still does not establish a uniform execution bound. Choosing `eta` after inspecting test-set execution errors and reporting the same test set as final evidence introduces evaluation leakage. Preserve development/calibration/test separation and freeze the profile before final evaluation.

## 2. Pinned source and configuration

The official source is [openfheorg/openfhe-development](https://github.com/openfheorg/openfhe-development). This starter pins:

| Item | Value |
|---|---|
| OpenFHE tag | `v1.5.1` |
| Source commit | `1306d14f8c26bb6150d3e6ad54f28dfe1007689e` |
| C++ standard | C++17 |
| Native integer / math backend | 64-bit / backend 4 |
| Native optimization, NTL, tcmalloc | OFF |
| Library build | Release, shared libraries |
| OpenMP | OFF |
| Encryption scheme | CKKS-RNS |
| Security setting | `HEStd_128_classic` |
| Ring dimension | Selected automatically by OpenFHE |
| Scaling technique | `FLEXIBLEAUTO` |
| Bootstrapping | Not used |
| Rotations and rotation keys | Not used |

The security setting means that the harness invokes OpenFHE's parameter-selection policy. The research does not supply a new security proof or an independent concrete attack-cost assessment. Do not substitute `HEStd_NotSet`, a manually reduced ring dimension, reduced noise, or noise-debug settings to obtain faster results. The C++ CLI has no option for disabling security checks, and its CMake configuration rejects noise-debug/reduced-noise library builds.

Changing OpenFHE versions is an execution-profile change. Removing the CMake version check does not make the result equivalent to a previously measured execution. Recheck APIs, level consumption, discrepancies, serialized sizes, compiler/binary identity, and the environment.

## 3. Build

Prerequisites are Git, CMake 3.16.3 or later, a C++17 compiler, a build tool, and public HTTPS access. The script installs into the working directory rather than a system prefix. From the repository root:

```bash
bash scripts/build_openfhe.sh --jobs 2
./build/selective_he_openfhe --help
```

The script places dependency source and installed libraries under `.deps/`, and the executable under `build/`. The first build takes time and disk space. It downloads the pinned source and submodules, checks the exact commit, and refuses to overwrite an existing checkout with a different revision or a dirty source/submodule checkout.

If CMake is unavailable, one isolated Python-based installation option is:

```bash
python -m venv .build-tools
.build-tools/bin/python -m pip install cmake==3.31.10
bash scripts/build_openfhe.sh --cmake "$PWD/.build-tools/bin/cmake" --jobs 2
```

Dependency and executable locations can be selected independently:

```bash
bash scripts/build_openfhe.sh \
  --work-dir /tmp/selective-he-dependencies \
  --build-dir "$PWD/build" \
  --jobs 2
```

`--prefix DIR` is also supported. The executable uses the installation directory as its library RPATH. Reconfigure and rebuild if that directory moves. For another machine, rebuild from the pinned source instead of assuming a copied executable has compatible shared libraries.

With a correctly installed OpenFHE 1.5.1 library:

```bash
cmake -S cpp -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/absolute/path/to/openfhe-install
cmake --build build --parallel 2
```

See the official [Linux installation guide](https://openfhe-development.readthedocs.io/en/latest/sphinx_rsts/intro/installation/linux.html) for dependency installation. The latest web documentation may describe a different release. The source commit above defines this experiment's implementation.

The starter archive deliberately excludes downloaded dependency source, build directories, shared libraries, and executable binaries. The tested source, build recipe, interface, and small execution records are included.

## 4. Run from Python

Run from the repository root. This example uses two inputs, three hidden units, and three outputs. It includes a constant activation and zero affine rows.

```python
from selective_he.model import Model, Profile
from selective_he.openfhe import OpenFHESettings, run_openfhe

model = Model(
    w1=[[1, 0], [0, 1], [0, 0]],
    b1=[0, 0, "1/4"],
    w2=[[1, "1/2", 0], [-1, 0, 1], [0, 0, 0]],
    b2=["1/10", "1/5", "-3/10"],
    lower=[-1, -1], upper=[1, 1],
)
profile = Profile(
    model_id=model.model_id,
    coefficients=[
        ["1/4", "1/2", "1/4"],
        ["1/4", "1/2", "1/4"],
        ["1/8"],
    ],
    eta="1/10000",                  # An assumed allowance in this example.
    execution_evidence="ASSUMED",  # Do not upgrade this label after a smoke test.
)
inputs = [[-1, 0], ["1/2", "-1/2"], [0, 0], [1, 1], ["1/4", "3/4"]]
result = run_openfhe(
    model, profile, inputs,
    binary="build/selective_he_openfhe",
    workdir="runs/openfhe-smoke",
    settings=OpenFHESettings(depth=6, scale_bits=40, first_mod_bits=60),
)
print(result["parameters"])
print(result["timings_seconds"])
print(result["observed_execution_error"])
print(result["scores"])
```

`eta="1/10000"` is a diagnostic allowance for this example. It is not a proven CKKS bound for arbitrary networks. Specify the source and assumptions of the research's execution allowance separately.

The `settings` argument also accepts a dictionary with the same fields. Defaults are `depth=8`, `scale_bits=40`, `first_mod_bits=60`, `batch_size=None`, and `timeout_seconds=600`. Automatic batch size is the smallest power of two at least as large as both the sample count and 8.

The executable handles one batch per invocation. Divide larger evaluation sets into batches and record both the number of samples and the number of invocations. Each invocation generates fresh keys. Adding the full times of multiple invocations therefore includes repeated setup, not a persistent server's key-reuse behavior.

Missing executables, failed runs, and malformed results raise exceptions. The adapter never silently falls back to plaintext evaluation or simulated ciphertexts.

### Connect to the conditional gate

```python
from selective_he.artifact import check_scores

decisions = [
    check_scores(artifact, x, score, expected_profile_id=profile.profile_id)
    for x, score in zip(inputs, result["scores"])
]
```

`artifact` must have been compiled for the same model and profile. `accepted=True` is a gate result conditional on the execution-error premise recorded in that artifact. Running this harness does not turn `ASSUMED` execution evidence into `VERIFIED` execution evidence.

The profile ID includes the exact coefficients, `eta`, evidence label, and the `execution_model_id` string. However, the current implementation does not check that this string represents the actual binary, library, CKKS parameters, or packing. Invocation provenance is recorded separately. See the evidence-boundary note before interpreting a parameter sweep as certified coverage. Changing `eta` or the profile's execution-contract identifier requires a new profile and artifact.

## 5. What the ciphertext circuit computes

The reference network is:

\[
f(x)=W_2\operatorname{ReLU}(W_1x+b_1)+b_2.
\]

The harness evaluates the fixed polynomial replacement:

\[
g(x)=W_2p(W_1x+b_1)+b_2.
\]

Different hidden units may use different polynomials. Coefficients are stored in ascending order. For example, `[1/4,1/2,1/4]` means `1/4 + z/2 + z²/4`.

For an `n × d` input batch, the harness creates one ciphertext for each feature `j`. Its slots hold `x[0,j], x[1,j], ..., x[n-1,j]`. **Samples, rather than a single sample's features, occupy the slot axis.**

| Stage | Ciphertexts | Meaning across slots |
|---|---:|---|
| Input | `d` | One feature across different samples |
| First affine layer | `h` | One hidden unit's preactivation across samples |
| Polynomial activation | `h` | One hidden unit's activation across samples |
| Output affine layer | `K` | One class score across samples |

Linear combinations use same-slot ciphertext addition and plaintext scalar multiplication. This layout therefore needs no rotations. Nonlinear polynomial evaluation uses OpenFHE `EvalPoly`. Constant and linear polynomials use explicit scalar multiplication/addition; trailing zero coefficients are trimmed. An all-zero weight row still creates a valid zero ciphertext and adds its bias.

This implementation provides a reproducible bridge between the polynomial model, the error-bound compiler, and decoded HE scores. It has a different cost structure from optimized matrix layouts that pack all features of one query into one ciphertext. More input features mean more input ciphertexts. Report `d,h,K,n`, actual batch size, slot utilization, and key-reuse policy when comparing measurements.

## 6. Direct CLI and interchange files

```bash
./build/selective_he_openfhe \
  --model model.txt --inputs inputs.txt --output result.json \
  --depth 6 --scale-bits 40 --first-mod-bits 60 --batch-size 8
```

Supported arguments are these paths, the three CKKS configuration numbers, and the batch size. Unknown or duplicate options are errors. If an ordinary exception occurs after an output path is known, the program writes `status:"error"` JSON and exits nonzero. Callers must check both the process exit status and the JSON status. An operating-system kill can leave no result file; file existence alone is not evidence of success.

The model text file contains, in order:

1. `SELECTIVE_HE_MLP_V1`.
2. `d h K degree`.
3. `W1`: `h` rows with `d` numbers per row.
4. `b1`: `h` numbers.
5. `W2`: `K` rows with `h` numbers per row.
6. `b2`: `K` numbers.
7. Polynomial coefficients: `h` rows with `degree+1` numbers per row, ascending powers and trailing zero padding.

The input file starts with `n d`, followed by `n` rows with `d` numbers per row. All numerical tokens must be finite decimals. The parser rejects NaN, infinity, dimension mismatches, and trailing tokens. Harness limits include dimensions at most 4096, polynomial degree at most 64, at most 65536 samples, and a separate total-allocation cap. These limits are parser safeguards, not claims that every allowed instance is practical or executable under every CKKS parameter choice.

The Python exporter converts stored rationals to binary64 and writes 17 significant decimal digits. The converted coefficient or input need not equal the original rational. Conversion counts and maximum differences are recorded. These conversions belong in the execution discrepancy covered by `eta`. Do not silently replace the exact verifier's original coefficients to hide the difference.

## 7. Interpret the result fields

| Field | Meaning |
|---|---|
| `scores` | Decoded `n × K` score matrix |
| `parameters.ring_dimension` | Actual OpenFHE-selected ring dimension `N` |
| `parameters.ciphertext_modulus_bits` | Bit length of the context's initial ciphertext modulus |
| `parameters.actual_rns_modulus_bits` | Bit lengths of individual moduli in the initial RNS chain |
| `parameters.requested_*` | Requested depth, scaling-modulus size, and first-modulus size |
| `parameters.maximum_slots` | Context capacity `N/2` |
| `packing` | Feature-major layout, ciphertext counts, occupied/padded slots, zero rotations |
| `output_ciphertext_state` | Each output's level, noise-scale degree, and log2 scale |
| `max_decoded_imaginary_abs` | Decoding diagnostic, not a certified error bound |
| `observed_execution_error` | Exact comparison with `g(x)` on the executed batch |
| `adapter` | IDs, conversion records, run directory, subprocess time, binding limitations |

`ciphertext_modulus_bits` describes the initial ciphertext modulus. It is not a complete listing of key-switching extension moduli or all security-related internal parameters. Include the pinned library and configuration when writing a security-parameter table.

### Timers

Values are elapsed seconds from `std::chrono::steady_clock`, except the Python subprocess timer.

| Timer | Included work |
|---|---|
| `context` | Parameter/context construction and enabling features |
| `key_generation` | Key-pair and multiplication-evaluation-key generation |
| `encode_encrypt` | Encoding and encrypting every input feature |
| `first_affine` | First homomorphic affine layer |
| `activation_polynomial` | Hidden polynomial activations |
| `output_affine` | Homomorphic output affine layer |
| `evaluate` | All three evaluation stages; do not add them again to this total |
| `decrypt_decode` | Decrypting/decoding every class output |
| `serialization_measurement` | Serializing objects to memory streams to measure their sizes |
| `process_work_total` | C++ work from reading inputs through serialization measurement; excludes final JSON writing |
| `adapter.subprocess_wall_seconds` | Python-observed subprocess duration, including process startup/shutdown |

A single run does not establish a stable average or a p95 latency. For a performance study, fix and report warm-up policy, repetition count, CPU/memory, and system load. Per-sample throughput in a large batch is different from one-query latency. The harness does not measure network delay, queuing, transmission, deserialization at another process, TLS, or interprocess communication.

### Serialized sizes

`serialized_bytes` is the actual length of each separately serialized OpenFHE binary object in a memory stream. It distinguishes context, public key, multiplication keys, input ciphertexts, and output ciphertexts. The secret key is never serialized or saved.

Separate object serialization may repeat context metadata. Do not present the sum as an optimized service's actual wire traffic. A deployed protocol should distinguish one-time context/key setup from per-request communication and measure both. The current output explicitly records `network_measured:false`.

## 8. Run records and privacy boundary

`run_openfhe` creates a fresh subdirectory under `workdir` for every invocation.

| File | Contents |
|---|---|
| `model.txt` | Plaintext model and polynomial coefficients |
| `inputs.txt` | Plaintext input batch |
| `invocation.json` | Model/profile IDs, exported-file hashes, executable hash, settings, exit status |
| `result.json` | Raw C++ result |
| `audited_result.json` | Python-added exact comparison, IDs, and provenance |
| `stdout.txt`, `stderr.txt` | Process logs |

These are **private experimental logs**. They contain inputs and model coefficients and must not be merged into a public bound artifact. Public synthetic examples can be distributed, but real confidential inputs should not be included in a research archive.

The experiment operator loads both the model and the inputs in this harness. This arrangement does not implement model confidentiality against a client. It also does not establish circuit privacy, remote attestation, authenticated request/result binding, or protection against a malicious evaluator.

The `diagnostic_execution_id` hashes executable/configuration/model-export provenance, including selected parameters and packing in newly produced records. It is not a proof about the shared-library environment or a remote attestation. `profile.execution_model_id` is preserved as supplied and is not automatically replaced or validated. A matching mathematical profile ID alone therefore does not authenticate the execution configuration.

The included historical smoke records were produced before the diagnostic hash was extended to incorporate selected parameters. Their `parameters` and `packing` fields still record the actual values explicitly. This provenance-format improvement does not change their measured scores, timers, or errors.

## 9. Verification procedures

Check exporter, parser, and failure handling without OpenFHE:

```bash
python -m unittest discover -s tests -p test_openfhe_io.py -v
```

Include the real executable:

```bash
SELECTIVE_HE_OPENFHE_BINARY="$PWD/build/selective_he_openfhe" \
  python -m unittest discover -s tests -p test_openfhe_io.py -v
```

The real integration test packs five inputs into one batch and exercises mixed polynomial degrees, a constant activation, zero affine rows, and three output classes. `1e-4` is a numerical smoke-test tolerance for that small fixture, not a uniform execution bound for a new model. Without the environment variable, this integration test is explicitly skipped while the I/O tests run. Synthetic parser fixtures are not counted as HE execution evidence.

### Actual execution performed while preparing this starter

On 2026-10-27 the pinned source was downloaded and the library and harness were built with CMake 3.31.10 and g++ 13.3.0 on Linux x86-64. Eleven Python I/O tests and one actual CKKS integration test passed. Three additional public synthetic cases were executed. Their scores, actual parameters, model/profile definitions, and inputs are in `cpp/validation/actual_smoke_results.json`. That file is an observation record, not a performance target that must match on another computer.

All three cases used `d=2, h=3, K=3`, five samples, batch size eight, depth six, requested scale 40 bits, and first modulus 60 bits. OpenFHE selected `N=32768` and an initial ciphertext-modulus bit length of 301. The two separately serialized input ciphertexts totaled 7,342,958 bytes. This sparsely occupied batch is a functional check, not a throughput study with efficiently filled slots.

| Executed case | One measured HE evaluation | Observed maximum execution discrepancy | Sum of output serialization sizes |
|---|---:|---:|---:|
| Quadratic polynomials and a constant activation | About 0.243 s | About `4.02e-9` | 6,296,115 bytes |
| Degree-six polynomial with linear/constant activations | About 0.385 s | About `4.22e-9` | 3,149,847 bytes |
| All constant activations | About 0.084 s | About `1.81e-10` | 7,869,273 bytes |

Different consumed levels leave different numbers of moduli in the output ciphertexts. Consequently, output size need not increase with circuit complexity in these examples. Each time is from one run and must not be used as a stable mean or percentile. Fresh random key generation and encryption can slightly change decoded scores and discrepancies on a repeat run. None of these small observed discrepancies establishes a global `eta` bound.

Actual CLI failure checks also confirmed that a NaN input and an insufficient-depth configuration returned a nonzero exit code with valid `status:"error"` JSON.

## 10. Common failures and their interpretation

| Symptom | Inspect first | Treatment in the research record |
|---|---|---|
| OpenFHE not found during configuration | Install prefix, `CMAKE_PREFIX_PATH`, pinned version | Environment/build failure |
| Shared library cannot load | Relocated install directory, RPATH, machine compatibility | Execution failure; no plaintext substitution |
| Level/depth exhaustion | First affine, polynomial, and final affine together | Record failure; change and identify the configuration |
| Decryption failure or large discrepancy | Value ranges, coefficient magnitudes, scale/depth, overflow | Numerical/cryptographic failure or discrepancy diagnostic |
| High time or memory cost | Automatically selected `N`, depth, feature/hidden counts, batch | Report cost without disabling security |
| Approximation verified, but observed error exceeds `eta` | Separate approximation and execution premises | Do not report a formal guarantee |
| Input outside the specified domain | Preprocessing and domain contract | Preserve the gate's unsupported-input outcome |

Increasing depth or changing scale can change ring dimension, key sizes, and timing. Record the change instead of silently substituting a successful setting. Preserve failed parameter trials when reporting tuning experiments.

## 11. Next implementation steps

The starter supports a research test of the connection between verified approximation bounds, their public representation/compiler, a conditional client gate, and actual encrypted outputs. Strengthen the implementation in this order:

1. Freeze each profile's input domain, polynomial circuit, and implementation configuration; specify the execution allowance's source. Retain empirical/conditional labels until a uniform claim is justified.
2. Define a machine-checkable execution contract, bind its hash into `execution_model_id`, and check the actual selected configuration against that contract. The current arbitrary placeholder string is insufficient.
3. Separate key-reuse sessions from individual requests, and isolate client and server processes. Confirm through the real interface that the secret key never reaches the evaluator.
4. Distinguish one-time key/context transfer from per-request ciphertext traffic and measure the actual transport.
5. If optimizing packing or circuits, keep the exact mathematical polynomial, approximation contract, and security setting controlled, and identify the changed execution implementation.
6. Treat a malicious server, authenticated model versions, request binding, and result integrity as separate protocol extensions. The current approximation gate does not establish them.

## Official source references

- [Pinned source tree](https://github.com/openfheorg/openfhe-development/tree/1306d14f8c26bb6150d3e6ad54f28dfe1007689e)
- [Pinned EvalPoly example](https://github.com/openfheorg/openfhe-development/blob/1306d14f8c26bb6150d3e6ad54f28dfe1007689e/src/pke/examples/polynomial-evaluation.cpp)
- [Pinned basic CKKS example](https://github.com/openfheorg/openfhe-development/blob/1306d14f8c26bb6150d3e6ad54f28dfe1007689e/src/pke/examples/simple-real-numbers.cpp)
- [Pinned serialization example](https://github.com/openfheorg/openfhe-development/blob/1306d14f8c26bb6150d3e6ad54f28dfe1007689e/src/pke/examples/simple-real-numbers-serial.cpp)
