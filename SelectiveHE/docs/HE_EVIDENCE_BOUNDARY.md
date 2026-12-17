# HE evidence boundary and execution-profile binding

The starter contains exact approximation verification, synthetic execution models, and actual OpenFHE runs. These support different statements. A paper or thesis must identify which statement a reported number supports.

## 1. Evidence classes

| Evidence | What is established | What is not established |
|---|---|---|
| Exact Bernstein box verification | A rational enclosure of the specified polynomial-versus-ReLU residual on the whole stated box, for the stored mathematical coefficients | A CKKS noise/encoding/execution bound |
| Exact ideal-polynomial replay | Correct evaluation of the mathematical `g(x)` on each replayed point; execution discrepancy is zero by construction | An encrypted implementation's behavior or runtime |
| Synthetic bounded disturbance | The constructed disturbance satisfies the chosen bound by construction | That actual CKKS errors have this bound or distribution |
| Floating-point replay | Behavior of the specified floating-point evaluator on observed inputs | Actual encryption or a uniform numerical bound |
| Actual OpenFHE functional run | Real key generation, encryption, ciphertext evaluation and decryption; recorded selected parameters, outputs, local times, and serialized sizes | A uniform execution bound, a deployed two-host protocol, wire latency, circuit privacy, or malicious-server integrity |
| Per-point exact audit of an actual run | Whether the observed decoded output satisfies `eta` and agrees with the exact reference on that particular point | A guarantee for future inputs or encryption randomness |

The theorem used by the public gate is conditional: if the approximation bound is valid and the execution discrepancy is within the assumed allowance, a sufficiently large decoded margin implies agreement with the unique reference winner. Neither invoking OpenFHE nor observing zero accepted disagreements removes that premise.

The distinction is also operational. Client-side gate evaluation uses the public artifact and decoded scores. The private audit additionally computes exact `f(x)` and `g(x)`. A deployed client that does not have the model cannot use that private oracle to detect an execution-allowance violation.

## 2. What the current IDs actually bind

`Model.model_id` identifies the stored exact reference coefficients, input domain, preprocessing identifier, and associated model metadata. `Profile.profile_id` identifies the reference-model ID, exact polynomial coefficients, `eta`, evidence label, and the literal `execution_model_id` string.

The current training helpers use placeholder execution IDs such as `not-instantiated-circuit-noise-model`. This is deliberate. **The code does not interpret or verify that string as a contract for a particular CKKS implementation.** A profile with the same coefficients and allowance can currently be invoked with different depth, scale, batch size, or executable settings without changing its profile ID.

`run_openfhe` does enforce model/profile coefficient identity, validates result dimensions and requested-parameter consistency, requires the intended security policy, and records binary/export hashes and selected parameters. New invocation records include actual selected ring/batch parameters and packing in `diagnostic_execution_id`. The adapter explicitly records:

```json
{
  "profile_execution_binding_validated": false,
  "configuration_is_provenance_not_verified_contract": true
}
```

This is useful provenance for an experiment. It is not a machine-checked link from the profile's execution premise to the actual implementation, and it does not authenticate a remote execution. An executable hash also does not by itself identify every loaded shared library or provide a cryptographic proof of its behavior.

The included early smoke records retain their original diagnostic IDs, which hashed requested settings rather than selected automatic parameters. Their actual selected parameters and packing are still present explicitly. They remain measured functional evidence, not formal execution contracts.

## 3. Consequences for `he` and `he-policy`

The `he` command evaluates an actual decoded batch. `he-policy` executes the fast profile, applies its gate, and actually invokes the precise profile only on unresolved rows. Each invoked profile gets a fresh local key setup. The policy records the observed execution discrepancies and describes formal `eta` as uninstantiated.

`ACCEPT_FAST` and `ACCEPT_PRECISE` therefore mean **conditional gate acceptance under the corresponding profile's execution premise**. They do not mean unconditional end-to-end certification. When reporting actual HE results, include the execution-evidence label and observed `eta` exceedance count. Do not rename the acceptance rate to formally certified coverage.

The oracle may show an observed error larger than `eta`. The runtime gate cannot infer this from its public information alone. Such a row may still meet the numerical margin rule, but it is outside the stated execution premise; it cannot substantiate the theorem's conclusion. The evaluation must retain this failed-premise fact, even if the predicted label happens to be correct.

Parameter sweeps must preserve the correspondence among model, profile, artifact, invocation configuration, and execution evidence. Reusing an artifact for exploratory executions under different settings is possible in the current software, but the result remains conditional and cannot inherit a previously claimed implementation-specific proof without checking its assumptions.

The current policy performs domain checks before scheduling HE. Inputs outside the fast domain but inside the precise domain go directly to the precise stage and are not counted as retries. Inputs admissible to neither profile are unsupported. This is still a local batch driver with fresh setup per invoked profile, rather than a persistent two-host service; its timing scope must remain explicit.

## 4. Required contract for stronger claims

To turn profile identity into a meaningful implementation-specific contract, add a canonical execution-contract record before compiling the public artifact. At minimum, bind:

- The exact mathematical model/profile and the allowed input domain, magnitude bounds, preprocessing, and coefficient/input conversion semantics.
- The evaluated circuit and packing policy, including permissible batch sizes and how padding is handled.
- OpenFHE version and exact source/build identity, compiler options, native backend, loaded-library identity, and relevant numerical implementation choices.
- The scheme/security policy, requested and selected ring/modulus/scale parameters, key-switching settings, supported depth, and any allowed automatic-selection rules.
- The asserted error relation, its norm and quantifiers, the treatment of encryption/key randomness or failure probability, and the evidence/proof supporting `eta`.
- The output decoding/serialization semantics and the exact boundary at which decoded scores are interpreted by the gate.

Hash that canonical contract into `execution_model_id`; the resulting profile ID and artifact ID must change accordingly. At execution time, resolve automatic choices and verify that the actual configuration satisfies the contract. Reject mismatches before treating a result as contract-supported. A parameter family can be allowed instead of a single configuration, but its membership test and error claim must be explicit.

This validation would establish configuration correspondence only. It would not create the numerical proof itself. A uniform deterministic bound and a probabilistic high-confidence error claim are different statements; identify which one is justified and report any failure probability. If only calibration is available, retain an empirical label and use a separate calibration split.

For malicious or remote evaluators, configuration metadata also needs an independently justified integrity mechanism. The current hash and JSON fields are self-reported local provenance and are not remote attestation, verifiable computation, or an authenticated protocol.

## 5. Appropriate wording for this starter

Supported wording:

> The prototype verifies approximation bounds with exact rational arithmetic and evaluates a conditional acceptance gate. It also executes real CKKS inference using a pinned OpenFHE implementation. Actual HE experiments report observed execution discrepancies and local cryptographic cost; a uniform implementation-level execution-error bound and a verified profile-to-configuration contract remain uninstantiated.

Avoid stronger phrases such as “end-to-end certified CKKS inference,” “zero-error encrypted classification,” “proved CKKS noise bound,” or “secure deployed two-party service” unless the missing requirements have actually been implemented and justified.
