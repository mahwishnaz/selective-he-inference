# Document 2: Implementation and Experimental Handbook

Selective Homomorphic Inference with Client-Evaluable Error Bounds

Version 1.0; companion bundle 0.1.0; 27 October 2026.

# How to use this handbook

This handbook turns the research proposal in Document 1 into an executable research program. Its companion is Document 3, the **SelectiveHE implementation bundle**. The student should work through the commands, inspect the generated objects, and explain the result of each checkpoint. Reading the text without running the small examples is insufficient preparation for modifying the method.

The immediate goal is to build a trustworthy chain from a frozen reference network, through a verified approximation-error representation, to an explicit client acceptance decision. The research goal is more demanding: show that a compact representation and its construction procedure improve a meaningful resource-versus-coverage tradeoff against strong alternatives, and determine whether this improvement translates into useful encrypted execution. The starter completes substantial implementation work; it does not establish that research conclusion.

**Reading order.** Complete Chapters 1–3 before editing code. Chapters 4–10 explain the numerical and algorithmic contracts. Chapters 11–14 explain execution, measurement, and the actual pilot results. Chapters 15–19 specify the research work still to be done. The appendices provide commands, interfaces, file schemas, and reporting templates.

**Required prior knowledge.** Document 0 explains homomorphic inference, polynomial approximation, interval reasoning, selective prediction, and the distinction between approximation error and CKKS execution error. Document 1 specifies the research question and proposed contribution. This document repeats only the mathematics needed to implement and audit those ideas.

## What has been delivered

| Component | Current status | What the student must understand |
|---|---|---|
| Exact mathematical verifier | Implemented and tested | Why its bounds hold throughout a box, and where interval dependence is lost |
| Public metadata and exact client gate | Implemented and tested | All competitors, strict inequalities, outward rounding, inheritance, and domain checks |
| Four global formats and five regional methods | Implemented and tested | What each baseline changes, how budgets are charged, and why search can stop early |
| NumPy MLP and one-ReLU CNN | Implemented and exercised | Training versus freezing, exact model semantics, and the CNN expansion |
| Paired evaluation and selective replay | Implemented and exercised | Common score realizations, denominators, final abstention, and replay limitations |
| OpenFHE CKKS harness | Built and executed | Local functional execution, actual parameters, timing scope, and observed numerical error |
| Whole-domain CKKS error allowance | Not established | A recorded allowance is a premise until a justified execution model is instantiated |
| Competitive research result | Open question | Initial real-data coverage is often low; strong global and dense baselines remain essential |

The editable handbook is included as `docs/IMPLEMENTATION_HANDBOOK.md`. Code and recorded pilot outputs are the implementation-specific evidence for statements about this release. External references identify the underlying literature, datasets, and official APIs. The release manifest records file hashes; it is an integrity record, not a cryptographic proof of numerical claims.

## Three rules for every experiment

**Keep the objects distinct.** The exact reference, exact polynomial model, floating implementation, and decoded HE output are different objects. Never use one name for all of them.

**Keep the evidence distinct.** A verified approximation bound, a bounded synthetic disturbance, an observed CKKS error, and a proven CKKS execution bound support different statements. Report the actual evidence level in the figure caption and result file.

**Keep the unsuccessful attempts.** Unsupported inputs, unresolved gates, execution failures, and exhausted construction budgets are part of the result. Removing them can make a weak method appear useful.



# 1. The task the code actually performs

## 1.1 The reference and its polynomial replacement

The first supported architecture contains one ReLU stage between two affine maps:

$$
f(x)=W_2\operatorname{ReLU}(W_1x+c_1)+c_2,
\qquad g_p(x)=W_2p(W_1x+c_1)+c_2.
$$

The weights are shared. Each hidden unit may have a different polynomial. The subscript $p$ identifies an execution profile, such as a quadratic fast model or a degree-six fallback model. A profile records its coefficients, execution allowance, and model identity. The initial library does not train an unrelated second network and then assume the same proof applies.

The exact mathematical input is a vector of rational numbers. A finite binary floating-point value has an exact rational interpretation, and the starter preserves that interpretation. Training happens in NumPy; the resulting weights are deliberately frozen on a dyadic grid. The verifier then reasons about those frozen values, not the continuously changing training variables.

The encrypted evaluator returns a decoded vector $\hat g_p(x)$. CKKS supports approximate arithmetic, so this vector need not equal the exact polynomial output. The execution premise is

$$
\|\hat g_p(x)-g_p(x)\|_\infty\leq\eta_p.
$$

The starter proves the reference-versus-polynomial part of the argument. Its real CKKS runs measure the discrepancy on executed inputs. They do not establish the displayed inequality uniformly throughout the declared input domain. CKKS and its numerical behavior are discussed in [R1, R13, R16].

## 1.2 The information the client receives

The public artifact provides a domain, an input-space routing tree, valid global defaults, and optional tighter class-pair bounds at selected nodes. The client knows its own input, routes locally, decrypts the returned scores, and compares every competing class with the returned winner. No leaf identifier is sent to the evaluator in the fixed-circuit design.

For a region containing the input, the public artifact bounds the class-gap discrepancy:

$$
L_{ij}(x)\leq (f_i(x)-f_j(x))-(g_i(x)-g_j(x))\leq U_{ij}(x).
$$

An absolute bound $B_{ij}$ is the special case $L_{ij}=-B_{ij}$ and $U_{ij}=B_{ij}$. If the returned winner is $a$, the exact gate accepts only when

$$
\hat g_a(x)-\hat g_j(x)+L_{aj}(x)>2\eta
\quad\text{for every }j\ne a.
$$

Under the approximation and execution premises, this proves that $a$ is the unique reference winner. It does not prove that the reference is correct relative to the ground-truth label. It also does not attest that an untrusted server executed the specified circuit.

## 1.3 What makes this a research problem

The margin implication is straightforward once the bounds are valid. The research difficulty is producing useful bounds at a reasonable offline cost and publishing them compactly enough for the online decision. A large table may offer higher coverage but be expensive to construct or distribute. A small table may be cheap but reject nearly everything. A greedy algorithm may miss a useful refinement that requires several simultaneous changes.

The proposed contribution is therefore a representation and construction method, evaluated through a resource-versus-coverage frontier. The student must compare it with strong static bounds, ordinary partition trees, and practical dense representations. Existing work on certified encrypted inference, abstraction refinement, and numerical management is directly relevant [R5–R8, R11–R14]. A favorable toy example does not establish novelty over that work.

**Checkpoint 1.** Explain, using one input, the difference between reference accuracy, polynomial agreement, gate coverage, and accepted disagreement. State which of these can be poor even when the verifier is correct.

# 2. First execution: from a clean directory to an interpretable result

## 2.1 Install the Python requirements

Extract the ZIP and open a terminal inside `SelectiveHE`, the directory containing `pyproject.toml`. The tested Python environment is version 3.12.14 with NumPy 2.3.5. The package declares Python 3.11 or later; the release validation was performed on the stated 3.12 environment. No GPU is required for the included pilots.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m selective_he doctor
```

On Windows, use the corresponding virtual-environment activation command. The Python reference code is portable in principle; the bundled build instructions and actual HE validation use Linux. Students using another operating system should record that environment rather than assume the Linux timings transfer.

The `doctor` command prints Python, NumPy, platform, and working-directory information. An optional `--he-binary` path checks whether that file exists. Existence alone does not validate its version or execution behavior.

The mathematical core uses only Python's standard library. The full training and pilot pipeline requires NumPy. Optional plotting requires `requirements-plots.txt`. The Python `Fraction` documentation explains why converting a float preserves its binary value instead of its displayed decimal spelling [R23].

## 2.2 Run the regression suite

```bash
python -m unittest discover -s tests -v
```

Read the final summary and any skipped-test message. Without a configured OpenFHE executable, the optional real-HE integration test is skipped. That outcome means the Python and interchange tests ran; it does not mean an encrypted computation ran. Chapter 13 explains how to enable the actual HE test.

The tests target scientific failure modes: wrong rounding direction, incorrect residual signs, missing pair entries, malformed identities, domain violations, equality at a strict threshold, proof-budget accounting, and inconsistent data roles. They are not substitutes for the mathematical argument, but they protect the implementation of that argument.

## 2.3 Run the one-dimensional example

```bash
python -m selective_he toy --out runs/toy --limit 129
```

The command writes a tiny reference model, fast and precise profiles, nine fast artifacts, shared score caches, evaluation reports, and selective-policy replay. The default backend adds an explicitly bounded rational disturbance. This is a synthetic gate experiment, not a CKKS simulation and not a distributional model of encryption noise.

The saved release run used 129 equally spaced inputs, a 65-point development grid, a quadratic fast polynomial, and the configuration embedded in `run_toy`. It differs from the pedagogical plotting experiment in Document 0: the allowance, grid size, exact arithmetic, and noise generator are different. Their counts should not be expected to match.

| Method | Accepted out of 129 | Public bytes |
|---|---:|---:|
| Global uniform coordinate error | 0 | 678 |
| Global coordinate errors | 4 | 687 |
| Global absolute pair errors | 43 | 685 |
| Global directional pair intervals | 101 | 702 |
| Uniform dense tree | 89 | 2,986 |
| Width-priority dense tree | 89 | 2,986 |
| Adaptive dense, no lookahead | 43 | 685 |
| Sparse single-pair, no lookahead | 43 | 685 |
| Sparse bundle, no lookahead | 43 | 685 |

All accepted outputs in this run agreed with the unique exact reference winner. The unfiltered fast output disagreed on 19 inputs. The directional static baseline accepted more inputs than the regional methods in this example. This is a useful result: a stronger static representation can matter more than partitioning.

The adaptive methods remain at the root because their immediate forecasted improvement is zero for the permitted first split. The test suite includes a separate lookahead example. Do not edit the algorithm to force the table into a preferred ranking.

## 2.4 Run the complete synthetic pilot

```bash
python -m selective_he pipeline \
  --config configs/synthetic_pilot.json
```

This command prepares data, trains a small MLP, freezes it, fits two polynomial profiles, constructs all nine baselines, evaluates a fixed validation subset, and writes comparison and policy-replay files. It uses the development role for construction and the validation role for the reported pilot. The generated test role remains unused.

Inspect `runs/synthetic_pilot/experiment/comparison.csv` first. Then open `comparison.json`, a method's `.evaluation.private.json`, and its `.private.json` compiler log in the `public` subdirectory. The latter is a private companion log despite sharing the directory with public files; publish only the explicitly selected artifact file.

**Checkpoint 2.** Locate the exact files that establish the model identity, score realization, public byte count, construction budget, accepted count, and execution evidence level. Explain why a CSV containing only accuracy would be insufficient.

# 3. Repository and dataflow

## 3.1 The executable components

Python module names in the first column are relative to the `selective_he/` package unless a different directory is shown.

| File or directory | Responsibility | First thing to inspect |
|---|---|---|
| `exact.py` | Exact values, canonical serialization, hashes, outward rounding | `F`, `ceil_dyadic`, `floor_dyadic` |
| `model.py` | Frozen model/profile objects and exact evaluators | Shape validation and identity payloads |
| `verify.py` | Continuous whole-box approximation bounds | Bernstein conversion and signed projection |
| `artifact.py` | Public schema, topology, inheritance, gate | `validate_artifact`, `check_scores` |
| `compiler.py` | Budgeted selection of verified information | `CompileOptions`, `compile_artifact` |
| `data.py`, `training.py`, `cnn.py` | Data roles, training, freezing, model expansion | Exact preprocessing and train-only updates |
| `experiments.py`, `cli.py` | Score caches, evaluation, replay, commands | Evidence fields and state accounting |
| `openfhe.py`, `cpp/` | Actual CKKS export, execution, parsing | Parameter validation and error diagnostics |
| `configs/` | Explicit pilot settings | Separate model, proof, metadata, and HE settings |
| `scripts/` | Auditing, diagnostics, frontier sweeps, plots | The script's input role and output scope |
| `examples/results/` | Recorded release evidence | Provenance, pilot scope, and unfavorable results |

## 3.2 The offline path

Prepare an immutable dataset role assignment. Train using the training role. Freeze the model and preprocessing contract. Fit a polynomial for each profile over declared affine ranges. Invoke the verifier to produce valid whole-box statements. Use the development inputs to decide which statements to publish. Serialize the public representation and preserve the private construction log.

The development inputs influence efficiency, not validity. A split may be chosen because it helps several development examples, but its published bounds must still hold for every point in the corresponding box. A sampled maximum residual cannot replace the whole-box verifier.

## 3.3 The online path

The client checks whether the input lies in a supported domain. It selects an available profile, encrypts under that profile's context, obtains decoded scores, and applies the public gate. A supported but unresolved fast result may trigger precise execution. The precise output is checked again and can remain inconclusive.

The Python replay path reads precomputed scores. The actual HE policy path calls the C++ harness for the fast batch and then for the required precise subset. These paths test different properties and expose different timing scopes. Never quote replay elapsed time as encrypted service latency.

## 3.4 Public and private objects

Public artifacts contain model-derived bound information, topology, thresholds, and identities. They deliberately exclude weights, development inputs, and reference scores. Their publication is still an explicit information disclosure: the design makes no formal claim that these objects reveal nothing about the model.

Files marked `.private.json` may contain input vectors, logits, exact model values, and construction diagnostics. The implementation bundle includes only public benchmark and generated synthetic examples. In a later private-data study, those files require the same handling as the underlying research data.

The local C++ harness contains both client and evaluator roles in one process. Its plaintext interchange files are experimental inputs to that process. They are not the communication protocol for a privacy-preserving two-host service.

**Checkpoint 3.** Draw the offline and online paths from memory. Identify where a model owner uses weights, where a client uses its own input, and which information the evaluator would receive in an eventual deployment.

# 4. Numerical semantics and reproducibility

## 4.1 Define the exact object before measuring error

The verifier treats stored finite values as exact rationals. For example, `F(0.1)` is the rational value of the binary64 float, while `F("1/10")` is exactly one tenth. These values are close but different. The code intentionally avoids replacing one with the other by calling `limit_denominator` or by rounding display strings [R23].

```python
from selective_he.exact import F, fs

print(fs(F(0.1)))
print(fs(F("1/10")))
assert F(0.1) != F("1/10")
```

This distinction matters when the acceptance inequality is close to equality. An apparently harmless decimal conversion can change whether the gate passes. The checker compares exact rational representations of the actual returned finite numbers.

The frozen model is the mathematical reference used by the theorem. Its NumPy evaluation is useful for training diagnostics, but it is another finite-arithmetic implementation. The release's reported training accuracy uses NumPy arithmetic. Exact evaluation reports use the rational reference. A claim about agreement with an existing floating implementation requires an additional bridge or an explicitly empirical comparison.

## 4.2 Outward rounding of published bounds

Exact fractions can become large. The public representation therefore permits a fixed dyadic precision. An absolute upper bound is rounded upward; a directional lower endpoint is rounded downward; a directional upper endpoint is rounded upward. With $q=2^b$,

$$
B^{\rm pub}=\frac{\lceil qB\rceil}{q},\qquad
L^{\rm pub}=\frac{\lfloor qL\rfloor}{q},\qquad
U^{\rm pub}=\frac{\lceil qU\rceil}{q}.
$$

Outward rounding preserves an already valid enclosure; it does not replace the proof establishing that enclosure. It can reduce coverage. Nearest rounding is inappropriate for a certified upper or lower endpoint. Negative endpoints require particular care: rounding a negative lower endpoint toward zero is inward rounding.

`bound_bits` controls publication precision. `threshold_bits` separately controls the split grid. Keeping these parameters separate prevents a storage-precision ablation from silently changing the search space.

## 4.3 Identities and serialization

Models, profiles, and public artifacts have SHA256 identities computed from canonical JSON. Keys are sorted, separators are compact, and nonfinite values are rejected. Public byte accounting includes the sealed artifact identity and all mandatory metadata. The exact public file has no trailing newline, so its size equals the size charged to the construction budget.

The JSON reader rejects duplicate keys and nonfinite values, including an overflowing exponent. These checks prevent two consumers from interpreting the same apparent record differently. A content hash detects accidental alteration and binds a record to its contents. It is not a signature, a trusted publisher certificate, or evidence that a remote server used the record.

## 4.4 What reproducibility should mean here

Separate deterministic content from timing. A repeated run in the same pinned numerical environment should reproduce dataset role indices and frozen content identities. Wall-clock times depend on process load and hardware. HE key generation and encryption use randomness, so decoded scores and numerical discrepancies can vary across executions even when the mathematical model is unchanged.

Record the configuration, dataset archive hash, preprocessing ID, role indices, model/profile IDs, compiler settings, actual HE parameters, source commit, executable hash, and environment. The starter records much of this automatically. Final experiments must additionally record hardware, thread policy, repetition order, warmup policy, and the distribution of request or batch sizes.

**Checkpoint 4.** Explain why an artifact can have an unchanged content identity while a new run has different timings, and why identical observed HE error is not a required reproducibility condition.

# 5. Data preparation and the four roles

## 5.1 Official datasets and preprocessing

The bundle includes the original UCI Pen-Based Recognition of Handwritten Digits and Optical Recognition of Handwritten Digits archives. They are distributed by UCI under CC BY 4.0; the authors, sources, and hashes are recorded in `THIRD_PARTY.md`. The PenDigits recommended dataset citation uses 1996, whereas the OptDigits citation uses 1998 [R21, R22].

| Dataset | Features | Exact preprocessing | Declared input box |
|---|---|---|---|
| PenDigits | 16 integer coordinates, each 0–100 | Subtract 50 and divide by 64 | Each coordinate in $[-25/32,25/32]$ |
| OptDigits | 64 block counts, each 0–16 | Divide by 16 | Each coordinate in $[0,1]$ |
| Synthetic | Two generated coordinates | Round to multiples of $1/256$ | $[-1,1]^2$ |

These transforms have exact dyadic outputs. The choice simplifies numerical bookkeeping; it is not a claim that these transforms are uniquely optimal for learning. Changing preprocessing changes the reference function and model identity. Do not normalize a test batch independently or apply a train-derived transform without recording its frozen parameters.

## 5.2 Preserve the original test boundary

The processed UCI files already provide separate training and test files. Preparation divides only the original training rows into training, development, and validation roles. It never mixes the original test rows into those roles. UCI describes distinct writer groups across the original partitions; the processed files do not expose a writer identifier for each row, so the internal role split is stratified by class at the row level, not grouped by writer [R21, R22].

| Dataset | Training | Development | Validation | Original test |
|---|---:|---:|---:|---:|
| PenDigits, split seed 42 | 5,242 | 1,120 | 1,132 | 3,498 |
| OptDigits, split seed 42 | 2,672 | 571 | 580 | 1,797 |
| Synthetic pilot | 839 | 178 | 183 | 400 |

Counts differ slightly from exact 70/15/15 percentages because the code takes integer counts within each class. Original-row indices are preserved in `dataset.npz`, and the manifest describes the role construction.

Do not replace the official OptDigits files with a convenient packaged digits subset and retain the same benchmark name. Such a substitution changes the data and the split protocol. A different dataset can be useful, but it requires its own manifest and experimental claim.

## 5.3 Prepare without training

```bash
python -m selective_he prepare pendigits \
  --archive data/raw/pendigits.zip --out runs/data/pendigits

python -m selective_he prepare optdigits \
  --archive data/raw/optdigits.zip --out runs/data/optdigits
```

Preparation reads the needed CSV members directly from each ZIP, validates shapes and raw ranges, and creates `dataset.npz` plus `manifest.json`. It does not execute archived code or expand unrelated members. If `--archive` is omitted, the command downloads the official archive over HTTPS and checks its expected members before using it.

## 5.4 Role responsibilities

**Training** updates model parameters. **Development** drives bound-publication decisions and candidate thresholds. **Validation** selects configurations and reveals whether the hypothesis is plausible. **Test** evaluates a frozen final protocol.

The initial pilots intentionally use small, deterministic subsets of development and validation rows. This makes the exact reference implementation practical while debugging. It also makes them pilot results. The exact subset indices are saved. Final experiments should use the complete selected roles when feasible and disclose any predeclared subsampling rule.

Repeatedly looking at validation results is allowed during method development, but then those results are not an unbiased final estimate. The test role must remain untouched until the model, profile family, comparator set, budget grid, and analysis protocol are frozen. The software records a configuration; it cannot enforce scientific discipline on a user who keeps changing it.

**Checkpoint 5.** Demonstrate that the original training indices are disjoint across the three internal roles and reconstruct each role from its original source member. Original training and test indices are file-local: row zero can occur in both files without leakage. Use the qualified identity `(source member, row index)` when checking the test boundary. Explain the remaining limitation caused by missing per-row writer IDs.

# 6. Train and freeze the reference model

## 6.1 The MLP training procedure

The MLP has one hidden ReLU layer. Training uses mini-batch cross-entropy, Adam updates, an explicit L2 term on the two weight matrices, and a fixed epoch-dependent learning-rate schedule. No validation or test feedback enters the update loop. After training, all parameters are rounded to a specified dyadic grid and a frozen `Model` is constructed.

The default small real-data pilots use 16 hidden units and 100 epochs. The synthetic pilot uses 8 hidden units and 80 epochs. These are reproducible starting configurations, not optimized architecture recommendations or claims of state-of-the-art accuracy.

```bash
python -m selective_he train \
  --data runs/data/optdigits \
  --out runs/optdigits_model
```

The bare `train` command uses the function default of 200 epochs, rather than the pilots' explicitly configured 100 epochs. To change training settings, create a JSON file and pass `--options`. The file contains keyword arguments such as `hidden`, `epochs`, `batch_size`, `learning_rate`, `l2`, `seed`, and `weight_bits`. The full pipeline configurations show concrete examples.

## 6.2 Why freezing is a separate step

Let the training procedure produce floating parameters. The MLP maps each parameter to the nearest multiple of $2^{-b}$ using NumPy rounding, then stores the exact resulting value. The CNN performs nearest-grid, ties-to-even freezing with exact fractions. The mathematical model is defined after freezing. It is therefore incorrect to prove a bound for frozen weights and evaluate a later checkpoint with slightly different weights under the same identity.

The training report contains post-freeze training, development, and validation accuracy computed with the NumPy reference implementation. It does not inspect the test role. The report explicitly states its arithmetic semantics. A final paper should also characterize any change in accuracy caused by freezing, especially if a coarser grid is studied.

## 6.3 The supported CNN

The optional CNN uses an 8-by-8 input, a valid 3-by-3 convolution, one ReLU stage, nonoverlapping 2-by-2 average pooling, and a linear class head. With four convolution channels, there are 144 ReLU nodes and 36 pooled features. It fits the same verifier because the convolution is a linear map and the pooling can be absorbed into the final linear map.

The code freezes shared kernels and the head first. It then expands them into the supported `Model`. Each first-layer row contains the corresponding 3-by-3 kernel at its image position. Each ReLU's output coefficient is its pooled head coefficient divided by four. This preserves weight sharing in the original frozen CNN object while producing a mathematically equivalent expanded network.

```bash
python -m selective_he pipeline \
  --config configs/optdigits_cnn_pilot.json
```

The release tests compare exact native CNN evaluation with exact expanded evaluation, check the spatial indexing and pooling factor, and verify gradients by finite differences. The expansion is a correctness bridge. It is not an efficient encrypted convolution layout, and no optimized encrypted-CNN performance claim follows from it.

## 6.4 Model-selection discipline

A model with good label accuracy can still be difficult to approximate or verify. Large input-box affine ranges and cancellation lost by interval propagation can yield poor gate coverage. Conversely, an easy-to-certify but inaccurate reference is not automatically a useful system.

Report reference accuracy, raw polynomial accuracy, raw polynomial-reference agreement, and accepted-set behavior separately. If training is modified to favor certifiability, compare against an accuracy-matched reference and report the effect on the original task. Do not improve a selective metric by silently changing what the reference is expected to do.

**Checkpoint 6.** Load `model.json`, verify its identity, evaluate one input exactly and with NumPy, and explain any arithmetic difference. For the CNN, identify the nine kernel-support positions in a selected expanded first-layer row. A quantized kernel coefficient can itself be zero.

# 7. Polynomial profiles and execution profiles

## 7.1 Fit over a declared range

For each hidden unit, the code computes the affine range over the model's declared box. A range entirely below zero uses the zero polynomial. A range entirely above zero uses the identity polynomial. A range crossing zero uses a Chebyshev least-squares fit on a grid, converts it to the ordinary power basis, and freezes its coefficients on a dyadic grid.

NumPy's `Chebyshev.fit` computes a least-squares fit to sampled data [R24]. That fitting operation is a design heuristic. It does not certify the error between grid points. Certification occurs later in `verify_box`, using the exact frozen coefficients.

```bash
python -m selective_he fit \
  --model runs/optdigits_model/model.json \
  --degree 2 --eta 1/65536 --name fast \
  --out runs/optdigits_model/fast.json

python -m selective_he fit \
  --model runs/optdigits_model/model.json \
  --degree 6 --eta 1/1048576 --name precise \
  --out runs/optdigits_model/precise.json
```

The stored coefficients are in ascending power order. A row `[a0, a1, a2]` means a constant plus a linear term plus a quadratic term. Confusing power-basis and Chebyshev-basis coefficients changes the function and invalidates the intended comparison.

## 7.2 What the two profiles mean

The initial fast profile has degree two; the initial precise profile has degree six. Higher degree may reduce approximation error, but it can increase circuit cost and numerical sensitivity. The word `precise` is a role name, not a guarantee of smaller error on every interval or acceptance of every input.

Scaling precision and multiplicative depth are separate controls. Scale affects numerical precision and noise tradeoffs; depth provisions a modulus chain for the circuit. More depth alone does not imply smaller error, and either change can alter ring dimension and cost. Neither change eliminates the reference-versus-polynomial approximation error. Conversely, reducing polynomial approximation error without a justified execution allowance does not establish an end-to-end HE guarantee.

The pilot values `1/65536` and `1/1048576` are explicit assumed allowances. They were not derived from a whole-domain CKKS proof. They should never be described as certified tolerances merely because all observed errors were smaller.

## 7.3 Mathematical identity versus actual circuit configuration

`Profile` binds the model ID, exact coefficients, allowance, name, evidence label, and execution-model identifier. In this release, the execution-model identifier is a placeholder. It is not validated against the OpenFHE executable, context, packing, selected parameters, or query scope.

The HE adapter separately records requested settings and actual settings. This supports reproducibility and diagnostics. A future formally justified execution profile must bind the proven allowance to the complete relevant configuration, including input domain, coefficient conversion, encryption and evaluation procedure, key or randomness assumptions, and allowed query behavior. Recording a hash is necessary bookkeeping, but does not supply the missing proof.

## 7.4 Fair profile comparisons

When comparing public representations, use the same frozen model, polynomial profile, allowance, score realization, and input set. When comparing degree or CKKS settings, say explicitly that the profile changed. A smaller assumed allowance can improve reported coverage without any algorithmic advance; therefore allowance sensitivity is a required analysis.

**Checkpoint 7.** Find a hidden unit whose range crosses zero, print its fitted coefficients, and explain why the grid fit still requires whole-range verification. State which fields would need additional validation before the profile could carry a formal HE execution claim.

# 8. The exact approximation verifier

## 8.1 Affine interval propagation

For a box with lower and upper endpoints, each affine coordinate is bounded by selecting the lower endpoint for a positive coefficient and the upper endpoint for a negative coefficient when computing the minimum. Reverse those choices for the maximum. The starter performs all arithmetic with exact fractions.

$$
\ell_t=c_{1,t}+\sum_k\min(W_{1,tk}\ell_k,W_{1,tk}u_k),
\qquad
u_t=c_{1,t}+\sum_k\max(W_{1,tk}\ell_k,W_{1,tk}u_k).
$$

For an affine map over a box, these extrema are exact. The conservatism appears later when different hidden residuals are treated as independently varying inside their intervals.

## 8.2 Split the residual at zero

Define the hidden residual as ReLU minus polynomial. On a nonpositive interval it equals the negative polynomial. On a nonnegative interval it equals the identity minus the polynomial. If the affine interval crosses zero, verify the two polynomial pieces separately and take the enclosing union.

The sign convention matters. The gate uses reference minus polynomial, so changing the verifier to polynomial minus reference without reversing all directional bounds is a correctness bug. The tests explicitly check both pair orientation and residual signs.

## 8.3 Bernstein enclosure

For a polynomial on an interval, transform the input to the unit interval. If the transformed power coefficients are $c_m$ and the degree is $d$, its Bernstein coefficients are

$$
\beta_i=\sum_{m=0}^{i}c_m\frac{\binom{i}{m}}{\binom{d}{m}}.
$$

The polynomial value lies between the smallest and largest Bernstein coefficients because the Bernstein basis functions are nonnegative and sum to one. The starter carries out the basis conversion exactly. Optional binary subdivision verifies smaller intervals and takes their enclosing union.

`subdivisions` is a binary subdivision depth, not an arbitrary number of pieces. Increasing it can tighten the univariate enclosure at additional proof cost. It does not restore dependence between distinct hidden residuals. The implementation accepts depths from 0 through 12 to bound introductory workloads.

## 8.4 Project directly to class gaps

After enclosing each hidden residual, the verifier computes signed linear combinations using the difference between two output rows:

$$
d_{ij}(x)=(W_{2,i}-W_{2,j})^\top e(x).
$$

This preserves cancellation already visible in the output-row difference. Bounding two output coordinates separately and adding their absolute errors can lose that cancellation. The verifier returns coordinate bounds as baselines as well as direct pair intervals and absolute pair bounds.

A direct pair bound is not always dramatically better. If the row difference is large or the hidden residual intervals are wide, the result can still be conservative. Exact arithmetic guarantees faithful calculation of the enclosure; it does not guarantee a tight enclosure.

## 8.5 A hand-checkable example

Take the toy activation $h(x)=\max(0,x)$ and quadratic $p(x)=(x+1)^2/4$ on $[-1,1]$. The residual is

$$
h(x)-p(x)=-\frac{(1-|x|)^2}{4}\in[-1/4,0].
$$

The two toy output rows are 2 and 1. Their difference is 1, so the direct class-gap discrepancy lies in $[-1/4,0]$. The absolute pair bound is $1/4$. A coordinate-wise treatment first bounds the two output errors and then adds them, losing information about their common residual.

The directional interval also says that the first-minus-second gap can only decrease relative to the polynomial. For the reversed pair, the discrepancy lies in $[0,1/4]$. The direction can therefore help one returned winner more than the other. This explains why the directional global baseline is strong in the toy experiment.

## 8.6 Run and inspect the verifier

```bash
python -m selective_he verify \
  --model runs/toy/model.json \
  --profile runs/toy/fast.json \
  --subdivisions 1 --out runs/toy/root_certificate.private.json
```

The certificate records the box, preactivation intervals, hidden residual intervals, coordinate errors, pair endpoints, and model/profile identities. It is a model-owner research artifact. Publishing the smaller public representation is a separate step.

**Checkpoint 8.** Reproduce the toy residual interval by hand. Then change an output row to equal the other row and verify that the corresponding class-gap approximation discrepancy becomes exactly zero, even when each coordinate has nonzero approximation error.

# 9. Public metadata, inheritance, and owner auditing

## 9.1 The global defaults

Every public representation begins with a valid global default. The four supported formats are a single coordinate-error bound, one bound per coordinate, one absolute bound per unordered class pair, and one directional interval per unordered pair.

| Stored format | Runtime lower endpoint for pair $(i,j)$ | Storage behavior |
|---|---|---|
| Uniform coordinate error $q$ | $-2q$ | One error value |
| Coordinate errors $q_i$ | $-(q_i+q_j)$ | One value per class |
| Absolute pair bound $B_{ij}$ | $-B_{ij}$ | One value per unordered pair |
| Directional interval | Stored $L_{ij}$, with orientation reversal | Two values per unordered pair |

All formats include the same required identity and domain metadata. Comparing only the count of numerical entries understates the size of small artifacts. The release charges their complete canonical UTF-8 JSON bytes.

## 9.2 Routing and shared boundaries

Each split contains a feature index, exact threshold, left child, and right child. At runtime, equality goes left. In the proof, both children use closed boxes containing the threshold. That overlap is safe: the selected child has a valid statement at the boundary. Trying to make the proof boxes open is unnecessary for this implementation.

The validator checks node IDs, parents, reachability, cycles, repeated children, feature indices, and thresholds strictly inside the derived parent box. It rejects malformed pair keys and missing required global pairs. A missing refinement means inheritance, never a zero error bound.

## 9.3 Inherited refinements

For absolute bounds, the effective value is the minimum of all applicable ancestor bounds. For directional intervals, it is their intersection. Each participating statement must be valid over its claimed region. The compiler may leave an internal node empty and retain a useful ancestor refinement while adding only selected entries below it.

Dense methods publish every pair at each leaf. The implementation removes redundant dense internal tables rather than charging the dense baseline for an avoidable copy at every level. This matters when interpreting a claimed sparse-storage advantage.

## 9.4 A compact public record

The actual artifact contains additional identities and complete bounds, but its structure is:

```json
{
  "schema": "selective-he/public-v1",
  "model_id": "...",
  "profile_id": "...",
  "eta": "1/65536",
  "bound_kind": "absolute",
  "base": {"kind": "pair_abs", "values": {"0,1": "1/4"}},
  "nodes": [{"id": 0, "parent": null,
             "split": null, "bounds": {}}]
}
```

The abbreviated record above is an explanation, not a valid standalone artifact. Use files generated by the compiler when exercising the validator. Manually deleting mandatory fields to make a figure smaller changes the object being evaluated.

## 9.5 Two different audits

```bash
python -m selective_he audit \
  --artifact runs/toy/experiment/public/sparse_bundle.json
```

This command checks the public format, identity, and canonical byte count. It does not prove the publisher's numerical claims.

```bash
python scripts/recheck_public.py \
  --model runs/toy/model.json --profile runs/toy/fast.json \
  --artifact runs/toy/experiment/public/sparse_bundle.json \
  --subdivisions 1
```

The second audit uses the model owner's weights and re-runs whole-box verification through the tree. It is independent of the compiler's decisions and private logs, but reuses the same verifier implementation. It is useful for reproducing a scientific result and detecting a faulty producer; it is neither a second independently implemented verifier nor a method for a client to verify a hidden model without access to it. `NOT_ESTABLISHED` means the chosen enclosure did not justify a publication, which does not prove that publication false. Different proof subdivision settings can change enclosure tightness; reproduce the producer's settings when comparing numerical claims.

**Checkpoint 9.** Explain why deleting a sparse override should fall back to an ancestor, whereas deleting a required root pair must fail validation. Then alter a published numerical bound, reseal the artifact, and show that format validity and owner-verification validity are different questions.

# 10. Budgeted construction and its comparators

## 10.1 Nine implemented methods

| Method identifier | Construction behavior | Purpose |
|---|---|---|
| `global_uniform` | One root proof, uniform coordinate error | Simplest global baseline |
| `global_coordinate` | One root proof, per-coordinate errors | Separate-coordinate baseline |
| `global_pair_abs` | One root proof, direct absolute pair errors | Isolate output-row cancellation |
| `global_pair_interval` | One root proof, signed pair intervals | Strong static comparator |
| `uniform` | Deterministic balanced midpoint splitting, dense leaves | Ordinary partition control |
| `width` | Width-priority midpoint splitting, dense leaves | Geometric refinement control |
| `dense_greedy` | Forecast-driven region selection, all pairs per leaf | Adaptive dense comparator |
| `sparse_single` | Publish an eligible single-pair refinement | Ablate joint blocker handling |
| `sparse_bundle` | Publish complete useful blocker bundles and unions | Proposed sparse construction mechanism |

The current regional compiler uses symmetric pair bounds. Directional regional refinement is an extension, while the global directional comparator is already implemented. A later directional extension must be compared with the existing strong baseline and must preserve all orientation rules.

## 10.2 Candidate splits and controlled comparisons

The split family begins with a midpoint. Adaptive methods can add snapped development-quantile proposals when `thresholds_per_feature` is greater than one. The geometric controls use their midpoint priority rules. For the cleanest default comparison, use `thresholds_per_feature=1`, as in the released pilots.

`max_features` restricts the feature list considered by the constructor. The recorded feature order and seed expose that restriction. A small feature cap can severely limit real-data refinement. Report it explicitly; do not describe a four-feature search as an unrestricted search over a 64-dimensional image.

Candidate boxes are verified continuously. Development examples only determine how valuable a verified candidate appears. The compiler records attempted, cached, failed, discarded, and installed proof work. A candidate that is expensive to prove and then rejected still consumes the cumulative proof budget.

## 10.3 Conservative forecast

The constructor uses exact ideal polynomial scores on the development inputs. Provided the stated execution-error premise holds, symmetric pair bounds guarantee runtime acceptance when every ideal gap exceeds the public pair bound plus four execution allowances:

$$
g_a(x)-g_j(x)>B_{aj}(x)+4\eta.
$$

Two allowances cover possible movement of the returned gap, and two appear in the runtime gate. This is a sufficient forecast, not a claim that every actual execution failing the forecast will be rejected. The real gate uses the actual returned scores and can accept more inputs.

For the directional global forecast, every ideal gap must exceed $2\eta$ and every ideal gap plus its directional lower endpoint must exceed $4\eta$. The first condition ensures ideal-winner stability. A directional interval alone can permit a favorable gap correction, so the constructor must not assume that an ideal winner remains the returned winner without an appropriate margin condition. The implementation records the forecast formula in its private log.

## 10.4 Why bundles are necessary

Acceptance is an AND condition over all competitors. If two class pairs block one input, improving only one pair may produce zero immediate acceptance gain. A complete action can publish both improvements and rescue the input. The sparse bundle constructor preserves a witness input for each useful blocker set and deduplicates identical sets without losing the witnesses.

The compiler tests include a genuine shared-affine-map three-class example where a single split yields no useful single-pair action, while a two-pair bundle accepts three of five development inputs. The sparse artifact uses 903 bytes and the dense artifact 989 bytes, both with three proof calls. This is a mechanism test. It does not establish a practical storage advantage on learned networks.

## 10.5 Objective and budget accounting

The objective estimates retry work saved, subtracting declared lookup work. With the default retry cost of one and lookup costs of zero, it is equivalent to acceptance maximization. The release does not claim a new latency-aware optimizer merely because the API contains cost fields.

The constructor ranks positive actions by gain per additional complete serialized byte, with deterministic tie handling. It enforces both a public-byte budget and a cumulative verifier-call budget. It also records elapsed verifier and compiler time. The call budget is a deterministic resource limit; elapsed time is measured, not enforced as a hard deadline.

The uniform and width methods may take zero-immediate-gain splits. The greedy methods normally require positive gain. Optional bounded lookahead reserves a declared fraction of verifier calls for two-split actions that may escape a zero-gain first step. Its default reserve is one tenth, a starter configuration rather than a universal rule. It does not find an optimal tree or prove that no useful refinement exists when it stops.

## 10.6 Run a custom construction

```bash
python -m selective_he compile \
  --model runs/optdigits_pilot/model/model.json \
  --profile runs/optdigits_pilot/model/fast.json \
  --data runs/optdigits_pilot/dataset \
  --method sparse_bundle --limit 128 \
  --options configs/compiler_detailed.json \
  --out runs/custom/sparse_bundle.json
```

Inspect `initial_forecast_accepted`, `final_forecast_accepted`, `verify_calls`, `verify_cache_hits`, `installed_actions`, `final_bytes`, and `stop_reason`. A stop caused by exhausted proof calls is different from an explored candidate family with no positive action. Both are different from a theorem that no small representation can work.

**Checkpoint 10.** Explain the difference between sparse publication and selective verification. The initial implementation often computes all pairs during a box proof, even when it publishes only a few. Do not claim the unpublished pairs were free to verify.

# 11. Client decisions and the two-stage policy

## 11.1 Perform local support checks first

An input is eligible only when the relevant domain and metadata conditions hold. The client should determine whether fast execution is supported before paying for it. If only the precise profile is available, the request goes directly to that profile; this is not a retry. If neither profile is supported, the request is unsupported.

The current model and compiler normally produce the same root domain for both profiles. The policy code nevertheless supports different published subdomains and tests the corresponding state transitions. A later execution model may impose additional profile-specific domains. Such a restriction must be checked explicitly; a large observed score margin cannot compensate for an invalid execution premise.

The actual HE policy pre-routes the rows, invokes fast execution only for eligible rows, and invokes precise execution for unresolved eligible rows plus direct-precise rows. Failed attempts remain in the denominator and have separate work records. It does not silently replace a failed HE call with an ideal polynomial evaluation.

## 11.2 Read the gate result correctly

`check_scores` returns a candidate, an acceptance Boolean, a reason, blocking class pairs, and the routing path. Its accepted result is named `PASS`, accompanied by the execution evidence label. The implementation deliberately avoids an unconditional `certified=True` field for actual HE.

The comparison is strict. Equality with the threshold is inconclusive. Every competing class is checked; the returned runner-up alone is insufficient when different pairs have different discrepancy bounds. Tests include a three-class network where a runner-up-only rule would accept the wrong reference prediction.

Returned-score ties and reference ties are different. With symmetric bounds and nonnegative allowance, a returned tie cannot pass the strict gate. A directional bound can sometimes prove a strict reference winner even when returned scores tie. Therefore the code applies the mathematical condition rather than blanket-rejecting all returned ties. A reference tie cannot satisfy the conclusion of a unique-reference-winner gate.

## 11.3 Final states

| State | Meaning | Required accounting |
|---|---|---|
| `ACCEPT_FAST` | Fast scores passed the conditional gate | Count the fast execution and client check |
| `ACCEPT_PRECISE` | Precise scores passed their conditional gate | Distinguish direct precise execution from retry |
| `INCONCLUSIVE` | A supported attempt produced no accepted result | Retain all attempted work; do not force a label |
| `UNSUPPORTED` | No available profile supports the input | Include the request in all-attempt coverage |
| `EXECUTION_FAILURE` | An invoked backend failed or returned invalid output | Preserve the failed stage and attempted work |

A valid fast result that remains inconclusive does not become unsupported merely because the precise profile is unavailable. The final state remains inconclusive with the corresponding reason. The regression suite guards this distinction.

## 11.4 Two keys or contexts are not a free promotion

If the precise profile needs a different context, the client must encode and encrypt again under that context. Evaluation keys, ciphertext sizes, setup, serialization, and communication can differ. The local harness creates a fresh context and keys for each invoked profile, so its cold-run timings include this work.

A production implementation could cache contexts and keys, but then the benchmark must measure that policy explicitly. It must also state the security and numerical assumptions for key reuse and repeated queries. The release does not claim that a precise ciphertext can be obtained from the fast one at zero cost.

## 11.5 Probability statements under an execution model

Suppose an execution model justifies a joint error event whose failure probability is at most $\delta$. Then the gate implication gives

$$
\Pr(\text{accepted and wrong reference winner})\leq\delta.
$$

The conditional error among accepted outputs is bounded by $\delta/\Pr(\text{accepted})$, capped at one, rather than automatically by $\delta$. For two profiles, a union bound may give the sum of two justified failure probabilities. Multiplying a precise-stage failure probability by the empirical retry rate requires an appropriate conditional guarantee; adaptively selected retries do not justify that multiplication on their own.

These probabilities describe a future execution theorem; they are not instantiated for the release's OpenFHE runs. Measured errors and zero observed disagreements remain empirical findings [R13].

**Checkpoint 11.** Trace one request through each final state. For a direct-precise request, identify which cost must be absent. For a failed fast invocation, identify why a replay score cannot be substituted into the result.

# 12. Evaluation, caches, and metrics

## 12.1 Four score backends

| Backend | Returned scores | Appropriate interpretation |
|---|---|---|
| `ideal` | Exact rational polynomial outputs | Exact polynomial gate experiment; no HE execution |
| `bounded` | Exact outputs plus constructed rational disturbance within the allowance | Gate robustness under the synthetic bounded model |
| `float` | NumPy polynomial outputs, reinterpreted as exact finite values | Empirical floating execution with an exact comparison against the oracle |
| `decoded` | Supplied actual decoded scores with provenance | Empirical execution evidence; OpenFHE provenance identifies actual CKKS runs |

The bounded backend is useful for regression testing because its error premise holds by construction. It is not calibrated CKKS noise. The ideal backend is useful for isolating approximation bounds from execution error. Neither backend supports a measured encrypted-performance claim.

## 12.2 Freeze a common score realization

The comparison command evaluates all representations on one shared score cache. This avoids giving two methods different noise realizations and then attributing the difference to the bound representation. The cache stores ordered inputs, labels when available, exact reference values, exact polynomial values, returned values, exact discrepancies, and content identities.

The reader validates internal consistency, including ordered input identity, row dimensions, derived winners, error flags, and evidence fields. These checks detect corrupted or inconsistent experimental records. They do not authenticate a hostile producer. For an independent reproduction, regenerate the scores from the frozen model and recorded backend.

## 12.3 Required denominators

Coverage over all attempted inputs is accepted count divided by attempted count. Coverage conditional on support uses the supported count instead. These values can differ substantially. Report both when domains differ.

Accepted reference disagreement uses the accepted count as its denominator. If no input is accepted, the rate is `null`, not zero percent. The count of observed disagreements can still be zero. Treating an empty accepted set as perfect conditional accuracy obscures the fact that the system produced no answers.

Accepted ground-truth accuracy asks whether accepted predictions match labels. Reference agreement asks whether they match the frozen reference. Both are necessary when labels are available, because a faithful answer from an inaccurate reference can still be wrong for the task.

Reference ties are counted separately. The gate theorem concerns a unique reference winner. The unfiltered disagreement diagnostic uses unique-reference cases and should not turn an arbitrary tie-breaking convention into a proof obligation the gate never claimed.

## 12.4 What the evaluation audit checks

For each supported input, the evaluator checks that the exact observed approximation discrepancy lies within the effective published interval. It also checks that every accepted result satisfying the execution premise agrees with the unique exact reference winner. A violation stops the experiment with an assertion rather than being averaged away.

These are pointwise consequences of the proof and are valuable integration checks. Passing them on a finite dataset does not establish validity everywhere. The whole-box verifier and the owner audit supply the continuous approximation argument.

Execution-allowance exceedances are reported separately. An exceedance invalidates the assumed execution premise for that row, even if the final class happens to agree. It should trigger investigation of parameters, circuit behavior, export conversion, and the chosen allowance, not automatic inflation of the allowance after inspecting the final test set.

## 12.5 Evaluate an existing artifact

```bash
python -m selective_he evaluate \
  --model runs/synthetic_pilot/model/model.json \
  --profile runs/synthetic_pilot/model/fast.json \
  --artifact runs/synthetic_pilot/experiment/public/sparse_bundle.json \
  --data runs/synthetic_pilot/dataset --role val \
  --backend ideal --limit 128 \
  --out runs/checks/sparse.evaluation.private.json
```

The score cache is saved beside the report. The reported gate timing includes Python artifact validation and exact rational comparison on every call. It excludes HE, exact-oracle evaluation, and the pointwise audit. It is therefore a reference implementation timing, not a prediction for an optimized deployed client.

## 12.6 Selective replay is a logical experiment

The pipeline computes both profiles' scores for the whole reporting subset and replays the selection rule. This reveals fast coverage, retry fraction, final coverage, and unresolved cases. Because all precise scores were precomputed, it cannot measure the work saved by actually skipping precise execution.

The real `he-policy` command exercises selective invocation. It still uses a local batch harness with cold setups and exact auditing around it. Its driver elapsed time includes oracle work, so use the recorded backend stage times when discussing cryptographic work and preserve their scope.

**Checkpoint 12.** Construct a report with zero accepted inputs and verify that the accepted disagreement rate is undefined. Explain why zero observed approximation violations is reassuring but not the source of the continuous guarantee.

# 13. Build and run actual OpenFHE CKKS

## 13.1 The pinned backend

The starter targets OpenFHE 1.5.1, official commit `1306d14f8c26bb6150d3e6ad54f28dfe1007689e`. This is a reproducibility pin, not a claim that it is the newest release. The official release page identifies the tag and commit; official documentation provides the build background [R25, R26].

The validated build uses C++17, shared libraries, native 64-bit arithmetic, math backend 4, Release mode, and OpenMP disabled. Noise-debug and reduced-noise modes are disabled. The build script installs into a local dependency directory and rejects an unexpected or modified source checkout rather than silently rewriting it.

The recorded local environment used g++ 13.3 and CMake 3.31.10. Read `docs/OPENFHE.md` for the full build procedure, supported settings, and troubleshooting. Large builds can require several minutes and substantial temporary disk space; the ZIP contains the harness source, not compiled dependencies.

```bash
bash scripts/build_openfhe.sh --jobs 2

SELECTIVE_HE_OPENFHE_BINARY="$PWD/build/selective_he_openfhe" \
  python -m unittest discover -s tests \
  -p 'test_openfhe_io.py' -v
```

The integration test actually encrypts, evaluates, decrypts, and compares with the exact polynomial. It does not substitute a simulation if the executable is unavailable. The validation records also include nonzero exits for malformed numerical input and insufficient depth.

## 13.2 Packing and circuit evaluation

The functional harness packs samples along SIMD slots. Each input feature has one ciphertext containing that feature for all samples in the batch. Affine layers combine ciphertexts using plaintext scalar weights. Each hidden ciphertext is evaluated with its polynomial, and output ciphertexts contain class scores across samples.

This arrangement needs no slot rotations for the naive algebraic MLP implementation. It is simple to inspect and works with the exact model representation. It is not an optimized feature-packed network implementation. Ciphertext counts scale with the number of features and classes, and expanded CNNs can be expensive.

Batch size is selected as a power of two sufficient for the requested rows unless explicitly supplied. The security level is `HEStd_128_classic`; OpenFHE selects the ring dimension automatically. Do not disable security checks or force an undersized ring to make a demonstration run. The parser checks that returned dimensions, packing, security labels, and parameters are consistent with the adapter contract.

## 13.3 Input and coefficient conversion

The C++ interchange uses round-trip-safe binary64 decimal strings. Exact rational values not representable in binary64 can change at export. The adapter counts such conversions and records their maximum discrepancy. The observed execution error compares decoded outputs against the original exact stored polynomial on the original exact inputs, so this diagnostic includes export conversion as well as subsequent numerical effects.

For the released dyadic preprocessing and frozen coefficients, many values export exactly. That observation must not be generalized to arbitrary rational models. A future formal execution model must account for every conversion and operation included in its reference semantics.

## 13.4 Single-profile execution

After the synthetic pipeline and backend build:

```bash
python -m selective_he he \
  --model runs/synthetic_pilot/model/model.json \
  --profile runs/synthetic_pilot/model/fast.json \
  --artifact runs/synthetic_pilot/experiment/public/sparse_bundle.json \
  --data runs/synthetic_pilot/dataset --role val --limit 16 \
  --binary build/selective_he_openfhe \
  --settings configs/he_fast.json --out runs/he_fast
```

The adapter creates a unique run subdirectory. It preserves the private plaintext interchange, stdout/stderr, backend result, hashes, actual parameters, timings, serialized sizes, and exact observed-error diagnostic. Secret keys are not saved. Reusing an output parent therefore does not mistake a stale backend result for a newly successful invocation.

## 13.5 Actual two-stage execution

```bash
python -m selective_he he-policy \
  --model runs/synthetic_pilot/model/model.json \
  --profile runs/synthetic_pilot/model/fast.json \
  --artifact runs/synthetic_pilot/experiment/public/sparse_bundle.json \
  --precise-profile runs/synthetic_pilot/model/precise.json \
  --precise-artifact runs/synthetic_pilot/experiment/public/precise_global.json \
  --data runs/synthetic_pilot/dataset --role val --limit 16 \
  --binary build/selective_he_openfhe \
  --settings configs/he_fast.json \
  --precise-settings configs/he_precise.json \
  --out runs/he_policy
```

The default precise public artifact is a fixed global directional comparator. It does not guarantee universal acceptance. The command records which original requests entered each stage, distinguishes direct precise execution from retry, and preserves unsupported and failed cases.

## 13.6 Interpret the timers and sizes

| Field | Included work | Interpretation |
|---|---|---|
| `context` | Construct HE context | Cold setup component |
| `key_generation` | Generate keys required by this circuit | Cold setup component |
| `encode_encrypt` | Encode and encrypt the batch inputs | Client cryptographic work |
| `first_affine` | First affine map | Evaluator stage |
| `activation_polynomial` | Polynomial activation evaluation | Evaluator stage |
| `output_affine` | Final affine map | Evaluator stage |
| `evaluate` | Total evaluated circuit work | Includes the three evaluator stages; do not add them again |
| `decrypt_decode` | Decrypt and decode outputs | Client cryptographic work |
| `serialization_measurement` | Serialize objects to measure sizes | Local measurement overhead |
| `process_work_total` | Instrumented local process work | No WAN transport or production queueing |

Serialized context, public keys, multiplication keys, input ciphertexts, and output ciphertexts are measured as bytes. They are not observed network traffic. Network transfer time, authentication, process isolation, retry round trips, and service scheduling remain unimplemented.

## 13.7 The actual evidence boundary

The release records `formal_eta_validated: false` and an unvalidated profile-to-execution binding. The adapter's diagnostic hash includes actual selected parameters and packing, but that hash is provenance. It is not a proof, a signed attestation, or a substitute for a justified error model.

The appropriate claim is: the implemented conditional gate was exercised on actual CKKS outputs, and the reported batch had the measured discrepancy and observed agreement. A claim of uniformly agreement-certified encrypted coverage requires additional work on execution error, configuration binding, and the scope of randomness and repeated queries. Read `docs/HE_EVIDENCE_BOUNDARY.md` before writing an abstract.

**Checkpoint 13.** Locate the actual ring dimension, selected batch size, observed error, input ciphertext bytes, and evidence flags in one run. Explain why a smaller observed maximum does not authorize reducing the allowance for an unseen input.

# 14. Recorded pilots and what they teach

## 14.1 Scope of the release evidence

The saved pilots are implementation and feasibility evidence. They use one training seed, small development subsets, small validation subsets, and deliberately modest construction budgets. The official test rows were not used. These are not final benchmark results and do not support a general performance ranking.

The MLP pilot profiles use degree two for fast execution and degree six for precise execution. The synthetic fast backend uses bounded rational disturbances; the real-data Python pilots use exact ideal polynomial outputs. The separate OpenFHE runs are identified explicitly. Mixing these rows into an unlabeled aggregate would be misleading.

## 14.2 Synthetic validation results

The synthetic pilot uses 96 development examples and 128 validation examples. The public-byte cap is 16,384, the proof-call cap 65, maximum depth five, and both input features are eligible. The adaptive methods enable bounded lookahead.

| Method | Accepted out of 128 | Public bytes |
|---|---:|---:|
| Global uniform | 57 | 724 |
| Global coordinate | 68 | 763 |
| Global absolute pair | 82 | 778 |
| Global directional pair | 88 | 849 |
| Uniform dense tree | 102 | 7,329 |
| Width-priority dense tree | 102 | 7,329 |
| Adaptive dense tree | 86 | 2,083 |
| Sparse single-pair | 86 | 1,731 |
| Sparse bundle | 86 | 1,731 |

The sparse methods match the adaptive dense method's acceptance at a smaller realized size. They do not beat the global directional baseline in coverage, and the larger ordinary dense trees accept more inputs. This is exactly why a frontier and strong comparator set are needed. Reporting only sparse versus a uniform scalar would hide the most informative comparisons.

For the sparse bundle fast artifact, precise replay accepts 26 additional inputs, leaving 16 inconclusive. Final replay coverage is 112 out of 128. Every method in this pilot reaches the same final accepted count with the fixed precise artifact, although their fast acceptance counts differ. That observation concerns logical routing; it is not measured HE savings.

## 14.3 Real-data MLP and CNN pilots

| Pilot | Validation reference accuracy, NumPy | Fast acceptance on reported subset | Final policy acceptance |
|---|---:|---:|---:|
| PenDigits MLP, 16 hidden units | 98.59% over 1,132 rows | 0/128 for all nine methods | 26/128 |
| OptDigits MLP, 16 hidden units | 97.93% over 580 rows | 0/128 for coordinate baselines; 2/128 for pair methods | 67/128 |
| OptDigits CNN, four channels | 96.03% over 580 rows | 0/32 for the five tested methods | 17/32 |

The MLP accuracy figures use the full validation role, while gate figures use the fixed reporting subsets. Their denominators are intentionally explicit. The CNN configuration is a 40-epoch architecture smoke and approximation pilot, not an optimized CNN comparison.

PenDigits and OptDigits use only 33 proof calls and four candidate features in the MLP pilots. The CNN pilot uses nine proof calls and two candidate features. These are small budgets, but the low coverage is still a substantive warning: the current box and independent-residual representation may not be useful enough for the intended application.

All accepted ideal/synthetic outputs in these pilots agree with the unique exact reference winner, and no pointwise approximation-bound violation was observed. A sound method that accepts almost nothing remains scientifically limited. Correctness and usefulness must both be investigated.

## 14.4 Actual encrypted runs

The bundled OpenFHE validation includes three public synthetic fixtures with five samples, two features, three hidden units, and three classes. The mixed degree-two fixture took approximately 0.243 seconds for circuit evaluation in its recorded single run; the mixed degree-six fixture took approximately 0.385 seconds. Their maximum observed discrepancies were approximately $4.02\times10^{-9}$ and $4.22\times10^{-9}$. The constant fixture is also included. These are local functional observations, not a latency benchmark.

The trained synthetic two-stage run uses 16 validation inputs. Eleven pass the fast gate; only five enter the precise stage; three of those pass and two remain inconclusive. The recorded state counts demonstrate actual selective invocation. The release also executes a trained OptDigits MLP fast profile on eight validation inputs. Exact timings, parameters, and discrepancies are preserved in the result snapshots rather than rounded into a universal performance claim.

The two-stage run's fast and precise configurations differ in depth and scale. Their contexts are generated separately. The precise subset is smaller, but it still occupies a SIMD batch. Do not multiply the measured full-batch precise time by the retry fraction and call that a measured cost. Chapter 16 explains the batching issue.

An additional always-precise run on the same 16 synthetic validation inputs accepted 14 and left two inconclusive, matching the two-stage run's final accepted count. Its measured circuit evaluation took 5.024 seconds. The two-stage run spent 0.823 seconds in fast evaluation and 5.111 seconds in precise evaluation, for 5.934 seconds combined. Cold instrumented process work was 5.535 seconds for always-precise and 6.708 seconds across the two stages. These single observations show no speedup for this local batch arrangement. They are a useful feasibility warning, not a statistical comparison: the precision-stage cost did not shrink proportionally with the five-input subset.

The trained OptDigits fast run had eight inputs, zero gate acceptances, and a maximum observed execution discrepancy of approximately $1.06\times10^{-7}$. Its 64 feature ciphertexts occupied about 235 million serialized input bytes. This exposes a second limitation of the simple feature-major harness: correctness-oriented packing can be expensive. The size is a local serialization measurement, not a network benchmark.

## 14.5 Diagnose low coverage in a fixed order

First check whether the exact polynomial already disagrees frequently with the reference. If so, a tighter verifier alone cannot make every input acceptable; the function being evaluated is different. Next check whether the true per-input discrepancy is small but the published interval is much wider. That pattern identifies verification or representation conservatism.

Then inspect the gap slack and blocking pairs. A few dominant pairs suggest a potentially useful sparse representation. Almost every pair blocking almost every point suggests that local sparse publication may have little advantage. Check whether tighter regions improve the actual bound or whether residual dependence remains the dominant source of looseness.

Finally inspect construction restrictions: feature cap, maximum depth, threshold family, proof-call exhaustion, byte admission, and lookahead allocation. A better search can only help if useful verified candidates exist. A tighter verifier can only help if the polynomial-reference discrepancy and execution allowance leave room for acceptance.

```bash
python scripts/diagnose_run.py \
  --run runs/pendigits_pilot/experiment \
  --method sparse_bundle
```

The diagnostic reports blocking-pair frequencies and distributions of minimum gate slack and bound width. It never overwrites verified bounds with empirical estimates. Use it to choose the next controlled experiment, not to justify a smaller unproved bound.

**Checkpoint 14.** Write a one-page interpretation of the real-data pilot that includes its unfavorable result. Propose one change to polynomial approximation, one to verification, and one to search; explain how an experiment would isolate each change.

# 15. The experimental program

## 15.1 Questions and falsifiable outcomes

| Question | Experiment | Evidence that would weaken the proposal |
|---|---|---|
| Do direct pair bounds help? | Same model/profile, compare coordinate and direct pair formats | Little gain after charging complete metadata size |
| Does localization help? | Compare root and dense regional bounds over budget frontiers | Useful refinement requires impractical proof or storage cost |
| Does sparse publication help? | Compare sparse and strong dense methods at matched realized resources | Sparse loses to the dense frontier or a strong global bound |
| Do bundles matter beyond a constructed example? | Compare single and bundle construction across seeds and tasks | Equal behavior on learned networks, or gains only from unfair candidate differences |
| Does bounded lookahead justify its cost? | Compare matched cumulative proof budgets with and without lookahead | Extra search consumes budget without stable held-out improvement |
| Does acceptance produce useful HE savings? | Actual selective invocation against matched always-precise execution | Setup, batching, retry, or client overhead removes the savings |

The student should be willing to report any of these outcomes. A failed hypothesis can redirect the study before months are spent building an unnecessary deployment. The initial pilots already justify caution about real-data usefulness and static directional baselines.

## 15.2 Minimum comparison set

Retain the nine implemented methods. Add a best practical dense configuration allowed to use more bytes when the environment can realistically distribute that metadata. This prevents an artificial byte cap from manufacturing the apparent benefit of sparsity. Report both equal-budget and practical-frontier views.

Compare against the closest available certified inference and numerical-analysis methods as the implementation matures. A shared verifier can isolate representation and search effects, but it does not replace comparison with a stronger verification backend. Document 1 discusses the related-work boundary; [R5–R8] are particularly relevant to the certification component.

The project must distinguish improvements caused by better polynomial selection, stronger bounds, better partition search, fewer published entries, or different execution parameters. A single combined system result cannot establish which part contributed.

## 15.3 First budget frontier

Use the fixed frozen model/profile and one shared score cache. Sweep complete public-byte caps and cumulative proof-call caps. The supplied script preserves each public artifact, private construction log, and evaluation report.

```bash
python scripts/sweep_budgets.py \
  --model runs/synthetic_pilot/model/model.json \
  --profile runs/synthetic_pilot/model/fast.json \
  --data runs/synthetic_pilot/dataset --role val \
  --byte-budgets 4096,8192,16384,32768 \
  --proof-budgets 17,33,65 --lookahead \
  --out runs/frontier_synthetic
```

The script's defaults use ideal polynomial scores and a fixed model. It does not retrain models, perform a final test, or measure HE cost. A root artifact that cannot fit the byte cap is reported as infeasible, not assigned zero bytes and silently included as a valid representation.

For a paper, plot realized bytes and measured verifier time in addition to configured caps. A method can stop far below a cap. Comparing only the cap can hide that its realized resource usage differs from another method's.

## 15.4 Required ablations

Vary publication precision while holding the threshold grid fixed. Vary univariate subdivision depth while holding the model and profile fixed. Vary the feature cap and threshold family while retaining a fair comparator. Compare full blocker bundles with single-pair refinement. Compare inherited sparse publication with an explicitly charged dense representation. Compare lookahead on and off at equal total proof calls.

Study polynomial degrees and execution allowances separately from representation ablations. A degree sweep changes the function and circuit; an allowance sweep changes the assumed numerical contract. These are valuable system dimensions, but should not be presented as if they were merely different metadata encodings.

## 15.5 Data and model scale

Begin with the synthetic task to understand mechanisms, then PenDigits and OptDigits MLPs, then the one-ReLU CNN. Add larger class counts and input dimensions only after identifying where current conservatism originates. Direct pair storage grows quadratically with the number of classes, while routing complexity and verification cost also change.

The CNN expansion provides a controlled second architecture with the same proof structure. A deeper network requires new error propagation and potentially a stronger abstract domain. Do not call a second architecture a general deep-network solution when it still has only one nonlinear stage.

**Checkpoint 15.** Pre-register a small validation frontier: model ID, profile ID, methods, byte caps, proof caps, feature family, seeds, and exact output files. State what result would make the next experiment unnecessary.

# 16. Cost, batching, and statistical analysis

## 16.1 Start with an explicit cost model

Suppose every request is fast-eligible and precise execution is always available. Let the fast cost be $C_F$, the client check $C_C$, precise execution $C_P$, retry overhead $C_R$, and amortized setup or publication work $S/H$. If fast acceptance is $\alpha$, the elementary work model is

$$
\overline C=C_F+C_C+(1-\alpha)(C_P+C_R)+S/H.
$$

Use this model to assess feasibility from measured component costs. Every term needs the same unit and accounting scope. It is not automatically a latency model for batched or concurrent execution.

Against always-precise cost $C_P$, the corresponding break-even condition is

$$
\alpha>\frac{C_F+C_C+C_R+S/H}{C_P+C_R}.
$$

For the illustrative values 2, 0.1, 10, 0.4, and 0.2, the selective work is 4.38 at acceptance 0.8 and 10.62 at acceptance 0.2. The threshold is approximately 0.2596. These are hypothetical work units, verified arithmetic examples rather than measured milliseconds.

```bash
python -m selective_he cost --alpha 0.8
python -m selective_he cost --alpha 0.2
```

## 16.2 Account for eligibility

If only a fraction $s$ is fast-eligible and the rest go directly to precise execution, add the domain-check cost $C_D$ and use

$$
\overline C=C_D+s[C_F+C_C+(1-\alpha)(C_P+C_R)]
 +(1-s)C_P+S/H.
$$

Here $\alpha$ is conditional on fast eligibility. Overall fast acceptance is $s\alpha$. With the previous values, $s=0.4$, $\alpha=0.8$, and $C_D=0.01$, the model gives 7.882 work units. Passing 0.32 as conditional acceptance would double-count ineligibility.

```bash
python -m selective_he cost --alpha 0.8 \
  --eligibility 0.4 --domain-check 0.01
```

The model assumes precise availability and constant costs. Unavailable profiles, variable batches, and failures require accounting by state. Preserve those states in the logs; do not force them into this simplified formula.

## 16.3 Setup is amortized work

$S/H$ spreads declared setup or publication work over $H$ requests; it is not per-request latency. Report cold-start latency, warm latency, and amortized total work separately.

The harness measures fresh contexts and keys. A warm-service experiment must measure a declared reuse policy separately. Apply consistent setup accounting to both methods, including model compilation, metadata distribution, and cached client validation.

## 16.4 SIMD changes the savings mechanism

A smaller nonempty SIMD subset can cost nearly as much as a fuller batch because the ring dimension and circuit need not shrink. Thus 70% fast acceptance does not imply 70% less precise-stage cryptographic work.

If a whole batch is retried whenever any member fails the fast gate, and individual acceptances were independent with probability $\alpha$, the probability of a batch retry would be $1-\alpha^b$ for batch size $b$. With $\alpha=0.9$ and $b=8$, this is approximately 0.5695. Independence is an illustrative assumption, not a property of the dataset; correlated inputs require direct measurement.

The supplied policy compacts unresolved rows into a new precise batch. It does not accumulate retries across a request stream. Adding that scheduler requires accounting for waiting time, packing, queueing, and possible information disclosures.

## 16.5 Latency distributions and matched outcomes

Report request or batch distributions as well as means. Selection can reduce average work while increasing p95 latency for retried requests. Separate throughput, latency, setup, and client computation. Predeclare warmup and repetitions; randomize or interleave method order to reduce machine-load drift.

Compare systems that provide matched evidence and final output conditions. Always-precise execution with no gate may return more labels but lacks the same agreement condition. Always-precise with the same final gate may abstain. A claimed speedup must state which comparison is being made and whether final accepted coverage differs.

## 16.6 Statistical reporting

The exploratory paired row bootstrap compares coverage on an identical score cache, conditional on a trained model and configuration. It omits training-seed uncertainty, writer clustering, hyperparameter selection, and multiple-configuration testing. Its interval is diagnostic, not a final inferential analysis.

For a final study, use multiple predeclared training seeds and report per-seed results as well as aggregate behavior. Preserve pairing across methods within each seed. If writer or device identifiers become available, consider the appropriate grouping rather than assuming all rows are independent. State the resampling unit and the uncertainty source in every interval caption.

Zero observed accepted disagreements can coexist with a nonzero unknown population disagreement probability. Approximation validity comes from the verifier; execution evidence must retain its justified scope. A binomial confidence interval does not turn an empirical maximum into a deterministic whole-domain bound.

**Checkpoint 16.** Use the cost command to reproduce all three numerical examples. Then explain why the actual 16-input HE run cannot be evaluated by multiplying precise-batch time by five sixteenths.

# 17. Failure analysis and regression tests

## 17.1 Stop conditions are part of the implementation

| Symptom | Likely explanation | First investigation |
|---|---|---|
| Nearly zero acceptance | Large approximation error, loose bounds, large allowance, or tiny search budget | Compare actual discrepancy, public width, and gate slack |
| A conditional accepted disagreement | Wrong sign, pair orientation, input identity, bound, or gate | Stop; preserve the complete counterexample |
| Public bound fails a point audit | Verifier/publication bug or mismatched model/profile | Re-run exact owner audit and inspect identities |
| HE error exceeds allowance | Assumption too small, wrong circuit/configuration, conversion, or numerical failure | Inspect exact discrepancy and actual parameters |
| Root artifact exceeds budget | Mandatory metadata and root bounds do not fit | Mark resource infeasibility; enlarge budget only in a declared comparison |
| Greedy stops at one node | No positive permitted immediate action, exhausted search, or missing complementarity | Inspect stop reason and lookahead logs |
| New run differs in byte count | Changed identity, rounding, topology, parameters, or serializer | Compare canonical records field by field |
| HE backend fails | Build, depth, range, settings, or executable issue | Read saved stderr/status; preserve failure denominator |

## 17.2 A minimum counterexample record

When a scientific invariant fails, save the model and profile IDs, artifact ID, exact input, original role and row index, exact reference and polynomial scores, returned scores, effective pair bounds, allowance, routing path, and backend provenance. Include the observed condition that failed and the smallest reproduction command.

Do not immediately change a tolerance to make the test pass. First determine whether the premise was false, the verifier was unsound, the public representation was misapplied, or the finite implementation did not match the declared model. These diagnoses imply different fixes and different claims.

## 17.3 Boundary cases students should be able to reproduce

The core tests cover a threshold equality, a tiny positive rational margin beyond equality, positive and negative outward rounding, a split-boundary input, reversed directional pairs, equal output rows, reference ties, returned-score ties, missing root pairs, and malformed topology. The compiler tests cover discarded proof costs, cache hits, failed candidate proofs, exact byte admission, and a useful two-split action whose first step has zero gain.

The CNN tests check both exact mathematical expansion and numerical gradients. The data tests protect split provenance and dyadic transforms. The experiment tests protect unsupported/direct-precise routing, failed attempts, cache consistency, undefined denominators, and cost formulas. The HE tests reject malformed or insecure-looking result records and include an optional actual encrypted execution.

These tests guard distinct scientific risks. Adding many tests that merely duplicate a function's own calculation is less valuable than adding one independently understood counterexample for a new proof obligation.

## 17.4 Owner recheck failure is not always unsoundness

The verifier's enclosure can be conservative. If the owner audit uses different subdivision settings or loses a useful ancestor enclosure, it may fail to establish a publication that is nevertheless true. The supplied auditor rechecks every derived node box and retains ancestor proof intersections, including information that justified a dense table before redundant internal entries were removed.

Its statuses distinguish successful re-establishment, inability to establish with the chosen enclosures, and malformed inputs. When the status is `NOT_ESTABLISHED`, inspect the required and published values. Do not report the publication as false without a mathematical argument or counterexample.

## 17.5 Operational troubleshooting

If Python cannot import the package, verify the current directory contains `selective_he` and that the intended virtual environment is active. If NumPy is missing, install the pinned requirements in that environment. If a report cannot be serialized, inspect for nonfinite values rather than enabling nonstandard JSON constants.

If OpenFHE is unavailable, continue the exact approximation and synthetic gate work, but mark the actual HE test as unexecuted. If the build fails, preserve the compiler and CMake output and follow the pinned backend guide. Do not disable security or noise checks to bypass a failure. If a declared depth is insufficient, change the explicit configuration, regenerate its provenance, and rerun the appropriate numerical experiment.

**Checkpoint 17.** Select three tests and explain the scientific claim each protects. At least one explanation must concern a plausible wrong answer that would look numerically reasonable in an ordinary accuracy report.

# 18. Extensions: implementation work versus research work

## 18.1 Tighten the right source of conservatism

The current verifier has an exact affine input range and exact rational univariate polynomial enclosures, but combines hidden residuals independently. If dependence dominates, increasing the Bernstein subdivision depth may produce little benefit. Possible research directions include stronger relational abstractions, jointly bounding selected class-gap expressions, or using a verifier that exploits shared input dependencies [R5–R8].

A stronger verifier can be integrated behind the box-certificate interface, but its output must preserve the same sign convention, model identity, domain meaning, and evidence scope. Compare both bound quality and total proof cost. Tighter bounds obtained at an impractical offline cost may not improve the relevant frontier.

## 18.2 Region design and public representation

Coordinate boxes are easy for a client to route through, but may partition the input space inefficiently. Richer region families could reduce conservatism while increasing lookup, metadata, verification, or disclosure costs. A new region family needs an explicit client membership rule and a sound region verifier. It also changes the baseline comparison.

Directional regional bounds are a natural extension because the static directional baseline is already strong. The acceptance test must select the correct orientation for every candidate class, and the forecast must handle returned-winner stability. Never reuse an absolute-bound ranking formula after changing the representation without re-deriving its sufficient condition.

## 18.3 Search and publication

The initial constructor has bounded two-split lookahead and witness-preserving blocker bundles. It has no global optimality guarantee. Research extensions might improve candidate reuse, lookahead allocation, branch selection, or the treatment of shared routing cost. Evaluate those ideas with the same cumulative proof accounting and realistic dense comparators.

A general equal-topology replay tool would help separate topology selection from pair publication. It is not implemented as a standalone command in this release. Students can first add it as a controlled experimental tool, then compare dense and sparse publication on an identical fixed tree with identical underlying certificates.

Selective verification is another separate extension. The current box verifier generally computes all output pairs. A method that proves only needed pairs could reduce offline work, but it must charge discovery of those pairs and preserve validity for every published statement. Sparse storage alone is insufficient evidence for that claim.

## 18.4 Deeper networks

A deeper network no longer shares identical preactivations between the reference and polynomial paths after the first nonlinear stage. Repeating the one-layer residual formula without propagating earlier errors is unsound. A simple starting recursion uses the ReLU Lipschitz property and an approximation allowance over the polynomial path's validated preactivation range:

$$
r_0=0,\qquad r_\ell=|W_\ell|r_{\ell-1}+\varepsilon_\ell.
$$

The final class-gap error can then be projected using the absolute difference between output rows. This recursion is a starting proof obligation, not an implemented deep-network verifier in this bundle. The domain for each approximation allowance and all finite-arithmetic premises must be justified. Stronger relational analyses may be necessary for useful bounds.

## 18.5 Actual execution contracts

The most consequential missing guarantee is a usable, configuration-bound CKKS execution allowance. Study composable noise/error models and parameter-management work [R11, R13]. Define the exact circuit, input domain, coefficient semantics, scale/level operations, randomness assumptions, and query scope. Show how a derived allowance is linked to the executable configuration and invalidated when that configuration changes.

A very loose valid allowance can make the gate useless. Therefore the feasibility criterion is both soundness and usefulness. If a practical formal allowance cannot be obtained, the study may still support a clearly labeled empirical systems contribution, but its abstract and theorem statements must change accordingly.

## 18.6 Deployment and security boundaries

The release does not implement a two-host transport, authenticated deployment, malicious-server verification, circuit privacy, or a formal model-privacy guarantee for public metadata. Adding a network layer is engineering work with new measurement and security requirements. It does not automatically strengthen the numerical claim.

The original protocol assumes the client can see decoded score vectors. Retried clients can see both fast and precise outputs, and the evaluator can observe a retry event in a direct implementation. The public routing metadata can also reveal model-derived structure. These disclosures belong in the stated service model. They should not be concealed by labeling the entire system simply private inference.

**Checkpoint 18.** Choose one extension and write its new proof obligations, its required baseline, the files that would change, and the observation that would show it did not help.

# 19. Student work plan and advisor decisions

## 19.1 An ordered eight-week plan

| Period | Work | Concrete deliverable |
|---|---|---|
| Week 1 | Run the toy, explain the gate, inspect exact semantics and data roles | Reproduction log, one hand derivation, annotated file map |
| Week 2 | Reproduce synthetic and real-data pilots; diagnose low coverage | Evidence table, blocking-pair report, three controlled hypotheses |
| Week 3 | Construct validation frontiers with strong static and dense baselines | Configurations, artifacts, logs, frontier plots, unfavorable cases |
| Week 4 | Isolate publication, search, and verifier effects | Equal-topology or equivalent controlled ablation; updated research claim |
| Week 5 | Reproduce actual HE and investigate execution allowance feasibility | Circuit/parameter ledger, observed-error report, formal-model gap analysis |
| Week 6 | Measure actual selective versus always-precise behavior under declared batching | Timings, sizes, state counts, matched-coverage comparison |
| Week 7 | Repeat the frozen promising configurations across seeds and the second architecture | Per-seed results and limitations; no selective omission |
| Week 8 | Freeze the final protocol, evaluate the test role if justified, draft the paper story | Reproducible release, result tables, claim-evidence map, advisor decision memo |

This schedule is an order of work, not a promise that a publishable result will appear in eight weeks. A negative feasibility gate should change the next task. The student should not proceed to a large deployment solely because a calendar says it is time.

## 19.2 First advisor meeting

The student should bring the toy comparison, one exact certificate, one public artifact, one private compiler log, and one actual or explicitly skipped HE test record. Ask the student to explain why the directional baseline wins on the toy, why the greedy root can stop early, and why precise execution still has an inconclusive state.

If these explanations are unclear, assign a small derivation or counterexample before authorizing a larger experiment. The bottleneck at this point is conceptual correctness, not compute availability.

## 19.3 Feasibility decisions

After real-data diagnostics, decide whether the existing box verifier can produce a useful frontier at plausible resources. If almost all improvements require very large regions tables, consider a stronger abstraction or a different application domain. If the true polynomial-reference discrepancy is the main blocker, prioritize the approximation design. If useful certificates exist but the constructor misses them, prioritize search.

After actual HE measurements, decide whether the workload supports selective savings. Small SIMD batches, fresh setup, or a costly fallback can eliminate the benefit. A favorable acceptance percentage alone is not sufficient. Record the decision and the evidence rather than continuing with the same performance story by inertia.

## 19.4 Minimum evidence for a paper claim

| Proposed claim | Minimum supporting evidence |
|---|---|
| Sound mathematical approximation bounds | Stated theorem, exact verifier implementation, owner recheck, independent understood regression cases |
| Compact representation advantage | Full-byte frontier against strong dense and static methods, comparable proof work, multiple settings |
| Better construction | Controlled search/publication ablations and all attempted verifier work |
| Useful actual HE policy | Real encrypted runs, complete state accounting, matched comparison, batching and setup scope |
| End-to-end formal agreement guarantee | Justified execution allowance bound to the actual supported configuration and query scope |
| Standalone research contribution | A useful problem, defensible distinction from prior work, and evidence beyond a hand-constructed example |

The research can fit into a thesis program on dependable private computation, but that connection does not substitute for the standalone evidence above. This handbook deliberately keeps the third study's scientific acceptance criteria independent of the existence of the earlier papers.

## 19.5 Weekly student report template

Each report states the question, fixed configuration and role, code revision, exact command, output files, main finding, unfavorable case, and next decision. Include attempted-input and final-state counts. Explain changed numbers by identifying changes to the model, profile, representation, execution configuration, or evaluation set.

Provide the command, configuration, and source data needed to reproduce each finding. A plot screenshot alone is insufficient.

**Checkpoint 19.** Write a two-paragraph paper pitch: one paragraph stating the problem and candidate contribution, and one stating what evidence is still missing. Do not describe the recorded pilots as proof that the proposed method is superior.

# Appendix A. Command reference

All paths below are relative to the extracted repository root unless they are absolute paths. Use a distinct output directory for each scientific run. Commands may overwrite ordinary generated files in an existing output directory; HE backend invocations additionally create unique private subdirectories.

| Command | Required inputs | Main outputs |
|---|---|---|
| `doctor` | None; optional HE binary | Environment JSON on stdout |
| `prepare` | Dataset name and output directory | Prepared arrays and provenance manifest |
| `train` | Prepared data and output directory | Frozen model and training report; optional frozen CNN |
| `fit` | Frozen model, degree, allowance, output | Profile and fitting report |
| `verify` | Model, profile, subdivision depth | Whole-domain exact certificate |
| `compile` | Model, profile, development data, options | Public artifact and private construction log |
| `evaluate` | Model, profile, artifact, reporting role | Score cache and evaluation report |
| `pipeline` | Complete JSON configuration | End-to-end pilot directory |
| `toy` | Output directory; optional backend/count | Hand-checkable comparison and replay |
| `cost` | Conditional acceptance and work assumptions | Explicit hypothetical work calculation |
| `he` | Model/profile/artifact/data, binary, settings | Actual CKKS run, cache, observed-error and gate reports |
| `he-policy` | Two profiles and artifacts plus HE inputs | Actual selective invocation and complete state report |
| `audit` | Public artifact | Format, identity, and byte validation |

For every command, `--help` lists the exact accepted arguments. The custom JSON options files pass keyword arguments to the corresponding functions. Unknown fields fail rather than silently changing the intended experiment.

## A.1 Exact audit and diagnostics

```bash
python scripts/recheck_public.py --help
python scripts/diagnose_run.py --help
python scripts/sweep_budgets.py --help
```

The owner audit accepts `--output` for a saved report. Exit code zero means the selected verifier re-established the approximation statements, one means it could not establish them, and two indicates invalid input or an error. The diagnostic script reads a completed comparison; the frontier script constructs new artifacts and evaluates them.

## A.2 Export a static figure

```bash
python -m pip install -r requirements-plots.txt
python scripts/plot_comparison.py \
  --csv runs/synthetic_pilot/experiment/comparison.csv \
  --out runs/synthetic_pilot/coverage.png
```

The exported figure compares pilot coverage and complete public bytes. Its title explicitly avoids a speedup claim. For a publication figure, add the model/profile, data role, construction limits, evidence layer, and uncertainty scope in the caption.

## A.3 Final held-out evaluation

After selecting and freezing a protocol, run `evaluate` on the test role using its existing model, profile, and artifact. Do not use `compile` on the test role: the constructor's command intentionally selects development data. If a final two-stage test is needed, generate both fixed-profile caches on the same ordered test inputs and replay the policy, or execute the actual HE policy with the declared test subset and batching protocol.

```bash
python -m selective_he evaluate \
  --model runs/frozen/model.json --profile runs/frozen/fast.json \
  --artifact runs/frozen/fast_public.json \
  --data runs/data/optdigits --role test --backend ideal \
  --out runs/final_test/fast.evaluation.private.json
```

The example assumes the frozen files have been deliberately placed at the displayed paths. It is a protocol example, not a promise that those paths already exist in the ZIP.

# Appendix B. Core Python interfaces

## B.1 Frozen mathematical objects

```python
Model(w1, b1, w2, b2, lower, upper,
      class_labels=None, preprocess_id="identity-v1", name="model")

Profile(model_id, coefficients, eta, name="profile",
        execution_evidence="ASSUMED",
        execution_model_id="uninstantiated")

eval_reference(model, x)
eval_polynomial(model, profile, x)
argmax_exact(scores)
```

The first weight matrix has shape hidden-by-input; the second has shape classes-by-hidden. Coefficients are hidden-by-polynomial-power with ascending powers. Labels are unique strings. Exact evaluators return rational score vectors. `to_dict` and `from_dict` preserve and validate content identities.

## B.2 Verification and publication

```python
verify_box(model, profile, lower=None, upper=None, subdivisions=1)
make_global_artifact(model, profile, certificate,
                     kind="pair_abs", bound_bits=20)
validate_artifact(artifact, expected_model_id=None,
                  expected_profile_id=None)
lookup_bounds(artifact, x)
check_scores(artifact, x, scores, expected_profile_id=None)
artifact_bytes(artifact)
```

The certificate exposes preactivation and residual intervals, coordinate bounds, and pair matrices. The lookup exposes the routing path and effective oriented pair intervals. Malformed artifacts raise an error. A valid artifact applied to an unsupported input produces an unsupported decision. Invalid numerical score output is separately rejected.

## B.3 Construction options

| Option | Default | Meaning |
|---|---:|---|
| `method` | `sparse_bundle` | One of nine documented methods |
| `max_bytes` | 65,536 | Complete sealed public JSON limit |
| `max_verify_calls` | 129 | Cumulative new box-verifier calls |
| `max_depth` | 5 | Maximum routing depth |
| `bound_bits` | 20 | Outward dyadic publication precision |
| `subdivisions` | 1 | Binary univariate verification depth |
| `max_features` | No cap | Candidate feature-list cap |
| `thresholds_per_feature` | 1 | Midpoint plus permitted adaptive proposals |
| `threshold_bits` | 24 | Split threshold grid precision |
| `lookahead` | False | Enable bounded two-split search for greedy methods |
| `lookahead_fraction` | 1/10 | Reserved fraction of proof calls |
| `seed` | 0 | Reproducible feature/candidate policy |
| `retry_work` | 1 | Declared saved-work unit per forecast rescue |
| `node_lookup_work` | 0 | Declared added node-visit cost |
| `entry_lookup_work` | 0 | Declared added override-visit cost |

See `docs/COMPILER.md` for enumeration, cache, rounding, and reservation details. `compile_artifact` returns the public artifact and a separate private log. It never substitutes sampled residual maxima for failed whole-box proofs.

## B.4 Experiments and HE adapter

```python
score_cache(model, profile, inputs, labels=None,
            backend="ideal", seed=11,
            decoded_scores=None, provenance=None)
evaluate_artifact(artifact, cache, audit_points=True)
policy_replay(fast_artifact, precise_artifact,
              fast_cache, precise_cache)
run_openfhe(model, profile, inputs, binary, workdir, settings=None)
```

`run_openfhe` accepts an `OpenFHESettings` object or matching dictionary. The default settings are depth eight, scale bits forty, first-modulus bits sixty, automatic batch size, and a 600-second timeout. The supplied fast and precise configuration files deliberately choose different settings. No setting is validated as a formal execution-error contract in this release.

# Appendix C. File schemas and reporting ledger

## C.1 Generated files in a pipeline run

| Relative path | Contents | Disclosure/evidence role |
|---|---|---|
| `dataset/manifest.json` | Source, hash, preprocessing, role counts | Dataset provenance |
| `dataset/dataset.npz` | Four roles and original-row indices | Research data; private if underlying data are private |
| `model/model.json` | Exact frozen weights and domain | Model-owner object |
| `model/training.json` | Configuration, history, accuracy | Training diagnostic |
| `model/fast.json`, `precise.json` | Exact polynomial profiles and allowances | Mathematical profile definitions |
| `run_manifest.private.json` | Configuration, identities, role subsets, environment | Reproduction ledger |
| `experiment/public/METHOD.json` | Sealed public metadata | Intended client-evaluable artifact |
| `experiment/public/METHOD.private.json` | Candidate/proof/accounting log | Private construction evidence |
| `experiment/scores_fast.private.json` | Common exact and returned scores | Private paired-evaluation cache |
| `experiment/METHOD.evaluation.private.json` | Every decision and aggregate metrics | Gate experiment |
| `experiment/METHOD.policy.private.json` | Two-stage replay states | Logical policy experiment |
| `experiment/comparison.csv` | Compact baseline comparison | Plot-ready summary |
| `experiment/comparison.json` | Summaries, assumptions, exploratory intervals | Full comparison record |

The generated run directory is not automatically a publishable artifact. Select the intended public files and review any examples containing inputs, weights, or reference outputs. The release snapshots use public benchmark or generated data, and their inclusion does not authorize publishing future private datasets.

## C.2 Minimum table for each final experiment

Record dataset and role; original and selected row counts; model/profile IDs; approximation degree; execution allowance and evidence; method; configured and realized metadata size; configured and actual proof work; supported count; fast accepted count; direct-precise count; retry count; precise accepted count; inconclusive count; unsupported count; failures; accepted disagreement; and accepted label accuracy where labels exist.

For actual HE, add ring dimension, total modulus information, scale/level configuration, batch size and active rows, ciphertext/key sizes, setup policy, per-stage timings, observed discrepancy, allowance exceedances, and the profile-binding limitation. A table may move detailed fields to an appendix, but the machine-readable ledger should preserve them.

## C.3 Figure caption template

State the fixed model and profile, data role and subset, score backend, comparator set, resource axes, construction limits, number of seeds/repetitions, and uncertainty scope. End with the claim supported by that figure. For example, a metadata frontier supports a representation-efficiency claim; it does not alone establish encrypted latency savings.

## C.4 Claim-evidence wording

| Evidence available | Defensible wording | Additional work for a stronger claim |
|---|---|---|
| Exact whole-box approximation certificate | Verified reference-versus-polynomial bound on the declared box | Execution allowance for decoded HE outputs |
| Ideal or bounded synthetic gate run | Accepted outputs agree under the defined mathematical execution model | Actual HE execution and justified numerical contract |
| Actual HE batch, observed error below allowance | Conditional gate exercised on real CKKS; measured discrepancy reported | Execution proof tied to the domain and configuration |
| Sparse artifact smaller at equal measured coverage | Storage benefit in that fixed comparison | Multiple seeds/settings and strong frontier baselines |
| Faster local selective run | Local measured improvement under the stated setup and batching | Repeated matched workload and deployment scope |

# Appendix D. Student delivery checklist

## D.1 Before changing the research method

The student can run the toy, explain its baseline ranking, reproduce the exact gate, identify every data role, distinguish model fitting from verification, and inspect a compiler stop reason. The student has read the actual pilot limitations and understands why high reference accuracy did not produce high selective coverage on the real-data pilots.

## D.2 Before claiming a representation improvement

The comparison uses complete serialized bytes, identical frozen model/profile and score cache, cumulative attempted proof work, strong global directional and dense baselines, and a declared candidate policy. It includes an ordinary partition control and an ablation separating bundle handling from other changes. All unsuccessful attempts are retained.

## D.3 Before claiming an HE performance improvement

The implementation executes actual encryption and decryption, records actual parameters, uses a consistent setup policy, handles all final states, measures retry and packing behavior, and compares matched output/evidence conditions. Simulated disturbances and replay timings are explicitly separated. The execution allowance's proof status is stated without ambiguity.

## D.4 Before the final test

The protocol, code revision, seeds, subset rule, profiles, allowance policy, comparator set, resource grid, and statistical analysis are frozen. The final test is run once according to that protocol, and any later change is treated as a new study decision rather than silently incorporated into the same result.

## D.5 Before sending the manuscript to the advisor

Every main claim has a supporting theorem, experiment, or explicit qualification. Every plotted value has a saved source record and reproduction command. The limitations include poor coverage, static-baseline strength, search incompleteness, batch economics, execution-error scope, and the absence of a deployed privacy/security claim where applicable. The student can explain what is independently valuable about the study even without the earlier thesis papers.

# References

The numbered literature entries retain the identifiers used in Documents 0 and 1 where applicable. Official API and build references are added for this handbook. Implementation-specific claims and numerical pilot tables are supported by the corresponding source code, tests, manifests, and recorded result files in Document 3. All release observations refer to the 27 October 2026 preparation of version 0.1.0.

**[R1]** Jung Hee Cheon, Andrey Kim, Miran Kim, and Yongsoo Song. *Homomorphic Encryption for Arithmetic of Approximate Numbers*. ASIACRYPT 2017, 2017. Earlier version: Cryptology ePrint Archive, Paper 2016/421.

<https://eprint.iacr.org/2016/421>

**[R5]** Gagandeep Singh, Timon Gehr, Markus Püschel, and Martin Vechev. *An Abstract Domain for Certifying Neural Networks*. Proceedings of the ACM on Programming Languages 3, POPL, Article 41, 2019. DOI: 10.1145/3290354.

<https://files.sri.inf.ethz.ch/website/papers/DeepPoly.pdf>

**[R6]** Edoardo Manino, Bernardo Magri, Mustafa Mustafa, and Lucas Cordeiro. *Certified Private Inference on Neural Networks via Lipschitz-Guided Abstraction Refinement*. Proceedings of the 6th Workshop on Formal Methods for ML-Enabled Autonomous Systems, Kalpa Publications in Computing 16, pp. 35-46, 2023. DOI: 10.29007/59w3.

<https://easychair.org/publications/paper/bVbP>

**[R7]** Philipp Kern, Edoardo Manino, and Carsten Sinz. *Certified Error Analysis of Homomorphically Encrypted Neural Networks*. AI Verification, SAIV 2025, Lecture Notes in Computer Science 15947, pp. 156-179, Springer, 2026. The publisher's recommended citation uses 2026; the conference was SAIV 2025 and the chapter was first online on 28 October 2025. DOI: 10.1007/978-3-031-99991-8_8. An author-linked version is available at https://openreview.net/forum?id=A6VgbtBrkG.

<https://link.springer.com/chapter/10.1007/978-3-031-99991-8_8>

**[R8]** Philipp Kern, Lorenzo Rovida, Samuel Teuber, Edoardo Manino, Carsten Sinz, and Alberto Leporati. *Encrypted Neural Networks without Overflows*. arXiv:2605.23096v2, preprint, 2026. Version 2 dated 25 August 2026.

<https://arxiv.org/abs/2605.23096v2>

**[R11]** Yongwoo Lee, Seonyoung Cheon, Dongkwan Kim, Dongyoon Lee, and Hanjun Kim. *ELASM: Error-Latency-Aware Scale Management for Fully Homomorphic Encryption*. 32nd USENIX Security Symposium, pp. 4697-4714, 2023. 

<https://www.usenix.org/conference/usenixsecurity23/presentation/lee-yongwoo>

**[R12]** Wei Ao and Vishnu Naresh Boddeti. *AutoFHE: Automated Adaption of CNNs for Efficient Evaluation over FHE*. 33rd USENIX Security Symposium, pp. 2173-2190, 2024. 

<https://www.usenix.org/conference/usenixsecurity24/presentation/ao>

**[R13]** Jean-Philippe Bossuat, Anamaria Costache, Christian Mouchet, Lea Nürnberger, and Juan Ramón Troncoso-Pastoriza. *Accurate and Composable Noise Estimates for CKKS with Application to Exact HE Computation*. IACR Communications in Cryptology 2, issue 2, 2025. Earlier version: Cryptology ePrint Archive, Paper 2024/853; revised 11 August 2025.

<https://eprint.iacr.org/2024/853>

**[R14]** Rui Li, Wenyuan Wu, and Weijie Miao. *Decision-Aware Quadratic ReLU Replacement for HE-Friendly Inference*. arXiv:2605.22237v2, preprint, 2026. Version 2 dated 22 May 2026.

<https://arxiv.org/abs/2605.22237v2>

**[R16]** Ahmad Al Badawi, Andreea Alexandru, Jack Bates, Flavio Bergamaschi, David Bruce Cousins, Saroja Erabelli, Nicholas Genise, Shai Halevi, Hamish Hunt, Andrey Kim, Yongwoo Lee, Zeyu Liu, Daniele Micciancio, Carlo Pascoe, Yuriy Polyakov, Ian Quah, Saraswathy R.V., Kurt Rohloff, Jonathan Saylor, Dmitriy Suponitsky, Matthew Triplett, Vinod Vaikuntanathan, and Vincent Zucca. *OpenFHE: Open-Source Fully Homomorphic Encryption Library*. 10th Workshop on Encrypted Computing and Applied Homomorphic Cryptography, WAHC 2022, 2022. Revised ePrint version dated 12 March 2024 includes later library updates.

<https://eprint.iacr.org/2022/915>

**[R21]** Ethem Alpaydin and Fevzi Alimoglu. *Pen-Based Recognition of Handwritten Digits*. UCI Machine Learning Repository, dataset, 1996. UCI recommended dataset citation; archive and source attribution included in the implementation bundle. CC BY 4.0.

<https://archive.ics.uci.edu/dataset/81/pen%2Bbased%2Brecognition%2Bof%2Bhandwritten%2Bdigits>

**[R22]** Ethem Alpaydin and Cenk Kaynak. *Optical Recognition of Handwritten Digits*. UCI Machine Learning Repository, dataset, 1998. Official original training and test archives used. CC BY 4.0.

<https://archive.ics.uci.edu/dataset/80/optical%2Brecognition%2Bof%2Bhandwritten%2Bdigits>

**[R23]** Python Software Foundation. *fractions - Rational numbers*. Official Python documentation, 2026. Accessed 27 October 2026. The starter was validated on Python 3.12.14.

<https://docs.python.org/3/library/fractions.html>

**[R24]** NumPy Developers. *numpy.polynomial.chebyshev.Chebyshev.fit*. Official NumPy reference documentation, 2026. Accessed 27 October 2026. The starter pins NumPy 2.3.5.

<https://numpy.org/doc/stable/reference/generated/numpy.polynomial.chebyshev.Chebyshev.fit.html>

**[R25]** OpenFHE project contributors. *OpenFHE Release v1.5.1*. Official GitHub release, 2026. Pinned full commit: 1306d14f8c26bb6150d3e6ad54f28dfe1007689e. This is a reproducibility pin, not a latest-version claim.

<https://github.com/openfheorg/openfhe-development/releases/tag/v1.5.1>

**[R26]** OpenFHE project contributors. *Installing OpenFHE on Linux*. Official OpenFHE documentation, 2026. General build background; follow the bundled pinned script for this release.

<https://openfhe-development.readthedocs.io/en/latest/sphinx_rsts/intro/installation/linux.html>
