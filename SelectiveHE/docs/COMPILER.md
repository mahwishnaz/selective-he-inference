# Reading and using the bound compiler

`selective_he/compiler.py` implements a deliberately small, inspectable research
compiler. It chooses which **whole-region verified approximation bounds** to put
in a public routing tree. It does not train the reference, design an HE circuit,
establish a CKKS execution allowance, or prove that its greedy tree is optimal.

Read `IMPLEMENTATION_CONTRACT.md` for the public schema and exact core APIs. The
research motivation and acceptance theorem are developed in Documents 0 and 1;
this file describes what this particular implementation actually does.

## 1. The two different jobs

The verifier asks whether an approximation statement holds for every point in a
box. It uses the exact stored model and polynomial coefficients, rational
Bernstein enclosures, and signed interval propagation. The compiler asks which
of those already justified statements are worth publishing. Development inputs
may select thresholds, pairs, and actions. They never supply replacement error
bounds through a sampled maximum.

The reference class and the ground-truth label are also different objects. A
successful gate supports agreement with the frozen reference under the declared
execution premise. It does not establish that the reference predicts the true
label. Keep ground-truth accuracy separate in the experiment reports.

## 2. Public Python API

```python
from selective_he.compiler import CompileOptions, compile_artifact
from selective_he.exact import save_json

options = CompileOptions(
    method="sparse_bundle",
    max_bytes=32768,
    max_verify_calls=129,
    max_depth=5,
    thresholds_per_feature=1,
    lookahead=True,
)
artifact, private_log = compile_artifact(model, fast_profile, development_inputs, options)
save_json("public_fast.json", artifact)
save_json("private_compilation_log.json", private_log)
```

`model` is a `Model`; `fast_profile` is a `Profile` bound to that model's ID.
`development_inputs` is an iterable of input vectors. Its values are interpreted
as exact rationals by `F`. A supplied finite Python float means its exact stored
binary value, not an implicitly rounded decimal value. Every development input
must lie inside the model's declared domain. An unsupported input raises an
error; the compiler does not quietly remove it from the denominator.

`options` can be a `CompileOptions`, a dictionary of its fields, or `None` for
defaults. The result is `(artifact, private_log)`, two ordinary JSON-compatible
Python dictionaries. Keep the log private: it contains construction diagnostics,
box coordinates, costs, and development-set performance. It is not part of the
public artifact or its byte budget.

### Current options

| Option | Default | Actual meaning |
| --- | --- | --- |
| `method` | `"sparse_bundle"` | One method from the table below. |
| `max_bytes` | `65536` | Maximum actual sealed compact UTF-8 JSON bytes of the complete public artifact. |
| `max_verify_calls` | `129` | Maximum new proof attempts, including the root, failed proofs, discarded candidates, and lookahead. |
| `max_depth` | `5` | Maximum number of routing splits on any root-to-leaf path. |
| `bound_bits` | `20` | Published bounds are rounded outward to multiples of `2**(-bound_bits)`. |
| `subdivisions` | `1` | Binary subdivision depth inside each exact Bernstein enclosure, from 0 through 12. |
| `max_features` | `None` | Size of the deterministic seeded feature pool; `None` permits all features. |
| `thresholds_per_feature` | `1` | Maximum midpoint/quantile proposals per feature and current region. |
| `lookahead` | `False` | Enable bounded two-split exploration for one of the three greedy methods. |
| `seed` | `0` | Seed for the deterministic feature order. There is no random proof arithmetic. |
| `threshold_bits` | `24` | Exact dyadic grid for split proposals; independent of `bound_bits`. |
| `lookahead_fraction` | `"1/10"` | Fraction of proof calls reserved for lookahead when enabled. |
| `retry_work` | `"1/1"` | Common work units saved by one additional forecast acceptance. |
| `node_lookup_work` | `"0/1"` | Common work units charged per additional visited node. |
| `entry_lookup_work` | `"0/1"` | Common work units charged per additional visited override entry. |

Work and fraction fields accept values that `F` can parse. Logs canonicalize
them as rational strings. `retry_work` must be positive, lookup work must be
nonnegative, and the lookahead fraction must be in `(0,1]`. Bit counts must be
between 0 and 4096. Invalid options fail before a proof is attempted.

These costs are user-supplied common work units. They are **not measured
milliseconds**. With the default zero lookup costs, the objective is exactly
acceptance-equivalent. Measured latency calibration, per-example retry costs,
and nonuniform example weights are not implemented here.

### Implemented methods

| Method | Region selection and publication |
| --- | --- |
| `global_uniform` | One root proof; one maximum coordinate error, used as `2*q` for all class pairs. |
| `global_coordinate` | One root proof; coordinate error vector, used as `q_i + q_j`. |
| `global_pair_abs` | One root proof; direct absolute error of every class gap. |
| `global_pair_interval` | One root proof; direct signed interval of every class gap. |
| `uniform` | Breadth-first midpoint refinement; complete pair bounds in leaves. Zero-gain splits are allowed. |
| `width` | Region with largest current pair bound first; longest normalized side and midpoint; complete leaf tables. Zero-gain splits are allowed. |
| `dense_greedy` | Positive objective gain per added byte; all class pairs in both new children. |
| `sparse_single` | The same greedy objective, but each publication action supplies one active blocking pair. |
| `sparse_bundle` | The same greedy objective, using complete blocking sets and explicit union actions. |

All regional methods start from the same complete **direct global pair** table.
Uniform coordinate-error bounds are a separate weak baseline, not the default
against which the proposed compiler is allowed to claim its gain. Include the
strong direct pair and signed interval comparators in actual experiments. A
global directional bound can outperform a regional symmetric tree.

## 3. The forecast is deliberately stronger than the runtime test

The compiler evaluates the ideal polynomial scores `g(x)` exactly. It selects
the first maximum as candidate `a`. For every `j != a`, an absolute-bound
forecast requires

```text
g_a(x) - g_j(x) > B_aj(x) + 4*eta.
```

The runtime checker, applied to returned scores, uses `B_aj(x) + 2*eta`. Allowed
execution error can reduce an ideal gap by another `2*eta`, which explains the
additional allowance in the development forecast. The inequality is strict.
Equality is inconclusive. Every competitor must pass; checking only the
runner-up of one score vector is insufficient in general.

The implication is conditional: if every returned score has error at most the
declared joint allowance, a forecast-positive example passes the exact runtime
gate. An example with a negative forecast may still pass in an actual execution.
The compiler does not infer the allowance from the development examples.

The public helper is:

```python
from selective_he.compiler import forecast_acceptance
from selective_he.model import eval_polynomial

ideal_scores = [eval_polynomial(model, fast_profile, x) for x in inputs]
forecast = forecast_acceptance(artifact, inputs, ideal_scores)
```

The result has `accepted_count`, `n`, `acceptance`, `mask`, `unsupported_count`,
and `scope`. Unlike the construction API, this evaluation helper counts
out-of-domain inputs as unsupported failures in the denominator. Malformed or
nonfinite scores raise an error. The caller must provide exact or validated
ideal scores: passing ordinary floating-point results does not validate the
calculation that produced them.

For directional artifacts the sufficient forecast is
`gap > 2*eta` **and** `gap + L_aj > 4*eta` for all competitors. The first condition
ensures the returned argmax stays the ideal candidate. A positive directional
correction alone does not provide that guarantee. This sufficient condition can
be conservative, including when `eta=0` and the ideal vector has a tie.

## 4. Candidate splits, proofs, and inherited defaults

Each current leaf has a box derived from the root domain and its route. For an
allowed feature, the first proposal is the midpoint, snapped to the fixed
dyadic threshold grid. Additional proposals use adjacent development order
statistics at empirical quantile positions, then the same grid. Duplicate or
non-interior thresholds are removed. A region narrower than its permitted grid
spacing may have no admissible split.

All methods share the feature pool and threshold representation. The three
greedy methods examine all proposals that their cumulative proof budget permits.
`uniform` and `width` deliberately use their fixed midpoint rules. Use
`thresholds_per_feature=1` for a strict common-midpoint comparison. If an
experiment enables additional quantiles for adaptive search, state that fact;
do not describe a fixed midpoint control as optimizing among those quantiles.

Both proof children are closed and include the threshold. Runtime equality
routes left. Overlapping proof boxes preserve coverage at the boundary; they do
not cause two runtime routes.

Before scoring a new split, the implementation attempts proofs for both child
boxes. Each absolute child bound is

```text
min(inherited bound, outward-rounded whole-child bound).
```

An absent sparse override inherits from ancestors. A failed child proof does
not create an estimated small bound. This starter simply declines a split for
which both child certificates are unavailable; keeping the existing artifact
is safe. A root proof failure stops construction. A byte budget too small for
the complete root artifact also stops with an error.

## 5. Why the dense baseline is a real comparator

A dense split stores the complete effective pair table in both children. When
a dense leaf is subsequently split, its former local table is removed from the
now-internal node. Its already valid information has been propagated into the
new complete child tables through the minimum above. Thus dense methods do not
pay redundant all-pairs tables at every internal node.

Sparse methods keep useful ancestor entries and inherit them. The actual byte
measurement includes all root defaults, topology, thresholds, feature indices,
pair identifiers, values, labels, hashes, evidence fields, and JSON punctuation.
A comparison that counts only bound values would miss much of the routing cost.

Comparisons at equal bytes and at equal tree structure answer different
questions. At an equal structure and with identical proof settings, a dense
table has at least the bounds that sparse publication selected. Sparse
publication is intended to make useful information cheaper to store, not to
make a dense table mathematically weaker. The current compiler does not expose
a general fixed-topology replay command; the analytic test compares the same
single split explicitly. Add such replay before claiming a broad equal-tree
ablation on trained models.

## 6. Complete bundles and the objective

For every presently inconclusive development example, collect **all** pairs
that fail the forecast. Identical blocker sets are deduplicated while their
witness examples are retained. The compiler keeps a proposed bundle if the new
verified child bounds rescue at least one witness. A harder witness with the
same set must not veto an easier one.

Single-pair selection tests each active improved pair separately. Bundle
selection tests complete blocker sets, their union in each child, and a joint
union covering both children. These are explicit heuristics. They are not an
exhaustive search through pair subsets, a set-cover optimizer, or a submodular
algorithm. After every installation, forecasts and blockers are updated.

For each candidate the compiler evaluates every development input affected by
the changed leaf, including those already accepted. With `N` examples:

```text
gain = [retry_work * (new accepted count - old accepted count)
        - node_lookup_work * (new total node visits - old total node visits)
        - entry_lookup_work * (new total entry visits - old total entry visits)] / N
```

Among admissible positive-gain actions, the greedy ranking is gain per actual
additional serialized byte. Nonpositive additional-byte actions are handled
separately to avoid division by zero. Ties follow deterministic enumeration,
then gain, acceptance gain, and size. The two structural baselines do not require
positive gain; that allows them to pass through an unhelpful first split.

Only affected examples need to be recomputed, because unchanged routes and
bounds give identical traces elsewhere. Entry work counts every override entry
visited along a path, not only pairs used by the final candidate's comparison.
Root table lookup and final all-competitor comparisons are common costs and
cancel from this incremental representation objective.

### A verified analytic mechanism example

The test model is one input, one ReLU unit, and three outputs on `[0,1]`:

```text
f(x) = (2, 8/5 + 3*x/5, 3/2 + 7*x/10)
g(x) = (2, 8/5, 3/2), from the deliberately crude polynomial p(x)=0
eta  = 1/100
development inputs = 0, 1/4, 1/2, 3/4, 1
```

The root absolute bounds are `3/5`, `7/10`, and `1/10`. In the left child at
`x<=1/2`, the first candidate's two needed bounds become `3/10` and `7/20`,
before outward storage rounding. Each single entry leaves the other competitor
blocking. Publishing both rescues the three left inputs.

With depth 1, `bound_bits=20`, and a common three-call budget, the supplied
implementation gives:

| Method | Forecast accepted | Public bytes | Proof calls |
| --- | ---: | ---: | ---: |
| Global direct pair | 0 / 5 | 723 | 1 |
| Sparse single | 0 / 5 | 723 | 3 |
| Sparse bundle | 3 / 5 | 903 | 3 |
| Dense greedy | 3 / 5 | 989 | 3 |
| Uniform midpoint | 3 / 5 | 989 | 3 |
| Width midpoint | 3 / 5 | 989 | 3 |

These byte counts refer to this exact schema and default labels. At a budget of
903 bytes the sparse bundle fits and the complete dense split does not. With
sufficient bytes the dense split has the same acceptance. This example checks
the mechanism and exact budgeting. The crude polynomial, tiny model, and five
chosen points cannot establish practical research significance.

## 7. Cumulative verification budgets and bounded lookahead

The cache key is the exact lower/upper box in the current fixed model and
profile. A box's first proof attempt consumes a call, whether it succeeds,
fails, or is later discarded. Cache hits are recorded separately. Failed
attempts are also cached. A proof skipped because its budget pool is exhausted
is not cached as a mathematical failure.

Proof time is the sum of measured elapsed time inside all executed verifier
calls. It includes discarded and failed candidates. It is **not** a hard wall
time deadline. There is no option silently enforcing milliseconds instead of
the stated deterministic proof-call budget.

When lookahead is enabled, the reserved call count is
`min(floor(max_verify_calls * lookahead_fraction), max_verify_calls - 1)`.
The rest forms the main pool, leaving at least one root call. A small overall
budget can therefore reserve zero calls; inspect the logged integer.

If myopic search finds no positive action, the compiler considers a first split
whose children have already been verified. It then explores a second split in
one of those children, spending from the reserved pool. Dense intermediate
children retain full effective tables. Sparse intermediate children initially
inherit defaults; the second split may publish a single entry or bundle.
The full compound action is compared against the original artifact, so both
routing changes and all affected examples are charged. Depth limits still
apply. Lookahead results can be reused from the explicit proof cache.

This is bounded two-split exploration, not exhaustive depth-two tree search.
It does not explore every possible first-stage sparse publication, deeper
zero-gain chains, or alternative trees after its reserved budget is exhausted.
Stopping with no profitable action is not proof that no better artifact exists.

The quadratic binary regression has `f=(2*ReLU(x)-1/4, ReLU(x))`,
`p(x)=(1+x)^2/4`, `eta=1/1024`, and 65 points `j/32` on `[-1,1]`. A first
midpoint leaves the root error unchanged. With depth 3 and 31 allowed calls,
myopic greedy accepts 19/65 forecast examples and remains a one-node artifact.
The bounded-lookahead variants accept 40/65 with seven nodes, using 11 total
calls, of which 3 are from the reserved pool. This is a regression showing the
intended escape from myopic failure, not an optimality result. On this same
fixture, the strong global directional comparator can accept more examples;
retain it when interpreting the mechanism.

## 8. What to inspect in the private log

The log's important groups are:

| Fields | Question they answer |
| --- | --- |
| `options`, `feature_order`, `candidate_policy` | What configuration and proposal family were actually used? |
| `initial_forecast_accepted`, `final_forecast_accepted`, `development_count` | How much development forecast gain was obtained, with what denominator? |
| `initial_bytes`, `final_bytes`, `byte_accounting` | Did the complete artifact obey its byte budget? |
| `nodes`, `leaves`, `stored_override_entries` | What public representation was emitted? |
| `verify_calls`, `main_verify_calls`, `lookahead_verify_calls`, pool limits | Did all proof work fit the declared cumulative budget? |
| `verify_cache_hits`, `verify_budget_skips`, `verify_failures` | Was reuse or unavailable verification responsible for decisions? |
| `verifier_seconds`, `compiler_seconds` | How much verifier work and total construction time occurred? |
| `candidate_actions_generated`, `candidate_actions_scored`, `candidate_actions_over_byte_budget` | Were candidates excluded by bytes before scoring? |
| `verification_events` | Which exact boxes were attempted, in which phase, with what outcome and elapsed time? |
| `installed_actions` | What changed at each installation, and how much did bytes and objective change? |
| `stop_reason`, `limits` | Why did search stop, and which claims remain unsupported? |

An installed action records its kind, leaf/split or pair set, bytes before and
after, exact rational objective gain, integer accepted gain, accepted total, and
cumulative verification calls. A lookahead action records both splits. The log
does not record every rejected action's entire proposed artifact; the proof
event list and aggregate candidate counts provide cumulative accounting without
retaining all discarded public copies.

Run the compiler regressions from the repository root:

```bash
python -m unittest discover -s tests -p test_compiler.py -v
```

`tests/test_compiler.py` covers the shared-model bundle example, exact byte
admission, whole-box rechecking of emitted bounds, monotone inheritance, dense
internal-table removal, failed proofs, all-competitor conditional forecasts,
and reserved lookahead. Grid checks in those tests are implementation
regressions; they are not substituted for continuous-box verification.

## 9. Recheck the publication with the private model

The built-in command `python -m selective_he audit --artifact ...` checks public
format, content identity, topology, and canonical bytes. It cannot establish
that a bound is truthful without the model that generated it.

For an owner-side approximation audit, use the separate script:

```bash
python scripts/recheck_public.py \
  --model runs/toy/model.json \
  --profile runs/toy/fast.json \
  --artifact runs/toy/experiment/public/sparse_bundle.json \
  --subdivisions 1 \
  --output runs/toy/recheck.private.json
```

The three inputs must describe the same frozen model and profile. The script
checks model/profile IDs and metadata, independently derives every node box from
the public tree, and reruns `verify_box` on every one of those boxes. It does not
need the compiler log, development inputs, or compiler action choices. It still
uses the same exact verifier implementation; this is separate reexecution, not
an independently implemented formal verifier.

Every ancestor proof remains applicable to a descendant box. The auditor
therefore intersects signed pair intervals from all ancestor proofs and the
fresh local proof before checking a published entry. It rechecks empty internal
nodes as well: a dense compiler can delete an internal table after propagating
its valid tighter information to descendants. Requiring a fresh local enclosure
alone to justify a bound would incorrectly reject some sound artifacts.

For example, the actual residual `r(x)=3/4+x-x^2` has a subdivision-depth-1
Bernstein enclosure `[-5/4,5/4]` on `[0,2]`, `[3/4,1]` on its internal box
`[0,1]`, and `[3/4,33/32]` on `[0,3/4]`. A descendant bound of `1` is still
justified by the internal proof, even if that internal node stores no table.
The audit tests exercise this case for absolute and directional publications.

| Result / exit code | Interpretation |
| --- | --- |
| `REESTABLISHED` / 0 | Every published approximation bound was justified by the selected whole-box recheck. |
| `NOT_ESTABLISHED` / 1 | A proof attempt failed or the selected enclosures could not justify a publication. This is not a proof that the bound is false. |
| `ERROR` / 2 | A file, schema, identity, metadata, domain, or option was invalid. |

Use the same subdivision setting as construction, or a stronger enclosure, when
reproducing an audit. A looser setting may fail to re-establish an otherwise
valid artifact. The resulting report is marked private. It contains model-owner
diagnostics, makes no claim that a client can run it without weights, and sets
`execution_allowance_proved` to `false` even when the approximation check passes.

```bash
python -m unittest discover -s tests -p test_public_recheck.py -v
```

## 10. Remaining research work

The implementation deliberately leaves several extensions visible: regional
directional compilation; measured or per-request work costs; nonuniform
development weights; a general equal-topology replay ablation; actual-HE-output
empirical synthesis; richer candidate/action families; and a justified joint
CKKS execution bound. None of these should be described as already evaluated by
this starter. Train/freeze profiles first, choose compiler settings on
development/validation data, then evaluate the frozen artifact on untouched
test and declared shift populations.
