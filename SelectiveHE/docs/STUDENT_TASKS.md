# Student tasks and decision gates

Read the complete companion handbook before selecting a task. This checklist is
an execution order, not a promise that a favorable paper result is already known.

## Week 1 — Explain and reproduce

Run the tests and the 129-input toy. Hand-derive the residual interval and the
all-competitor gate. Locate model/profile/artifact identities. Explain the global
directional baseline's strong toy result and the zero-gain first-split problem.

Deliver: one-page derivation, reproduction commands, annotated artifact, and a
table separating reference accuracy, agreement, coverage, and numerical evidence.

## Week 2 — Diagnose the real-data pilots

Run all four pipeline configurations. Keep official tests untouched. Reconstruct
the role identities from the original UCI members. Inspect blocking pairs, gate
slack, raw polynomial disagreement, and compiler stop reasons.

Deliver: complete pilot table including low or zero coverage; three controlled
hypotheses distinguishing approximation, verification, and search bottlenecks.

Decision gate: do not build a large deployment before understanding the poor
real-data coverage in this release.

## Weeks 3–4 — Establish a meaningful frontier

Sweep realized bytes and cumulative proof work with a fixed model/profile/cache.
Keep the directional global baseline and practical dense configurations. Isolate
single-pair versus bundle publication and lookahead versus myopic search. Keep
midpoint candidate parity unless a changed family is explicitly an ablation.

Deliver: configurations, per-seed artifacts/logs, plots, unfavorable examples,
and an explanation of what part of the proposed method helped.

Research extension: add equal-topology dense/sparse replay to isolate publication
from topology selection. This dedicated command is not present in the starter.

## Week 5 — Understand actual execution evidence

Build the pinned OpenFHE harness. Run the actual integration test and two-stage
pilot. Explain profile/configuration binding, scale versus depth, exact export,
actual batch parameters, and the difference between an observed maximum and a
formal execution allowance.

Deliver: circuit/parameter ledger and a feasibility analysis of a justified
whole-domain CKKS error model. If no usable bound is available, state the weaker
empirical claim clearly.

## Week 6 — Measure selective execution economics

Use actual encrypted selective and always-precise calls with matched output
conditions. Separate cold setup, warm work, client checks, packing, serialization,
and any network measurements actually implemented. Repeated measurements must
use a declared order and repetition protocol.

Deliver: all final states, component timing distributions, active/padded batch
sizes, and a break-even analysis. The release's one-batch synthetic comparison
does not show a speedup; explain why.

## Weeks 7–8 — Freeze or revise

Repeat promising configurations across predeclared training seeds and the second
architecture. Choose the final validation-based protocol, freeze it, and only
then evaluate the official test role. A negative feasibility gate can justify a
method change or a revised paper question instead.

Deliver: reproducible release, claim-evidence map, final tables, limitations,
and a concise standalone contribution statement.

## Weekly report

1. Question and falsifiable expectation.
2. Fixed configuration, code revision, model/profile IDs, and data role.
3. Exact command and generated files.
4. Result with every attempted input and final state accounted for.
5. Most important unfavorable observation.
6. Next decision, including a possible stop or redirection.

Never replace a failed proof with sampled maxima, a failed HE call with ideal
scores, or an inconclusive result with a forced label. These would change the
scientific object under study.
