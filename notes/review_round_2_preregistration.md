# Review round 2 — pre-registration of additional analyses (written 2026-12-02, before any run)

Training, development and validation rows only, or frozen aggregate files. The official test splits are not opened.
Output: `SelectiveHE/runs/guide/review2/`. Every result is reported whatever it is.

## Y1 — Work vs p95-latency frontier over the wait limit, with an ungated baseline (COST-SIM)
- Trace-driven simulation (`analysis/stage4_des.py grid`, unchanged scheduler) on the Stage 4 OptDigits validation
  campaign, b = 16, W ∈ {0, 5, 10, 30, 90} s, policies P1, P2, P3, ORACLE_P3, all nine loads, seeds 1–5
  (W = 10 is the Stage 4 grid, W = 30 and 90 the Stage 4b grids; only W = 0 and 5 are new runs).
- Ungated always-precise baseline P0: P1's batches with the measured client gate time removed from each precise batch
  (work and latency reduced by the mean measured gate time per batch; reported separately as the cost of certification).
- Report, per load ρ ≤ 0.7, the (work, p95) points of every policy over W and whether any P3 point is Pareto-better than
  every P1 point (lower work and lower p95).

## Y2 — Break-even sensitivity map (analytic on measured costs)
- Pooled and batch-local (b = 1, 16, 128) break-even pass rate as functions of F/P ∈ [0.05, 0.95] and R/P ∈ {0, 0.05, 0.1},
  with the observed fast pass rate (validation 2/128 and its Clopper–Pearson upper limit) and the agreement ceiling overlaid.
- Two retry designs priced with the measured phase times: re-encryption (current) and dual upload (the client sends
  both encryptions at once; the retry then saves the precise encryption, the fast pass pays it).
- One new figure if it fits within the page limit; otherwise a table.

## Y3 — Distribution of the CKKS execution error (EMPIRICAL_HE, validation executions)
- All decoded validation executions with per-row observed error: Stage 2 caches, Stage 4 campaign (b = 1, 16), Stage 5
  step-0 PenDigits campaign, review-1 b = 128 runs. Per profile: count, quantiles (50, 90, 99, 99.9 %), maximum, all as
  fractions of η; a normal fit to the signed per-score errors and the implied probability of exceeding η per score
  (DIAG, a model, not a bound).

## Y4 — Equivalence of the compiler methods with the predeclared 1-point margin (frozen Stage 5 aggregates)
- For every method and model–seed cell, the frozen paired row-bootstrap 95 % interval of (method − root) coverage
  (`stage5_summary.json`, `paired`). Equivalence holds in a cell if the interval lies within ±1 percentage point
  (the margin of Stage 5 expectation 3). Report the number of cells and methods that pass.

## Y5 — Live check of the simulator at b = 1 (COST)
- b = 1, W = 0, ρ = 0.5, the first 128 requests of the seed-1 stream, P1 and P3, one run each; validation with the
  unchanged criterion (mean and p95 latency within ±10 %, throughput within ±5 %).

## Y6 — Data-derived supported domain (VERIFIED_APPROXIMATION)
- Domain = per-feature [min, max] over the training rows (instead of the preprocessing range). Root bounds re-certified
  with the starter verifier on that box; inputs outside it are UNSUPPORTED. Report validation fast-gate acceptance
  (128-row subset and all validation rows) and the unsupported share, for OptDigits and PenDigits.

## Analyses of frozen aggregates (no new runs)
- Clopper–Pearson intervals for all validation counts out of 32, 64 and 128 quoted in the text, and 95 % upper bounds
  for the zero accepted-disagreement counts; server-only and total work ratios (Stage 5 DES aggregates); cost per
  accepted label for every policy including the oracle.
