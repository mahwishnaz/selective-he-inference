# Review round 1 — pre-registration of additional experiments (written 2026-12-02, before any run)

All experiments use training, development and validation rows only. The official test splits are not opened.
Frozen models, profiles, η = 2⁻¹⁶ (assumption), artifacts and measured Stage 4 campaign records are reused unchanged
unless an item says otherwise. Every result is reported whatever it is. Output: `SelectiveHE/runs/guide/review1/`.
Timing runs (X2, X7) run alone on the host; CPU-heavy analyses run only after them.

## X1 — Pass-rate sensitivity sweep (COST-SIM on measured COST)
Question: at which fast-gate pass rate a does selection save work and at what latency, beyond the analytic model?
- Simulator: `analysis/stage4_des.py` scheduler and the measured warm OptDigits batch pools (Stage 4 campaign,
  b = 1 and 16; b = 128 from X7 if available). Only the fast-gate outcomes are synthetic: a seeded subset of
  round(a·128) validation rows passes; precise outcomes stay the measured ones.
- Grid: a ∈ {0, 0.1, …, 1.0}; policies P1, P2, P3; b = 16 with W = 30 s, b = 1 with W = 0; ρ ∈ {0.3, 0.5, 0.7}
  (stable for P1); simulation seeds 1–5; streams of 512 requests (4 permutations of the 128 rows).
- Correlation variant: fast-pass decided per block of 16 consecutive arrivals (same marginal a).
- Report: work/P1, mean and p95 latency/P1; the smallest a with work/P1 < 1 per cell; compare with the analytic
  break-even (Eq. 2, 3) using the same pools.
- Analytic part: break-even pass rates for F/P ∈ {0.1, 0.2, …, 0.9} (pooled and batch-local, b = 16, R measured).

## X2 — Live validation of the simulator at high load (COST)
Question: does the simulator match live runs away from ρ = 0.5?
- b = 16, ρ = 0.9, W = 30 s, the first 512 requests of the seed-1 stream (4 permutations), policies P1 and P3,
  2 repetitions each in alternating order; fresh warm server per run (as Stage 4).
- Criterion (unchanged from Stage 4): simulated mean of throughput and work per request within ±10 % of the live
  mean; latency compared descriptively. Live spread (min–max over repetitions) reported.

## X3 — η sensitivity and retry-bit dependence (VERIFIED_APPROXIMATION / EMPIRICAL_HE, validation rows)
- η sensitivity: number of validation rows (128-row subset and all validation rows, ideal scores; 128-row measured
  decoded scores from the Stage 4 campaign) accepted by the fast and precise gates with η × {1, 2, 4, …, 2¹⁰} and
  η = 0; report the largest multiple that leaves every decision unchanged.
- Retry bit: per-class fast-pass rate and the empirical mutual information I(retry; reference class) and
  I(retry; true label) on all validation rows, for the verifiable fast gate (root artifact) and for the oracle gate
  (pass = agreement), plus a plug-in upper bound of 1 bit per request.

## X4 — Verifier tightness bracket (VERIFIED_APPROXIMATION vs search-based lower bound, DIAG)
- For the winner pair of each of the 64 development rows (OptDigits and PenDigits), on the root box and on ℓ∞ boxes
  of radius 1/16, 1/8, 1/4 around the row: certified upper bound (starter interval verifier) on
  (p_c − p_j) − (f_c − f_j) vs a lower bound on its supremum from search (random starts + coordinate ascent, exact
  evaluation, fixed budget of 2,000 evaluations per box, seed 0). Report median ratio certified / found.

## X5 — Compiler with the full development role (VERIFIED_APPROXIMATION)
- Methods sparse_bundle, dense_greedy, sparse_single, global_pair_interval, uniform; pilot options (depth 4, 4
  features, lookahead on), budgets 32,768 B / 33 calls and 131,072 B / 129 calls; development rows = the full
  dev role (571 OptDigits, 1,120 PenDigits) instead of 64. Report installed actions, rescued development rows and
  validation acceptance (128 rows).

## X6 — Minimax degree-2 fast polynomial (VERIFIED_APPROXIMATION, ideal scores)
- Per hidden unit, a degree-2 polynomial minimizing the maximum |ReLU(z) − p(z)| on that unit's certified root
  preactivation interval (Lawson iteration on a 4,001-point grid, coefficients rounded to 2⁻³⁰ dyadics). Same
  frozen reference, same η. Root pair bounds certified exactly; report agreement and fast-gate acceptance on the
  128 validation rows and all validation rows, against the frozen fast profile. HE cost unchanged (same degree);
  no HE run.

## X7 — Timing controls (COST, EMPIRICAL_HE)
- (a) b = 128: one warm server with 128 slots; 4 repetitions × (fast, precise) on all 128 validation rows.
- (b) zero-weight control: OptDigits model export with every exactly-zero weight replaced by 2⁻³⁰ (export only;
  reference, profiles and gate unchanged); b = 16, 2 repetitions × 8 batches × (fast, precise), as Stage 4.
- Report mean service time per batch vs the Stage 4 b = 16 pools.

## Decision use
Results enter the manuscript as robustness analyses on validation rows, labelled as such. None changes a frozen
Stage 1–6 number. A result that contradicts a manuscript claim is reported and the claim is changed.

**Amendment 1 (2026-12-02, written while X7/X2 were running and before any X2 result was seen).** The X2
criterion above misquoted Stage 4. The unchanged Stage 4 criterion, applied here with `stage4_des.py validate`
(200 simulated replicates on the live arrivals), is: mean and p95 latency within ±10 % and throughput within ±5 % of
the mean of the live repetitions. Work per request is compared descriptively.
