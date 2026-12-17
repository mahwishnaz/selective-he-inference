# Review round 3 — pre-registration of additional analyses (written 2026-12-02, before any run)

Training, development and validation rows only, or frozen aggregate files. The official test splits are not opened.
Output: `SelectiveHE/runs/guide/review3/`. Every result is reported whatever it is. Simulation analyses (Z1, Z2, Z4–Z7)
run first; the live runs (Z3) run alone on the host afterwards, and nothing CPU-heavy runs while they do.
Purpose (File 2, service experiment and cost model; File 1, claim on when selection saves computation):
test whether the negative cost conclusion depends on the stream length, batch size, arrival process, wait limit or
network, and characterize the leakage and the execution error better.

## Z1 — Break-even with a network transfer term (analytic on measured COST)
- F, P, R as in Stage 4 (warm b = 16 pools), plus transfer time = (input + output ciphertext bytes per batch) / B for
  bandwidth B ∈ {0.1, 1, 10} Gb/s and ∞ (no network). Retry pays the precise transfer again (re-encryption design).
- Report pooled break-even (F + T_F + R)/(P + T_P) and batch-local b = 16 break-even per bandwidth. Keys are sent once
  and are excluded.

## Z2 — Retry-bit leakage with respect to margin and class, with uncertainty (DIAG, validation rows)
- All validation rows, ideal fast scores, root artifact (as X3). Retry bit for the verifiable gate and the oracle gate.
- I(retry; reference class) and I(retry; margin quartile), where margin = top-1 minus top-2 score of the exact
  reference network, quartiles over the validation rows of each dataset.
- Plug-in and Miller–Madow corrected estimates; 95 % percentile bootstrap interval (2,000 resamples, seed 0).

## Z3 — Live validation of the simulator at the primary wait limit with long streams (COST)
- b = 16, W = 30 s, ρ ∈ {0.3, 0.7, 1.1}, the first 1,024 requests of the seed-1 stream (8 permutations), P1 and P3,
  one run each, fresh warm server per run (as Stage 4). Validation with the unchanged criterion of Stage 4
  (`stage4_des.py validate`): mean and p95 latency within ±10 %, throughput within ±5 %. At ρ = 1.1, which is above
  the capacity of P3, latency is a transient value; the result is reported whatever it is, with that note.

## Z4 — Growth of the maximum CKKS error with the number of executions (HE, DIAG) and per-gate soundness counts
- Validation executions of Y3 (warm campaigns, b = 1, 16; OptDigits and PenDigits). For subsample sizes
  n ∈ {16, 32, 64, …, all} rows, the median over 1,000 random subsamples (seed 0) of the maximum per-row error as a
  fraction of η, per profile.
- Frozen Stage 5 aggregates: accepted gate decisions and accepted disagreements per dataset, seed and gate (fast,
  precise), with Clopper–Pearson 95 % upper bounds.

## Z5 — Batch-size sweep of the service (COST-SIM)
- Unchanged scheduler and simulator; measured warm pools for b = 1 (Stage 4), 16 (Stage 4) and 128 (X7 timing run).
- Policies P1, P3, ORACLE_P3; ρ ∈ {0.3, 0.5, 0.7}; seeds 1–5; streams of 2,048 requests (16 permutations).
  W = 0 for b = 1; W ∈ {10, 30} s for b = 16; W ∈ {30, 90} s for b = 128.
- Report work per request, p95 latency and P3/P1 work ratio per cell; whether P3 does less work than the
  least-work P1 configuration at the same load.

## Z6 — Pass rate needed to beat a tuned always-precise service (COST-SIM, synthetic gate as X1)
- X1 simulator with independent synthetic fast-pass outcomes, a ∈ {0, 0.1, …, 1.0}, b = 16,
  W ∈ {5, 10, 30, 90} s for P3 and P1, ρ ∈ {0.3, 0.5, 0.7}, seeds 1–5, 512-request streams.
- Per load, the smallest a at which some P3 configuration (any W) has less work and lower p95 than every P1
  configuration (any W), using means over seeds; also the smallest a at which P3 has less work than the least-work P1.

## Z7 — Bursty arrivals (COST-SIM)
- Two-state Markov-modulated Poisson arrivals with the same mean rate as the Poisson stream: rates 1.8λ and 0.2λ,
  exponential sojourn times with mean 60 s in each state; same row order as the Poisson stream of the seed.
- b = 16, W ∈ {10, 30} s, ρ ∈ {0.3, 0.5, 0.7}, P1, P3, ORACLE_P3, seeds 1–5, 512-request streams.
- Report P3/P1 work and p95 ratios, compared with the Poisson results at the same W.

## Not run (reasons in `review_round_3_summary.md`)
Test-split re-analyses (writer clustering, Pareto on test streams), multi-threaded OpenFHE, smaller rings or other
packings, a shared-parameter single-encryption implementation, network emulation, a new verifier, larger compiler
budgets, the CNN under OpenFHE, an analytic η.
