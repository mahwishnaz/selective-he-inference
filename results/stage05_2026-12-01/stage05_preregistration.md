# Stage 5 — pre-registration: frozen final evaluation (written 2026-12-01; NOT run)

**Status: declaration only.** Nothing in this file has been run. The official test data have not been opened.
They will be opened only after Mahwish (and the professor) approve this file and the go decision in §11.

Serves Document 4 p. 7 ("Freeze the final evaluation"), File 1 (claims and go/no-go rules) and File 2
(evaluation protocol). Every value below is fixed now. A change after the test data are opened is a protocol
violation and is reported as such.

## 1. Three separated data uses

| Use | Data | What it may influence |
|---|---|---|
| **Design** | Training partition only: `train` (model fitting), `dev` (compiler construction), `val` (every choice made in Stages 1–4b: profiles, η, budgets, methods, wait limits, arrival grid, this protocol) | Everything; already used and now frozen |
| **Estimation** | UCI official test split (`optdigits.tes`, 1,797 rows; `pendigits.tes`, 3,498 rows); writers disjoint from the training partition (person-separated by the UCI construction) | Nothing; reported once |
| **Limit testing** | Kept apart from the estimates: (i) a low-margin stratum of the *same* test rows, reported separately and never re-weighted into the estimate; (ii) constructed boundary and out-of-domain inputs (no labels, from `analysis/evidence_audit.py`); (iii) overload arrival rates in the simulation | Nothing; reported as limits |

- No oversampling of low-margin cases, so no population weighting is needed.
- **Low-margin stratum:** test rows whose exact reference top-2 margin is below the median margin of the
  dev rows of the same seed. The threshold is fixed from dev before the test is opened.
- Within the training partition the dev/val split is class-stratified, not writer-separated: per-row writer
  IDs are not in the processed UCI files. This is stated as a limitation. The test split *is* writer-separated.

## 2. Frozen seeds and rules

| Item | Value |
|---|---|
| Training seeds | **7, 8, 9** (seed 7 reproduces the pilot models exactly) |
| Split seed | 42 (role construction, unchanged) |
| Subset seed | 101 (dev subset) |
| Compiler seed | 0 |
| Simulation arrival / service seeds | 1–5 |
| Live-validation stream | seed 1 |
| HE sampling rule | **every** official test row is executed. No HE subsampling, so no sampling weights |
| CKKS randomness | OpenFHE's own; not seeded, and recorded as such |

Models are trained with the frozen pilot configurations (`configs/{optdigits,pendigits,optdigits_cnn}_pilot.json`),
changing only `training.seed`. The reference accuracy on the test split is reported for every seed. Difficult
seeds stay in the analysis; no seed is replaced.

## 3. Architectures and evidence type

| Architecture | Fast/precise profiles | Real OpenFHE execution | Ideal polynomial evaluation |
|---|---|---|---|
| OptDigits MLP (64-16-10) | degree 2 / degree 6 | **yes**: all 1,797 test rows, both profiles, every seed | yes (all nine methods) |
| PenDigits MLP (16-16-10) | degree 2 / degree 6 | **yes**: all 3,498 test rows, both profiles, every seed | yes (all nine methods) |
| OptDigits CNN (one ReLU layer, 144 hidden) | degree 2 / degree 6 | **no**: the harness reads only the MLP format (`SELECTIVE_HE_MLP_V1`) | yes (the pilot's five methods) |

CNN results are therefore VERIFIED_APPROXIMATION on ideal polynomial scores only, with no cost, latency or
EMPIRICAL_HE claim. This is stated in every CNN caption.

## 4. Per seed and dataset: what is computed

1. **Train** the reference (`pipeline` with `evaluation_role: val`). The Stage 5 run directory is new:
   `runs/stage5/<ds>/seed<s>/`. Pilot directories are not touched.
2. **Compile** on dev (design), at the pilot budgets (MLP: 32,768 B, 33 proof calls, depth 4, 4 features,
   lookahead on; CNN: the pilot's options), Arm A. MLP: all nine methods. CNN: the pilot's five methods.
3. **Freeze** the run manifest, artifacts and the low-margin threshold. Write a SHA-256 list. Only then open the
   test rows.
4. **Ideal evaluation on test** (all rows): reference accuracy, fast-agreement ceiling, and the fast gate for every
   method's artifact. Precise gate with `precise_global`.
5. **Real HE on test (MLPs)** with the Stage 4 warm harness (`analysis/stage4_server`, sha256 `44dab140…`), b = 16:
   - Warm-up: 1 fast + 1 precise batch on val rows, discarded.
   - Then every test row in fixed order (batch j = rows 16j…16j+15). Each batch runs fast and precise, with the
     profile order alternating by batch.
   - One full pass per seed. Gate decisions in Stage 4 were identical across 5 repetitions, so the full pass
     supplies outcomes, not timing.
6. **Timing campaign (MLPs)**, as in Stage 4, after the full pass:
   - 5 repetitions × 8 batches of 16 test rows (the first 128 test rows), fast and precise, order alternating;
   - plus b = 1: 5 × 16 single rows;
   - a fresh server per repetition, with a discarded warm-up.
7. **Client gate on the same decoded scores, for every method's artifact.** The gate runs on the client, so all
   nine fast artifacts can be checked against the *same* returned CKKS scores. This is an offline client-side
   check, never quoted as latency. The HE policies use the root table (`global_pair_abs`) as the fast artifact,
   unless the seed's `sparse_bundle` artifact differs from it. In that case both are reported, and the
   "proposed" policy uses `sparse_bundle`.
8. **Policies** on the test stream, using the Stage 4 simulation (`stage4_des.py`) with the seed's own measured
   service pool and its own CKKS gate outcomes:
   - P1 always precise; P2 selective, batch-local; P3 selective, pooled;
   - ORACLE_P2 and ORACLE_P3 as **reference arms, not client-verifiable**;
   - b ∈ {1, 16}; ρ ∈ {0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.5, 2.0, 3.0};
   - W = 30 s primary (removes the batch-fill confound found in Stage 4b), W = 10 s secondary;
   - stream = **all test rows, one permutation per simulation seed** (1,797 / 3,498 requests), Poisson
     arrivals.
9. **Live validation (MLPs, seed 7 only)**:
   - b = 16, ρ = 0.5, W = 30 s; the first 128 requests of the simulation seed-1 stream;
   - P1, P2, P3, ORACLE_P3 in order P1 P2 P3 O, 1 repetition each, warm server;
   - same ±10% (latency) / ±5% (throughput) criterion as Stage 4.

## 5. Matching conditions

- Identical test inputs and identical request order across policies within a seed and dataset.
- One host (<HOST>); no other project job during HE runs.
- Identical security settings (HEStd_128_classic, FLEXIBLEAUTO, automatic N) and identical final acceptance
  conditions: starter `check_scores`, exact and strict.
- The same reference per seed.
- **Method order:**
  - in the full pass, fast/precise alternate by batch;
  - in timing repetitions, by batch and repetition;
  - in live runs, P1 P2 P3 O;
  - across datasets per seed: OptDigits first, then PenDigits.

## 6. Measures and denominators (each reported per seed and as a cross-seed summary: mean, min, max)

| Measure | Definition |
|---|---|
| Reference task accuracy | reference argmax = label, over all test rows |
| Fast coverage (all) | fast passes / all attempted test rows |
| Fast coverage (eligible) | fast passes / fast-eligible rows (inside the fast artifact's domain) |
| Final coverage | (fast + precise passes) / all attempted rows; both denominators shown |
| Fast-agreement ceiling | fast winner = unique reference / all attempted (diagnostic) |
| Accepted disagreement | accepted labels ≠ unique reference / accepted labels, with the count of accepted labels and of reference ties; "undefined" when 0 accepted |
| Paired coverage | within each seed, every method against the root and against `global_pair_interval`, on the same rows: discordant-pair counts and the starter's paired bootstrap (`paired_coverage_bootstrap`, 2,000 resamples of test rows, seed 123). Seeds are not pooled as independent rows |
| System cost | work and server work per attempted request, completed requests per second, arrival-to-response mean and p95 latency, rejections, failures, queue time and bytes per request |
| Latency uncertainty | the sampling unit is the request within one simulation seed. Raw per-request times are kept for every run; p95 sample count = attempted requests per run; intervals are reported across the 5 simulation seeds and the timing repetitions |
| Execution error | per profile: η, maximum observed error, exceedances, rows executed (EMPIRICAL_HE) |
| Low-margin stratum | fast, final coverage and disagreement reported separately (limit testing) |

The 16-input pilot numbers are marked as early estimates wherever they are quoted.

## 7. Expected outcomes (falsifiable; stated before opening the test data)

1. **Reference accuracy** per seed lies within 4 percentage points of that seed's val accuracy (OptDigits pilot
   val 0.979, PenDigits 0.986). **Falsified** by a drop of more than 4 pp.
2. **Fast verifiable coverage** with the root table: OptDigits ≤ 5% of test rows and PenDigits ≤ 2% in every seed
   (val: 2/128 and 0/128). CNN ≤ 5%. The fast-agreement ceiling stays ≥ 85%.
3. **Compiler:** no tree method exceeds the root's fast coverage by more than 1% of test rows on either MLP in
   any seed. Sparse bundle = sparse single = adaptive dense in coverage.
4. **Precise final coverage** in each seed: OptDigits 40–65%, PenDigits 10–35% (val: 67/128 = 52%, 26/128 = 20%).
5. **Accepted disagreement: 0** in every seed, method and policy. A single disagreement under claimed premises
   triggers the counterexample procedure (Handbook §17.2): stop, save the record, trace the first failed premise.
6. **η exceedances: 0**, with observed errors ≤ 5% of η (Stage 4: 1.5% fast, 2.9% precise). This is empirical
   only: `formal_eta_validated: false`.
7. **Value of selection:** with the verifiable gate, P2 and P3 do ≥ 1.25× P1's work per request at b = 16 for
   ρ ≥ 0.9 on both MLPs, and P3/P1 ≥ 1 at every ρ with W = 30 s. ORACLE_P3 < P1 in work at every ρ on OptDigits.
   For PenDigits the oracle outcome is not predicted, because PenDigits' F/P ratio has not been measured
   (see §9).
8. **Simulation validation** passes for seed 7 on both MLPs.

The headline claim "selection with a client-verifiable gate saves work" counts as **supported** only if
expectation 7 is falsified in the favourable direction (P3 < P1 in work at matched final coverage, in ≥ 2 of 3
seeds). Otherwise the paper reports the negative result and the oracle ceiling.

## 8. Retained outputs

- Per seed: run manifest, artifacts, ideal and decoded caches (private), the gate outcome per row and method,
  simulation rows, live runs, raw per-request latencies.
- A cross-seed summary.
- Test input IDs (within-role indices) and every command.
- The regime where retries cost more than they save.
- Frozen aggregates in `results/stage05_<date>/` with SHA-256 sums and the host manifest.

## 9. Step 0 before opening the test data (validation rows only)

PenDigits HE cost has never been measured. Before the test data are opened, run the Stage 4 campaign on the
PenDigits pilot (seed 7) with **val rows only**:
- 2 repetitions × 8 batches at b = 16, plus 16 single rows at b = 1.
- About 10 minutes, assuming F ≈ 2 s and P ≈ 6 s (16 inputs instead of 64).

This calibrates the run-time estimate below and checks the harness on a 16-feature model. It changes no
protocol value. If PenDigits fails in the harness, PenDigits moves to "ideal only", and this is recorded before
the test data are opened.

## 10. Estimated total run time (<HOST>, sequential HE)

| Step | Per seed | 3 seeds |
|---|---|---|
| Train + compile + ideal test evaluation, 3 architectures | ≈ 5 min (pilots took 11–15 s each to train; exact evaluation of 1.8k–3.5k test rows ≈ 1–3 min per dataset) | ≈ 15 min |
| OptDigits full HE pass: 113 batches × (F 3.62 + P 8.97 s) | 24 min | 71 min |
| OptDigits timing campaign (Stage 4 measured) | 28 min | 84 min |
| PenDigits full HE pass: 219 batches × (≈ 2 + 6 s), *to be calibrated* | ≈ 29 min | ≈ 88 min |
| PenDigits timing campaign, scaled | ≈ 18 min | ≈ 54 min |
| Simulation grids (seconds each) + summaries | ≈ 5 min | ≈ 15 min |
| Live validation, seed 7 only, 2 MLPs × 4 policies × ≈ 3.5 min | — | ≈ 30 min |
| **Total** | | **≈ 6 h** (≈ 5–7 h depending on PenDigits' measured F, P) |

The ideal and compile steps can run in parallel across seeds. HE steps run one at a time on a quiet host, inside
tmux.

## 11. Go/no-go before opening the test data

The following must hold before the test data are opened:
- (a) Mahwish and the professor approve this file;
- (b) Step 0 has been completed and its estimate recorded;
- (c) the regression suite passes and SelectiveHE is manifest-clean;
- (d) the scripts for steps 4–9 exist and have been dry-run on **val** rows with seed 7 (val-only dry run;
  numbers not reported as Stage 5).

Any open question about the paper's framing (Stage 4 open questions 1–2) does not change this protocol. It
changes only how the results are written up.

## Amendment 1 (2026-12-01, after Step 0; test data NOT opened; no protocol value changed)

**Step 0 done** (§9), on validation rows only: PenDigits pilot (seed 7), Stage 4 warm harness, 13:21–13:27, with
2 repetitions × 8 batches at b = 16 and 16 single rows at b = 1.
- Command: `python ../analysis/stage4_measure.py --run runs/guide/pendigits --fast-artifact global_pair_abs.json --reps 2 --b1-reps 1 --out runs/guide/stage5_step0/pendigits_measure`.
- The new options of `stage4_measure.py`/`stage4_lib.py` default to the Stage 4 behaviour; pre-edit copies are in
  `_to_review/`.
- Aggregates: `runs/guide/stage5_step0/step0_summary.json`.

| PenDigits (16 inputs) [COST] | b = 1 | b = 16 |
|---|---|---|
| Fast batch time F (mean ± sd, n = 16) | 2.24 ± 0.006 s | 2.24 ± 0.005 s |
| Precise batch time P | 7.56 ± 0.011 s | 7.55 ± 0.015 s |
| Ciphertext MB per batch (in + out), fast / precise | 80 / 124 | 80 / 124 |

**Other Step 0 observations:**
- **Harness check:** it works on the 16-feature model. Gate outcomes were identical in both repetitions:

  | Gate | Accepted (of 128 val rows) |
  |---|---|
  | Fast verifiable | 0 |
  | Fast agreement with reference | 111 |
  | Precise | 26 |

  These equal the pilot's ideal-score counts.
- **Execution errors:** 1.95e-7 fast and 3.13e-8 precise, with 0 exceedances of η [EMPIRICAL_HE, val rows, these
  runs only].
- **Calibration facts, not expectations** [MODEL]:
  - break-even F/P = 0.297 with pooled retries, and (F/P)^(1/16) = 0.927 batch-local;
  - the PenDigits agreement ceiling on val is 111/128 = 0.867.
  - Expectation 7 is **not** changed: the PenDigits oracle outcome remains "not predicted".

**Updated run-time estimate (§10).** Only the PenDigits rows change:

| Step | Per seed | 3 seeds |
|---|---|---|
| Train + compile + ideal test evaluation, 3 architectures | ≈ 5 min | ≈ 15 min |
| OptDigits full HE pass (113 × 12.59 s) | 24 min | 71 min |
| OptDigits timing campaign | 28 min | 84 min |
| **PenDigits full HE pass (219 × 9.79 s, measured)** | **36 min** | **107 min** |
| **PenDigits timing campaign (5 × (89 + 167) s, measured)** | **21 min** | **64 min** |
| Simulation grids + summaries | ≈ 5 min | ≈ 15 min |
| Live validation, seed 7, 2 MLPs × 4 policies | — | ≈ 30 min |
| **Total** | | **≈ 6.4 h** (previous estimate ≈ 6 h) |

**Labelling decision (Mahwish, 2026-12-01).** The OptDigits CNN is accepted as ideal-polynomial-only (Document 4
allows it). It must be labelled as such in **every table and every note**, not only in captions (§3). No protocol
value changes.

Go/no-go (§11) is still pending Mahwish's review of this file. Stage 5 has not started.

## Amendment 2 (2026-12-01, approved by Mahwish together with the go decision; test data NOT opened)

Expectation 2: the **PenDigits** fast-agreement ceiling threshold changes from ≥ 85% to **≥ 80%**. The PenDigits
val value is 111/128 = 86.7%, close to the old threshold. OptDigits keeps ≥ 85%. No other protocol value changes.

**Go decision: approved** (Mahwish, 2026-12-01). Order of execution:
1. Write the step 4–9 scripts and dry-run them on val rows, seed 7, without reporting the numbers.
2. Run the regression suite and the manifest check.
3. Freeze the manifests, artifacts, low-margin thresholds and SHA-256 list.
4. Open the test rows.
