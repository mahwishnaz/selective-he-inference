# Stage 5: frozen final evaluation on the official test splits (2026-12-01)

Weekly-report format (Handbook §19.5). Protocol: `notes/stage05_preregistration.md` (§1–11, Amendment 1 of
Step 0, Amendment 2: PenDigits ceiling ≥ 80%, go approved). The CNN is evaluated on **ideal polynomial
scores only, with no HE execution**, and is labelled that way in every table, figure and note below.

## Question

1. On the official, writer-separated UCI test splits, frozen before opening and run with three predeclared
   seeds, does the client gate reproduce the pilot picture? The pilot picture:
   - almost no fast passes;
   - 0 accepted disagreements;
   - no compiler method above the root table.
2. With every test row executed on real OpenFHE (both MLPs), does selection with a client-verifiable gate save
   server work compared with always running the precise profile?

## Configuration

- **Seeds:** 7, 8, 9 (seed 7 reproduces the pilot models and profiles exactly). Split seed 42, subset seed 101,
  compiler seed 0, simulation seeds 1–5, live stream seed 1.
- **Models:** frozen pilot configurations, only `training.seed` changed.
  - Artifacts compiled on dev rows at the pilot budgets (MLP: 32,768 B, 33 proof calls, all nine methods; CNN:
    the pilot's five methods).
  - Low-margin threshold: the median exact top-2 reference margin over the full dev role (`thresholds.json`).
- **Freeze:** `runs/stage5/FREEZE.json` and `SHA256SUMS.freeze` (249 files: configs, run manifests, models,
  public artifacts, thresholds, all analysis code, the server binary, `MANIFEST.json`).
  - Written at 14:33:51 and re-verified before any test row was read.
  - Re-verified after the run: all 249 match.
- **HE (MLPs only):** Stage 4 warm harness (`stage4_server` sha256 `44dab140…`), HEStd_128_classic,
  FLEXIBLEAUTO, N = 2¹⁵, depth 10, 16 slots. Every test row was executed with both profiles (1,797 OptDigits,
  3,498 PenDigits, per seed).
- **Timing:**
  - 5 repetitions × 8 batches of 16 (the first 128 test rows), fast and precise, alternating order;
  - plus b = 1 runs: 5 × 16 single rows;
  - a fresh server for each repetition.
- **Simulation:** each seed's own measured service pool and its own CKKS gate outcomes.
  - Policies: P1, P2, P3, ORACLE_P2, ORACLE_P3.
  - b = 16 with W = 30 s (primary) and W = 10 s (secondary); b = 1.
  - 9 load levels ρ, 5 simulation seeds.
  - Stream: every test row once, Poisson arrivals.
- **Live validation:** seed 7, b = 16, ρ = 0.5, W = 30 s; the first 128 requests; policies P1, P2, P3,
  ORACLE_P3.
- **Host:** <HOST> (AMD Ryzen 9 7900, 24 threads, 125 GiB, Linux 5.15). Single-threaded OpenFHE, no other
  project job, no network. The run started at 14:33:19 and ended at 20:36:15 KST (6 h 03 min). The estimate
  was ≈ 6.4 h.

## Commands (from `SelectiveHE/`)

```
python ../analysis/stage5_run.py all --root runs/stage5_dryrun --role val --seeds 7 --dry   # dry run (not reported)
python -m unittest discover -s tests; python scripts/verify_manifest.py                         # 121 OK (1 skipped); clean
tmux new -s she_stage5 'python ../analysis/stage5_run.py all --root runs/stage5 --role test --seeds 7 8 9 \
    > runs/guide/logs/stage5_run.log 2>&1; echo EXIT=$? >> runs/guide/logs/stage5_run.log'
python ../analysis/stage5_summary.py --root runs/stage5
cd .. && python paper/figure_sources/make_tables.py  --runs SelectiveHE/runs/guide --out paper/tables
         python paper/figure_sources/make_figures.py --runs SelectiveHE/runs/guide --out paper/figures/main
```

## Output files

- **Raw outputs:** `SelectiveHE/runs/stage5/<ds>/seed<s>/` holds the pipeline run plus `stage5/{ideal, he_full,
  timing, gates_decoded, des, live}` and `stage5/paired.json`.
  - Private caches and per-request latencies are `*.private.*`.
- **Summary:** `runs/stage5/stage5_summary.json`, `stage5_coverage.csv`, `stage5_des.csv`.
- **Tables:** `paper/tables/stage5_{coverage, methods, cost, expectations}.tex`.
- **Figure:** `paper/figures/main/fig_stage5_work.{pdf,png}`.
- **Frozen copy:** `results/stage05_2026-12-01/` (manifest, SHA256SUMS).
- **Log:** `runs/guide/logs/stage5_run.log`. Dry-run log: `stage5_dryrun.log`.

## Main findings

**Correctness, all seeds, every method and policy (EMPIRICAL_HE decoded scores; CONDITIONAL_AGREEMENT under η):**
- 0 accepted disagreements.
- 0 approximation-bound violations.
- 0 η exceedances.
- No counterexample record was written.

**Coverage** (table `tab-stage5-coverage`; percentages of all attempted test rows).

| Model | Ref. acc. (7/8/9) | Ceiling | Fast passes, root | P1 final = selective final |
|---|---|---|---|---|
| OptDigits MLP | 95.4 / 95.5 / 95.5 | 93.6–97.7 | 11 / 4 / 3 (0.2–0.6%) | 50.8 / 53.9 / 46.2 |
| PenDigits MLP | 96.5 / 96.6 / 96.8 | 86.2–91.7 | 0 / 0 / 0 | 19.1 / 13.7 / 21.3 |
| OptDigits CNN (ideal only, no HE) | 93.3 / 93.7 / 93.1 | 96.7–98.2 | 0 / 17 / 0 | 48.2 / 64.8 / 52.4 |

- Every fast pass was also a precise pass (`fast_only_not_precise` = 0 in all six MLP cells). So, selective
  final coverage equals P1's exactly. The fast gate adds no coverage. Fast passes on decoded CKKS scores equal
  the ideal-score counts in every MLP cell.
- **Low-margin stratum** (test rows below the dev-median margin, about half the rows):
  - fast passes: 0 in every cell, including the CNN;
  - precise passes: OptDigits 128/951, 155/944, 64/900; PenDigits 31/1,949, 5/1,893, 70/1,901.
  - So final coverage there is 0.3–16%.

**Compiler** (table `tab-stage5-methods`, VERIFIED_APPROXIMATION on ideal scores).
- **Tree methods vs the root table:** every tree method equals the root table in every MLP cell. Sparse bundle =
  sparse single = adaptive dense. The only tree difference is CNN seed 8: the width-priority tree is +0.06 pp
  above the root (95% CI [0.00, 0.17]), using 7,255 B against the root table's 2,549 B.
- **Unfavourable to the proposed method:** the strong baseline `global_pair_interval` (directed-pair table,
  ≈ 3.5 kB) beats the sparse bundle (≈ 2.5 kB) in 2 of 9 model–seed cells:
  - OptDigits seed 8: +0.11 pp, 95% CI [0.00, 0.28];
  - CNN seed 8: +1.28 pp, 95% CI [0.78, 1.84].
- This is not a matched-bytes comparison; the interval table spends ≈ 37% more public bytes. The sparse
  bundle is never above it.

**Cost** (table `tab-stage5-cost`, figure `fig-stage5-work`; COST-SIM on measured COST, MLPs only).

| | OptDigits seeds 7 / 8 / 9 | PenDigits (all seeds) |
|---|---|---|
| Fast batch, b = 16 (s) | 3.58 / 3.88 / 3.43 | 2.24 |
| Precise batch, b = 16 (s) | 8.93 / 9.88 / 8.39 | 7.55 |

- b = 1 costs the same per batch as b = 16; one ciphertext packs the batch.
- **W = 30 s primary:**
  - P3/P1 work ≥ 1.03 at every ρ in every cell. Min OptDigits 1.04–1.08, PenDigits 1.03–1.04.
  - At ρ ≥ 0.9, P2 and P3 do 1.39–1.41× (OptDigits) and 1.30× (PenDigits) the work of P1.
  - P2 and P3 saturate before P1. At ρ = 0.9, P3's p95 latency is 288 s (OptDigits) and 287 s (PenDigits);
    P1's is 21 s and 18 s.
- **The non-verifiable oracle** (ORACLE_P3) does 0.38–0.80× P1's work. This is the ceiling a perfect gate would
  reach; the verifiable gate gets none of it.
- **b = 1:** P2 = P3 = 1.39–1.41× (OptDigits) and 1.30× (PenDigits) P1's work.

**Headline rule** ("client-verifiable selection saves work": P3 below P1 in work in ≥ 2 of 3 seeds, at the
primary W = 30 s): **not supported**, on either MLP. The paper reports the negative result and the oracle
ceiling, as declared.

## Expectations (declared before the test was opened)

| # | Expectation | Outcome |
|---|---|---|
| 1 | Reference accuracy within 4 pp of val | holds, 9/9 (drops 2.0–2.9 pp) |
| 2 | Fast coverage ≤ 5/2/5%; ceiling ≥ 85/80/85% | holds, 9/9. The PenDigits seed-7 ceiling of 86.2% passes only because Amendment 2 set the threshold at 80% *before* the test was opened. |
| 3 | No tree > root by > 1% of rows; sparse = dense | holds, 6/6 |
| 4 | P1 final OptDigits 40–65%, PenDigits 10–35% | holds, 6/6 |
| 5 | 0 accepted disagreements | holds, total 0 |
| 6 | 0 η exceedances and max error ≤ 5% of η | **missed.** 0 exceedances, but the precise max error is 10.0% of η. Details below. |
| 7 | P2, P3 ≥ 1.25× P1 (ρ ≥ 0.9); P3/P1 ≥ 1 at all ρ (W = 30 s); oracle < P1 (OptDigits) | holds, 6/6 |
| 8 | Simulation passes live validation (seed 7) | **missed for one arm.** P1–P3 pass on both MLPs; the OptDigits ORACLE_P3 throughput misses. Details below. |

**E6 detail (EMPIRICAL_HE; `formal_eta_validated: false`).** η = 2⁻¹⁶ (fast), 2⁻²⁰ (precise).

| Profile | Max observed error, as % of η, over full passes |
|---|---|
| Fast | 1.4–1.6% in every cell |
| Precise, OptDigits seeds 7 / 8 / 9 | 4.3 / 2.9 / 10.0% |
| Precise, PenDigits seeds 7 / 8 / 9 | 5.3 / 7.0 / 5.7% |

- So the precise profile exceeds 5% of η in 4 of 6 cells. The timing campaign's maximum is 7.0% (OptDigits
  seed 9, b = 16).
- The pre-registered value came from 128 val rows (2.9–3.6%). Over 1,797–3,498 rows the tail is larger.
- No exceedance occurred, but the headroom for the precise profile is about 10×, not the ≈ 30× quoted from the
  pilot. The evidence section should quote the Stage 5 maximum.

**E8 detail (COST, one host).**

| Policy | Validation result |
|---|---|
| P1–P3, both MLPs | largest error 0.7% (criterion: ±10% latency, ±5% throughput) |
| PenDigits ORACLE_P3 | passes |
| OptDigits ORACLE_P3 | (simulation − live)/live: throughput −16.5% (0.663 vs 0.793 req/s), mean latency +7.5%, p95 −0.1% |

Cause, traced from the logs (DIAG):
- **Same rows.** The live run and the simulation retried the same six rows.
- **A timing race.** The live run and all 200 simulation replicates have a pending retry whose 30 s deadline
  falls within 0.17 s of the last arrival (149.61 s):
  - live deadline: 149.69 s;
  - simulated deadlines: 149.44–149.76 s.
- **The two branches.**
  - When the last arrival comes first, as in the live run, three retries go into one final precise batch and
    the stream ends at about 161 s.
  - When the deadline comes first, the last retry waits a further 30 s alone, and the stream ends at about
    200 s.
- **How often.** 30 of 200 replicates follow the live branch; 170 follow the other
  (`notes/_stage5_oracle_race.txt`).
- **What it means.** This is a tail effect of a short 128-request stream, not a service-time error. The
  service-time means agree within 1.1% (fast 3.58 s pool vs 3.62 s live; precise 8.93 vs 8.98 s).
- **Verdict.** The pre-registered criterion is kept, and the miss is reported as is. The oracle arm is a
  non-verifiable reference, and no protocol value depends on it.

## Unfavourable outcomes (kept)

1. **No coverage from the fast gate.**
   - The verifiable fast gate adds no final coverage on the test splits: every fast pass is also a precise pass.
   - Fast coverage is 0–0.6% (MLPs) and 0–0.9% (CNN, ideal).
   - The fast-agreement ceiling is 86–98%, so the gap is in the gate, not in the fast profile.
2. **Selection costs more than it saves.** At W = 30 s it costs 3–41% more work than always-precise at every
   load, and it saturates the server earlier.
3. **The proposed compiler is not better on test.**
   - It is never above the root table on the MLPs.
   - It is below the strong `global_pair_interval` baseline in 2 of 9 cells, by up to 1.28 pp (CNN seed 8),
     although the baseline uses more bytes.
4. **The precise profile's observed error** reaches 10% of η (E6 missed). There is still no exceedance.
5. **Secondary wait limit W = 10 s** (DIAG, mechanism verified):
   - In 13 low-load cells (ρ ≤ 0.3 on both MLPs in all seeds, plus OptDigits seed 8 at ρ = 0.5), P3 does 1.6–14.6%
     less work than P1, at 1.85–2.10× P1's p95 latency.
   - The saving does not come from skipping precise work: P3 still runs 1,793 of 1,797 rows precisely
     (OptDigits seed 8). It comes from batch fill. Pooled retries fill precise batches to 11.4 rows at ρ = 0.3,
     against 5.8 rows for P1's 10 s partial batches; at ρ = 0.1 it is 4.3 vs 2.6.
   - This is the confound Stage 4b found. P1 with a longer wait limit removes it; that is why W = 30 s is the
     primary setting.
   - It must not be reported as a selection gain.
6. **OptDigits timings differ across seeds** by up to 18% (precise 8.39–9.88 s), with identical parameters and
   architecture.
   - The order matches the number of exactly zero weights in each model: 354 (seed 9, fastest), 284 (seed 7),
     94 (seed 8, slowest).
   - PenDigits models have no zero weights, and their timings agree within 0.2% across seeds.
   - Each seed's own pool is used in its simulation, so ratios are not affected. Absolute OptDigits seconds are
     per-seed numbers, not a single platform constant.
   - DIAG, a correlation over 3 models; not tested further.
7. **Accuracy drop.** Test reference accuracy is 2.0–2.9 pp below val in every seed (writer-separated test vs
   class-stratified val), within the 4 pp tolerance.

## Deviations and clarifications (recorded, none changes a protocol value)

- **CNN reason (clarification).** The pre-registration says the harness "reads only the MLP format". More
  precisely:
  - the CNN is stored as an exact expanded one-hidden-layer network (64-144-10), which the MLP harness could
    technically execute;
  - but `cnn.py` states that the expanded circuit is not a CNN HE benchmark.
  - The approved decision (CNN as ideal-only) is unchanged.
- **Low-margin threshold:** the median over the **full** dev role (571 OptDigits, 1,120 PenDigits rows), fixed
  before the freeze.
- **Warm-up rows (clarification).** The full-pass warm-up batch uses 16 val rows (`_select(val, 16, 202)`), as
  declared ("val rows").
  - The timing-campaign warm-up batch uses test rows 0–15. The pre-registration did not name its rows; those
    rows are also measured rows, and the warm-up results are discarded.
- **Live validation:** run once, for seed 7 only, as declared. It ran after all three seeds' HE passes, before
  the simulations.
- **Presentation-only edits after seeing results** (no numbers, rules or protocol values changed; old versions in
  `_to_review/make_tables.before_stage5_notes.py`, `_to_review/make_figures.before_stage5_label.py`):
  - table notes now name the failing validation arm and give the sparse-bundle vs `global_pair_interval` paired
    comparison;
  - the tree-vs-root note covers all five tree methods (before: two);
  - the coverage table header is grouped to fit the width;
  - the expectations outcome column wraps;
  - the "P1" label in the figure is moved off a data point.
- **Execution errors:** none. The run needed no restarts and wrote 0 counterexample records, and the log has no
  traceback. The dry run (val, seed 7) passed every step before the freeze.

## Evidence tiers

| Tier | What it covers |
|---|---|
| VERIFIED_APPROXIMATION | ideal-score gates, the compiler comparison, all CNN numbers (ideal polynomial evaluation only, no HE execution) |
| EMPIRICAL_HE | decoded CKKS scores and observed errors (MLPs) |
| CONDITIONAL_AGREEMENT | accepted labels, under the η premise (`formal_eta_validated: false`) |
| COST | timing campaign and live runs (one host, no network) |
| COST-SIM | the simulation grid, validated by COST for P1–P3 |
| DIAG | the oracle race, the W = 10 s batch fill, the zero-weight timing pattern |

Python replay time is never quoted as encrypted latency.

## Next decision

Stage 5 confirms the pilot's negative result on frozen test data:
- the client-verifiable gate neither adds coverage nor saves work at matched coverage;
- the compiler does not beat the root table, and the strong interval baseline is ahead in 2/9 cells.

Under Document 4 this points to the FGCS framing: the measured negative result, with its mechanism (ceiling
86–98% vs gate 0–0.6%) and the oracle ceiling. TDSC conditions 2 and 3 are not met. The manuscript sections
for Stage 5 can now be drafted from these tables.
