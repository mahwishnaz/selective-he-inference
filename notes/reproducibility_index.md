# Reproducibility index (figure/table → inputs → command)

All paths relative to `work/`. Code: SelectiveHE 0.1.0 (manifest-clean) + `analysis/` scripts.
Host: <HOST> (`notes/environment.md`). Data role: validation subsets (official test untouched).
Regenerate all paper assets:

```
python paper/figure_sources/make_tables.py  --runs SelectiveHE/runs/guide --out paper/tables
python paper/figure_sources/make_figures.py --runs SelectiveHE/runs/guide --out paper/figures/main
```

| Asset | Inputs (under `SelectiveHE/runs/guide/`) | Producing commands (see `notes/stage01_02.md` §3) | Evidence |
|---|---|---|---|
| `tables/pilot_coverage.tex` | `{synthetic,pendigits,optdigits,optdigits_cnn}/experiment/comparison.csv` | `pipeline --config configs/<x>_pilot.json --out runs/guide/<x>` | VERIFIED_APPROXIMATION, ideal/bounded scores |
| `tables/stage1_counts.tex` | `<pilot>/experiment/stage1_counts_signed.private.json` | `analysis/reconstruct_counts.py` | exact reproduction |
| `tables/stage1_interventions.tex` | `stage1/<ds>/{b4,b5,b5_monotone,b6}/*_summary.json` | `analysis/exp_b4_representation.py`, `exp_b5_verifier.py`, `exp_b6_search.py` | VERIFIED_APPROXIMATION |
| `tables/verifier_looseness.tex` | `stage1/<ds>/b5b_gap.json` | `analysis/exp_b5b_gap.py --samples 100 --rows 12` | bounds proved; sampled range diagnostic |
| `tables/stage2_cost.tex` | `stage2/stage2_summary.json` (from `stage2/b{1,16}/rep*/`) | `analysis/stage2_run.sh`, `analysis/stage2_summary.py` | measured cost; EMPIRICAL_HE |
| `tables/stage2_cost.tex` (max. observed error row) | `stage2/b*/rep*/**/*cache.private.json` (all 40 executions) | `make_tables.py` reads the raw caches | EMPIRICAL_HE, observed not proved |
| `tables/stage3_coverage.tex` | `stage3/stage3_rows.csv`, `stage3/grid.json`, `stage3/stage3_summary.json` | `analysis/stage3_run.py --workers 20`; `analysis/stage3_summary.py --root runs/guide/stage3` | VERIFIED_APPROXIMATION (Arm B: extension) |
| `tables/stage3_budget_{optdigits,pendigits}.tex` | `stage3/stage3_rows.csv`, `stage3/stage3_summary.json` | as above | compile statistics |
| `tables/stage3_tightening.tex` | `stage3/box_tightening.json` | `analysis/stage3_box_tightening.py --out runs/guide/stage3/box_tightening.json` | VERIFIED_APPROXIMATION, diagnostic |
| `tables/stage3b_lookahead.tex` | `stage3b/stage3b_summary.json`, `stage3b/grid.json` | `analysis/stage3b_run.py --workers 20`; `analysis/stage3b_summary.py --root runs/guide/stage3b` | VERIFIED_APPROXIMATION; compile statistics |
| `tables/stage3b_synthetic.tex` | `stage3b/stage3b_summary.json` (part 2 + synthetic ratio diagnostic) | as above | VERIFIED_APPROXIMATION bounds; bounded simulated scores (not CKKS) |
| `tables/stage4_service.tex` | `stage4/stage4_summary.json` (from `stage4/measure/b{1,16}/rep*/records.json`) | `analysis/stage4_measure.py --out runs/guide/stage4/measure`; `analysis/stage4_summary.py --root runs/guide/stage4` | COST (measured warm batches); EMPIRICAL_HE |
| `tables/stage4_policies.tex` | `stage4/stage4_summary.json` (from `stage4/des/des_grid.json`) | `analysis/stage4_des.py grid --measure runs/guide/stage4/measure --out runs/guide/stage4/des`; summary | COST-SIM (validated); oracle rows not verifiable |
| `tables/stage4_live.tex` | `stage4/live/live_runs.json`, `stage4/des/des_validation.json` | `analysis/stage4_live.py --measure ... --out runs/guide/stage4/live`; `analysis/stage4_des.py validate ...` | COST (live wall clock); COST-SIM |
| `tables/stage4_amortized.tex` | `stage4/stage4_summary.json` | summary | COST, COST-SIM |
| `tables/stage4b_wait.tex` | `stage4b/stage4b_summary.json` (from `stage4b/des/des_grid_W{30,90}.json`, `stage4/des/des_grid.json`, `stage4b/live/`) | `analysis/stage4_des.py grid ... --W16 {30,90} --tag W{30,90} --policies P1 P2 P3 ORACLE_P3`; `analysis/stage4_live.py ... --W 30 --rho 0.3 --policies P1 P3 --reps 1`; `stage4_des.py validate`; `analysis/stage4b_summary.py --root runs/guide/stage4b --stage4 runs/guide/stage4` | COST-SIM, validated by COST |
| `tables/evidence_approximation.tex` | `evidence/evidence_summary.json` (pilot dev/val rows, public artifacts) | `analysis/evidence_audit.py --out runs/guide/evidence` | VERIFIED_APPROXIMATION |
| `tables/evidence_execution.tex` | `evidence/evidence_summary.json` (Stage 2 caches, Stage 4 campaign/live and Stage 4b live result files) | as above | EMPIRICAL_HE |
| `figures/main/fig_pilot_frontier` | `synthetic/experiment/comparison.csv` | pipeline (synthetic) | VERIFIED_APPROXIMATION, bounded synthetic disturbance |
| `figures/main/fig_region_size` | `stage1/<ds>/b5/b5_summary.json` (ball_*, root families) | `analysis/exp_b5_verifier.py` | VERIFIED_APPROXIMATION; diagnostic region family |
| `figures/main/fig_stage3_frontier` | `stage3/stage3_rows.csv` (Arm A; Arm B byte-identical) | `analysis/stage3_run.py`, `stage3_summary.py` | VERIFIED_APPROXIMATION |
| `figures/main/fig_stage3_tightening` | `stage3/box_tightening.json` | `analysis/stage3_box_tightening.py` | VERIFIED_APPROXIMATION, diagnostic |
| `figures/main/fig_stage2_cost` | `stage2/stage2_summary.json` | `analysis/stage2_summary.py` | measured cost; break-even model |
| `figures/main/fig_stage3b_ratio` | `stage3b/stage3b_summary.json`, `stage3/box_tightening.json` | `analysis/stage3b_summary.py`, `analysis/stage3_box_tightening.py` | VERIFIED_APPROXIMATION, diagnostic |
| `figures/main/fig_stage4_breakeven` | `stage4/stage4_summary.json` (analytic block: measured warm F, P, R) | `analysis/stage4_summary.py` | MODEL on measured COST |
| `figures/main/fig_stage4_latency` | `stage4/stage4_summary.json` (DES aggregates, b = 16) | `analysis/stage4_des.py grid`; summary | COST-SIM; oracle not verifiable |
| `figures/main/fig_stage4b_wait` | `stage4b/stage4b_summary.json` | `analysis/stage4b_summary.py` | COST-SIM |
| `tables/stage5_coverage.tex` | `runs/stage5/stage5_summary.json` (from `runs/stage5/<ds>/seed<s>/stage5/{ideal,he_full,gates_decoded}`), official test split, seeds 7–9 | `analysis/stage5_run.py all --root runs/stage5 --role test --seeds 7 8 9` (tmux); `analysis/stage5_summary.py --root runs/stage5` | MLP: EMPIRICAL_HE, CONDITIONAL_AGREEMENT; CNN: ideal polynomial evaluation only, no HE execution (VERIFIED_APPROXIMATION) |
| `tables/stage5_methods.tex` | `runs/stage5/stage5_summary.json` (ideal gate summaries, `stage5/paired.json`) | as above | VERIFIED_APPROXIMATION; CNN ideal only |
| `tables/stage5_cost.tex` | `runs/stage5/stage5_summary.json` (from `stage5/des/des_rows.json`, `stage5/timing/`, `stage5/live/`) | as above | COST-SIM on measured COST; live validation COST (seed 7) |
| `tables/stage5_expectations.tex` | `runs/stage5/stage5_summary.json` (expectations block) | as above | mixed, per row |
| `figures/main/fig_stage5_work` | `runs/stage5/stage5_summary.json` (DES aggregates, b = 16, W = 30 s) | as above | COST-SIM; oracle not verifiable |
| `tables/stage6_probe.tex` | `stage6/stage6_summary.json`, `stage6/extension_linear.json`, `stage6/extension_linear_posthoc.json`, `{optdigits,pendigits}/experiment/comparison.csv` (root rows) | `analysis/stage6_probe.py --out runs/guide/stage6 --workers 20`; `analysis/stage6_extension.py [--posthoc] --summary runs/guide/stage6/stage6_summary.json --out ...`; `analysis/stage6_diag.py --out runs/guide/stage6/diag.json` (text numbers) | VERIFIED_APPROXIMATION, ideal polynomial scores; exploratory, dev/val only (test not opened); pre-registration `notes/stage06_preregistration.md`; frozen copy `results/stage06_2026-12-02/` |

Identities (first 12 hex): OptDigits model `186c89db4702`, fast `56cc19e8944c`, precise `1576f55a49c4`,
sparse_bundle `3e963e41b43c`, precise_global `a20717d3c855`; PenDigits model `04a047de900a`, fast `c4e3d61a6956`,
precise `444d5a938455`; CNN model `b7f89ffe1ef6`; synthetic model `88f3659cd4d0`. OpenFHE harness sha256 `073d083c…`.
Frozen aggregate copies: `results/stage01_02_2026-11-27/`, `results/stage03_2026-11-30/`, `results/stage03b_2026-12-01/`,
`results/stage04_2026-12-01/`, `results/stage04b_2026-12-01/`, `results/stage05_2026-12-01/` (pre-registrations: `notes/stage03_preregistration.md`, `notes/stage03b_preregistration.md`,
`notes/stage04_preregistration.md`, `notes/stage04b_preregistration.md`; Stage 5 run on the official test split after the freeze
(`runs/stage5/FREEZE.json`, 249 files; report `notes/stage05.md`): `notes/stage05_preregistration.md`; its Step 0 PenDigits calibration (val rows only) is in
`runs/guide/stage5_step0/step0_summary.json`, made by `analysis/stage4_measure.py --run runs/guide/pendigits --fast-artifact global_pair_abs.json --reps 2 --b1-reps 1`). Stage 4 warm harness `analysis/stage4_server/build/stage4_server` sha256 `44dab140…`
(built from `analysis/stage4_server/server.cpp` against the same OpenFHE install).
