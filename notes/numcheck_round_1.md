# Number check — review round 1 revisions (2026-12-02)

Every number added or changed in `paper/main.tex` in round 1, against its source file. R1 = `SelectiveHE/runs/guide/review1/`.
Generated tables (`tables/claims.tex`, `tables/review1.tex`, figure `fig_stage5_latency`) take their numbers directly
from the files named; their cells were compared with the same sources below.

| Place | Number(s) | Source | Match |
|---|---|---|---|
| §2.1 allowances | scales 2^40 (fast), 2^45 (precise) | `SelectiveHE/configs/he_fast.json` scale_bits 40; `he_precise.json` 45 | yes |
| §5 setup | ring dimension 2^15 chosen automatically, both profiles | Stage 4 records `parameters.ring_dimension` = 32768, `ring_dimension_source` = OpenFHE_automatic | yes |
| §6.3 synthetic control | 88 vs 86 of 128; 849 vs 1,570 B; trees 98 to 102 | `tables/stage3b_synthetic.tex` (Global dir. pair 88, 849 B; Sparse bundle 86, 1570 B; Uniform/Width 98, Handbook cell 102) | yes |
| §6.5 Clopper–Pearson | upper limits 1.1, 0.57, 0.49 % (OptDigits), 0.11 % (PenDigits) | R1 `aggregates.json` proportions: 11/1797 → 0.01093; 4/1797 → 0.00572; 3/1797 → 0.00486; 0/3498 → 0.00105 | yes (rounded) |
| §6.5 McNemar | 23 vs 0, p < 10⁻⁶; 2 vs 0, p = 0.5 | R1 `aggregates.json` mcnemar: optdigits_cnn seed 8 (23, 0, p = 2.4e-7); optdigits seed 8 (2, 0, p = 0.5) | yes |
| §6.5 latency | P3 p95 1.1 to 2.2 × P1 at ρ ≤ 0.7 | `runs/stage5/stage5_summary.json` DES agg, b16 W30: ratios 1.56–2.19 (OptD), 1.09–1.97 (PenD) over seeds and ρ ∈ {0.1,…,0.7} | yes |
| §6.5 capacity | P3 ≈ 0.71 (OptD), 0.76 (PenD) of P1 throughput | R1 `aggregates.json` service saturation throughput: P3 1.241 / P1 1.757 = 0.706; 1.608 / 2.113 = 0.761 | yes |
| §6.5 ρ = 0.9 | p95 13 to 16× (275 to 307 s vs 17 to 23 s) | stage5 DES agg: OptD ratios 13.32–14.07, P3 275–307 s, P1 20–23 s; PenD 16.42–16.44, 287 s, 17 s | yes |
| §6.5 no label | 49.7 % (OptD), 82.0 % (PenD) INCONCLUSIVE | R1 `aggregates.json` service P1 inconclusive_share 0.497, 0.820 | yes |
| §6.5 work per label | P1 1.13–1.22 s / 2.72–2.79 s; P3 1.58–1.65 s / 3.52–3.58 s (ρ ≤ 0.7) | R1 `aggregates.json` service work_per_accepted_label at ρ 0.3, 0.5, 0.7 | yes |
| §6.5 zero weights | 327, 264, 88 (seeds 9, 7, 8) — **corrected from 354, 284, 94** | exact-zero entries of w1 + w2 in `runs/stage5/optdigits/seed{9,7,8}/model/model.json` (327, 264, 88). The old values (notes/stage05.md l.203) have no machine-readable source and do not match the model files; ordering unchanged | corrected |
| §6.5 zero control | 11 and 8 % slower | R1 `timing/timing.json` nonzero_b16: fast 4.019 s vs Stage 4 F16 3.621 s (+11.0 %); precise 9.657 s vs P16 8.969 s (+7.7 %) | yes |
| Fig. 5 caption | P1 capacity ρ ≥ 1.1, P2/P3 ρ ≥ 0.9 | ρ defined vs P1 full-batch capacity; P3 capacity 0.71–0.76 (above) | yes |
| §6.7 X1 | P3 below P1 from a = 0.5; p95 1.7 to 1.9×; P2 needs a = 1 (independent) | R1 `passrate.json`: smallest_a independent/16/P3 = 0.5 at ρ 0.3–0.7 (work 0.98, 0.96, 0.92); p95 ratio 1.69, 1.82, 1.93; independent/16/P2 = 1.0 | yes ("1.7 to 1.9" rounds 1.69–1.93) |
| §6.7 X2 | 512 requests; within 1.1 % | R1 `live/live_runs.json` (n_perm 4 → 512 rows); `des_validation/des_validation.json` max |error| latency 0.0113, throughput 0.0019 | yes |
| §6.7 X3 | η × 0 to × 1,024, no decision change; 0.025 / 0 bit; oracle 0.065 / 0.057 | R1 `eta_leak.json` (accepted constant over all multiples, ideal and decoded, fast and precise); mi_bits_reference_class 0.0252 / 0.0; oracle 0.0649 / 0.0566 | yes |
| §6.7 X4 | 1.12 / 1.28; 2 to 3.5 | R1 `tightness.json` root ratio_median 1.118 / 1.282; box medians 2.09–3.45 | yes |
| §6.7 X5 | 571 and 1,120 rows; no row rescued | R1 `bigdev/bigdev_summary.json` dev_n, installed_dev_rows_rescued = 0 in all 20 jobs | yes |
| §6.7 X6 | raised agreement; at most one more input | R1 `minimax.json`: val128 agree 121→123, 111→123; accepted 2→3, 0→0 | yes |
| §6.7 X7 | b = 128 costs the same as b = 16; 8 to 11 % | R1 `timing.json` b128 3.561 / 8.911 s vs 3.621 / 8.969 s; zero control +11.0 / +7.7 % | yes |
| §7 Limitations | allowances up to 1,024 × | R1 `eta_leak.json` | yes |
| §7 When selection would pay | fast pass ≈ 40 % of precise | Stage 4 analytic F16/P16 = 0.404 | yes |
| Abstract | unchanged numbers | — | — |

Mismatches found and corrected: one (zero-weight counts). No other number in the manuscript was changed.
