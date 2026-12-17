# Manuscript number check (2026-12-02)

**Scope.** Every number in the Results (§5, lines 162–257), Discussion and Conclusion of `paper/main.tex`. The
base is the <HOST> version from `paper3_overleaf_update.zip`. Line numbers refer to that base.

**Sources.**
- Frozen copies in `results/`.
- The notes `notes/*.md`.
- The raw run summaries under `SelectiveHE/runs/`.

Counts that sit in generated tables are checked against the generator output: all 22 tables regenerated from
the runs are byte-identical to the zip's tables, after the CNN label update listed in `manuscript_edits.md`.

**Match column.** "yes" means the number equals the source after normal rounding. "no" means it was corrected
(see `manuscript_edits.md`). "yes*" means the number is right but there is a remark.

## Results: Stage 1 (§sec:stage1)

| Line | Sentence (abridged) | Number(s) | Source | Match |
|---|---|---|---|---|
| 166 | ideal fast agrees on 121/128, 111/128, 32/32 | 121, 111, 32; 128, 32 | `tables/stage1_counts.tex`; `notes/stage01_02.md` §8.2 | yes |
| 166 | published artifact passes only 2, 0, 0 | 2, 0, 0 | same | yes |
| 166 | symmetric form accepts 67, 33, 28 | 67, 33, 28 | same | yes |
| 170 | 31-node tree; depth-8 tree with 256 leaves; added at most one validation input | 31, 8, 256, one | `tables/stage1_interventions.tex` (max val gain +1: Bernstein, 3 vs 2); `stage01_02.md` l.138–139 | yes |
| 174 | residual varies by at least 13 score units | 13 | `stage01_02.md` l.134, l.225 | yes |
| 174 | r = 1/16: 58 vs 45 of 64; r = 1/8: 39 vs 23 | 1/16, 58, 45, 64, 1/8, 39, 23 | `stage01_02.md` l.113–114 | yes |
| 174 | halves a few of the 64 coordinates | 64 | OptDigits input dimension | yes |

## Results: Stage 2 (§sec:stage2)

| Line | Sentence | Number(s) | Source | Match |
|---|---|---|---|---|
| 185 | cold: fast ≈ 4.1 s, precise ≈ 9.9 s | 4.1, 9.9 | `stage01_02.md` Stage 2 table (F 4.06/4.10, P 9.85/9.87) | yes |
| 185 | 64 input ciphertexts | 64 | `stage01_02.md` l.212 | yes |
| 185 | selective +41% (b = 1), +42% (b = 16) | 41, 42 | `stage01_02.md` (13.92 vs 9.85; 14.01 vs 9.87) | yes |
| 189 | warm: fast 3.62 s, precise 8.97 s | 3.62, 8.97 | `notes/stage04.md` l.67–68 | yes |
| 189 | client encryption + input transfer 41% of fast; activation 48% of precise | 41, 48 | `stage04.md` l.83–84 | yes |
| 189 | keys 19.4 MB / 29.4 MB; batch of 16 is 256 / 401 MB | 19.4, 29.4, 16, 256, 401 | `stage04.md` l.87–88 | yes |
| 189 | break-even 0.402 single, 0.404 pooled, 0.945 batch-local, n = 16 | 0.402, 0.404, 0.945 | `stage04.md` l.188–189, 197 (0.9449) | yes |
| 189 | ceiling 121/128 = 0.945; observed 2/128; "batch-local retry cannot pay even with perfect decisions" | 121/128, 0.945, 2/128 | `stage04.md` l.193, 197 | yes* (see remark 1) |
| 194 | caption: F = 3.62 s, P = 8.97 s, observed 0.016, ceiling 0.945 | 3.62, 8.97, 0.016, 0.945 | `stage04.md` l.183, 204 (2/128 = 0.0156) | yes |

## Results: Stage 3 / 3b (§sec:stage3)

| Line | Sentence | Number(s) | Source | Match |
|---|---|---|---|---|
| 200 | nine methods + three without lookahead; three byte budgets, two call budgets; depth 4 / 4 features; depth 10 / 16 features | 9, 3, 3, 2, 4, 4, 10, 16 | `notes/stage03.md` l.30–33; `stage03b.md` l.21–22 | yes |
| 200 | 576 compiles, same count | 576 | `stage03.md` l.57 | yes |
| 200 | 424 (OptDigits) and 447 (PenDigits) blocking instances | 424, 447 | `stage03.md` l.72–73 | yes |
| 200 | 129 nodes, 81,730 B, 32 to 39× the root | 129, 81,730, 32–39 | `stage03.md` l.76, 134 | yes |
| 204 | median ratio 1.003–1.030 (OptDigits), 1.015–1.053 (PenDigits), depth 1–7 | as stated | `stage03.md` l.83–84 | yes |
| 204 | linear tighter on none of 11,610 node-pair bounds; 6–12× verifier time | 11,610; 6–12 | `stage03.md` l.93, 132 | yes |
| 204 | full-reserve lookahead completed in all 36 runs; 10–20× verifier time | 36; 10–20 | `stage03b.md` l.49, 102 | yes |
| 204 | first lookahead had a 10% reserve | 10 | `SelectiveHE/selective_he/compiler.py:82` (`lookahead_fraction = "1/10"`); `stage03.md` l.113 | yes |
| 206 | synthetic: root 82/128, adaptive 86, structural 98–102 | 82, 128, 86, 98, 102 | `stage03b.md` l.68–75; `tables/stage3b_synthetic.tex` | yes |
| 206 | smaller boxes certify ≈ 0.85× the root | 0.85 | `tables/stage3b_synthetic.tex` note (median 0.85) | yes |
| 206 | directional pair reaches 88 with about half the bytes | 88, half | `stage03b.md` l.98 (849 B vs 1,570–1,873 B) | yes |

## Results: Stage 4 / 4b (§sec:stage4)

| Line | Sentence | Number(s) | Source | Match |
|---|---|---|---|---|
| 210 | b = 16 saturation: P1 1.77 req/s, P2/P3 1.26; b = 1: 0.112 and 0.081 | 16, 1.77, 1.26, 1, 0.112, 0.081 | `stage04.md` l.134–135 | yes |
| 210 | P2, P3 work 1.31–1.40× P1 at and above saturation | 1.31–1.40 | `stage04.md` l.136 | yes |
| 210 | final coverage 67/128, no accepted disagreement | 67, 128 | `stage04.md` l.101, 125 | yes |
| 210 | retry coordination 0.003 s (b = 1) to 0.045 s (b = 16), cold runs | 0.003, 0.045 | `stage01_02.md` Stage 2 table | yes |
| 212 | W = 10 s: P3 5–9% less work than P1 at ρ ≤ 0.3 | 10, 5–9, 0.3 | `stage04b.md` l.15, 62–63 (0.95, 0.91) | yes |
| 212 | W = 30 s or 90 s: P3 at least 8% more at every load | 30, 90, 8 | `stage04b.md` l.56 (≥ 1.08) | yes |
| 212 | P3 p95 "34 to 39 s" against 19 s at light load | 34–39, 19 | `stage04b.md` l.62–63: W = 10 s P3 p95 is 39 s (ρ = 0.1) and 36 s (ρ = 0.3); P1 19 s. 34 s is at ρ = 0.5, outside the light-load range of the sentence | **no** → 36 to 39 |
| 220 | oracle pooled 0.53–0.74× P1's work, 1.56× throughput | 0.53–0.74, 1.56 | `stage04.md` l.152, 222 | yes |

## Results: Stage 5 (§sec:stage5)

Source for all rows: `results/stage05_2026-12-01/stage5_summary.json`, `stage5_des.csv`,
`des_validation_*.json` and `_stage5_oracle_race.txt`, plus `notes/stage05.md`. All were computed from the raw
files under `SelectiveHE/runs/stage5/`.

| Line | Sentence | Number(s) | Source detail | Match |
|---|---|---|---|---|
| 224 | reference accuracy 93.1–96.8% | 93.1, 96.8 | E1 block, min CNN s9 0.9310, max Pen s9 0.9680 | yes |
| 224 | 2.0 to 2.9 points below validation | 2.0, 2.9 | E1 val − test: 1.97–2.93 pp | yes |
| 224 | ceiling 93.6–97.7 (Opt), 86.2–91.7 (Pen), 96.7–98.2 (CNN) | as stated | E2 / CNN ideal ceilings | yes |
| 224 | root gate: 11, 4, 3 of 1,797 Opt; none of 3,498 Pen; none, 17, none of 1,797 CNN; seeds 7, 8, 9 | as stated | `tables/stage5_coverage.tex` | yes |
| 224 | final coverage 46–54% (Opt), 14–21% (Pen); fast-only passes 0 | 46.2–53.9; 13.7–21.3 | `final_P1`; `fast_only_not_precise` = 0 | yes |
| 230 | largest tree-vs-root difference 0.06 points | 0.06 | `paired` width vs root, CNN s8 (+0.06 pp) | yes |
| 230 | strong baseline ahead in 2 of 9 cells, up to 1.28 points, CNN seed 8, [0.78, 1.84], ≈ 37% more bytes | 2, 9, 1.28, 8, 0.78, 1.84, 37 | `paired` `ideal\|sparse_bundle\|global_pair_interval`; bytes 3,487/2,549 = 1.37 (CNN), 3,505/2,557 = 1.37 (Opt) | yes |
| 232 | W = 30 s: P3 1.03–1.41× P1 work | 30, 1.03, 1.41 | `stage5_des.csv` P3 work_ratio_P1, W = 30: 1.032–1.408 | yes |
| 232 | Opt batch times differ by up to 18%, precise 8.39–9.88 s; zero weights 354, 284, 94 | 18, 8.39, 9.88, 354, 284, 94 | timing `precise_b16` means; model files (counts in `stage05.md`); 9.88/8.39 = 1.18 | yes |
| 232 | W = 10 s: P3 1.6–14.6% less work at low load, about twice the p95; 1,793 of 1,797 precise | 10, 1.6, 14.6, 1,793, 1,797 | `stage5_des.csv` (0.984–0.854; p95 ratio 1.85–2.10); `des_rows.json` Opt s8 ρ 0.3 | yes |
| 239 | caption: 3 training seeds, 5 simulation seeds, b = 16, W = 30 s | 3, 5, 16, 30 | protocol | yes |
| 243 | six of eight expectations held | 6, 8 | `expectations` block (E6, E8 missed) | yes |
| 243 | precise error 10.0% of η vs predicted 5%, 128 val rows; fast ≤ 1.6% | 10.0, 5, 128, 1.6 | E6: 0.1001, 0.0163 | yes |
| 243 | oracle sim −16.5% throughput; deadline within 0.17 s of last arrival of 128-request stream; 30 of 200; P1–P3 within 0.7% | −16.5, 0.17, 128, 30, 200, 0.7 | `des_validation_optdigits_seed7.json` (−0.1646); race file (149.442–149.759 vs 149.610); P1–P3 max error 0.67% | yes |

## Results: evidence (§sec:evidence)

| Line | Sentence | Number(s) | Source | Match |
|---|---|---|---|---|
| 249 | 8,640 pair checks per profile | 8,640 | `notes/evidence.md` l.49–52 | yes |
| 249 | largest residual/bound ratio 0.80 (fast), 0.63 (precise), OptDigits | 0.80, 0.63 | `evidence.md` l.49–50 | yes |
| 253 | fast 1.5% in OptDigits validation runs; ≤ 1.6% in final | 1.5, 1.6 | `evidence.md` l.81 (1.50); Stage 5 E6 | yes |
| 253 | precise 3.6% in validation; up to 10.0% on test | 3.6, 10.0 | `evidence.md` l.89 (3.59); E6 | yes |
| 253 | "moved the precise maximum from about 3% to 10% of η" | 3, 10 | The same sentence quotes 3.6% for validation (`evidence.md` all-scope max 3.59%). "About 3%" understates it. | **no** → about 4% |
| 257 | a further 2⁻⁶⁰ makes it accepted | 2⁻⁶⁰ | `evidence.md` l.127 | yes |
| 257 | closest decision ≈ 76,000× (fast), 300,000× (precise) beyond 2 × max error; 128 val rows | 76,000, 300,000, 128 | `evidence.md` l.117 | yes |
| 257 | one bit per request | 1 | definition | yes |

## Discussion

| Line | Sentence | Number(s) | Source | Match |
|---|---|---|---|---|
| 261 | agreement on 86–98% vs at most 0.6% certified | 86, 98, 0.6 | MLP ceilings 86.2–97.7; MLP fast coverage max 0.61% (Opt s7, 11/1,797) | yes* (see remark 2) |
| 263 | fast pass ≈ 40% of a precise pass | 40 | F/P = 3.62/8.97 = 0.404 | yes |
| 263 | pass rate must exceed 0.40 pooled, 0.945 batch-local at b = 16 | 0.40, 0.945, 16 | `stage04.md` l.188, 197 | yes |
| 263 | oracle 0.38–0.80× always-precise work | 0.38, 0.80 | `stage5_des.csv` ORACLE_P3, W = 30: 0.384–0.804 | yes |
| 263 | pass rate near 0.016 | 0.016 | 2/128 | yes |
| 265 | one host, one thread | 1 | manifests | yes |

## Conclusion

| Line | Sentence | Number(s) | Source | Match |
|---|---|---|---|---|
| 269 | table certified at most 0.6% on the two MLPs; fast agrees on at least 86% | 0.6, 2, 86 | Stage 5 (0.61%; 86.2%) | yes |
| 269 | nine construction methods | 9 | protocol | yes |
| 269 | selection used 3–41% more server work | 3, 41 | Stage 5 W = 30 P3 1.03, P2/P3 max 1.41 | yes |
| 269 | pays only above 0.40 pooled, 0.945 batch-local | 0.40, 0.945 | `stage04.md` | yes |

## Remarks (numbers correct, wording left unchanged as instructed)

1. **Line 189.** The sentence says "batch-local retry cannot pay even with perfect decisions". With warm costs the
   break-even is 0.9449 and the ceiling is 0.9453: the ceiling sits 0.0004 above break-even (`stage04.md`
   l.197, "the ceiling now ties the whole-batch break-even").
   - Both round to 0.945, so the numbers are right.
   - But strictly, perfect decisions would only tie, not lose. "Cannot pay" holds only to three decimals.
   - Resolved 2026-12-02 by edit 4 ("can at best break even, even with perfect decisions").
2. **Line 261.** "86 to 98%" and "at most 0.6%" are both correct for the two MLPs (ceiling 86.2–97.7%). If the
   reader includes the CNN (ideal only), the ceiling range is unchanged (98.2%), but the CNN's largest fast
   coverage is 0.95% (17/1,797, seed 8), above 0.6%. The Conclusion restricts the claim to the MLPs; the
   Discussion sentence did not; resolved 2026-12-02 by edit 3 ("on the MLPs").
3. **Outside the checked sections, for information only.**
   - The abstract repeats the Discussion/Conclusion numbers (86–98%, 0.6% on the MLPs, 3–41%, 0.40, 0.945,
     0.38–0.80), and all match.
   - The highlights ("under 1%", "3 to 41%") match.
