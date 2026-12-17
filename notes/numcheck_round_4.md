# Number check — review round 4 revisions (2026-12-02)

| Place | Number(s) | Source | Match |
|---|---|---|---|
| §6.2 | ceiling 0.945, 95 % interval 0.89–0.98 | R2 `analyses_part1.json` ci.val_counts optd_fast_agree [121, 128, 0.8906, 0.9777] | yes |
| §6.5 | McNemar cells: the two cells where the directional-pair baseline is ahead (CNN s8 23 vs 0; OptD s8 2 vs 0) | R1 `aggregates.json` mcnemar; §6.5 "ahead … in 2 of 9 model-seed cells" | yes (unchanged numbers) |
| Limitations | 13 and 14 test writers | §5 dataset description (13 and 14 test writers) | yes (unchanged source) |
| §4.4 | b = 1 for multi-tenant | text only; b = 1 results X12, X16 | — |
| §6.7 X10 | 0 exceedances among 9,920 scores per profile; 3.7 × 10⁻⁴ | R2 y3 scores 7,200 (OptD) + 2,720 (PenD) per profile; maxima 1.5 % / 3.3 % of η < 1; CP(0, 9,920) upper 3.718 × 10⁻⁴; saved as `runs/guide/review3/z8_exceedance.json` | yes |
| Abstract | unchanged numbers ("simulated" added; "Even" removed) | — | — |

No mismatch found. No frozen number was changed.
