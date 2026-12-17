# Stage 4b — pre-registration: longer wait limit (written 2026-12-01, before any Stage 4b run)

Serves Document 4 p. 6 ("if p95 grows as retries wait to fill a batch, give the resulting work–latency
trade-off") and the Stage 4 review. Stage 4 found that, at b = 16 and ρ ≤ 0.3, P3 did 0.91–0.95× P1's work per
request with W = 10 s. The explanation offered then was batch filling: P1's batches leave partly full, while P3's
pooled retries leave full. This run tests that explanation by giving every policy a longer wait limit.

## Fixed (unchanged from Stage 4)

- Model and profiles: OptDigits MLP; fast degree 2, precise degree 6.
- Artifacts: root table (fast) and precise global table.
- Data: validation rows only; the official test data is not opened.
- Measured service-time pool: the Stage 4 campaign (`runs/guide/stage4/measure`), with no new HE calibration.
- Scheduler: `stage4_lib.run_policy`, as fixed in Stage 4 (wait test `t >= entered + W`).
- Arrival rates and stream: ρ grid {0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.5, 2.0, 3.0} of P1's full-batch capacity; b = 16;
  512-request streams; seeds 1–5, with gate outcomes from campaign repetition s.
- Policies: P1, P2, P3, plus ORACLE_P3 as a reference arm (not client-verifiable).

## Changed (the single intervention)

Wait limit W ∈ **{30 s, 90 s}** for the first-stage batches and the P3 retry queue, against Stage 4's 10 s.
The values come from fill times, not from results: W·λ = 16 rows at ρ ≈ 0.3 (30 s) and at ρ = 0.1 (90 s), since
λ = ρ·16/P̄ with P̄ = 8.97 s. W = 10 s is re-read from the Stage 4 grid (`des_grid.json`) as the baseline; it is not
re-run.

## Commands (declared)

```
cd SelectiveHE
python ../analysis/stage4_des.py grid --measure runs/guide/stage4/measure --out runs/guide/stage4b/des --W16 30 --tag W30
python ../analysis/stage4_des.py grid --measure runs/guide/stage4/measure --out runs/guide/stage4b/des --W16 90 --tag W90
python ../analysis/stage4_live.py --measure runs/guide/stage4/measure --out runs/guide/stage4b/live --W 30 --rho 0.3 --policies P1 P3 --reps 1
python ../analysis/stage4_des.py validate --measure runs/guide/stage4/measure --live runs/guide/stage4b/live --out runs/guide/stage4b/des
python ../analysis/stage4b_summary.py --root runs/guide/stage4b --stage4 runs/guide/stage4
```

**Live validation [COST].** One live run each of P1 and P3, at b = 16, W = 30 s and ρ = 0.3: the first 128 requests
of the seed-1 stream, a warm server, the order P1 then P3, and nothing else from the project running. Criterion as
in Stage 4: the simulation's mean and p95 latency within ±10% and throughput within ±5% (200 service-draw
replicates).

## Reported

For every policy and ρ, at W = 10, 30 and 90 s: work and server work per attempted request, the ratio to P1 at the
same W, mean and p95 latency, throughput, mean rows per batch, and final states. Plus a direct statement of whether
P3's low-load work advantage over P1 disappears. All [COST-SIM], validated by [COST].

## Expected outcome (stated before running)

1. **W = 90 s:** P1's batches are nearly full at every ρ. Its work at ρ = 0.1–0.3 falls toward the full-batch value
   (≈ P̄/16 ≈ 0.56 s plus the partial-batch excess). **P3/P1 work ≥ 1 at every ρ**, so the low-load advantage
   disappears.
2. **W = 30 s:** P3/P1 < 1 may persist at ρ = 0.1 only. P3's retry queue restarts its wait clock when rows enter it,
   so retries collect over more than one fast batch, an effective wait longer than W. At ρ ≥ 0.3 the ratio is ≥ 1.
3. Longer W raises low-load latency for every policy (P1 p95 at ρ = 0.1 approaching W + P̄). This is the
   work–latency trade-off.
4. Above saturation (ρ ≥ 1.1), W does not matter: batches fill without waiting, so results match W = 10 s within
   seed-to-seed spread.
5. The simulation passes the live validation.

**Falsified if** P3's work per request is below P1's at any ρ with W = 90 s. That would mean the Stage 4 effect is
not explained by batch filling alone. It would be reported as such and nothing re-tuned.
