# Stage 4 — pre-registration (written 2026-12-01, before any Stage 4 measurement)

Serves Document 4 p. 6 ("Measure the value of selection"), paper question (2) "under which operating
conditions does the decision actually save computation?", and File 2 (cost accounting, HE evidence boundary).

**Disclosure.** Before this file was written, one smoke batch per profile (16 rows) was run on the new warm
harness to check the protocol (`SelectiveHE/runs/guide/stage4_smoke/`). It is not used in any result.

## Fixed configuration

- Model: OptDigits MLP pilot (`runs/guide/optdigits`), frozen reference, preprocessing and weights.
- Profiles: fast degree 2 (η = 1/65536, `configs/he_fast.json`: depth 6, scale 40, first mod 60); precise
  degree 6 (η = 1/1048576, `configs/he_precise.json`: depth 10, scale 45, first mod 60). HEStd_128_classic,
  FLEXIBLEAUTO, automatic ring dimension (N = 2¹⁵); nothing forced; OpenFHE 1.5.1, OpenMP off.
- Artifacts: fast = pilot `sparse_bundle.json`, which is byte-identical to `global_pair_abs.json` (the root
  table; same SHA-256). Stage 3/3b found no compiler method that beats the root on this model, so the
  "proposed policy" and the "best simple selective policy" are **the same policy with the same artifact**: a
  tie, reported as such. Precise = pilot `precise_global.json`.
- Requests: the 128 frozen pilot **validation** rows only. Official test untouched.
- Client gate: starter `check_scores` (exact, all competitors, strict), unchanged. All 128 rows lie in both
  artifacts' domains (checked: 128/128), so no UNSUPPORTED or direct-to-precise rows are expected for P2/P3.
- Harness: `analysis/stage4_server/server.cpp` (new; SelectiveHE untouched). One process holds both profiles'
  contexts and keys, built once (cold setup timed separately). Per batch it runs pack → encode+encrypt →
  serialize/deserialize inputs → evaluate (on the deserialized ciphertexts) → serialize/deserialize outputs →
  decrypt/decode; the Python driver adds input export, result parsing and the gate. Slots: 8 for batch 1 (as in
  Stage 2), 16 for batch 16. Single host, single thread; no network, so **no network-latency claim**.

## Policies (same request stream, reference, security settings)

- **P1** always precise, with its precise gate.
- **P2** selective, batch-local retries: the failed rows of a fast batch run as one precise batch immediately
  after it (starter behaviour; conservative case).
- **P3** selective, pooled retries: failed rows join a retry queue; a precise batch is dispatched when the
  queue holds b rows or its oldest row has waited W.
- **ORACLE_P3 / ORACLE_P2** (reference arms, **not client-verifiable**): the fast "gate" accepts exactly the
  rows whose fast winner equals the reference winner ("free access to correct decisions"). Ceiling only.

Batch formation: first-stage batch when b requests wait or the oldest has waited W. Server: one batch at a
time; a batch-local retry goes first, otherwise the ready batch whose oldest request arrived earliest.
Fixed wait limit **W = 10 s** for b = 16 (first stage and retry queue); for b = 1 every batch is full on arrival.

## Step 1 — warm measurement campaign [COST], [EMPIRICAL_HE]

Command: `python ../analysis/stage4_measure.py --out runs/guide/stage4/measure` (tmux `she_stage4`).
5 repetitions; each repetition starts a fresh server for b = 16, then a fresh server for b = 1 (interleaved).
- b = 16: warm-up 1 fast + 1 precise batch on val rows 0–15 (discarded), then the 8 batches of 16 val rows
  (fixed order), each run fast and precise, order alternating per batch and repetition.
- b = 1: warm-up 1 fast + 1 precise on one row (discarded), then the 16 Stage 2 batch-16 rows one at a time,
  fast and precise, order alternating.
Service time S of a batch = driver wall time from input export to the end of the client gate. Phases,
serialized bytes, RSS and peak RSS are recorded per batch, plus cold setup per profile per server.
Outputs give F and P (b = 1, 16), the per-row fast and precise gate outcomes and reference agreement on CKKS
scores for all 128 rows in every repetition, and observed CKKS errors vs η (observations, never proof).

## Step 2 — trace-driven discrete-event simulation [COST-SIM]

`analysis/stage4_des.py`, same scheduler code as the live run (`stage4_lib.run_policy`).
- Policies P1, P2, P3, ORACLE_P2, ORACLE_P3; b ∈ {1, 16}.
- Arrival rates λ = ρ · b / P̄_b, with P̄_b the measured mean precise service time at batch b (P1's
  full-batch capacity) and ρ ∈ {0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.5, 2.0, 3.0}: under-load, near-saturation and
  overload for P1 (ρ ≈ 1), for P2/P3 (capacity ≈ P/(F+P) of P1's) and for the oracle.
- Stream: 512 requests = 4 independent permutations of the 128 val rows; Poisson arrivals. Seeds s = 1…5:
  arrival/permutation seed s, service draws seed s, and gate outcomes from campaign repetition s.
- Service times: each executed batch draws one measured batch record (with replacement) from the campaign pool
  of the same profile and batch size; its S, phases and bytes are charged. Retry coordination R is the measured
  run time of the scheduler's own retry bookkeeping.
- Assumptions (stated): one service resource for client and server work (one host); a partial batch costs a
  full batch (packing is flat in rows; checked by comparing b = 1 and b = 16 campaign times); the gate cost is
  inside F and P; R once per retry batch; b = 1 DES uses each row's gate outcome from the b = 16 campaign
  (checked against the 16 b = 1 rows); a finite 512-request stream, so overload latencies grow with stream
  length and are reported as such.

## Step 3 — real wall-clock validation [COST]

`analysis/stage4_live.py`: b = 16, ρ = 0.5, the first 128 requests of the seed-1 stream (one permutation),
warm server per run (warm-up 1 fast + 1 precise batch, discarded), policies P1, P2, P3, ORACLE_P3, 2 repetitions,
order P1 P2 P3 O then O P3 P2 P1. Nothing else from this project runs concurrently.
**Validation criterion (declared):** the DES on the same arrival trace (200 service-draw replicates, campaign
outcomes of repetition 1) predicts the live mean and p95 latency within ±10 % and throughput within ±5 %, for
each policy (mean of the 2 live repetitions). If it fails, the DES results are reported with the measured
discrepancy; nothing is re-tuned.

## Metrics per policy

All attempted requests and final states (eligibility, retry, direct-to-precise, ACCEPT_FAST, ACCEPT_PRECISE,
INCONCLUSIVE, UNSUPPORTED, EXECUTION_FAILURE); accepted-set overlap with P1 and disagreements with the
reference; server work per attempted request (server deserialize + evaluate + serialize) and total work;
throughput; warm mean and p95 latency (arrival to final response, including queue wait, packing, encryption,
serialization and client checking); bytes per attempted request (input + output ciphertexts; keys once);
server RSS and peak RSS; maximum queue lengths; cold setup separately and amortized at horizons
H ∈ {1, 16, 128, 1,024, 10,000} requests.

## Step 4 — analytic curve [MODEL]

Cost per 16 inputs vs fast pass rate a ∈ [0, 1], with measured warm F, P (b = 16) and R:
whole-batch (batch-local) C(a) = F + (1 − a¹⁶)(P + R), break-even a* = ((F + R)/(P + R))^(1/16);
pooled C(a) = F + (1 − a)(P + R), a* = (F + R)/(P + R); P1 = P. Marked: observed verifiable pass rate on CKKS
and the agreement ceiling (121/128 on ideal scores; the CKKS value is also reported).

## Expected outcome (stated before running)

1. Verifiable fast pass rate on CKKS ≈ 2/128, so P2 and P3 cost ≈ (F + P)/P ≈ 1.4× P1's work per request at
   every load, saturate at ≈ 0.7 of P1's capacity, and have higher mean and p95 latency at every ρ. P3 ≈ P2 in
   work; at low load P3 adds up to W of retry wait. Selection with the verifiable gate never pays on this
   workload. Proposed = best simple selective policy (tie, same artifact).
2. Final coverage: P2/P3 accept the same set as P1, give or take the ≤ 2 fast-accepted rows; 0 accepted
   disagreements.
3. ORACLE_P3 at b = 16 does ≈ half of P1's work per request or less and has higher capacity; at low load its
   retried rows pay F + wait + P, so its p95 can exceed P1's. ORACLE_P2 at b = 16 is near break-even (needs all
   16 rows to agree).
4. Analytic break-even with warm costs ≈ 0.95 (whole-batch) and ≈ 0.4 (pooled); the observed verifiable pass
   rate is far below both; the agreement ceiling is below the whole-batch break-even and above the pooled one.
5. The DES passes the validation criterion.
6. Client-side encryption and input (de)serialization take a large share (≈ 40 %) of F; this phase is paid by
   every request and consumes most of the potential saving.

## Amendment 1 (2026-12-01 11:36, before any batch-1 measurement)

The campaign stopped at its first batch-1 repetition: the Stage 2 batch-16 IDs (76, 77, …) are validation-role
IDs from the CLI's own 16-row subset rule and are **not** in the 128-row pilot validation subset used here.
Batch-1 rows are therefore val-subset positions 0–15 (the rows of b = 16 batch 0), one at a time, which also
makes the declared b = 1 vs b = 16 outcome check possible. Everything else is unchanged; the completed
b = 16 repetition 1 is kept. No batch-1 timing had been produced.
