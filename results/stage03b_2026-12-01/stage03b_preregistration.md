# Stage 3b — pre-registration (written 2026-12-01, before any Stage 3b run)

Serves File 2 (nine methods at matched realized bytes and proof calls; lookahead on/off) and File 1
(method claims vs strong simple baselines). Follows the Stage 3 review (open questions 4 and 5).

Unchanged from Stage 3: starter `compile_artifact` (SelectiveHE 0.1.0, manifest-clean), frozen pilot models,
profiles, η, dev rows for construction, frozen pilot val rows for reporting, Arm A (starter interval
verifier), bound_bits 20, subdivisions 1, one threshold per feature, seed 0, the Stage 3 job code
(`analysis/stage3_run.py::run_job`, both owner rechecks, pointwise audit, rescue accounting). The official test
role is not touched. ℓ∞ balls are not used.

## Part 1 — lookahead with a reserve that covers one full two-step expansion

**Question.** Stage 3 Q3 was untested because the lookahead reserve ran out. Does lookahead, given enough proof
calls for one complete two-step expansion at the root, install anything that greedy does not?

**Call arithmetic (declared).** With f features and one threshold per feature, the root greedy level needs
1 + 2f main calls. Lookahead from the root expands each of the f first splits, each of its 2 children, over f
second features, with 2 child proofs each: at most 4f² lookahead calls (fewer if a child has no dev rows or a
box is cached).

| Setting | depth / features | main need 1+2f | lookahead need ≤ 4f² | lookahead_fraction | max_verify_calls | reserve = ⌊C·9/10⌋ | main limit |
|---|---|---|---|---|---|---|---|
| pilot_la | 4 / 4 | 9 | 64 | 9/10 | 129 | 116 | 13 |
| deep_la | 10 / 16 | 33 | 1,024 | 9/10 | 1,153 | 1,037 | 116 |

Byte budgets: 8,192 / 32,768 / 131,072 (Stage 3). Methods: dense_greedy, sparse_single, sparse_bundle, each with
lookahead on and off (off: same call budget, all calls main). Datasets: OptDigits MLP, PenDigits MLP.
2 × 2 × 3 × 3 × 2 = **72 compiles**, plus the root reference (`global_pair_abs`) in every cell (12 compiles).

**Completion check.** A lookahead-on compile counts as a *complete* expansion iff its lookahead phase had
zero budget skips (counted by a wrapper on `_VerifierBudget.get`; starter files unchanged).

**Expected outcome (stated before running).** Every lookahead-on compile completes the expansion, installs
nothing, stops with `no_positive_action_found`, and accepts exactly the root's val rows (OptDigits 2/128,
PenDigits 0/128); on = off in every cell. Reason: Stage 3 measured node/root bound ratios ≥ 1 at depth 1–2,
and the compiler keeps min(parent, child), so a two-split action cannot publish a tighter entry either.
**Falsified if** any lookahead action is installed, or any lookahead-on compile differs from its off twin in
val accepted. If a compile does not complete the expansion, that is reported as a failed declaration, not
re-run with a larger budget.

## Part 2 — positive control on the synthetic pilot

**Question.** Does the Stage 3 harness show compiler gains where the Handbook says they exist (synthetic pilot:
tree methods 86–102 vs root 82 of 128)? This tests the harness, not the method.

**Configuration.** Synthetic pilot run `runs/guide/synthetic` (frozen model and profiles; 96 dev rows; 128 val
rows; the pilot's frozen val cache, which uses the Handbook's *bounded* simulated backend, not CKKS). Arm A only.

- Grid A (Stage 3 pilot setting): depth 4, 4 features (the input has 2 features, so effectively 2), byte
  budgets 8,192 / 32,768 / 131,072, proof calls 33 / 129, nine methods + 3 lookahead-off variants =
  **72 compiles**.
- Grid H (Handbook reproduction cell, the synthetic pilot's own compiler options): 16,384 B, 65 calls,
  depth 5, 2 features, lookahead on, nine methods + 3 lookahead-off variants = **12 compiles**.
- Diagnostic [DIAG]: node/root class-gap bound ratios on the largest compiled uniform tree (Grid A, 131,072 B,
  129 calls), as in Stage 3.

**Expected outcome.** Grid H reproduces the Handbook counts exactly (global_uniform 57, global_coordinate 68,
global_pair_abs 82, global_pair_interval 88, uniform 102, width 102, dense_greedy / sparse_single /
sparse_bundle 86). In Grid A, at least one tree method exceeds the root (82) by ≥ 2 val rows in at least one
cell, greedy methods install ≥ 1 action with positive dev rescue, and node/root ratios fall below 1 on part of
the tree. **The control fails** if Grid H does not reproduce, or if no tree method exceeds the root in Grid A;
then the Stage 3 harness, not the models, is suspect, and Stage 3 conclusions are withdrawn pending review.

No algorithm, budget or seed is changed after results are seen.

## Commands (declared)

```
cd SelectiveHE
python ../analysis/stage3b_run.py --workers 20          # tmux she_stage3b
python ../analysis/stage3b_summary.py --root runs/guide/stage3b
```
