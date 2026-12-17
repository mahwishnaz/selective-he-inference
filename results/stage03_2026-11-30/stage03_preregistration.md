# Stage 3 pre-registration (written 2026-11-30, before any Stage 3 run)

Serves: Document 4, Stage 3 ("what the compiler adds"); File 1 §method/claims (budgeted compiler vs strong
simple baselines); File 2 experiment plan (nine methods at matched realized bytes and proof calls).

## Fixed configuration
- Datasets: OptDigits MLP and PenDigits MLP, frozen pilot runs `SelectiveHE/runs/guide/{optdigits,pendigits}`
  (same model, fast profile, η, 64 dev rows for construction, 128 val rows for reporting). Official test untouched.
- Compiler: starter `compile_artifact`, SelectiveHE 0.1.0, unmodified (manifest-clean). Fixed: bound_bits 20,
  subdivisions 1, thresholds_per_feature 1, seed 0, threshold_bits 24, lookahead_fraction 1/10, unit work costs.
- Arms: **A** = starter interval verifier (primary). **B** = starter verifier intersected with the linear
  class-gap bound of Stage 1 B5 (`analysis/stage1_lib.certify(..., "linear")`), substituted for `verify_box`
  from `analysis/` only. B is an extension/ablation, labelled as such. Coordinate/uniform bounds are unchanged in B.
- Budgets: max_bytes ∈ {8192, 32768, 131072}; max_verify_calls ∈ {33, 129}.
- Region settings: **pilot** (max_depth 4, max_features 4, as in the pilot configs), then **deep** repeated once
  (max_depth 10, max_features 16; first 16 features of the same seeded shuffle).
- Methods: all nine; greedy methods with lookahead on (pilot setting) and additionally off (Q3).
- Grid: 2 datasets × 2 arms × 2 settings × 3 bytes × 2 calls × 12 compiles = 576 compiles.
- Audit: starter owner recheck on every artifact (Arm B may be NOT_ESTABLISHED by the looser starter verifier),
  arm-matched owner recheck (same recheck code with the arm's verifier) must be REESTABLISHED; evaluate_artifact
  pointwise audit on dev and val must show 0 violations and 0 accepted disagreements, else stop.
- ℓ∞ balls around dev rows are not a method and are not run here.

## Expected outcome (to be falsified)
Root = `global_pair_abs` (same symmetric bound kind as the trees): val 2/128 OptDigits, 0/128 PenDigits.
- **E1 (Arm A, pilot):** every tree method accepts root + 0 val rows (±1 allowed as single-row noise, cf. B7).
- **E2 (Arm A, deep):** same, root + 0 (±1). The B8 diagnosis says useful regions need ℓ∞ radius ≲ 1/16 in all
  input dimensions; a depth-10 tree over 16 features cannot produce such boxes.
- **E3 (Arm B):** identical to Arm A at pilot budgets (B5: linear never beat interval at tree scale); deep: root ± 1.
- **E4 (Q1–Q3):** greedy methods find no positive action, so dense_greedy = sparse_single = sparse_bundle = root
  artifact, lookahead on = off, single = bundle; uniform/width spend bytes for zero gain.
- **Falsification:** any tree method in any cell with val accepted ≥ root + 2, or any installed greedy action with
  positive dev gain. Either result would make the compiler's value an open question worth a Stage-3b follow-up.
