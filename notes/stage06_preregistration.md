# Stage 6 — pre-registration: exploratory probe of client-routable region families (written 2026-12-02, before any run)

**Status: declaration only, written before any Stage 6 computation.** Exploratory probe on development and
validation rows of the training partition. The official UCI test splits are **not** opened: the script loads
only the `train`, `dev` and `val` arrays and refuses the `test` role.

Serves File 1, research question (1) (when can the client establish that a fast prediction agrees with the
reference?), and the Stage 1 finding "fixed regions stay loose" (Document 4, Stage 1 branch): the only
intervention that certified many inputs was a small region around an input (B5, ℓ∞ radius ≤ 1/16), which a
coordinate tree cannot express. Stage 6 asks whether a region family that a client can route to *from its
plaintext input alone* recovers part of that.

## 1. Question

Can a client-routable region family certify a fast-gate pass rate well above the pooled break-even of 0.40
on validation rows, at a reasonable artifact size?

## 2. Fixed configuration (unchanged from Stages 1–5)

| Item | Value |
|---|---|
| Models | Pilot (seed 7) OptDigits MLP 64-16-10 (`186c89db4702`) and PenDigits MLP 16-16-10 (`04a047de900a`), frozen |
| Fast profile, η | degree 2 (`56cc19e8944c`, `c4e3d61a6956`), η = 2⁻¹⁶ (assumption, not validated) |
| Verifier | Starter interval verifier (`verify_box` path: exact preactivation interval → rational Bernstein residual range, s = 1 → pair intervals). For non-box regions only the preactivation interval step changes (§3a). |
| Gate | Exact strict directional gate, `y_c − y_j + L_cj − 2η > 0` for every j (`analysis/stage1_lib.gate`), on ideal polynomial scores; symmetric gate reported alongside |
| Rounding | Outward dyadic rounding, 20 bits |
| Rows | dev subset (64 rows, subset seed 101) for every choice; frozen val subset (128 rows, as in all earlier stages) for the decision; all val rows (580 / 1,132) reported as a supplement; train rows for PCA, anchors and the falsification test |
| Routing input | The plaintext input only. Never hidden values, scores or weights. |

## 3. Designs (one change at a time from the root table)

**(a) Principal-component tree.** Principal directions of the centred training inputs (float SVD, then each
direction rounded to 2⁻¹⁶ dyadics; the rounded vectors are the public ones). A node at depth ℓ splits on
direction ℓ+1 at the median projection of the training rows that reach it (rounded to 2⁻¹⁶). Depth
d ∈ {1, …, 8} (2 to 256 leaves). A node region is the domain box intersected with the half-spaces on its path.
Its preactivation intervals are bounded soundly by weak Lagrangian duality: for any multipliers μ, the minimum
of the affine map over the box of (w + Σ μ_k v_k)·x minus the constraint terms is a lower bound on the minimum
over the region. Multipliers are chosen by a float search and rounded to dyadics; the bound itself is then
evaluated exactly in rationals, so its soundness does not depend on the search. A leaf publishes the
intersection of the certificates on its root-to-leaf path. Routing: exact projections of x on the public
directions.

**(b) Anchor cover.** k anchors that are training rows (the training row nearest to each centre of a k-means
clustering of the training inputs, seed 0; duplicates removed). Region of anchor a: the ℓ∞ box of radius r
around a, clipped to the domain, certified with the starter verifier and intersected with the root bound.
Routing: the client finds the nearest anchor in ℓ∞ (ties: lowest index); if its distance is ≤ r it uses that
box's bound, otherwise the root bound. (With ℓ∞ routing, "nearest within r" equals "inside some box".)
Sweep: k ∈ {16, 64, 256, 1024}, r ∈ {1/32, 1/16, 1/8, 1/4, 1/2} (preprocessed units; OptDigits pixel step is
1/16, PenDigits coordinate step 1/64). Diagnostic outside the budget: every training row as an anchor
(ceiling of the design).

**Byte budget.** 1 MiB (1,048,576 B) per artifact, measured as canonical JSON bytes of the region artifact
(public directions or anchors, thresholds or radius, and leaf/anchor pair bounds). About 400 times the 2,553 B
root table. Configurations above the budget are reported but labelled and not eligible for the decision.

**Extension (secondary, one further change).** The linear class-gap verifier of Stage 1 (B5, V2), applied on the
dev-selected configuration of each design. Reported separately; the decision uses the starter verifier unless
the extension row is the only one that changes the outcome, in which case both are stated.

## 4. Baselines at matched bytes

The root table (the artifact the proposed compiler produces on these models, 2,553 B / 2,050 B, identical in
bytes to `global_pair_abs`), `global_pair_abs` (symmetric gate) and `global_pair_interval` (directional root,
strong baseline). Their validation counts are 2/128 (OptDigits) and 0/128 (PenDigits) in all three. Stage 3
showed that every tree method up to 81,730 B equals the root, so the root is the matched-bytes baseline at every
budget tested here.

## 5. Metrics

1. Validation fast-gate pass rate (accepted / 128) per dataset and configuration; full-val rate as supplement.
2. Accepted disagreements with the reference (must be 0; a non-zero count is a scientific invariant failure:
   stop and save a counterexample record).
3. Artifact bytes; regions; owner proof time (total seconds and per region).
4. Client time per input: routing plus gate, measured in the reference Python implementation (a relative
   indication only, never an encrypted latency).
5. Anchor cover only: share of rows that fall inside some box (the rest fall back to the root).
6. Soundness audit (test, never a proof): exact d_ij at every training row and every dev/val row against the
   bound of the region it routes to.

## 6. Selection and decision rule

- For each design and dataset, the configuration with the highest **dev** pass rate within the byte budget is
  selected (ties: fewer bytes). Its **validation** pass rate is the decision quantity. All configurations are
  reported with both dev and val counts.
- **Below 0.20** validation pass rate: report as a negative result.
- **0.20 to 0.40:** report as a partial gain that does not reach break-even; no further run.
- **Above 0.40 at ≤ 1 MiB:** stop and report it as a candidate for a fresh, separately pre-registered test run.
  That run is **not** made here.
- The rule is applied per dataset. Validation rows were used in earlier stages, so any validation result here is
  exploratory evidence, not an estimate.

## 7. What would change the next step

A design above 0.40 would justify a new pre-registration and a fresh test evaluation. A design between 0.20 and
0.40 would point at the region family as the bottleneck and motivate a tighter verifier on those regions. A
design below 0.20 confirms the Stage 1–5 conclusion that client-routable public regions are too wide.

## 8. Output

Run directory `SelectiveHE/runs/guide/stage6/` (new; nothing existing is touched). Script
`analysis/stage6_probe.py`. Report `notes/stage06.md`. Time budget about 4 hours.
