# Stage 6 — exploratory probe: client-routable region families (2026-12-02)

**Pre-registration:** `notes/stage06_preregistration.md`, written before any run; its sha256 is in the run
manifest. **Data:** train, dev (64-row subset) and val (128-row frozen subset, plus all val rows) of the
training partition. The official test splits were **not** opened; the script refuses the `test` role.
**Evidence:** VERIFIED_APPROXIMATION (proved bounds, exact rationals), ideal polynomial scores, exact strict
gate. The probe is exploratory: validation rows were already used in Stages 1–4b, so the counts are not estimates.

## 1. Question

Can a region family that a client routes to from its plaintext input alone certify a fast-gate pass rate well
above the pooled break-even of 0.40 on validation rows, at a reasonable artifact size (≤ 1 MiB)?

## 2. Configuration

Pilot OptDigits and PenDigits MLPs (seed 7), degree-2 fast profiles, η = 2⁻¹⁶ (assumption), starter interval
verifier (s = 1), directional exact strict gate (symmetric reported), 20-bit outward rounding, byte budget
1,048,576 B. Designs, one change at a time from the root table:

- **(a) PCA tree.** Public principal directions of the training inputs (rounded to 2⁻¹⁶), node at depth ℓ splits on
  direction ℓ+1 at the median training projection; depth 1–8. Region = domain box ∩ path half-spaces;
  preactivation intervals by an exact weak-duality (Lagrangian) bound; leaf = intersection of path certificates.
- **(b) Anchor cover.** k training rows (nearest to k-means centres; OptDigits k = 256 gave 255 distinct rows),
  ℓ∞ box of radius r around each, intersected with the root bound; nearest anchor in ℓ∞, root bound outside every
  box. k ∈ {16, 64, 256, 1024}, r ∈ {1/32, 1/16, 1/8, 1/4, 1/2}; diagnostic with every training row as anchor.
- **Extension (pre-registered):** linear class-gap verifier on the dev-selected configuration of each design.
  **Post hoc (not pre-registered, chosen after the interval results):** the linear verifier on the largest
  in-budget configurations (PCA depth 8; anchors k = 256, r = 1/8 and 1/4).

Host <HOST> (AMD Ryzen 9 7900, 24 threads), 20 worker processes, conda env `selectivehe`. Wall time: main sweep
about 3 min, extensions about 2 min.

## 3. Commands (from `SelectiveHE/`)

```
python ../analysis/stage6_probe.py --out runs/guide/stage6 --workers 20                      # tmux session stage6
python ../analysis/stage6_extension.py --summary runs/guide/stage6/stage6_summary.json \
    --out runs/guide/stage6/extension_linear.json                                            # pre-registered
python ../analysis/stage6_extension.py --posthoc --summary runs/guide/stage6/stage6_summary.json \
    --out runs/guide/stage6/extension_linear_posthoc.json                                    # post hoc
python ../analysis/stage6_diag.py --out runs/guide/stage6/diag.json                          # DIAG
```

Paper table (from `work/`): `python paper/figure_sources/make_tables.py --runs SelectiveHE/runs/guide --out paper/tables`
→ `paper/tables/stage6_probe.tex`. All 22 earlier tables regenerate byte-identical.

Plot of validation pass rate against artifact bytes (notes only, not in the paper; from `work/`):

```
python -c "
import csv, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
rows=list(csv.DictReader(open('SelectiveHE/runs/guide/stage6/stage6_configs.csv')))
fig,axs=plt.subplots(1,2,figsize=(7,2.6),sharey=True)
for ax,ds in zip(axs,['optdigits','pendigits']):
    for des,mk,col in [('pca','o','#0072B2'),('anchor','s','#E69F00')]:
        R=[r for r in rows if r['dataset']==ds and r['design']==des]
        ax.scatter([int(r['bytes']) for r in R],[int(r['val_acc'])/128 for r in R],marker=mk,color=col,label=des)
    ax.axhline(0.40,ls='--',color='k',lw=.8); ax.axhline(0.20,ls=':',color='k',lw=.8); ax.axvline(2**20,color='grey',lw=.8)
    ax.set_xscale('log'); ax.set_title(ds); ax.set_xlabel('artifact bytes')
axs[0].set_ylabel('val pass rate'); axs[0].legend(); fig.tight_layout(); fig.savefig('stage6_passrate.png',dpi=150)
"
```

## 4. Output files (`SelectiveHE/runs/guide/stage6/`)

`stage6_summary.json` (all configurations, dev/val/val-all evaluations, audits), `stage6_configs.csv`,
`extension_linear.json`, `extension_linear_posthoc.json`, `diag.json`, `public/` (PCA depth-8 and anchor k = 256
artifacts), logs, `manifest.json` (hardware, script and output hashes). Frozen copy: `results/stage06_2026-12-02/`.

## 5. Main finding

**Negative result on both MLPs.** No configuration within the budget passes more validation inputs than the root
table. The dev-selected configurations (dev ties everywhere, so the smallest: PCA depth 1; anchors k = 16,
r = 1/32) pass 2/128 = 0.016 (OptDigits) and 0/128 = 0 (PenDigits), the root's counts. Decision rule: below 0.20 → negative result.

| | OptDigits | PenDigits |
|---|---|---|
| Fast agrees with reference (val / all val) | 121/128, 554/580 | 111/128, 976/1,132 |
| Root table (val / all val), 2,553 B / 2,050 B | 2, 6 | 0, 0 |
| (a) PCA tree, depth 1–8, 6.7–561 kB: best val | 2 (all depths) | 0 (all depths) |
| (b) Anchors in budget (k ≤ 256), 35–620 kB: best val | 2 (all 15) | 1 (k = 256, r = 1/8; all val 16/1,132) |
| (b) Over budget (k = 1,024 or all training rows, 2.1–11.2 MB): best val | 2 | 7 (all rows, r = 1/8; all val 86/1,132) |
| Linear verifier, dev-selected (pre-registered) | 2 | 0 |
| Linear verifier, largest in budget (post hoc) | 2 (all val ≤ 8) | 5 (k = 256, r = 1/4; all val 46/1,132; dev 6/64) |
| Best in-budget val pass rate, interval / post-hoc linear | 0.016 / 0.016 | 0.008 / 0.039 |

Accepted disagreements: 0 in every configuration and extension row. Audit (a test, not a proof): exact d_ij at
every training, dev and val row against the bound of the region it routes to: 0 violations in 321,882
row–region checks. Client routing plus gate: at most 0.34 ms per input in the in-budget rows (Python reference,
relative only). Owner proof time: PCA depth 8 182 s (OptDigits) and 69 s (PenDigits); anchors k = 256 about 2 s;
the linear verifier on PCA depth 8 took 834 s and 300 s.

## 6. Why (DIAG, `diag.json`)

- **Anchors are too far away.** The ℓ∞ distance from a validation input to its nearest training row is at least
  0.1875 (median 0.375) on OptDigits and at least 0.078 (median 0.172) on PenDigits. No validation input lies
  within 1/16 of any training row, and on OptDigits none lies within 1/8 (PenDigits: 18.0% within 1/8,
  84.4% within 1/4). Stage 1 (B5) showed that a box certifies most inputs only at radius ≤ 1/16 *around the input
  itself* (OptDigits dev: 45/64 at 1/16, 1/64 at 1/4). Boxes small enough to certify do not contain the inputs;
  boxes large enough to contain them (r = 1/2: 79 and 119 of 128 inside) certify nothing beyond the root.
- **PCA half-spaces shrink preactivations but not pair bounds.** On depth-8 leaves the certified preactivation
  interval is 0.874 (OptDigits) and 0.727 (PenDigits) of the box interval (median; min 0.675 and 0.404), yet the
  leaf pair-interval width is 1.000 of the root's in median (min 0.99999 and 0.969; 0.56% and 4.3% of leaf–pair
  bounds below the root). A half-space in 64 or 16 dimensions leaves most of the box free.

## 7. Unfavorable cases and caveats

- The dev-based selection rule picked the smallest configurations because dev counts tie everywhere; the
  pre-registered extension therefore tested trivial configurations. The post-hoc row covers the larger ones.
- The post-hoc PenDigits gain (5/128 with the linear verifier at k = 256, r = 1/4) was found after looking at the
  interval results on the same validation rows; it is far below 0.20 in any case.
- The Lagrangian multipliers come from a coordinate search, so the PCA region bounds are sound but may be looser
  than the exact optimum over the region, which was not computed (no LP solver in the environment). Whether an
  exact region bound would change the counts is therefore open; the anchor result does not depend on it.
- Anchors are published training rows; a real deployment would leak training data through the artifact.

## 8. Decision

Report as a negative result (pre-registered rule, < 0.20 on both MLPs). No candidate for a test run; nothing
further is run. The manuscript gets one short exploratory subsection with `tab-stage6-probe`, one sentence in
the Discussion and an updated Limitations sentence (which said principal-direction splits were not tested). The
Conclusion and abstract are unchanged: the decision rule's positive branch was not met and no abstract number
changes.

## 9. All configurations (interval verifier; from `stage6_configs.csv`)

**OptDigits MLP** (val subset n = 128)

| Design | Depth / k | r | Regions | Bytes | Budget | Proof calls | Proof s | Client ms | Dev | Val | Val all | Val sym. | Val in box | Disagr. | Audit viol. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pca | 1 | – | 2 | 7,247 | in | 3 | 0.2 | 0.06 | 1 | 2 | 6 | 2 | – | 0 | 0 |
| pca | 2 | – | 4 | 12,344 | in | 7 | 1.6 | 0.10 | 1 | 2 | 6 | 2 | – | 0 | 0 |
| pca | 3 | – | 8 | 21,761 | in | 15 | 4.5 | 0.15 | 1 | 2 | 6 | 2 | – | 0 | 0 |
| pca | 4 | – | 16 | 39,793 | in | 31 | 7.7 | 0.19 | 1 | 2 | 6 | 2 | – | 0 | 0 |
| pca | 5 | – | 32 | 75,059 | in | 63 | 17.4 | 0.23 | 1 | 2 | 6 | 2 | – | 0 | 0 |
| pca | 6 | – | 64 | 144,850 | in | 127 | 36.6 | 0.27 | 1 | 2 | 6 | 2 | – | 0 | 0 |
| pca | 7 | – | 128 | 283,813 | in | 255 | 80.2 | 0.31 | 1 | 2 | 6 | 2 | – | 0 | 0 |
| pca | 8 | – | 256 | 561,074 | in | 511 | 182.3 | 0.34 | 1 | 2 | 6 | 2 | – | 0 | 0 |
| anchor | 16 | 1/32 | 16 | 39,874 | in | 16 | 0.1 | 0.04 | 1 | 2 | 6 | 2 | 0 | 0 | 0 |
| anchor | 16 | 1/16 | 16 | 40,149 | in | 16 | 0.1 | 0.04 | 1 | 2 | 6 | 2 | 0 | 0 | 0 |
| anchor | 16 | 1/8 | 16 | 40,528 | in | 16 | 0.1 | 0.04 | 1 | 2 | 6 | 2 | 0 | 0 | 0 |
| anchor | 16 | 1/4 | 16 | 41,013 | in | 16 | 0.1 | 0.04 | 1 | 2 | 6 | 2 | 0 | 0 | 0 |
| anchor | 16 | 1/2 | 16 | 40,796 | in | 16 | 0.1 | 0.04 | 1 | 2 | 6 | 2 | 33 | 0 | 0 |
| anchor | 64 | 1/32 | 64 | 153,076 | in | 64 | 0.4 | 0.04 | 1 | 2 | 6 | 2 | 0 | 0 | 0 |
| anchor | 64 | 1/16 | 64 | 153,773 | in | 64 | 0.3 | 0.04 | 1 | 2 | 6 | 2 | 0 | 0 | 0 |
| anchor | 64 | 1/8 | 64 | 155,806 | in | 64 | 0.3 | 0.04 | 1 | 2 | 6 | 2 | 0 | 0 | 0 |
| anchor | 64 | 1/4 | 64 | 157,320 | in | 64 | 0.4 | 0.04 | 1 | 2 | 6 | 2 | 1 | 0 | 0 |
| anchor | 64 | 1/2 | 64 | 156,584 | in | 64 | 0.4 | 0.04 | 1 | 2 | 6 | 2 | 57 | 0 | 0 |
| anchor | 256 | 1/32 | 255 | 603,199 | in | 255 | 2.3 | 0.05 | 1 | 2 | 6 | 2 | 0 | 0 | 0 |
| anchor | 256 | 1/16 | 255 | 605,775 | in | 255 | 2.3 | 0.05 | 1 | 2 | 6 | 2 | 0 | 0 | 0 |
| anchor | 256 | 1/8 | 255 | 613,422 | in | 255 | 2.3 | 0.05 | 1 | 2 | 6 | 2 | 0 | 0 | 0 |
| anchor | 256 | 1/4 | 255 | 620,109 | in | 255 | 2.2 | 0.05 | 1 | 2 | 6 | 2 | 2 | 0 | 0 |
| anchor | 256 | 1/2 | 255 | 617,141 | in | 255 | 2.4 | 0.05 | 1 | 2 | 6 | 2 | 79 | 0 | 0 |
| anchor | 1024 | 1/32 | 1024 | 2,413,947 | over | 1024 | 9.2 | 0.11 | 1 | 2 | 6 | 2 | 0 | 0 | 0 |
| anchor | 1024 | 1/16 | 1024 | 2,424,872 | over | 1024 | 10.0 | 0.11 | 1 | 2 | 6 | 2 | 0 | 0 | 0 |
| anchor | 1024 | 1/8 | 1024 | 2,455,448 | over | 1024 | 9.6 | 0.11 | 1 | 2 | 6 | 2 | 0 | 0 | 0 |
| anchor | 1024 | 1/4 | 1024 | 2,481,875 | over | 1024 | 9.6 | 0.11 | 1 | 2 | 7 | 2 | 5 | 0 | 0 |
| anchor | 1024 | 1/2 | 1024 | 2,470,979 | over | 1024 | 10.3 | 0.11 | 1 | 2 | 6 | 2 | 110 | 0 | 0 |
| anchor | all | 1/32 | 2672 | 6,294,846 | over | 2672 | 24.6 | 0.22 | 1 | 2 | 6 | 2 | 0 | 0 | 0 |
| anchor | all | 1/16 | 2672 | 6,325,823 | over | 2672 | 25.3 | 0.21 | 1 | 2 | 6 | 2 | 0 | 0 | 0 |
| anchor | all | 1/8 | 2672 | 6,403,931 | over | 2672 | 26.4 | 0.22 | 1 | 2 | 6 | 2 | 0 | 0 | 0 |
| anchor | all | 1/4 | 2672 | 6,474,341 | over | 2672 | 27.0 | 0.21 | 1 | 2 | 7 | 2 | 9 | 0 | 0 |
| anchor | all | 1/2 | 2672 | 6,444,173 | over | 2672 | 27.6 | 0.22 | 1 | 2 | 6 | 2 | 116 | 0 | 0 |

**PenDigits MLP** (val subset n = 128)

| Design | Depth / k | r | Regions | Bytes | Budget | Proof calls | Proof s | Client ms | Dev | Val | Val all | Val sym. | Val in box | Disagr. | Audit viol. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pca | 1 | – | 2 | 6,653 | in | 3 | 0.0 | 0.04 | 0 | 0 | 0 | 0 | – | 0 | 0 |
| pca | 2 | – | 4 | 11,154 | in | 7 | 0.1 | 0.05 | 0 | 0 | 0 | 0 | – | 0 | 0 |
| pca | 3 | – | 8 | 19,961 | in | 15 | 0.5 | 0.06 | 0 | 0 | 0 | 0 | – | 0 | 0 |
| pca | 4 | – | 16 | 37,367 | in | 31 | 1.8 | 0.07 | 0 | 0 | 0 | 0 | – | 0 | 0 |
| pca | 5 | – | 32 | 71,950 | in | 63 | 5.2 | 0.08 | 0 | 0 | 0 | 0 | – | 0 | 0 |
| pca | 6 | – | 64 | 140,987 | in | 127 | 13.0 | 0.10 | 0 | 0 | 0 | 0 | – | 0 | 0 |
| pca | 7 | – | 128 | 279,028 | in | 255 | 30.1 | 0.11 | 0 | 0 | 0 | 0 | – | 0 | 0 |
| pca | 8 | – | 256 | 554,957 | in | 511 | 69.2 | 0.12 | 0 | 0 | 0 | 0 | – | 0 | 0 |
| anchor | 16 | 1/32 | 16 | 35,295 | in | 16 | 0.1 | 0.03 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| anchor | 16 | 1/16 | 16 | 35,489 | in | 16 | 0.1 | 0.03 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| anchor | 16 | 1/8 | 16 | 36,010 | in | 16 | 0.1 | 0.03 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| anchor | 16 | 1/4 | 16 | 36,469 | in | 16 | 0.1 | 0.03 | 0 | 0 | 0 | 0 | 8 | 0 | 0 |
| anchor | 16 | 1/2 | 16 | 36,569 | in | 16 | 0.1 | 0.03 | 0 | 0 | 0 | 0 | 69 | 0 | 0 |
| anchor | 64 | 1/32 | 64 | 134,512 | in | 64 | 0.3 | 0.03 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| anchor | 64 | 1/16 | 64 | 135,411 | in | 64 | 0.3 | 0.03 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| anchor | 64 | 1/8 | 64 | 137,136 | in | 64 | 0.3 | 0.03 | 0 | 0 | 4 | 0 | 1 | 0 | 0 |
| anchor | 64 | 1/4 | 64 | 139,162 | in | 64 | 0.3 | 0.03 | 0 | 0 | 0 | 0 | 26 | 0 | 0 |
| anchor | 64 | 1/2 | 64 | 139,412 | in | 64 | 0.4 | 0.03 | 0 | 0 | 0 | 0 | 108 | 0 | 0 |
| anchor | 256 | 1/32 | 256 | 531,437 | in | 256 | 1.7 | 0.04 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| anchor | 256 | 1/16 | 256 | 534,489 | in | 256 | 1.7 | 0.04 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| anchor | 256 | 1/8 | 256 | 541,808 | in | 256 | 2.0 | 0.04 | 0 | 1 | 16 | 0 | 2 | 0 | 0 |
| anchor | 256 | 1/4 | 256 | 549,895 | in | 256 | 2.0 | 0.04 | 0 | 0 | 0 | 0 | 49 | 0 | 0 |
| anchor | 256 | 1/2 | 256 | 550,925 | in | 256 | 2.1 | 0.04 | 0 | 0 | 0 | 0 | 119 | 0 | 0 |
| anchor | 1024 | 1/32 | 1024 | 2,118,364 | over | 1024 | 7.9 | 0.07 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| anchor | 1024 | 1/16 | 1024 | 2,130,449 | over | 1024 | 7.9 | 0.07 | 0 | 0 | 3 | 0 | 0 | 0 | 0 |
| anchor | 1024 | 1/8 | 1024 | 2,161,828 | over | 1024 | 7.9 | 0.07 | 0 | 3 | 37 | 0 | 13 | 0 | 0 |
| anchor | 1024 | 1/4 | 1024 | 2,192,394 | over | 1024 | 8.9 | 0.07 | 0 | 0 | 3 | 0 | 78 | 0 | 0 |
| anchor | 1024 | 1/2 | 1024 | 2,196,384 | over | 1024 | 8.9 | 0.07 | 0 | 0 | 0 | 0 | 127 | 0 | 0 |
| anchor | all | 1/32 | 5242 | 10,835,597 | over | 5242 | 41.1 | 0.24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| anchor | all | 1/16 | 5242 | 10,897,857 | over | 5242 | 42.7 | 0.24 | 1 | 0 | 7 | 0 | 0 | 0 | 0 |
| anchor | all | 1/8 | 5242 | 11,055,595 | over | 5242 | 44.3 | 0.24 | 3 | 7 | 86 | 0 | 23 | 0 | 0 |
| anchor | all | 1/4 | 5242 | 11,212,466 | over | 5242 | 46.4 | 0.24 | 0 | 0 | 3 | 0 | 108 | 0 | 0 |
| anchor | all | 1/2 | 5242 | 11,234,977 | over | 5242 | 48.6 | 0.24 | 0 | 0 | 0 | 0 | 128 | 0 | 0 |
