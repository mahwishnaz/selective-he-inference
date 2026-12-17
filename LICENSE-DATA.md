# Licence for data, results, manifests, notes and figures

Copyright (c) 2026 Mahwish Naz, Hyunyoung Oh.

The following parts of this release are licensed under the Creative Commons Attribution 4.0
International licence (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/ :

- aggregate results and run records: `SelectiveHE/runs/`, `results/`
- frozen models, profiles, public artifacts and thresholds listed in `SelectiveHE/runs/stage5/SHA256SUMS.freeze`
  (except the two scripts and the compiled server binary in that list, which are code under `LICENSE`)
- manifests and checksum files (`SHA256SUMS`, `SHA256SUMS.freeze`, `FREEZE.json`, `manifest.json`, `MANIFEST.json`)
- notes: `notes/`
- tables and figures: `paper/tables/`, `paper/figures/`

Attribution: cite the paper (see `CITATION.cff`).

Code (`analysis/`, `frozen_scripts/`, `paper/figure_sources/`, `scripts/` and the code of `SelectiveHE/`) is under the
MIT licence in `LICENSE`; the starter implementation keeps its own MIT licence (see `NOTICE.md`).

## Third-party data

The UCI datasets are not included. They keep their own licence, CC BY 4.0:

- E. Alpaydin and C. Kaynak (1998). Optical Recognition of Handwritten Digits. UCI Machine Learning Repository.
  doi:10.24432/C50P49
- E. Alpaydin and F. Alimoglu (1996). Pen-Based Recognition of Handwritten Digits. UCI Machine Learning Repository.
  doi:10.24432/C5MG6K

Model weights, scores and other results derived from these datasets are research outputs, not original UCI annotations.
