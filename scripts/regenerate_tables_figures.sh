#!/usr/bin/env bash
# Regenerate every table and figure of the paper from the aggregate results in this release.
# Needs Python 3.12 with NumPy and Matplotlib (SelectiveHE/requirements*.txt); no OpenFHE, no data download.
# Output goes to a new folder (default: regenerated/); compare it with paper/tables and paper/figures/main.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${1:-regenerated}"
python paper/figure_sources/make_tables.py  --runs SelectiveHE/runs/guide --out "$OUT/tables"
python paper/figure_sources/make_figures.py --runs SelectiveHE/runs/guide --out "$OUT/figures"
diff -r "$OUT/tables" paper/tables && echo "tables: byte-identical to paper/tables"
