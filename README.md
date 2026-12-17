# One-Pass Homomorphic Inference with Compressed Class-Margin Certificates — release v2.0.0

Code, frozen records and aggregate results for the manuscript

> Mahwish Naz, Hyunyoung Oh. *One-Pass Homomorphic Inference with Compressed Class-Margin Certificates.*
> Release DOI: 10.5281/zenodo.25035443

Archive deposit: https://doi.org/10.5281/zenodo.25035443 (version 2.0.0)

This release combines the frozen records of the earlier score-and-retry study with the one-pass and multilayer
experiments of the manuscript. The archive contains the frozen records of the retry study and the source code, experimental protocols, checksums and aggregate results for the one-pass and multilayer experiments.
The supplementary material of the manuscript is included as `Supplementary.pdf`.

In the retry study, the server first runs a cheap degree-2 polynomial CKKS profile. The client decrypts the scores
and accepts the answer only if the winning class beats every competitor by more than a published, verified
approximation bound plus an assumed execution allowance eta; otherwise it retries with the precise degree-6
profile. A budgeted compiler builds the public bound table; the study evaluates nine methods of building it on two
UCI digit tasks with real OpenFHE execution and measures when selection saves work. In the one-pass study
(`one_pass/`), the server returns one encrypted quadratic response, and the client checks a separate lower bound on
each class margin and either certifies the reference winner or abstains. The multilayer experiments
(`one_pass/paper3_deep/`) reuse bounds on signed preactivations across hidden layers without raising the degree of
the encrypted map. Please read `SECURITY.md` (research code; eta is an empirical assumption).

## One-pass study (`one_pass/`, added in v2.0.0)

`one_pass/` holds the one-pass and multilayer experiments of the manuscript. The server returns one encrypted
quadratic response, and the client checks a separate lower bound on each class margin. It either certifies the
reference winner or abstains, with no retry. The folder contains source code, experimental protocols
(`PROTOCOL.txt`, `paper3_deep/segment/plan.txt`), a checksum manifest (`MANIFEST.sha256`) and aggregate results
(CSV files in `reported/` and `paper3_deep/aggregates/`). Fitted decoders, trained models and raw measurement files
are not included; reproducing them requires the original inputs (see `one_pass/README.md`). The experiments cover
Dry Bean, activity recognition, Landsat, Image Segmentation and the digit tasks.
It was added without changing any file of the retry study. The 249-file freeze (see "Verify the freeze") describes the retry study only.

- Start with `one_pass/README.md`; `one_pass/MERGE.txt` explains how the folder sits next to `SelectiveHE/`.
- File digests: `cd one_pass && sha256sum -c MANIFEST.sha256` (140 files).
- Data-free check (Python standard library only): `python3 -B one_pass/tools/check.py`.
- Numerical check (needs `one_pass/requirements.txt` and a C++20 compiler): `python3 -B one_pass/tools/check.py --synthetic`.
- Licences: `one_pass/LICENSE` (MIT), `one_pass/LICENSE-STARTER` and `one_pass/NOTICE.txt` (CC BY 4.0 for aggregate
  tables, plans and manifests; UCI dataset sources).
- OpenFHE versions differ by study: the retry study used OpenFHE 1.5.1 (see "Hardware and software used" below),
  and the one-pass encrypted benchmarks used OpenFHE 1.4.2 (see `one_pass/README.md`, which also gives the Python
  version). The hardware table below refers to the retry study.

## Licences

- Code: MIT (`LICENSE`). The starter bundle in `SelectiveHE/` keeps its own MIT licence (`NOTICE.md`).
- Results, manifests, notes, tables and figures: CC BY 4.0 (`LICENSE-DATA.md`).
- UCI datasets (not included): CC BY 4.0, doi:10.24432/C50P49 (OptDigits), doi:10.24432/C5MG6K (PenDigits).
- Cite with `CITATION.cff`.

## Where the files live

This GitHub repository holds the code, the aggregate results and the documents. The archive deposit
(DOI: 10.5281/zenodo.25035443) holds the complete package, identical to this repository plus one compiled frozen file:

| Path | Size | SHA-256 |
|---|---:|---|
| `analysis/stage4_server/build/stage4_server` | 1,745,280 bytes | `44dab1405e1239aa47378c3fca95f141b643740dd2b0fb9e2887f6257e309e32` |

This file is the compiled warm OpenFHE server used for the measured warm batch times and live runs (Stages 4, 4b, 5
and the review-round timing and live checks). It is one of the 249 files of the Stage 5 freeze. It is kept out of
this repository only because it embeds the build path of the authors' workspace (OpenFHE library and header
paths); it contains no other personal data. It cannot run on another machine without rebuilding it from
`analysis/stage4_server/server.cpp` against OpenFHE 1.5.1, and a rebuild will have a different hash, so only the
deposited file is the frozen one. `scripts/verify_freeze.sh` reports 248 OK and names the missing file until it is
downloaded from the deposit and placed at that path; it exits with a non-zero code until all 249 files verify.
The path is listed in `.gitignore`.

## Folder map

| Path | Contents |
|---|---|
| `SelectiveHE/` | Starter implementation bundle 0.1.0 (Python package `selective_he/`, C++ OpenFHE harness `cpp/`, `configs/`, `scripts/`, `tests/`, `docs/`), unchanged |
| `SelectiveHE/runs/stage5/` | Stage 5 frozen evaluation: the 249-file freeze (models, profiles, public artifacts, thresholds), `SHA256SUMS.freeze`, `FREEZE.json`, and aggregate results (`stage5_summary.json`, `stage5_coverage.csv`, `stage5_des.csv`, per-seed summaries, batch timing records, DES rows, live runs) |
| `SelectiveHE/runs/guide/` | Stages 1–4, 4b, Step 0, Stage 6 and review rounds 1–3 (`review1`–`review3`): summaries, grids, DES and live-run aggregates, the pilot models and public artifacts that the tables read |
| `analysis/` | Experiment and analysis code of the retry study (later versions, see below); `stage4_server/` = warm OpenFHE server (`server.cpp`; the frozen binary is in the archive deposit) |
| `frozen_scripts/` | Frozen versions of `stage4_des.py` and `stage4_live.py` (as listed in the freeze manifest) |
| `paper/figure_sources/` | `make_tables.py`, `make_figures.py` |
| `paper/tables/`, `paper/figures/main/` | The tables and figures of the retry study |
| `results/` | Frozen copies of each stage's aggregate results, with per-stage `SHA256SUMS` |
| `notes/` | Pre-registrations (`stage0*_preregistration.md`, `review_round_*_preregistration.md`), number checks (`manuscript_numcheck*.md`, `numcheck_*.md`) and `reproducibility_index.md` (table/figure → inputs → command) |
| `one_pass/` | One-pass and multilayer experiments (added in v2.0.0): source code, protocols, checksum manifest and aggregate results; see "One-pass study" above |
| `scripts/` | `verify_freeze.sh`, `regenerate_tables_figures.sh`, `download_uci.sh` |
| `SHA256SUMS` | SHA-256 of every file in this repository (the deposited binary is not listed here) |
| `Supplementary.pdf` | Supplementary material of the manuscript (added in v2.0.0) |
| `EXCLUDED.md`, `CHANGES_FOR_RELEASE.md` | What was left out and why; every text replacement made for the release |

### The two versions of `stage4_des.py` and `stage4_live.py`

`frozen_scripts/stage4_des.py` and `frozen_scripts/stage4_live.py` are byte-identical to the versions frozen before
the official test split was opened (SHA-256 `ce4a4c28…` and `e7cde7e3…`, as in the freeze manifest). After the
freeze, the review-round analyses extended both scripts; those later versions are in `analysis/`.
`stage4_live.py` gained the optional arguments `--b` (batch size, default 16) and `--n-perm` (stream length in
permutations of the 128 validation rows, default 1); the `validate` step of `stage4_des.py` reads the batch size
from the live-run record (default 16 when the record has none) and writes it to its output. With the defaults,
both later versions keep the frozen behavior. The freeze manifest names both scripts at
`../analysis/`; `scripts/verify_freeze.sh` checks those two entries against `frozen_scripts/`.

## Verify the freeze

```
scripts/verify_freeze.sh            # runs sha256sum -c on SelectiveHE/runs/stage5/SHA256SUMS.freeze
sha256sum SelectiveHE/runs/stage5/SHA256SUMS.freeze
# 8c85e0bb2f86eca05ac9228d891e818948db079c407154a7ac58af35299a0212 (also recorded in results/stage05_2026-12-01/SHA256SUMS)
sha256sum -c SHA256SUMS             # every file of the release
```

In this repository the script reports 248 OK and exits non-zero, because the compiled server is stored only in
the archive deposit (see "Where the files live"); after placing it at `analysis/stage4_server/build/stage4_server`
all 249 files must report `OK`, with exit code 0. Equivalent manual command (from `SelectiveHE/`):

```
sed -e 's#  ../analysis/stage4_des.py$#  ../frozen_scripts/stage4_des.py#' \
    -e 's#  ../analysis/stage4_live.py$#  ../frozen_scripts/stage4_live.py#' \
    runs/stage5/SHA256SUMS.freeze | sha256sum -c -
```

### Per-stage `results/*/SHA256SUMS` (11 entries report FAILED by design)

The per-stage checksum files in `results/` were written when each stage's results were frozen, and they are kept
unchanged. For the public release, the authors' absolute workspace path and the lab server's host name were replaced
by neutral placeholders (`/path/to/selective-he-inference/work` and `<HOST>`; see `CHANGES_FOR_RELEASE.md`). Eleven
files listed in those checksum files contained such strings, so `sha256sum -c` reports them as FAILED:

| File (under `results/`) | Replacement |
|---|---|
| `stage03b_2026-12-01/manifest.json` | workspace path, full host name |
| `stage04_2026-12-01/manifest.json` | workspace path, full host name |
| `stage04_2026-12-01/protocol.json` | workspace path, full host name |
| `stage04_2026-12-01/protocol_resume1.json` | workspace path, full host name |
| `stage04b_2026-12-01/manifest.json` | full host name |
| `stage04b_2026-12-01/stage05_preregistration.md` | short host name |
| `stage05_2026-12-01/manifest.json` | full host name |
| `stage05_2026-12-01/stage05.md` | short host name |
| `stage05_2026-12-01/stage05_preregistration.md` | short host name |
| `stage06_2026-12-02/manifest.json` | full host name |
| `stage06_2026-12-02/stage06.md` | short host name |

Every other listed file reports OK (`stage01_02_2026-11-27/` has no checksum file); the run logs listed there (`*.log`)
are not included and are skipped by `--ignore-missing`:

```
cd results && for d in */; do [ -f "$d/SHA256SUMS" ] && (cd "$d" && sha256sum -c --ignore-missing SHA256SUMS); done
```

The 11 files can be checked against their recorded hashes by reversing the replacements, which is unambiguous because
each file contains only one host-name form (full name in the `.json` files, short name in the `.md` files). The check
needs the three original strings (`WORK_ROOT`, `HOST_FULL`, `HOST_SHORT`), which are deliberately not published; the
authors can provide them to reviewers on request. One line, run from `results/`:

```
for f in stage03b_2026-12-01/manifest.json stage04_2026-12-01/manifest.json stage04_2026-12-01/protocol.json stage04_2026-12-01/protocol_resume1.json stage04b_2026-12-01/manifest.json stage04b_2026-12-01/stage05_preregistration.md stage05_2026-12-01/manifest.json stage05_2026-12-01/stage05.md stage05_2026-12-01/stage05_preregistration.md stage06_2026-12-02/manifest.json stage06_2026-12-02/stage06.md; do case $f in *.json) h=$HOST_FULL;; *) h=$HOST_SHORT;; esac; s=$(sed "s#/path/to/selective-he-inference/work#$WORK_ROOT#g; s#<HOST>#$h#g" "$f" | sha256sum | cut -c1-64); grep -qE "^$s [ *]?$(basename $f)\$" "$(dirname $f)/SHA256SUMS" && echo "$f: OK" || echo "$f: FAILED"; done
```

The authors ran this command with the original strings on 2026-12-10: all 11 files reported OK, so they differ from
the recorded versions only by the replacements. Without the original strings, the release-wide `SHA256SUMS` (which
covers every file as released) is the check to use.

## Regenerate the tables and figures (no OpenFHE, no data download)

```
conda create -n selectivehe python=3.12
conda activate selectivehe
pip install -r SelectiveHE/requirements.txt -r SelectiveHE/requirements-plots.txt
scripts/regenerate_tables_figures.sh regenerated
```

which runs

```
python paper/figure_sources/make_tables.py  --runs SelectiveHE/runs/guide --out regenerated/tables
python paper/figure_sources/make_figures.py --runs SelectiveHE/runs/guide --out regenerated/figures
```

The 25 tables are byte-identical to `paper/tables/`. Figure PDFs differ only in their embedded creation date
(they render pixel-identically). `paper/figures/main/fig_pilot_frontier.png` is an older render of a figure that the
paper does not use; the regenerated PNG differs from it, its PDF does not.

## Re-running the experiments

1. `scripts/download_uci.sh` (archives contain the official test files; see below).
2. Build OpenFHE 1.5.1 and the harness: `cd SelectiveHE && scripts/build_openfhe.sh` (see `SelectiveHE/docs/OPENFHE.md`),
   then build `analysis/stage4_server/` with CMake against the same install.
3. From `SelectiveHE/`, run the stage commands listed per table and figure in `notes/reproducibility_index.md`,
   e.g. `python -m selective_he pipeline --config configs/optdigits_pilot.json --out runs/guide/optdigits`,
   `python ../analysis/stage3_run.py --workers 20`, `python ../analysis/stage4_measure.py --out runs/guide/stage4/measure`,
   `python ../analysis/stage5_run.py all --root runs/stage5 --role test --seeds 7 8 9`.
4. Regression suite: `cd SelectiveHE && python -m unittest discover -s tests`.

**Official test splits.** All design choices used training, development and validation rows only. The official
UCI test files must stay unopened until the frozen Stage 5 protocol is replayed with the frozen files of
`SHA256SUMS.freeze`; do not use them for training, tuning or inspection before that.

## Hardware and software used

| Item | Value |
|---|---|
| CPU | AMD Ryzen 9 7900 (12 cores / 24 threads), 125 GiB RAM, one host |
| OS | Ubuntu 20.04.6 LTS, kernel 5.15 |
| OpenFHE | Retry study: 1.5.1, commit 1306d14f8c26bb6150d3e6ad54f28dfe1007689e, OpenMP off, single thread, HEStd_128_classic, ring dimension 2^15. The one-pass study used OpenFHE 1.4.2 (`one_pass/README.md`) |
| Python | 3.12.14, NumPy 2.3.5, Matplotlib 3.10.8 |
| Compiler | g++ 11.5.0, CMake 3.16.3 |
| Training seeds | 7, 8, 9 (Stage 5); simulation seeds 1–5 |

Client and server ran on the same host with no network; the retry study reports bytes, not transfer time. The GPU of the
host was not used.
