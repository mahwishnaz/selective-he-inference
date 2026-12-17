Single-hidden-layer pilot

This folder contains the one-pass digit experiments and the Dry Bean width
study. It can sit beside paper3_extension and paper3_deep under the same
parent. The historical score-and-retry implementation is unchanged. Run
commands from this directory in a fresh working copy. The scripts write
derived files under results/, work/, src/external/results/ and src/ten/results/.
Keep those outputs separate from the exact archived measurements and from
the original release. Do not disable Python assertions.

Input preparation

Use Python 3.13, NumPy 2.3.5 and SciPy 1.16.3. Reporting also needs pandas
and Matplotlib. Use a clean shell and set the following variables to paths
on your machine. RELEASE_ROOT contains SelectiveHE/ and STARTER is the
original implementation bundle. The adapter also accepts the v1.0.0 archive
via --release-zip in place of --release-root. If the starter is unavailable,
replace --starter with --optdigits PATH --pendigits PATH, pointing at the
UCI ZIPs containing optdigits.tra and pendigits.tra.

  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
  python3 prepare_inputs.py --release-root "$RELEASE_ROOT" --starter "$STARTER" --out work/inputs
  export SELECTIVE_STARTER="$PWD/work/inputs/training_only.zip"
  export SELECTIVE_RELEASE="$PWD/work/inputs/reference_only.zip"

The adapter checks the original freeze digest and 30 allowlisted model,
profile and public-table JSONs. It verifies the hash of each UCI training
member. It never loads the .tes members, archived per-row scores or gate
records. It does not verify every file in the historical freeze. The two
generated ZIPs are local inputs and must stay out of source control.

OptDigits is UCI dataset 10.24432/C50P49 by E. Alpaydin and C. Kaynak.
PenDigits is UCI dataset 10.24432/C5MG6K by E. Alpaydin and F. Alimoglu.
Retain the parent project's original third-party notices and MIT licence.
Data archives are obtained separately under their own terms.

Quick integration check

  python3 src/check_inputs.py

This checks split sizes, six model identifiers and the original seed-7
agreement counts against validation inputs. No OpenFHE installation or
fitting is needed. For a small end-to-end refit, run the first two commands
below and the eight-cluster bank command with --datasets optdigits --seeds 7,
using a separate working copy. On OptDigits seed 7 the recorded acceptance
counts on 580 validation inputs were 542, 557 and 567 respectively.
Floating-point optimization may vary with the BLAS implementation, thread
count and CPU. On the original MKL 2025.0 platform the following setting reproduced all
six archived compact JSONs and the OptDigits seed-7 bank byte for byte.
With one MKL thread the coefficients differed. This setting concerns
offline fitting only. Never mix refitted heads with old CKKS responses.

  export MKL_NUM_THREADS=16

Digit experiments

  python3 src/gap20.py --bundle "$SELECTIVE_STARTER" --release "$SELECTIVE_RELEASE" --output results/compact
  python3 src/gap90.py --bundle "$SELECTIVE_STARTER" --release "$SELECTIVE_RELEASE" --output results/direct
  python3 src/gapbank.py --bundle "$SELECTIVE_STARTER" --release "$SELECTIVE_RELEASE" --base results/compact --output results/bank --clusters 8
  python3 src/gapbank.py --bundle "$SELECTIVE_STARTER" --release "$SELECTIVE_RELEASE" --base results/compact --output results/bank14 --clusters 14
  python3 src/exact.py
  python3 src/prepare.py --seeds 7 8 9

For the optional ten-output controls, repeat this command with --mode class.

  python3 src/ten/gap10.py --bundle "$SELECTIVE_STARTER" --release "$SELECTIVE_RELEASE" --base results/compact --mode pca --output src/ten/results

Single-host encrypted measurements

Use Linux, Bash, g++ with C++17 and OpenMP, and OpenFHE 1.4.2 with native
64-bit arithmetic and MATHBACKEND 4. OPENFHE_PREFIX defaults to /usr/local.
Set OPENFHE_LIBDIR if the shared libraries are outside its lib directory.
The script compiles locally, times each warm batch and generates the audit
tables. It excludes setup, network transit and the final client decision.
The early 6/40 diagonal control exceeded its allowance in some cases. Keep
its diagnostic rows separate from the final reduced and packed controls.

  bash run_he.sh
  python3 src/budget.py
  python3 src/soft_budget.py
  python3 src/summary.py
  MPLBACKEND=Agg python3 src/plots.py

The last four steps need freshly measured outputs or a complete matched
evidence archive with the original fitted coefficients. A source-only
checkout has no decoded outputs. Use the figures/plots.py variant under
paper3_deep for the revised manuscript's plot dimensions and PDF fonts.

Dry Bean development study

Set BEAN_ZIP to the absolute path of the original UCI Dry Bean archive
(10.24432/C50S4B, M. Koklu and I. A. Ozkan). Only training and development
rows are parsed. Run all seeds before the dependent extension studies.

  for s in 7 8 9; do python3 src/external/drybean.py --data "$BEAN_ZIP" --seed "$s" --output src/external/results; done

The optional historical comparator imports the student's selective_he
package. Set RELEASE_ROOT to the absolute path of the extracted checkout,
export BEAN_ZIP and run the following command.

  (cd src/external && PYTHONPATH="$RELEASE_ROOT/SelectiveHE" python3 legacy_reference.py)
