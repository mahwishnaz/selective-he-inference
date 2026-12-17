Multilayer class-margin certificates

This directory accompanies Section 4.5, Section 8 and Supplementary Section S5.
Run the commands below from paper3_deep in an isolated working copy. Keep
paper3_pilot and paper3_extension as siblings when combining the experiments.
The scripts do not download data or contact another machine by default.

Quick check without datasets

  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  python3 -B src/verify.py
  g++ -O3 -std=c++20 -shared -fPIC src/decoder.cpp src/mix.cpp -o src/decoder.so
  python3 -B src/smoke.py

Use Linux, a C++20 compiler with signed 128-bit integers and Python with NumPy
and SciPy. The original environment used Python 3.13.9, NumPy 2.3.5 and SciPy
1.16.3. Plotting also needs pandas and Matplotlib. Do not disable assertions.
The first check validates totals in aggregates/. The smoke test uses a synthetic
three-hidden-layer network. It checks directed gap inequalities, agreement of
accepted decisions, dominance of shared bounds, and the independent C++ decoder
against a Python integer implementation. Neither check opens any study dataset.

What the release contains

The public copy includes all original experiment programs in src/, direct/
and figures/, updated for portability, plus environment.py and smoke.py.
The historical plans are PROTOCOL.txt and segment/plan.txt. The initial plan
covered exploratory two- and three-layer Dry Bean runs. Work subsequently
expanded to four and six layers, digit datasets and sharing across anchors.
The separate Image Segmentation plan covers all four depths. Historical plans
describe the experiments and do not trigger execution.

The four CSV files in aggregates/ contain model-level or depth-level summaries
of the reported runs. The percentages count certified agreement with the
reference and differ from accuracy against dataset labels. Inputs repeat across
model seeds. The two-host file gives mean warm batch time through decryption.
Local gate times are separate means of per-batch medians from five replays.
A simultaneous execution-error allowance remains an assumption.

This is a source release. No raw inputs, fitted weights, per-row outputs,
decrypted replies, keys or executable binaries are included. The original
code and local freeze are preserved separately. Public formatting, setup
checks, local paths, client input guards and replication controls change file
hashes. Never use this tree to replace files in the historical freeze.
A custodian with the original unmodified evidence can run the following
read-only audit using the original paper3_deep directory as its argument.

  python3 -B src/verify.py --archive /path/to/original/paper3_deep

The historical verifier checks the original manifest before inspecting records.
The optional --allow-different-build switch applies only to a locally rebuilt
decoder binary. It does not waive any other recorded digest.

Independent development runs

Use absolute local paths for archive variables. The full run requires the
original UCI Dry Bean archive (10.24432/C50S4B), OptDigits (10.24432/C50P49)
and PenDigits (10.24432/C5MG6K). The digit helper reads only the .tra members,
checks their hashes and writes a fresh training-only container. SELECTIVE_STARTER
may also point to an existing compatible training bundle.

  export BEAN_ZIP=/path/to/drybean.zip
  python3 -B src/prepare_digits.py /path/to/optdigits.zip /path/to/pendigits.zip training_only.zip
  export SELECTIVE_STARTER="$PWD/training_only.zip"
  python3 -B src/train.py
  python3 -B src/lift.py
  python3 -B src/mix.py

For the Dry Bean development study alone, set BEAN_ZIP and run these commands
after building decoder.so. No digit data are needed.

  python3 -B src/train.py --dataset bean
  python3 -B src/lift.py bean
  python3 -B src/mix.py --dataset bean

train.py writes frozen Q16 references to models/. lift.py writes the fitted
banks and independent-anchor checks to results/. mix.py stores the compatible
signs, shared decisions and counts in mix/. A full run writes mix/summary.csv.
A single-dataset run writes a separate CSV such as mix/bean.csv. The screens
in src/pilot.py use floating point and a larger exploratory bank. For example,
after training use python3 -B src/pilot.py "$BEAN_ZIP" 2 7. See direct/README.txt
for the separate direct quadratic control. Generated files are local research
artifacts and can be overwritten by another run in the same directory.

Independent Image Segmentation replication

The historical evaluation is complete. Its public counts are in
aggregates/segment.csv. For a new independent replication, create a clean
working copy and build the decoder. Use the UCI Image Segmentation archive,
10.24432/C5GP4N. The original study used 210 training regions and 2,100 test
regions sampled from seven images. The study does not establish generalization
to independent scenes.

  export SEGMENT_ZIP=/path/to/image-segmentation.zip
  python3 -B src/segment.py fit
  sha256sum -c segment/manifest.sha256

The fit step checks the archive digest, parses training records and hashes the
local plan, source, decoder binary, preprocessing and model banks. It creates
a new local manifest for this replication. Only the following explicit command
parses the test records. It verifies the local manifest before and after use,
creates an exclusive local start marker and refuses to overwrite an existing
test run. This is a local safeguard, not independent time stamping.

  python3 -B src/segment.py test

Keep the resulting segment/results/summary.csv and manifest together. Do not
use these outcomes to refit or reselect a method.

Optional CKKS acquisition and replay

The Dry Bean two-host experiment requires compatible OpenFHE 1.4.2 builds,
native 64, MATHBACKEND 4 and Linux x86-64. Build the net executable on both
hosts, adapting library paths to the installation. A typical command follows.

  g++ -std=c++17 -O3 -fopenmp -DMATHBACKEND=4 -I/usr/local/include/openfhe -I/usr/local/include/openfhe/core -I/usr/local/include/openfhe/pke -I/usr/local/include/openfhe/binfhe src/network.cpp -o net -lOPENFHEpke -lOPENFHEcore -lOPENFHEbinfhe

Set NET_LOCAL to the local directory with the net executable and any required
shared libraries. Set NET_SSH to a trusted SSH alias or user@host. NET_REMOTE
must be an existing absolute directory without spaces on the approved server,
with a matching net executable and working dynamic linker. The optional NET_CPU_ID
defaults to core 2. Set NET_CPU_ID to an empty string to disable pinning. Use
dedicated working directories outside the public source tree. Keep credentials
in SSH configuration. Do not put secrets in the repository.

After the Dry Bean development run, the following two commands with --run
copy model files to the configured host and execute a new experiment.
check_live.py reuses the first set of decrypted replies locally.

  python3 -B src/run_net.py --run
  python3 -B src/check_live.py
  python3 -B src/split.py --run

Without --run the two launchers replay locally recorded responses. For replay,
the matching local inputs, models, banks, he/live/ or he/split/ logs and decoded
responses must already exist. A fresh checkout cannot replay historical ciphertexts
from the public counts. The scripts report missing prerequisites without initiating
SSH. Audit and replay results in he/ should be kept separate from published totals.

The public decoder can reveal all final-layer class-weight differences and some
deeper weights. Use these experiments only with models approved for this form
of disclosure. The suffix control discloses the entire model after the first
preactivation. Never treat one-pass selection as a model privacy guarantee.

Figures

figures/plots.py redraws two earlier validation plots from the sibling
paper3_pilot/results/ directory. It reads sparse/soft.csv, sparse/counts.csv
and the three audit.csv files under he/reduced, he/packed and he/factored.
The PDFs are written to figures/. Use MPLBACKEND=Agg on a headless system.
