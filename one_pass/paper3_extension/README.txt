One-pass extensions | Verification, basis reconstruction and encrypted layouts

Start in paper3_extension. Keep paper3_pilot as a sibling. Use a disposable
working copy for new runs. The source distribution contains no fitted models,
client traces, original datasets or historical evaluation records here. Scripts
write results under the study directories. Keep generated files out of commits.

Data-free checks

  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
  python3 -B smoke.py

The synthetic check exercises quadratic lower bounds, basis reconstruction under
perturbed pivot values and the client/model file split. It requires NumPy and
SciPy. It opens no benchmark data and uses no HE library or network. Keep Python
assertions enabled throughout. The original Python stack used Python 3.13.9,
NumPy 2.3.5 and SciPy 1.16.3. Candidate search additionally used Clarabel 0.11.1.
Plots require Matplotlib and pandas.

Optional historical verification

Extract the research group's Paper3_Evidence.zip outside the repository, keeping
its original paper3_extension and paper3_pilot directories together. Point
EVIDENCE_ROOT at their parent. Use a trusted copy of that archive.

  python3 -B src/verify.py --evidence-root "$EVIDENCE_ROOT"

This read-only script checks the original manifests, counts and recorded 53.4%
timing reduction. The timing assertion describes those historical traces only.
Fresh runs use different keys and timings. Keep the private archive separate
from the public source. The synthetic check works without the private archive.

1. Development experiments

Set BEAN_ZIP to the absolute path of the original UCI Dry Bean archive
(10.24432/C50S4B). The scripts use the training and development roles only.
The first loop generates all nine model bundles for the diagnostic and the
equal-output comparisons. Other scripts use the same training schedule.

  for s in 7 8 9
  do
    python3 -B ../paper3_pilot/src/external/drybean.py --data "$BEAN_ZIP" --seed "$s" --output oracle/models
  done

  (
    cd rank || exit 1
    for h in 16 32 64
    do
      for s in 7 8 9
      do
        for script in beans sparse rank paired
        do
          python3 -B "$script.py" --data "$BEAN_ZIP" --width "$h" --seed "$s" || exit 1
        done
      done
    done
    python3 -B summarize.py
  )

  python3 -B equal/equal.py --src rank --models oracle/models --data "$BEAN_ZIP" --out equal/results
  python3 -B oracle/oracle.py --data "$BEAN_ZIP" --models oracle/models --out oracle/results
  python3 -B oracle/extension.py --data "$BEAN_ZIP" --models oracle/models --out oracle/results
  python3 -B oracle/oracle.py --verify --data "$BEAN_ZIP" --models oracle/models --out oracle/results
  python3 -B oracle/extension.py --verify --data "$BEAN_ZIP" --models oracle/models --out oracle/results
  python3 -B oracle/summarize.py --out oracle/results

The last three commands recheck saved integer proof records. Only a checked
obstruction counts as blocked. Record any unresolved comparisons. The fixed-map
ceiling does not apply to arbitrary feature maps or nonlinear decoders.

For digit ablations, first build the compact maps and bank counts in the sibling
pilot. Set SELECTIVE_STARTER and SELECTIVE_RELEASE to the absolute ZIP paths
described in the pilot instructions. MH_PILOT optionally overrides the sibling
path. These controls read the digit training members and v1.0.0 model metadata.

  python3 -B ablations/run_all.py --workers 4

2. External evaluations

The historical tests have already been run. Do not rerun them for tuning or to
merge the code. For an independent replication start with a clean separate copy
and the original UCI archives. Keep har/PROTOCOL.txt and landsat/PROTOCOL.txt.
Use the original outer HAR ZIP (10.24432/C54S4K) and Landsat ZIP (10.24432/C55887).
The fit and train commands use training data. The score and evaluate commands
open official test members and are reserved for that independent replication.

  python3 -B src/har.py fit "$HAR_ZIP"
  python3 -B src/har.py seal "$HAR_ZIP"
  python3 -B landsat/landsat.py train --archive "$LANDSAT_ZIP"

After fixing the plans, scripts and trained models for the independent run only:

  python3 -B src/har.py score "$HAR_ZIP"
  python3 -B landsat/landsat.py evaluate --archive "$LANDSAT_ZIP"

New local manifests belong to the replication. Preserve the historical hashes
and evidence in their separate archive. HAR and Landsat evaluate distinct methods.

3. Encrypted layout controls

Use Linux x86-64, OpenFHE 1.4.2 (64-bit native, MATHBACKEND 4), compatible C++17
builds and a single OpenMP thread. The following example assumes OpenFHE under
/usr/local. Adjust the include paths and linker settings for your installation.

  compile_fgcs_layout() {
    g++ -std=c++17 -O3 -fopenmp -DMATHBACKEND=4 \
      -I/usr/local/include/openfhe -I/usr/local/include/openfhe/core \
      -I/usr/local/include/openfhe/pke -I/usr/local/include/openfhe/binfhe \
      "$1" -o "$2" -lOPENFHEpke -lOPENFHEcore -lOPENFHEbinfhe
  }

  python3 -B rank/prepare_he.py --data "$BEAN_ZIP" --output rank/he
  compile_fgcs_layout rank/rank.cpp rank/he/rank
  python3 -B rank/run_he.py
  (cd rank && python3 -B audit_he.py)

  (cd bsgs && python3 -B prepare_bsgs.py --source ../rank/he)
  compile_fgcs_layout bsgs/bsgs.cpp bsgs/bsgs
  python3 -B bsgs/run_bsgs.py
  (cd bsgs && python3 -B audit_bsgs.py)

  mkdir -p one
  cp rank/he/dry*_b4.case one/
  compile_fgcs_layout src/interleave.cpp one/interleave
  (cd one && python3 -B ../src/one_run.py)
  python3 -B src/audit_one.py
  python3 -B src/plot.py

The last plot uses the rank, oracle, interleaved and diagonal aggregate tables.
Set CPU_ID to a permitted evaluator core if the defaults are unavailable.
The layout controls reuse the same 32 Dry Bean development inputs across seeds.

4. Optional two-host acquisition

Only use trusted research hosts with compatible OpenFHE builds, noninteractive
SSH and dedicated experiment directories. Set NET_LOCAL to the existing local
directory for client binaries, NET_SSH to your configured SSH alias and NET_REMOTE
to the existing absolute remote directory without spaces. NET_CPU_ID defaults to
2. Install matching libraries and the corresponding net, equal or wide binary
on both hosts. The model files sent to the evaluator contain owner coefficients.
Private client cases, decoded outputs and all raw logs stay outside version control.

  compile_fgcs_layout src/network.cpp "$NET_LOCAL/net"
  compile_fgcs_layout src/equal.cpp "$NET_LOCAL/equal"
  compile_fgcs_layout src/wide.cpp "$NET_LOCAL/wide"

For the width-64 trial use the fixed sample of 128 development rows per model.

  python3 -B wide/prepare_wide.py --data "$BEAN_ZIP"
  python3 -B src/wide_link.py
  python3 -B src/audit_wide.py

For the digit trial prepare the pilot cases for seeds 7, 8, 9 and the trained
bank files. The prepare command separates the cases and uploads model files.
It includes any HAR cases also present in this working copy.

  python3 -B src/link.py --prepare
  python3 -B src/link.py --run
  python3 -B src/link.py --equal
  python3 -B src/network_audit.py matched two tuned equal

If a separate HAR replication produced its prescribed sample, run --prepare
with those cases available, then src/link.py --har. To include all five tags
in the summary run python3 -B src/network_audit.py without arguments. A HAR-only
audit accepts the argument har. The audit rewrites the summary for the selected
tags, so retain a separate working directory for each campaign.
