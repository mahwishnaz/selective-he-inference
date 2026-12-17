#!/usr/bin/env bash
# Run from a new copy of this folder after src/prepare.py. No test roles.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ulimit -c 0
root="$PWD"
: "${SELECTIVE_STARTER:?Set SELECTIVE_STARTER to the absolute training archive path}"
: "${SELECTIVE_RELEASE:?Set SELECTIVE_RELEASE to the absolute reference archive path}"
for input in "$SELECTIVE_STARTER" "$SELECTIVE_RELEASE"; do
    if [[ "$input" != /* || ! -f "$input" ]]; then
        echo "Set absolute input paths as described in README.txt." >&2
        exit 2
    fi
done
for ds in optdigits pendigits; do
    for seed in 7 8 9; do
        for method in gap20 gap90 fast precise split env1 env4 env8; do
            if [[ ! -s "work/$ds${seed}_$method.case" ]]; then
                echo "Missing benchmark cases. Run src/prepare.py --seeds 7 8 9 first." >&2
                exit 2
            fi
        done
    done
done
prefix="${OPENFHE_PREFIX:-/usr/local}"
include="$prefix/include/openfhe"
lib="${OPENFHE_LIBDIR:-$prefix/lib}"
export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p work results/he/{reduced,common,factored,packed,simple}
for app in reduced packed diagonal; do
    "${CXX:-g++}" -std=c++17 -O3 -fopenmp -DMATHBACKEND=4 -I"$include" \
      -I"$include/core" -I"$include/pke" -I"$include/binfhe" \
      "src/$app.cpp" -o "work/$app" -L"$lib" \
      -lOPENFHEpke -lOPENFHEcore -lOPENFHEbinfhe
done
unset FACTOR_ACTIVATION SPLIT_ABLATION
cd "$root/results/he/reduced"
"$root/work/reduced" 4 48 "$root"/work/*_gap20.case > reduced4.csv
"$root/work/reduced" 4 48 "$root"/work/*_fast.case > reducedF.csv
FACTOR_ACTIVATION=1 "$root/work/reduced" 7 52 "$root"/work/*_precise.case > reduced6.csv
cd "$root/results/he/common"
"$root/work/reduced" 7 52 "$root"/work/*_gap20.case "$root"/work/*_fast.case > common.csv
cd "$root/results/he/factored"
FACTOR_ACTIVATION=1 "$root/work/packed" 6 52 "$root"/work/*_precise.case > factored6.csv
FACTOR_ACTIVATION=1 "$root/work/packed" 4 48 "$root"/work/*_fast.case > factored4.csv
SPLIT_ABLATION=1 "$root/work/packed" 2 48 "$root"/work/*_split.case > split.csv
cd "$root/results/he/packed"
"$root/work/packed" 4 48 "$root"/work/{optdigits,pendigits}7_{gap20,env8,fast,gap90,env1,env4}.case > packed.csv
"$root/work/packed" 6 48 "$root"/work/*7_precise.case > precise.csv
"$root/work/packed" 4 48 "$root"/work/*[89]_{gap20,fast,env8}.case > more4.csv
"$root/work/packed" 6 48 "$root"/work/*[89]_precise.case > more6.csv
cd "$root/results/he/simple"
"$root/work/diagonal" 6 40 "$root"/work/{optdigits,pendigits}7_{env8,fast,gap20,gap90,env1,env4}.case > fast.csv
cd "$root"
for folder in reduced common factored packed simple; do
    python3 src/audit.py --folder "$folder" --seeds 7 8 9
done
