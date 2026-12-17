#!/usr/bin/env bash
# Install into the research checkout (or --work-dir), never the system prefix.
set -euo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
work_dir="${repo_dir}/.deps"
build_dir="${repo_dir}/build"
install_prefix=""
cmake_executable="cmake"
jobs="2"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --work-dir) work_dir="$2"; shift 2 ;;
        --build-dir) build_dir="$2"; shift 2 ;;
        --prefix) install_prefix="$2"; shift 2 ;;
        --jobs) jobs="$2"; shift 2 ;;
        --cmake) cmake_executable="$2"; shift 2 ;;
        --help)
            cat <<'HELP'
Usage: bash scripts/build_openfhe.sh [--work-dir DIR] [--build-dir DIR]
       [--prefix DIR] [--jobs N] [--cmake PATH]
Requires Git, CMake >=3.16.3, a C++17 compiler, Make/Ninja, and public HTTPS.
Clones the exact official OpenFHE v1.5.1 commit with submodules. Builds shared
libraries in Release mode, OpenMP OFF, ordinary noise and security checks ON.
No sudo, global installation, private credentials, or secret-key files.
HELP
            exit 0 ;;
        *) printf 'Unknown argument: %s\n' "$1" >&2; exit 2 ;;
    esac
done
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || { printf 'Invalid --jobs\n' >&2; exit 2; }
command -v git >/dev/null || { printf 'Git is required\n' >&2; exit 2; }
command -v "$cmake_executable" >/dev/null || { printf 'CMake is required; see docs/OPENFHE.md\n' >&2; exit 2; }
mkdir -p "$work_dir" "$build_dir"
work_dir="$(cd "$work_dir" && pwd)"
build_dir="$(cd "$build_dir" && pwd)"
if [[ -z "$install_prefix" ]]; then install_prefix="${work_dir}/openfhe-install"; fi
mkdir -p "$install_prefix"
install_prefix="$(cd "$install_prefix" && pwd)"
source_dir="${work_dir}/openfhe-development"
library_build_dir="${work_dir}/openfhe-build"
expected_commit="1306d14f8c26bb6150d3e6ad54f28dfe1007689e"
if [[ ! -d "$source_dir/.git" ]]; then
    if [[ -e "$source_dir" ]]; then
        printf 'Existing source path is not the expected checkout: %s\n' "$source_dir" >&2
        exit 2
    fi
    git clone --depth 1 --branch v1.5.1 --recurse-submodules --shallow-submodules \
        https://github.com/openfheorg/openfhe-development.git "$source_dir"
fi
actual_commit="$(git -C "$source_dir" rev-parse HEAD)"
if [[ "$actual_commit" != "$expected_commit" ]]; then
    printf 'Refusing to alter an existing checkout. Expected %s, found %s\n' "$expected_commit" "$actual_commit" >&2
    exit 2
fi
if [[ -n "$(git -C "$source_dir" status --porcelain --untracked-files=normal --ignore-submodules=none)" ]]; then
    printf 'Pinned OpenFHE checkout is not clean; use a clean work directory.\n' >&2
    exit 2
fi
git -C "$source_dir" submodule update --init --recursive
"$cmake_executable" -S "$source_dir" -B "$library_build_dir" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$install_prefix" \
    -DBUILD_UNITTESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARKS=OFF \
    -DBUILD_EXTRAS=OFF -DBUILD_STATIC=OFF -DBUILD_SHARED=ON \
    -DNATIVE_SIZE=64 -DMATHBACKEND=4 -DWITH_NATIVEOPT=OFF \
    -DWITH_NTL=OFF -DWITH_TCM=OFF -DWITH_OPENMP=OFF \
    -DWITH_NOISE_DEBUG=OFF -DWITH_REDUCED_NOISE=OFF
"$cmake_executable" --build "$library_build_dir" --parallel "$jobs"
"$cmake_executable" --install "$library_build_dir"
"$cmake_executable" -S "$repo_dir/cpp" -B "$build_dir" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$install_prefix"
"$cmake_executable" --build "$build_dir" --parallel "$jobs"
printf 'Pinned OpenFHE source commit: %s\nHarness: %s/selective_he_openfhe\n' "$actual_commit" "$build_dir"
