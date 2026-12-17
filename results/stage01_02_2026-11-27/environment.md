# Environment record — Stage 1/2 runs

Recorded 2026-11-27 (KST) at the start of the Stage 1/2 work. All Stage 1 and Stage 2
runs in `SelectiveHE/runs/guide/` were made on this machine; no timings from other
hosts are mixed in.

| Item | Value |
|---|---|
| Hostname | `<HOST>` (<HOST>) |
| OS | Ubuntu 20.04.6 LTS, kernel 5.15.0-139-generic, x86-64, glibc 2.31 |
| CPU | AMD Ryzen 9 7900 12-Core Processor, 1 socket, 12 cores / 24 threads |
| `nproc` | 24 |
| RAM | 125 GiB (131,082,008 kB MemTotal) |
| GPU | 2 × NVIDIA GeForce RTX 4070 SUPER (12 GiB) — present, **not used** by this project |
| Python | 3.12.14 (conda env `selectivehe`) |
| NumPy | 2.3.5 |
| matplotlib | 3.10.8 (plots only) |
| Compiler / CMake | g++ 11.5.0, CMake 3.16.3 (system) |
| OpenFHE | v1.5.1, commit `1306d14f8c26bb6150d3e6ad54f28dfe1007689e`, Release, shared, OpenMP OFF, `HEStd_128_classic` (built by `scripts/build_openfhe.sh --jobs 8`, log `SelectiveHE/runs/guide/logs/build_openfhe.log`) |
| Harness binary | `SelectiveHE/build/selective_he_openfhe`, sha256 `073d083cec892342956b7db0924457fd96319f1f86935ed139996fc763455aee` |
| Load at start | load average 0.11 (16 logged-in sessions; other users' tmux sessions untouched) |

## Code version

The workspace is not a git repository. The code version is therefore identified as
**SelectiveHE bundle 0.1.0 (2026-10-27), manifest-clean**: `python scripts/verify_manifest.py`
checked 332 delivered files with zero failures (`MANIFEST.json` sha256
`70e93614971c2d130ac98dc4887948ce2365f2aba109ddef5f2907edc0627be4`). No starter file
was modified for Stage 1/2. New analysis code lives outside the bundle in `work/analysis/`.

Regression suite at start: `python -m unittest discover -s tests -q` → 121 tests, OK, 1 skipped (OpenFHE integration, binary not yet configured).
