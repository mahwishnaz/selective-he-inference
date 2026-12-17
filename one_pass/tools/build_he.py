"""Build the Linux OpenFHE 1.4.2 research binaries without running experiments."""

import argparse
import concurrent.futures
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
TARGETS = {
    "diagonal": "paper3_pilot/src/diagonal.cpp",
    "packed": "paper3_pilot/src/packed.cpp",
    "reduced": "paper3_pilot/src/reduced.cpp",
    "rank": "paper3_extension/rank/rank.cpp",
    "bsgs": "paper3_extension/bsgs/bsgs.cpp",
    "interleave": "paper3_extension/src/interleave.cpp",
    "wide": "paper3_extension/src/wide.cpp",
    "equal": "paper3_extension/src/equal.cpp",
    "net": "paper3_extension/src/network.cpp",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, default=Path("/usr/local"))
    parser.add_argument("--libdir", type=Path, help="Override PREFIX/lib")
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "bin")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--target", action="append", choices=list(TARGETS))
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("Use a positive number of jobs.")
    include = args.prefix / "include" / "openfhe"
    if not (include / "pke/openfhe.h").exists():
        parser.error("Install OpenFHE or point --prefix to its installation directory.")
    libdir = args.libdir or args.prefix / "lib"
    args.out.mkdir(parents=True, exist_ok=True)
    if (ROOT / TARGETS["net"]).read_bytes() != (
        ROOT / "paper3_deep/src/network.cpp"
    ).read_bytes():
        parser.error(
            "The two copies of the network kernel differ. Review them before sharing a binary."
        )

    def build(name):
        print("Building", name, flush=True)
        subprocess.run(
            [
                os.environ.get("CXX", "g++"),
                "-std=c++17",
                "-O3",
                "-fopenmp",
                "-DMATHBACKEND=4",
                *["-I" + str(include / sub) for sub in ("", "core", "pke", "binfhe")],
                str(ROOT / TARGETS[name]),
                "-o",
                str(args.out / name),
                "-L" + str(libdir),
                "-lOPENFHEpke",
                "-lOPENFHEcore",
                "-lOPENFHEbinfhe",
            ],
            check=True,
        )

    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(build, dict.fromkeys(args.target or TARGETS)))
    print("Built in", args.out)


if __name__ == "__main__":
    main()
