"""Run in a directory containing interleave and the Dry Bean b4 cases from prepare_he.py."""

import os, subprocess
from pathlib import Path


def main():
    for b in (4, 16, 2, 8):
        for kind in ("rank", "full") if b in (4, 8) else ("full", "rank"):
            files = []
            for seed in (7, 8, 9):
                orig = Path(f"dry{seed}_{kind}_b4.case")
                p = Path(f"dry{seed}_{kind}_b{b}.case")
                if b != 4:
                    header, body = orig.read_text().split("\n", 1)
                    _, d, n, degree, _ = header.split()
                    p.write_text(f"{p.stem} {d} {n} {degree} {32 // b}\n" + body)
                files.append(str(p))
            print(b, kind, flush=True)
            with open(f"{kind}_b{b}.csv", "w") as f:
                subprocess.run(
                    [
                        "taskset",
                        "-c",
                        os.environ.get("CPU_ID", "6"),
                        "./interleave",
                        "4",
                        "48",
                        str(b),
                    ]
                    + files,
                    check=True,
                    env=dict(os.environ, OMP_NUM_THREADS="1"),
                    stdout=f,
                )


if __name__ == "__main__":
    main()
