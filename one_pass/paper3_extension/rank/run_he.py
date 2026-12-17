"""Run the rank/he binary and case files on one CPU. Override the core via CPU_ID."""

from pathlib import Path
import subprocess
import os

folder = Path(__file__).resolve().parent / "he"


def main():
    for b in (2, 4):
        for label in ("rank", "full"):
            files = sorted(folder.glob(f"dry*_{label}_b{b}.case"))
            assert len(files) == 3
            with (folder / f"{label}_b{b}.csv").open("w") as csv:
                subprocess.run(
                    [
                        "taskset",
                        "-c",
                        os.environ.get("CPU_ID", "8"),
                        "./rank",
                        "4",
                        "48",
                        str(b),
                        *[str(x) for x in files],
                    ],
                    cwd=folder,
                    env=dict(os.environ, OMP_NUM_THREADS="1"),
                    stdout=csv,
                    check=True,
                )
            print(b, label, "complete", flush=True)


if __name__ == "__main__":
    main()
