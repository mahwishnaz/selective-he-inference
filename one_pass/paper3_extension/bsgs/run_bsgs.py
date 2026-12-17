"""Run adjacent BSGS binary and case files, one core. Use CPU_ID= for a different CPU."""

from pathlib import Path
import subprocess
import os

folder = Path(__file__).resolve().parent


def main():
    for b in (16,):
        for label in ("rank", "full"):
            files = sorted(folder.glob(f"dry*_{label}_b{b}.case"))
            assert len(files) == 3
            with (folder / f"{label}_b{b}.csv").open("w") as csv:
                subprocess.run(
                    [
                        "taskset",
                        "-c",
                        os.environ.get("CPU_ID", "8"),
                        "./bsgs",
                        "4",
                        "48",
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
