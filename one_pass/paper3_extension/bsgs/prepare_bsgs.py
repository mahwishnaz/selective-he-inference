"""Use exactly the same 32 width-64 rows and witness tables as the b=2 check."""

import argparse
from pathlib import Path
import shutil

parser = argparse.ArgumentParser()
parser.add_argument("--source", type=Path, required=True)
args = parser.parse_args()
for seed in [7, 8, 9]:
    for ext in (".bin", ".npz"):
        f = args.source / f"dry{seed}{ext}"
        shutil.copyfile(f, f.name)
    for method in ("rank", "full"):
        old = f"dry{seed}_{method}_b2"
        new = f"dry{seed}_{method}_b16"
        hd, data = (args.source / (old + ".case")).read_text().split("\n", 1)
        parts = hd.split()
        assert parts[0] == old and parts[-1] == "16"
        parts[0] = new
        parts[-1] = "2"
        Path(new + ".case").write_text(" ".join(parts) + "\n" + data)
