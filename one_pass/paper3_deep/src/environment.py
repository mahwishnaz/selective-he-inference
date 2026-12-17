"""Validation helpers shared by the source distribution."""

import os
from pathlib import Path

if not __debug__:
    raise SystemExit("Run without -O. The numerical audits use Python assertions.")


def required_path(name):
    value = os.environ.get(name)
    if not value or not Path(value).expanduser().is_file():
        raise SystemExit(
            f"Set {name} to a local archive as described in paper3_deep/README.txt."
        )
    return Path(value).expanduser().resolve()


def require_files(paths, hint):
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise SystemExit(
            f"{hint}\nFirst missing file: {missing[0]} ({len(missing)} missing in total)."
        )


def require_decoder():
    require_files(
        [Path(__file__).with_name("decoder.so")],
        "Build the C++ client as described in paper3_deep/README.txt.",
    )


def require_live_inputs(base, split=False, shared=False, acquire=False):
    """Check local prerequisites before a long transport or replay run."""
    tag = "split" if split else "live"
    prefix = "z1d" if split else "bean"
    generated = []
    archived = []
    for seed in (7, 8, 9):
        folder = base / "he" / tag
        archived.append(folder / f"log-{prefix}2_{seed}.csv")
        for depth in (2, 3, 4, 6):
            name = f"bean{depth}_{seed}.npz"
            generated.append(base / "models" / name)
            if not split:
                generated.append(base / "results" / name)
            if shared:
                generated.append(base / "mix" / name)
            archived.append(folder / f"{prefix}{depth}_{seed}.decoded")
    if shared:
        archived.append(base / "he" / "observed.csv")
    if not acquire:
        script = "split.py" if split else "run_net.py"
        require_files(
            archived,
            f"Replay needs local CKKS records. To acquire new records, configure both hosts and run python3 src/{script} --run.",
        )
    require_files(
        generated,
        "Generate the Dry Bean models and client banks first. See paper3_deep/README.txt.",
    )
    if not split:
        require_decoder()
