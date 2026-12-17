"""Check the source handoff and paper totals without opening any benchmark split."""

from pathlib import Path
import argparse
import csv
import hashlib
import os
import shutil
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def require(ok, message):
    if not ok:
        raise SystemExit("Check failed: " + message)


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def total(records, col):
    return sum(int(r[col]) for r in records)


def integrity():
    path = ROOT / "MANIFEST.sha256"
    seen = set()
    for line in path.read_text().splitlines():
        digest, name = line.split("  ", 1)
        p = ROOT / name
        require(
            p.resolve().is_relative_to(ROOT) and not p.is_symlink() and p.is_file(),
            name,
        )
        require(
            name not in seen and hashlib.sha256(p.read_bytes()).hexdigest() == digest,
            name,
        )
        seen.add(name)
    require("README.md" in seen and "tools/check.py" in seen, "incomplete manifest")
    print(
        "Verified",
        len(seen),
        "distributed files. Local additions are outside this manifest.",
    )


def results():
    pilot = "reported/paper3_pilot/results/"
    ext = "reported/paper3_extension/"
    digits = rows(pilot + "he/reduced/audit.csv")
    cells = lambda kind: [r for r in digits if r["method"] == kind]
    for kind, count in (("gap20", 646), ("bank", 742)):
        subset = cells(kind)
        require(
            len({(r["dataset"], r["seed"]) for r in subset}) == len(subset) == 6, kind
        )
        require(total(subset, "n") == 768 and total(subset, "accepted") == count, kind)
        require(total(subset, "wrong") == total(subset, "rows_over_eta") == 0, kind)
    val = rows(pilot + "validation.csv")
    require(
        total(val, "he_bank") == 742 and total(val, "he_n") == 768, "validation counts"
    )
    print("Digit validation, same responses: 646 to 742 of 768.")
    widths = rows(ext + "oracle/results/final_unbounded.csv")
    control = rows(ext + "equal/results/coverage.csv")
    for r in widths:
        width = r["width"]
        n = int(r["n"])
        accepted, blocked, recovered, unknown = [
            int(r[k]) for k in ("bank", "blocked", "rescue", "unknown")
        ]
        require(
            n == accepted + blocked + recovered and unknown == 0,
            "obstruction partition",
        )
        (basis,) = [v for v in control if v["width"] == width and v["method"] == "rank"]
        require(int(basis["n"]) == n and int(basis["wrong"]) == 0, "basis labels")
        if width == "64":
            require(
                (accepted, blocked, recovered, int(basis["yes"]))
                == (3854, 2157, 112, 5556),
                "width 64",
            )
            print(
                f"Dry Bean width 64: {accepted}/{n}, fixed-map ceiling {n - blocked}/{n}, basis {basis['yes']}/{n}."
            )
    har = {r["measure"]: int(r["count"]) for r in rows(ext + "har/summary.csv")}
    require(
        [har[k] for k in ("learned1", "learned10", "direct")] == [4518, 4844, 5271],
        "HAR",
    )
    print(
        "Activity recognition: 4,844/8,841 for the learned bank, 5,271/8,841 for direct bounds."
    )
    land = rows(ext + "landsat/results/results.csv")
    for method, count in (
        ("direct_equal", 4247),
        ("rank128", 5387),
        ("direct_all", 5387),
    ):
        cells_ = [r for r in land if r["method"] == method]
        require(
            len(cells_) == 3
            and total(cells_, "n") == 6000
            and total(cells_, "certified") == count
            and total(cells_, "wrong") == 0,
            method,
        )
        if method != "direct_all":
            require(
                all(int(r["outputs"]) == 32 for r in cells_), method + " output count"
            )
    print("Landsat at 32 outputs: 4,247 to 5,387 of 6,000 (70.78% to 89.78%).")
    wide = rows(ext + "net/wide/audit.csv")
    require(len({(r["up"], r["down"]) for r in wide}) == 1, "matched wire sizes")
    means = {}
    for method in ("rank", "diag", "full"):
        entries = [r for r in wide if r["method"] == method]
        require(
            len(entries) == 3
            and total(entries, "yes") == 347
            and total(entries, "n") == 384,
            method,
        )
        require(
            all(
                total(entries, k) == 0 for k in ("wrong", "changed", "above", "vs_rank")
            ),
            method,
        )
        means[method] = statistics.mean(float(r["mean_s"]) for r in entries)
    saving = 100 * (1 - means["rank"] / min(means["diag"], means["full"]))
    require(round(saving, 1) == 53.4, "matched direct layout comparison")
    print(
        f"Single hidden layer, Dry Bean: {means['diag']:.3f} s to {means['rank']:.3f} s per warm batch ({saving:.1f}% less)."
    )
    deep = "paper3_deep/aggregates/"
    segment = rows(deep + "segment.csv")
    dev = rows(deep + "development.csv")
    require(len(segment) == 12 and len(dev) == 36, "model count")
    require(
        all(
            int(r["independent"]) <= int(r["shared"]) <= int(r["n"])
            for r in segment + dev
        ),
        "shared coverage",
    )
    require(
        total(segment, "wrong") == total(segment, "lost") == 0,
        "Segment disagreement or loss",
    )
    for d, before, after in (
        (2, 5764, 5828),
        (3, 5320, 5458),
        (4, 4916, 5050),
        (6, 4479, 4609),
    ):
        group = [r for r in segment if int(r["depth"]) == d]
        require(
            {r["seed"] for r in group} == {"7", "8", "9"}
            and all(r["rank"] == "32" for r in group),
            "Segment seeds/rank",
        )
        require(
            [total(group, k) for k in ("n", "independent", "shared")]
            == [6300, before, after],
            "Segment coverage",
        )
        print(
            f"Image Segmentation, {d} layers: {before} to {after} of 6,300 ({100 * after / 6300:.2f}%)."
        )
    live = rows(deep + "two_host.csv")
    require(
        [
            total(live, k)
            for k in ("n", "independent", "shared", "split", "wrong", "changed")
        ]
        == [1536, 1156, 1199, 1536, 0, 0],
        "deep two-host comparison",
    )
    require(
        all(
            float(r["max_error_quadratic"]) <= 2**-16
            and float(r["max_error_split"]) <= 2**-16
            for r in live
        ),
        "measured error",
    )
    print("Multilayer Dry Bean: 1,156 to 1,199 of 1,536. Full suffix: 1,536.")
    print(
        "These checks use stored aggregates. They do not rerun an official evaluation."
    )


def execute(script, env):
    subprocess.run(
        [sys.executable, "-B", str(script)], env=env, cwd=script.parent, check=True
    )


def synthetic():
    # Rebuild in a temporary copy. Never load an existing local decoder binary.
    env = os.environ | {
        k: "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    }
    execute(ROOT / "paper3_extension/smoke.py", env)
    execute(ROOT / "paper3_deep/src/verify.py", env)
    with tempfile.TemporaryDirectory(prefix="one_pass_") as tmp:
        src = Path(tmp) / "paper3_deep" / "src"
        src.mkdir(parents=True)
        for p in (ROOT / "paper3_deep/src").glob("*"):
            if p.suffix in {".py", ".cpp"}:
                shutil.copyfile(p, src / p.name)
        subprocess.run(
            [
                os.environ.get("CXX", "g++"),
                "-O3",
                "-std=c++20",
                "-shared",
                "-fPIC",
                "decoder.cpp",
                "mix.cpp",
                "-o",
                "decoder.so",
            ],
            cwd=src,
            check=True,
        )
        execute(src / "smoke.py", env)


def plots(out):
    if out.exists():
        raise SystemExit("Choose a new output directory to preserve any prior figures.")
    with tempfile.TemporaryDirectory(prefix="one_pass_fig_") as tmp:
        scratch = Path(tmp)
        shutil.copytree(ROOT / "reported", scratch, dirs_exist_ok=True)
        env = os.environ | {"MPLBACKEND": "Agg", "MPLCONFIGDIR": str(scratch / "mpl")}
        for name in ("paper3_extension/src/plot.py", "paper3_deep/figures/plots.py"):
            dest = scratch / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, dest)
            execute(dest, env)
        out.mkdir(parents=True)
        for name, dest in (
            ("paper3_extension/evidence.pdf", "fig_rank.pdf"),
            ("paper3_deep/figures/budget.pdf", "fig_witness_budget.pdf"),
            ("paper3_deep/figures/frontier.pdf", "fig_witness_frontier.pdf"),
        ):
            shutil.copyfile(scratch / name, out / dest)
        print("Rendered three plots in", out)


def main():
    if not __debug__:
        raise SystemExit("Run Python with assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run synthetic checks with NumPy, SciPy and a C++20 compiler",
    )
    parser.add_argument(
        "--plots",
        type=Path,
        help="Render three plots in a new directory with pandas and Matplotlib",
    )
    parser.add_argument(
        "--allow-edits",
        action="store_true",
        help="Skip the supplied file digests after intentional local edits",
    )
    args = parser.parse_args()
    if not args.allow_edits:
        integrity()
    results()
    sys.stdout.flush()
    if args.synthetic:
        synthetic()
    if args.plots:
        plots(args.plots)


if __name__ == "__main__":
    main()
