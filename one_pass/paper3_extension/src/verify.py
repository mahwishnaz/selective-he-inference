"""Verify frozen objects and regenerate headline counts without loading any raw benchmark."""

from pathlib import Path
import argparse, csv, hashlib, json
import numpy as np

root = Path(__file__).resolve().parents[1]


def csvrows(path):
    with (root / path).open() as f:
        return list(csv.DictReader(f))


def sha(path):
    path = path.resolve()
    if not any(
        path.is_relative_to(base.resolve())
        for base in (root, root.parent / "paper3_pilot")
    ):
        raise ValueError("Manifest path outside the extracted study folders")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    global root
    parser = argparse.ArgumentParser(
        description=(
            "Check the manuscript counts and original timing traces in the internal "
            "Paper3_Evidence.zip archive. This is not a fresh benchmark test."
        )
    )
    parser.add_argument(
        "--evidence-root",
        type=Path,
        help="Extraction directory containing paper3_extension and paper3_pilot",
    )
    args = parser.parse_args()
    if args.evidence_root is not None:
        root = args.evidence_root.expanduser().resolve() / "paper3_extension"
    if (
        not (root / "har/freeze.json").is_file()
        or not (root / "landsat/results/freeze.json").is_file()
    ):
        parser.error(
            "The source package excludes historical fixtures. Extract the internal "
            "Paper3_Evidence.zip and pass --evidence-root /path/to/extraction. "
            "Use smoke.py for the data-free check."
        )
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    for k, v in json.loads((root / "har/freeze.json").read_text()).items():
        if k != "UCI-outer-zip":
            assert sha(root / "har" / k) == v, k
    for k, v in json.loads((root / "landsat/results/freeze.json").read_text())[
        "files"
    ].items():
        assert sha(root / "landsat" / k) == v, k
    assert (
        sha(root / "landsat/results/results.csv")
        == json.loads((root / "landsat/results/completion.json").read_text())[
            "results_sha256"
        ]
    )
    hs = [
        np.load(root / "har" / f"decisions{s}.npz", allow_pickle=False)
        for s in (7, 8, 9)
    ]
    assert all(np.array_equal(f["subjects"], hs[0]["subjects"]) for f in hs)
    assert len(np.unique(hs[0]["subjects"])) == 9
    for k, n in [
        ("learned1", 4518),
        ("learned10", 4844),
        ("direct", 5271),
        ("analytic10", 3961),
        ("accuracy", 7900),
    ]:
        assert sum(int(f[k].sum()) for f in hs) == n
    print("HAR: 4518 -> 4844 / 8841, direct 5271. Nine subjects, 2947 unique windows.")
    sat = csvrows("landsat/results/results.csv")
    assert not any(int(r["wrong"]) for r in sat)
    for name, n in [
        ("bank10", 3890),
        ("trained_direct", 4151),
        ("direct_equal", 4247),
        ("rank128", 5387),
        ("direct_all", 5387),
    ]:
        cells = [r for r in sat if r["method"] == name]
        assert len(cells) == 3
        assert sum(int(r["certified"]) for r in cells) == n
        if name == "direct_all":
            assert all(
                int(r["rank_gains"]) == int(r["rank_losses"]) == 0 for r in cells
            )
    print("Landsat: 4247 -> 5387 / 6000, 1140 added, 0 lost. Direct all identical.")
    rows = csvrows("oracle/results/final_unbounded.csv")
    controls = csvrows("equal/results/coverage.csv")
    for i, row in enumerate(rows):
        h = row["width"]
        assert int(row["unknown"]) == 0
        a = int(row["bank"])
        b = int(row["rescue"])
        c = int(row["blocked"])
        assert a + b + c == 6123 and a + b == [5501, 4710, 3966][i]
        d = {r["method"]: r for r in controls if r["width"] == h}
        assert int(d["rank"]["yes"]) == [5892, 5765, 5556][i]
        assert (
            int(d["same_direct"]["rank_only"])
            == int(d["same_direct"]["comparator_only"])
            == 0
        )
        if h == "64":
            assert int(d["prefix80"]["yes"]) == 4978
        print(
            "Dry Bean H" + h + ": bank",
            a,
            "ceiling",
            a + b,
            "basis",
            d["rank"]["yes"],
            "/ 6123.",
        )
    for r in csvrows("net/summary.csv"):
        assert all(int(r[k]) == 0 for k in ["wrong", "changes", "above"])
    digit = [r for r in csvrows("net/summary.csv") if r["tag"] == "equal"]
    assert len(digit) == 2 and sorted([int(a["accepted"]) for a in digit]) == [282, 742]
    assert len(set((r["up"], r["down"]) for r in digit)) == 1
    dry = csvrows("net/wide/audit.csv")
    assert len(dry) == 9
    assert all(
        not any(int(r[k]) for k in ["wrong", "changed", "above", "vs_rank"])
        for r in dry
    )
    assert len(set((r["up"], r["down"]) for r in dry)) == 1
    vals = {}
    for m in ("rank", "diag", "full"):
        cells = [r for r in dry if r["method"] == m]
        assert sum(int(r["yes"]) for r in cells) == 347
        vals[m] = np.mean([float(r["mean_s"]) for r in cells])
        print("Two-host", m, round(vals[m], 6), "s, 347 / 384.")
    assert round((1 - vals["rank"] / min(vals["diag"], vals["full"])) * 100, 1) == 53.4
    print(
        "All headline checks passed. This is consistency checking, not independent replication."
    )


if __name__ == "__main__":
    main()
