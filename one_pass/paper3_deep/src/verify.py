"""Verify published aggregates or inspect an explicit, separately retained historical archive."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from environment import require_files

PUBLIC_ROOT = Path(__file__).resolve().parents[1]


def rows(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def counts(a, k):
    return sum(int(r[k]) for r in a)


def check_aggregates():
    folder = PUBLIC_ROOT / "aggregates"
    require_files(
        [folder / f"{x}.csv" for x in ("segment", "development", "direct", "two_host")],
        "Public count tables are missing. Restore paper3_deep/aggregates from the source archive.",
    )
    segment = rows(folder / "segment.csv")
    development = rows(folder / "development.csv")
    direct = rows(folder / "direct.csv")
    live = rows(folder / "two_host.csv")
    assert (len(segment), len(development), len(direct), len(live)) == (12, 36, 36, 4)
    for cells, cols in [
        (segment, ["depth", "seed"]),
        (development, ["ds", "depth", "seed"]),
        (direct, ["depth", "seed", "witnesses"]),
        (live, ["depth"]),
    ]:
        assert len({tuple(r[c] for c in cols) for r in cells}) == len(cells)
    for r in segment + development + live:
        assert 0 <= int(r["independent"]) <= int(r["shared"]) <= int(r["n"])
    assert counts(segment, "wrong") == counts(segment, "lost") == 0
    assert (
        counts(development, "independent") == 37098
        and counts(development, "shared") == 38133
    )
    for d, pre, post in [
        (2, 5764, 5828),
        (3, 5320, 5458),
        (4, 4916, 5050),
        (6, 4479, 4609),
    ]:
        cells = [r for r in segment if int(r["depth"]) == d]
        assert counts(cells, "n") == 6300
        assert (counts(cells, "independent"), counts(cells, "shared")) == (pre, post)
        print(
            f"Image Segmentation, {d} hidden layers: {pre} to {post} of 6300 decisions."
        )
    for d, expected in ((2, [4616, 4910]), (3, [1589, 2017])):
        assert [
            counts(
                [
                    r
                    for r in direct
                    if int(r["depth"]) == d and int(r["witnesses"]) == k
                ],
                "accepted",
            )
            for k in (512, 1024)
        ] == expected
    assert counts(direct, "wrong") == 0
    assert [
        counts(live, k)
        for k in ("n", "independent", "shared", "split", "wrong", "changed")
    ] == [1536, 1156, 1199, 1536, 0, 0]
    assert all(
        float(r[k]) <= 2**-16
        for r in live
        for k in ("max_error_split", "max_error_quadratic")
    )
    print(
        "Dry Bean two-host runs: 1156 to 1199 of 1536 decisions, 1536 for the suffix control."
    )
    print(
        "Aggregate consistency checks passed. No raw data, model, CKKS execution or historical freeze was checked."
    )


def check_archive(root, allow_build):
    def rows(name):
        with (root / name).open(newline="") as f:
            return list(csv.DictReader(f))

    require_files(
        [
            root / p
            for p in (
                "segment/manifest.sha256",
                "segment/results/summary.csv",
                "mix/summary.csv",
                "direct/results/summary.csv",
                "he/shared.csv",
                "he/split.csv",
            )
        ],
        "The optional --archive mode requires the separate historical paper3_deep evidence directory. Use no flags for public aggregates.",
    )
    if root.resolve() == PUBLIC_ROOT:
        raise SystemExit(
            "The public sources have been reformatted. Use an unmodified copy of the original evidence for --archive."
        )
    freeze = root / "segment/manifest.sha256"
    if (
        digest(freeze)
        != "ebbafa14c16934f36cfa7d6d2442acec10710972cb6e9fd84f186aac9693f732"
    ):
        raise SystemExit(
            "This is a different run or a different manifest. Use the historical evidence directory only."
        )
    for line in freeze.read_text().splitlines():
        key, p = line.split("  ")
        if p == "src/decoder.so" and not (root / p).exists():
            print(
                "Decoder binary omitted from source export. Rebuild as in README to compare its hash."
            )
            continue
        if p == "src/decoder.so" and allow_build and key != digest(root / p):
            print("WARNING: local decoder binary differs from frozen build.")
            continue
        assert key == digest(root / p), p
    a = rows("segment/results/summary.csv")
    m = rows("mix/summary.csv")
    assert len(a) == 12 and len(m) == 36

    def check(pred, ref):
        assert pred.shape == ref.shape and np.all((pred == -1) | (pred == ref))
        return int((pred >= 0).sum())

    def dominance(l, r):
        assert np.all((l < 0) | (l == r))

    for r in a + m:
        d, s = int(r["depth"]), int(r["seed"])
        if "ds" not in r:
            name = f"m{d}_{s}.npz"
            z = np.load(root / "segment/results" / name)
            b = np.load(root / "segment/frozen" / name)
            pr, pm, ref = z["independent"], z["shared"], z["ref"]
            assert check(z["single"], ref) == int(r["single"])
            dominance(z["single"], pr)
            assert (
                len(ref) == 2100
                and int(r["rank"]) == len(b["B"]) == 32
                and int(r["anchors"]) == 85
            )
            assert int(r["lost"]) == int(r["wrong"]) == 0
        else:
            ds = r["ds"]
            name = f"{ds}{d}_{s}"
            b = np.load(root / "results" / (name + ".npz"))
            pr, ref = b["pred"], b["ref"]
            z = np.load(root / "mix" / (name + ".npz"))
            pm = z["pred"]
            t = rows(f"results/{name}.csv")
            assert [int(j["anchors"]) for j in t] == [1, 5, 21, 85]
            assert (
                int(t[-1]["accepted"]) == int(r["independent"])
                and int(r["extra_bytes"]) == z["S"].nbytes
            )
            assert 0 < len(b["B"]) <= 32 and int(t[-1]["payload"]) == sum(
                b[k].nbytes for k in ("T", "P", "guard")
            )
        assert len(ref) == int(r["n"])
        assert check(pr, ref) == int(r["independent"]) and check(pm, ref) == int(
            r["shared"]
        )
        dominance(pr, pm)
        n = int(b["nodes"])
        p = int(b["pairs"])
        A = int(b["anchors"])
        T = b["T"].reshape(A, n + p, n)
        assert (T >= 0).all()
        for k in range(0, n, 16):
            assert not T[:, k : k + 16, k:].any()
        w = (
            b["w" + str(d)]
            if "ds" not in r
            else np.load(root / "models" / (name + ".npz"))["w" + str(d)]
        )
        i, j = np.where(~np.eye(len(w), dtype=bool))
        assert np.all(T[:, n:, -16:] == np.maximum(w[j] - w[i], 0) * (1 << 24))
    for d in (2, 3, 4, 6):
        t = [r for r in a if int(r["depth"]) == d]
        print(
            "Segment",
            d,
            "layers",
            counts(t, "independent"),
            "->",
            counts(t, "shared"),
            "/",
            counts(t, "n"),
        )
    assert counts(a, "shared") == 20945 and counts(a, "independent") == 20479
    assert counts(m, "shared") == 38133 and counts(m, "independent") == 37098
    assert len(list((root / "direct/models").glob("*.npz"))) == 6
    for p in (root / "direct/models").glob("*.npz"):
        x = np.load(p)
        y = np.load(root / "models" / p.name.replace("model", "bean"))
        assert set(x.keys()) == set(y.keys()) and all(
            np.array_equal(x[k], y[k]) for k in x
        )
    t = rows("direct/results/summary.csv")
    for d, expected in ((2, [4616, 4910]), (3, [1589, 2017])):
        assert [
            counts(
                [r for r in t if int(r["depth"]) == d and int(r["witnesses"]) == k],
                "accepted",
            )
            for k in (512, 1024)
        ] == expected
    assert counts(t, "wrong") == 0
    for kind in ["live", "split"]:
        log = rows("he/" + ("shared" if kind == "live" else kind) + ".csv")
        assert len(log) == 96 and counts(log, "wrong") == 0 and counts(log, "n") == 1536
        tag = "bean" if kind == "live" else "z1d"
        for s in (7, 8, 9):
            with (root / "he" / kind / f"log-{tag}2_{s}.csv").open() as f:
                records = {
                    (v[1], int(v[5])): v
                    for v in csv.reader(f)
                    if v[0] == "sample" and int(v[5]) >= 0
                }
            assert len(records) == 32
            for row in [r for r in log if int(r["seed"]) == s]:
                v = records[(tag + row["depth"] + "_" + str(s), int(row["batch"]))]
                assert int(v[9]) + int(v[10]) == int(row["wire"])
                assert (
                    float(v[8]) == float(row["time_s"])
                    and float(v[11])
                    == float(row["error" if kind == "live" else "err"])
                    <= 2**-16
                )
        if kind == "live":
            assert counts(log, "accepted") == 1156 and counts(log, "shared") == 1199
            assert (
                counts(log, "shared_wrong")
                == counts(log, "shared_changed")
                == counts(log, "changed")
                == 0
            )
        else:
            assert counts(log, "accepted") == 1536
        print(
            kind,
            counts(log, "accepted"),
            np.mean([float(r["time_s"]) for r in log]),
            "s through decryption",
        )
    print(
        "Checks passed. All counts use model-input evaluations, not independent trials."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        help="Original historical paper3_deep evidence directory",
    )
    parser.add_argument(
        "--allow-different-build",
        action="store_true",
        help="Skip only the archived decoder binary match when using an alternate toolchain",
    )
    args = parser.parse_args()
    if args.allow_different_build and not args.archive:
        parser.error("--allow-different-build requires --archive")
    if args.archive:
        try:
            check_archive(args.archive, args.allow_different_build)
        except FileNotFoundError as exc:
            raise SystemExit(
                f"Historical evidence is incomplete. Missing {exc.filename}"
            ) from exc
    else:
        check_aggregates()
