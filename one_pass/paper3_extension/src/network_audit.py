"""Read existing traces and saved plaintext validations only. No official test file access."""

import csv, os, sys
from pathlib import Path
import numpy as np

base = Path(__file__).resolve().parents[1]
net = base / "net"
pilot = base.parent / "paper3_pilot"
sys.path.insert(0, str(pilot / "src"))
from prepare import make, expected, gate
from gapclient import load_bank, decide

Q, R = 2**24, 2**16


def check_har(name, score):
    seed = int(name[3])
    tag = name.split("_")[1]
    meta = np.load(base / "har" / f"decisions{seed}.npz")
    model = np.load(base / "har" / f"model{seed}.npz")
    sel = meta["sample"]
    ref = meta["ref"][sel]

    def run(h):
        s = np.rint(h * Q).astype(np.int64).astype(object)
        if tag == "learned":
            p = model["learnedP"].astype(object)
            off = model["learnedO"].astype(object)
            v = (
                s @ p.reshape(-1, 12).T
                + off.ravel()
                - (Q // R + 1) * np.abs(p).sum(2).ravel()
            )
            val = v.reshape(len(h), 10, 6, 5).max(1).min(2)
        else:
            val = (s - Q // R - 1).reshape(len(h), 6, 5).min(2)
        assert np.all((val > 0).sum(1) <= 1)
        return np.where(val.max(1) > 0, val.argmax(1), -1)

    f = (base / "har" / (name + ".case")).read_text().splitlines()
    n = score.shape[1]
    ideal = np.loadtxt(f[-len(score) :])
    assert ideal.shape == score.shape
    tag0 = "learned10" if tag == "learned" else "direct"
    return ref, run(score), np.where(meta[tag0][sel], ref, -1), ideal


def save(name, rows):
    with (net / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def go(tags):
    setups = []
    full = []
    sampling = []
    agg = []
    lookup = {
        a[0]: a
        for seed in (() if set(tags) == {"har"} else (7, 8, 9))
        for ds in ("optdigits", "pendigits")
        for a in make(ds, seed)
        if a[0].split("_")[-1] in ("gap20", "precise", "fast")
    }
    for tag in tags:
        p = net / tag
        bycase = {}
        for trace in sorted(p.glob("log-*.csv")):
            with trace.open() as f:
                rows = csv.reader(f)
                start = next(rows)
                assert start[0] == "setup"
                setups.append(
                    dict(
                        tag=tag,
                        trace=trace.name,
                        gen_serial_s=start[4],
                        session_start_s=start[5],
                        key_bytes=int(start[6]) + int(start[7]),
                    )
                )
                for line in rows:
                    assert line[0] == "sample"
                    if int(line[5]) < 0:
                        continue
                    bycase.setdefault(line[1], []).append(line)
        assert len(bycase) == (6 if tag == "har" else 12)
        for name, rows in bycase.items():
            method = name.split("_")[-1]
            seed = int(name.split("_")[0][-1])
            ds = name.split("_")[0][:-1]
            v = np.loadtxt(p / (name + ".decoded"))
            assert v.shape[0] == 16 * len(rows) and np.isfinite(v).all()
            if ds == "har":
                ref, pred, old, ideal = check_har(name, v)
            else:
                _, X, w, b, z, ref, h, off = lookup[name]
                ideal = expected(z, h)

                def run(y):
                    if method == "gap20":
                        return decide(
                            y,
                            load_bank(
                                pilot / "results" / "bank" / f"{ds}-seed{seed}.npz"
                            ),
                        )[0]
                    lab, ok = gate(method, y, off)
                    return np.where(ok, lab, -1)

                pred, old = run(v), run(ideal)
            eta = 2 ** (-20 if method == "precise" else -16)
            err = np.abs(v - ideal)
            by = np.array([float(d[8]) for d in rows])
            assert [int(d[5]) for d in rows] == list(range(len(rows)))
            assert np.isclose(err.max(), max(float(d[11]) for d in rows), atol=1e-9)
            for r in rows:
                sampling.append(
                    dict(
                        tag=tag,
                        method=method,
                        case=name,
                        batch=int(r[5]),
                        seconds=float(r[8]),
                    )
                )
            full.append(
                dict(
                    tag=tag,
                    method=method,
                    dataset=ds,
                    seed=seed,
                    n=len(ref),
                    accepted=int((pred >= 0).sum()),
                    wrong=int(np.count_nonzero((pred >= 0) & (pred != ref))),
                    changes=int(np.count_nonzero(pred != old)),
                    max_err=err.max(),
                    above=int((err > eta).any(1).sum()),
                    batch_s=by.mean(),
                    up=int(rows[0][9]),
                    down=int(rows[0][10]),
                )
            )
        for method in sorted(set(j["method"] for j in full if j["tag"] == tag)):
            r = [j for j in full if j["tag"] == tag and j["method"] == method]
            times = [
                j["seconds"]
                for j in sampling
                if j["tag"] == tag and j["method"] == method
            ]
            a = dict(
                tag=tag,
                method=method,
                batches=len(times),
                **{
                    k: sum(j[k] for j in r)
                    for k in ["n", "accepted", "wrong", "changes", "above"]
                },
                max_error=max(j["max_err"] for j in r),
                up=r[0]["up"],
                down=r[0]["down"],
                mean=np.mean(times),
                p50=np.median(times),
                p95=np.percentile(times, 95),
            )
            assert all(j["up"] == a["up"] and j["down"] == a["down"] for j in r)
            print(
                tag,
                method,
                a["accepted"],
                a["n"],
                a["wrong"],
                a["above"],
                a["changes"],
                round(a["mean"], 5),
                round(a["p95"], 5),
                a["up"] + a["down"],
            )
            agg.append(a)
    for name, rows in [
        ("setup.csv", setups),
        ("audit.csv", full),
        ("summary.csv", agg),
        ("samples.csv", sampling),
    ]:
        save(name, rows)


if __name__ == "__main__":
    go(sys.argv[1:] or ["matched", "two", "tuned", "equal", "har"])
