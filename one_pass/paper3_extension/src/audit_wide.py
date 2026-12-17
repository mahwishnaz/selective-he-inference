"""Cross-check the live signed-128-bit gate against the independent Python client."""

from pathlib import Path
import csv, sys
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "rank"))
from audit_he import unpack, gate, iq, Q

p = root / "net" / "wide"
metrics = []
paired = {}
for seed in (7, 8, 9):
    (file,) = p.glob(f"log-dry{seed}_*.csv")
    with file.open() as f:
        reader = csv.reader(f)
        setup = next(reader)
        trace = list(reader)
    obj = np.load(root / "wide" / f"dry{seed}.npz")
    ref = obj["reference"]
    decoder = unpack((root / "wide" / f"dry{seed}.bin").read_bytes())
    assert len(ref) == 128
    for kind in ("rank", "full", "diag"):
        name = f"dry{seed}_{kind}"
        runs = [v for v in trace if v[1] == name and int(v[5]) >= 0]
        assert [int(v[5]) for v in runs] == list(range(8))
        y = np.loadtxt(p / (name + ".decoded"))
        labels = np.loadtxt(p / (name + ".labels"), dtype=int)
        co = iq(obj["coeff"][: y.shape[1]], Q)
        z = iq(obj["raw"], Q)
        exact = (z @ co[:, 1:65].T) * Q + (z * z) @ co[:, 65:].T + co[:, 0] * Q**2
        assert np.array_equal(
            np.array(exact / (Q**3), float), obj["truth"][:, : y.shape[1]]
        )

        def diff(a, t):
            n, d = a.as_integer_ratio()
            return abs(n * Q**3 - d * int(t)) / (d * Q**3)

        err = np.array([diff(a, t) for a, t in zip(y.flat, exact.flat)]).reshape(
            y.shape
        )
        ideal = gate(obj["truth"][:, : y.shape[1]], decoder, kind == "rank")
        now = gate(y, decoder, kind == "rank")
        assert np.array_equal(now, labels)
        if seed not in paired:
            paired[seed] = now
        metrics.append(
            dict(
                seed=seed,
                method=kind,
                n=len(y),
                yes=int((now >= 0).sum()),
                wrong=int(np.count_nonzero((now >= 0) & (now != ref))),
                changed=int((now != ideal).sum()),
                vs_rank=int((now != paired[seed]).sum()),
                above=int((err > 2**-16).any(1).sum()),
                max_error=err.max(),
                up=int(runs[0][9]),
                down=int(runs[0][10]),
                keys=int(setup[6]) + int(setup[7]),
                session_s=float(setup[5]),
                mean_s=np.mean([float(v[8]) for v in runs]),
            )
        )
with (p / "audit.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=metrics[0])
    w.writeheader()
    w.writerows(metrics)
for kind in ("rank", "full", "diag"):
    times = []
    for file in p.glob("log-*.csv"):
        times.extend(
            [
                float(v[8])
                for v in csv.reader(file.open())
                if v[0] == "sample" and int(v[5]) >= 0 and v[1].endswith("_" + kind)
            ]
        )
    assert len(times) == 24
    group = [v for v in metrics if v["method"] == kind]
    print(
        kind,
        len(times),
        np.mean(times),
        np.percentile(times, [50, 95]),
        max(v["max_error"] for v in group),
        {
            k: sum(v[k] for v in group)
            for k in ["n", "yes", "wrong", "above", "changed", "vs_rank"]
        },
    )
