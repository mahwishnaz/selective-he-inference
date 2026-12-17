"""Offline checker and exact integer client for bsgs.cpp. No raw UCI data needed."""

from pathlib import Path
import csv
import struct
import time
import statistics
import numpy as np

Q = 1 << 24


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        wr = csv.DictWriter(stream, fieldnames=rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)


WQ = 1 << 16


def iq(x, q):
    assert np.array_equal(np.rint(x * q), x * q)
    return np.rint(x * q).astype(np.int64).astype(object)


def unpack(data):
    magic, r, n, bits, h, den = struct.unpack_from("<4sHHHHI", data, 0)
    if (magic, r, n, h, den) != (b"RDB1", 80, 398, 64, 65536) or not (16 <= bits <= 30):
        raise ValueError("Unsupported decoder")
    if len(data) != 16 + r + n * (4 * r + 9):
        raise ValueError("Bad decoder length")
    ids = np.frombuffer(data, dtype="u1", count=n + r, offset=16)
    if np.any(ids >= 49) or np.any(ids // 7 == ids % 7):
        raise ValueError("Bad class mapping")
    P = (
        np.frombuffer(data, dtype="<i4", count=n * r, offset=16 + r + n)
        .reshape(n, r)
        .astype(object)
    )
    penalty = np.frombuffer(
        data, dtype="<i8", count=n, offset=16 + n + r + n * r * 4
    ).astype(object)
    return r, n, 1 << bits, ids, P, penalty


def gate(decoded, decoder, ranked=True):
    r, n, S, ids, P, penalty = decoder
    if decoded.shape[1] != (r if ranked else n + r):
        raise ValueError("Mismatch")
    if not np.isfinite(decoded).all() or np.abs(decoded).max() >= 2**36:
        raise ValueError("Invalid score")
    # Charge one extra Q24 unit for rounding each decoded component.
    fixed = np.rint(decoded * Q).astype(np.int64).astype(object)
    cert = fixed > Q // 65536 + 1
    if ranked:
        rival = fixed @ P.T * WQ > penalty * S
        cert = np.column_stack((cert, rival))
    # A witness can only certify its assigned ordered pair.
    hits = np.zeros((len(decoded), 49), dtype=bool)
    np.logical_or.at(hits.T, ids, cert.T)
    accepted = hits.reshape(len(decoded), 7, 7).sum(2) == 6
    if np.any(accepted.sum(1) > 1):
        raise ArithmeticError("Multiple candidates")
    return np.where(accepted.any(1), accepted.argmax(1), -1)


def check(folder):
    rows = []
    for b in (16,):
        for kind in ("rank", "full"):
            trace = folder / f"{kind}_b{b}.csv"
            if not trace.exists():
                continue
            with trace.open() as f:
                timing = list(csv.DictReader(f))
            for seed in [7, 8, 9]:
                name = f"dry{seed}_{kind}_b{b}"
                batch = [
                    a for a in timing if a["case"] == name and int(a["batch"]) >= 0
                ]
                assert [int(a["batch"]) for a in batch] == list(range(32 // b))
                score = np.loadtxt(folder / f"{name}.decoded")
                meta = np.load(folder / f"dry{seed}.npz", allow_pickle=False)
                header = (folder / f"dry{seed}.bin").read_bytes()
                decoder = unpack(header)
                ref = meta["reference"]
                assert len(ref) == len(score) == 32
                # Compute measured deviations exactly against dyadic profile, including coefficient rounding.
                coef = meta["coeff"][: score.shape[1]]
                Z = iq(meta["raw"], Q)
                coef_q = iq(coef, Q)
                exact = (
                    (Z @ coef_q[:, 1:65].T) * Q
                    + (Z * Z) @ coef_q[:, 65:].T
                    + coef_q[:, 0] * Q**2
                )
                yt = np.array(exact / (Q**3), float)
                assert np.array_equal(yt, meta["truth"][:, : score.shape[1]])

                # Exact decoded binary64 vs Q72 reference after promotion to denominator >=2^72.
                def error(actual, target):
                    a, b = actual.as_integer_ratio()
                    return abs(a * Q**3 - b * target) / (b * Q**3)

                residual = np.fromiter(
                    (error(a, int(t)) for a, t in zip(score.ravel(), exact.ravel())),
                    float,
                ).reshape(score.shape)
                pred = gate(score, decoder, kind == "rank")
                ideal = gate(yt, decoder, kind == "rank")
                trials = []
                for trial in range(4):
                    st = time.perf_counter()
                    for i in range(0, 32, b):
                        gate(score[i : i + b], decoder, kind == "rank")
                    trials.append((time.perf_counter() - st) * b / 32)
                warm = np.array([float(a["total_s"]) for a in batch])
                item = dict(
                    seed=seed,
                    method=kind,
                    batch_size=b,
                    n=32,
                    accepted=int(np.sum(pred >= 0)),
                    wrong=int(np.sum((pred >= 0) & (pred != ref))),
                    ideal_accepted=int(np.sum(ideal >= 0)),
                    decision_changes=int(np.sum(pred != ideal)),
                    outputs=score.shape[1],
                    ciphertexts=int(batch[0]["blocks"]),
                    max_error=float(residual.max()),
                    rows_above_eta=int((residual > 1 / 65536).any(1).sum()),
                    mean_batch_s=warm.mean(),
                    sd_batch_s=warm.std(ddof=1),
                    measured_cpu_gate_ms_per_batch=statistics.median(trials) * 1000,
                    up_bytes=batch[0]["up_bytes"],
                    down_bytes=batch[0]["down_bytes"],
                    public_bytes=len(header) if kind == "rank" else 478,
                )
                rows.append(item)
                print(
                    name,
                    item["accepted"],
                    item["wrong"],
                    item["decision_changes"],
                    item["rows_above_eta"],
                    round(item["max_error"], 9),
                    round(item["mean_batch_s"], 4),
                    flush=True,
                )
    if rows:
        write_csv(folder / "audit.csv", rows)


if __name__ == "__main__":
    check(Path("."))
