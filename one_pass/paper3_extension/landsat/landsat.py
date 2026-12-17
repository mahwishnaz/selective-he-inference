"""Use 'train' once, then 'evaluate' once. The archive stays external to the results."""

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile
import argparse
import csv
import hashlib
import io
import json
import platform
import numpy as np
import scipy
from methods import (
    CLASSES,
    K,
    Q,
    R,
    II,
    JJ,
    reference,
    fit,
    compile_head,
    kmeans2,
    one_pair,
    compile_witness,
    train_one,
    compile90,
    sparse_model,
    compile_basis,
    iq,
)

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results"
SEEDS = (7, 8, 9)
CAP = 128 * 1024
GUARD = Q // 65536 + 1
SHA = "7c54e0e11c872a1b0b647da370d596dcb06746159cce4121d92ccd70b7d7ce3c"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def read_member(path, member, rows):
    with ZipFile(path) as archive:
        raw = archive.read(member)
    table = np.loadtxt(io.BytesIO(raw), dtype=np.int64)
    assert table.shape == (rows, 37)
    labels = np.searchsorted(CLASSES, table[:, -1])
    assert np.array_equal(np.array(CLASSES)[labels], table[:, -1])
    return table[:, :36], labels, hashlib.sha256(raw).hexdigest()


def pre(x, mu, sd):
    return np.rint(np.clip((x - mu) / sd, -4, 4) * 256) / 256


def train(seed, x, y, mu, sd):
    w, b, W, v = reference(x, y, 16, seed)
    z = x @ w.T + b
    labels = (np.maximum(z, 0) @ W.T + v).argmax(1)
    assert np.min(np.bincount(labels, minlength=K)) >= 8
    endpoint = list(fit(W, v, z, labels))[-1]
    A, C, B, E, _ = compile_head(W, v, endpoint)
    F = np.vstack([A, -C]) / Q
    G = np.vstack([B, E]) / Q
    scores = z @ F.T - z**2 @ G.T
    clusters = [
        kmeans2(z[labels == cand], 8, iter=25, minit="++", seed=42)[1]
        for cand in range(K)
    ]
    bank = []
    for layer in range(10):
        rows = []
        for i, j in zip(II, JJ):
            group = (
                None
                if layer == 0
                else False
                if layer == 1
                else clusters[i] == layer - 2
            )
            rows.append(one_pair(i, j, group, z, labels, scores, F, G, W, v))
        bank.append(compile_witness(np.vstack(rows), F, G, W, v, II, JJ))
    direct_models = [list(train_one(i, W, v, z[labels == i]))[-1] for i in range(K)]
    DA, DB, Dc = compile90(W, v, direct_models)
    items = sparse_model(z, labels, W, v)[:512]
    heads, pair, piv, others, N, guard, metadata = compile_basis(w, b, items)
    n = min(len(others), (CAP - 16 - len(piv)) // (4 * len(piv) + 9))
    assert n >= 0
    path = OUTPUT / f"seed{seed}.npz"
    np.savez(
        path,
        w=w,
        b=b,
        W=W,
        v=v,
        mu=mu,
        sd=sd,
        F=F,
        G=G,
        P=np.stack([p for p, c in bank]),
        off=np.stack([c for p, c in bank]),
        DA=DA,
        DB=DB,
        Dc=Dc,
        A=heads[0],
        B=heads[1],
        c=heads[2],
        pair=pair,
        piv=piv,
        others=others[:n],
        N=N[:n],
        guard=guard[:n],
        metadata=np.array(json.dumps(metadata)),
    )
    check(seed, x[:24], y[:24])
    print("Training-only shape and inequality checks passed for seed", seed, flush=True)
    return path


def truth_scores(z, W, v):
    return np.maximum(z, 0) @ iq(W, Q).T + iq(v, Q) * Q


def rounded(z, A, B, c):
    raw = (z @ A.T) * Q - (z * z) @ B.T + c * Q**2
    response = (raw + Q**2 // 2) // Q**2
    assert np.max(abs(raw - response * Q**2)) <= Q**2 // 2
    return response


def vote(gaps, pair, true, scale):
    assert np.all(gaps * Q**2 <= (true[:, pair[:, 0]] - true[:, pair[:, 1]]) * scale)
    covered = np.zeros((len(true), K, K), dtype=bool)
    covered[:, np.arange(K), np.arange(K)] = True
    for col, (i, j) in enumerate(pair):
        covered[:, i, j] |= gaps[:, col] > 0
    winners = covered.all(2)
    assert np.all(winners.sum(1) <= 1)
    return winners


def check(seed, x, y):
    with np.load(OUTPUT / f"seed{seed}.npz", allow_pickle=False) as archive:
        f = dict(archive)
    z = iq(x @ f["w"].T + f["b"], Q)
    truth = truth_scores(z, f["W"], f["v"])
    ref = truth.argmax(1)
    ties = (truth == truth.max(1)[:, None]).sum(1) > 1
    basic = np.column_stack([II, JJ])
    cases = {}
    sketch = rounded(z, iq(f["F"], Q), iq(f["G"], Q), 0)
    for count in (1, 10):
        pq = f["P"][:count].astype(object).reshape(-1, 2 * K)
        off = f["off"][:count].astype(object).reshape(-1)
        values = sketch @ pq.T + off - GUARD * np.abs(pq).sum(1)
        decisions = vote(values, np.tile(basic, (count, 1)), truth, Q * R)
        cases[f"bank{count}"] = (decisions, 2 * K, len(pq), len(pq) * (4 * 2 * K + 8))
    direct = (
        rounded(
            z, f["DA"].astype(object), f["DB"].astype(object), f["Dc"].astype(object)
        )
        - GUARD
    )
    cases["trained_direct"] = (vote(direct, basic, truth, Q), len(II), len(II), 0)
    raw = rounded(z, iq(f["A"], Q), iq(f["B"], Q), iq(f["c"], Q))
    gaps = raw - GUARD
    pairs = f["pair"]
    piv = f["piv"]
    nr = len(piv)
    for name, ids in [
        ("direct_first30", np.arange(len(II))),
        ("direct_equal", np.arange(nr)),
        ("pivot_only", piv),
        ("direct_all", np.arange(len(pairs))),
    ]:
        cases[name] = (
            vote(gaps[:, ids], pairs[ids], truth, Q),
            len(ids),
            len(ids),
            len(ids),
        )
    metadata = json.loads(str(f["metadata"]))
    mult = 1 << metadata["qbits"]
    decoded = (raw[:, piv] @ f["N"].astype(object).T) * R - f["guard"].astype(
        object
    ) * mult
    others = f["others"]
    combined = np.column_stack([gaps[:, piv] * mult * R, decoded])
    index = np.r_[piv, others]
    rank_votes = vote(combined, pairs[index], truth, Q * R * mult)
    payload = 16 + nr + len(others) * (4 * nr + 9)
    assert payload <= CAP
    cases["rank128"] = (rank_votes, nr, len(index), payload)
    main = rank_votes.any(1)
    rows = []
    for name, (wins, noutputs, nrules, payload) in cases.items():
        pick = wins.argmax(1)
        accepted = wins.any(1)
        wrong = int(np.sum(accepted & ((pick != ref) | ties)))
        assert wrong == 0
        rows.append(
            dict(
                seed=seed,
                method=name,
                n=len(x),
                ref_correct=int((ref == y).sum()),
                ref_ties=int(ties.sum()),
                certified=int(accepted.sum()),
                wrong=wrong,
                certified_task_correct=int((accepted & (pick == y)).sum()),
                rank_gains=int((main & ~accepted).sum()),
                rank_losses=int((~main & accepted).sum()),
                outputs=noutputs,
                rules=nrules,
                payload_bytes=payload,
                rank=nr,
                total_supports=len(pairs),
                rank_qbits=metadata["qbits"],
                rank_max_l1=metadata["max_l1"],
                rank_max_rounding_bound=metadata["max_rounding_bound"],
            )
        )
    return rows


def files():
    return [
        ROOT / "PROTOCOL.txt",
        ROOT / "methods.py",
        ROOT / "landsat.py",
        *[OUTPUT / f"seed{seed}.npz" for seed in SEEDS],
    ]


def manifest():
    return {str(path.relative_to(ROOT)): digest(path) for path in files()}


def run(args):
    if not __debug__:
        raise RuntimeError("Arithmetic checks must stay enabled")
    if digest(args.archive) != SHA:
        raise ValueError("Unexpected UCI archive")
    freeze = OUTPUT / "freeze.json"
    marker = OUTPUT / "evaluation_started.json"
    if args.action == "train":
        if freeze.exists() or marker.exists():
            raise RuntimeError("Use an empty copy for independent reproduction")
        OUTPUT.mkdir(exist_ok=True)
        x, y, train_hash = read_member(args.archive, "sat.trn", 4435)
        mu = x.mean(0)
        sd = x.std(0)
        assert np.all(sd > 0)
        transformed = pre(x, mu, sd)
        with ProcessPoolExecutor(max_workers=3) as pool:
            jobs = [pool.submit(train, seed, transformed, y, mu, sd) for seed in SEEDS]
            for job in jobs:
                job.result()
        freeze.write_text(
            json.dumps(
                dict(
                    files=manifest(),
                    created_utc=timestamp(),
                    archive=SHA,
                    training_member=train_hash,
                    numpy=np.__version__,
                    scipy=scipy.__version__,
                    python=platform.python_version(),
                ),
                indent=2,
            )
            + "\n"
        )
        print("Frozen", digest(freeze))
        return
    if manifest() != json.loads(freeze.read_text())["files"]:
        raise RuntimeError("Frozen files do not match")
    with marker.open("x") as file:
        json.dump(
            dict(opened_utc=timestamp(), freeze_sha256=digest(freeze)), file, indent=2
        )
    x, y, test_hash = read_member(args.archive, "sat.tst", 2000)
    rows = []
    for seed in SEEDS:
        with np.load(OUTPUT / f"seed{seed}.npz", allow_pickle=False) as obj:
            normalized = pre(x, obj["mu"], obj["sd"])
        current = check(seed, normalized, y)
        rows.extend(current)
        print(
            seed,
            [(r["method"], r["outputs"], r["certified"]) for r in current],
            flush=True,
        )
    with (OUTPUT / "results.csv").open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUTPUT / "completion.json").write_text(
        json.dumps(
            dict(
                completed_utc=timestamp(),
                test_member=test_hash,
                results_sha256=digest(OUTPUT / "results.csv"),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["train", "evaluate"])
    parser.add_argument("--archive", type=Path, default=ROOT / "landsat.zip")
    run(parser.parse_args())
