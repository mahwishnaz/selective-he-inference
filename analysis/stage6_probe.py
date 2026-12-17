#!/usr/bin/env python3
"""Stage 6 exploratory probe: client-routable region families (pre-registered in
notes/stage06_preregistration.md, written before this script was run).

Designs (one change at a time from the root table):
  (a) pca    principal-component tree: node at depth l splits on public direction
             l+1 at the median training projection; regions are the domain box
             intersected with path half-spaces.
  (b) anchor anchor cover: k training rows (nearest to k-means centres), an
             l_inf box of radius r around each; route to the nearest anchor in
             l_inf, use its bound if inside, otherwise the root bound.

Every bound is a sound enclosure computed in exact rationals. For a non-box
region only the preactivation interval step differs from the starter verifier:
it uses weak Lagrangian duality, min_R w.x >= min_box (w + sum mu_k v_k).x -
sum mu_k t_k (mu_k >= 0 for v.x <= t, mu_k <= 0 for v.x >= t). The multipliers
come from a float search and are rounded to dyadics; the bound is then
evaluated exactly, so soundness never depends on the search. mu = 0 (the box
bound) is always included. Gate: exact strict, directional (and symmetric).

Data: train, dev (64-row subset) and val (128-row frozen subset, plus all val
rows). The test role is refused.

Run from SelectiveHE/:
  python ../analysis/stage6_probe.py --out runs/guide/stage6 --workers 20
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path.cwd()))
from stage1_lib import load_run, rows_for, certify, gate, _phi_affine_sandwich  # noqa: E402
from selective_he.exact import F, fs, save_json, canonical_bytes, floor_dyadic, ceil_dyadic, fingerprint  # noqa: E402
from selective_he.model import eval_polynomial, eval_reference  # noqa: E402
from selective_he.verify import _relu_residual_range, _affine_interval  # noqa: E402
from selective_he.data import load_role  # noqa: E402

Z = Fraction(0)
BITS = 20
DIR_BITS = 16
MU_BITS = 20
BUDGET = 1 << 20
DATASETS = ("optdigits", "pendigits")
KS = (16, 64, 256, 1024)
RADII = ("1/32", "1/16", "1/8", "1/4", "1/2")
DEPTHS = tuple(range(1, 9))


def safe_role(run, role):
    if role == "test":
        raise SystemExit("Stage 6 must not open the official test split")
    x, y, _ = load_role(Path(run) / "dataset", role)
    return x, y


# --------------------------------------------------------------- contexts
_CTX = {}


def ctx_for(ds):
    if ds not in _CTX:
        run = Path("runs/guide") / ds
        c = load_run(run)
        xt, _ = safe_role(run, "train")
        xv, yv = safe_role(run, "val")
        c["train_f"] = xt.astype(float)
        c["train"] = [tuple(F(v) for v in r) for r in xt.tolist()]
        c["valall"] = [tuple(F(v) for v in r) for r in xv.tolist()]
        _CTX[ds] = c
    return _CTX[ds]


def scored(m, p, xs, ids=None):
    ids = ids if ids is not None else list(range(len(xs)))
    return [(i, x, tuple(eval_polynomial(m, p, x)), tuple(eval_reference(m, x))) for i, x in zip(ids, xs)]


# ------------------------------------------------------------- bounds
def round_pub(pl, pu):
    """Outward 20-bit dyadic rounding, kept antisymmetric."""
    k = len(pl)
    L = [[Z] * k for _ in range(k)]; U = [[Z] * k for _ in range(k)]
    for i in range(k):
        for j in range(i + 1, k):
            a, b = floor_dyadic(pl[i][j], BITS), ceil_dyadic(pu[i][j], BITS)
            L[i][j], U[i][j], L[j][i], U[j][i] = a, b, -b, -a
    return L, U


def intersect(a, b):
    k = len(a[0])
    pl = [[max(a[0][i][j], b[0][i][j]) for j in range(k)] for i in range(k)]
    pu = [[min(a[1][i][j], b[1][i][j]) for j in range(k)] for i in range(k)]
    for i in range(k):
        for j in range(k):
            if i != j and pl[i][j] > pu[i][j]:
                raise AssertionError("disjoint sound enclosures: arithmetic error")
    return pl, pu


def affine_min(w, bias, lo, hi, cons, lof, hif):
    """Sound exact lower bound of w.x + bias over {lo<=x<=hi, cons}.

    cons: list of (v, t, side) meaning v.x <= t (side=+1) or v.x >= t (side=-1),
    v and t exact. Float search for multipliers, exact evaluation.
    """
    base = _affine_interval(w, lo, hi, bias)[0]
    if not cons:
        return base
    wf = np.array([float(v) for v in w])
    V = np.array([[float(t) for t in v] for v, _, _ in cons])
    T = np.array([float(t) for _, t, _ in cons]); S = np.array([s for _, _, s in cons])

    def g(mu):
        c = wf + mu @ V
        return np.minimum(c * lof, c * hif).sum() - (mu * T).sum()

    mu = np.zeros(len(cons)); best = g(mu)
    for _ in range(8):
        improved = False
        for kk in range(len(cons)):
            c_other = wf + mu @ V - mu[kk] * V[kk]
            nz = V[kk] != 0
            cand = -c_other[nz] / V[kk][nz]
            cand = cand[(cand * S[kk]) >= 0]
            cand = np.concatenate([cand, [0.0]])
            vals = []
            for cv in cand:
                m2 = mu.copy(); m2[kk] = cv; vals.append(g(m2))
            j = int(np.argmax(vals))
            if vals[j] > best + 1e-12:
                mu[kk] = cand[j]; best = vals[j]; improved = True
        if not improved:
            break
    # exact evaluation at rounded multipliers (sign kept)
    muq = []
    for val, s in zip(mu, S):
        q = Fraction(round(val * (1 << MU_BITS)), 1 << MU_BITS)
        muq.append(q if q * s >= 0 else Z)
    c = list(w); const = F(bias)
    for q, (v, t, _) in zip(muq, cons):
        if q == 0:
            continue
        c = [a + q * b for a, b in zip(c, v)]
        const -= q * t
    lag = _affine_interval(c, lo, hi, const)[0]
    return max(base, lag)


def affine_range(w, bias, lo, hi, cons, lof, hif):
    a = affine_min(w, bias, lo, hi, cons, lof, hif)
    b = -affine_min([-v for v in w], -F(bias), lo, hi, cons, lof, hif)
    return a, b


def certify_region(m, p, lo, hi, cons, verifier="interval", s=1):
    """Pair intervals on the region; interval verifier with region preactivations (+ optional linear)."""
    t0 = time.perf_counter()
    lof = np.array([float(v) for v in lo]); hif = np.array([float(v) for v in hi])
    pre = [affine_range(row, b, lo, hi, cons, lof, hif) for row, b in zip(m.w1, m.b1)]
    res = [_relu_residual_range(c, a, b, s) for c, (a, b) in zip(p.coefficients, pre)]
    el = tuple(v[0] for v in res); eu = tuple(v[1] for v in res)
    k = m.n_classes
    pl = [[Z] * k for _ in range(k)]; pu = [[Z] * k for _ in range(k)]
    for i in range(k):
        for j in range(i + 1, k):
            diff = tuple(a - b for a, b in zip(m.w2[i], m.w2[j]))
            a, b = _affine_interval(diff, el, eu)
            pl[i][j], pu[i][j], pl[j][i], pu[j][i] = a, b, -b, -a
    if verifier == "linear":
        sand = [_phi_affine_sandwich(c, za, zb, s) for c, (za, zb) in zip(p.coefficients, pre)]
        for i in range(k):
            for j in range(i + 1, k):
                c = [a - b for a, b in zip(m.w2[i], m.w2[j])]
                v = [Z] * m.input_dim; k_lo = k_hi = Z
                for h, (ch, (al, bl, bh)) in enumerate(zip(c, sand)):
                    if ch == 0:
                        continue
                    sc = ch * al
                    if sc != 0:
                        for t, wt in enumerate(m.w1[h]):
                            if wt:
                                v[t] += sc * wt
                    k_lo += sc * m.b1[h] + (ch * bl if ch > 0 else ch * bh)
                    k_hi += sc * m.b1[h] + (ch * bh if ch > 0 else ch * bl)
                a_lo, a_hi = affine_range(v, Z, lo, hi, cons, lof, hif)
                low, up = max(a_lo + k_lo, pl[i][j]), min(a_hi + k_hi, pu[i][j])
                if low > up:
                    raise AssertionError("disjoint sound enclosures")
                pl[i][j], pu[i][j], pl[j][i], pu[j][i] = low, up, -up, -low
    return (pl, pu), time.perf_counter() - t0


# --------------------------------------------------------- PCA tree design
def pca_directions(train_f, n):
    xc = train_f - train_f.mean(axis=0)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    dirs = []
    for v in vt[:n]:
        dirs.append(tuple(Fraction(int(round(t * (1 << DIR_BITS))), 1 << DIR_BITS) for t in v))
    return dirs


def build_pca_tree(c, depth):
    m = c["model"]
    dirs = pca_directions(c["train_f"], depth)
    dirf = np.array([[float(t) for t in v] for v in dirs])
    proj = c["train_f"] @ dirf.T          # exact for these dyadic inputs up to float rounding; thresholds only
    nodes = [{"id": 0, "parent": None, "depth": 0, "cons": [], "rows": np.arange(len(proj))}]
    out = []
    while nodes:
        nd = nodes.pop(0)
        out.append(nd)
        d = nd["depth"]
        if d >= depth or len(nd["rows"]) < 2:
            nd["split"] = None; continue
        th = Fraction(int(round(float(np.median(proj[nd["rows"], d])) * (1 << DIR_BITS))), 1 << DIR_BITS)
        left = nd["rows"][proj[nd["rows"], d] <= float(th)]
        right = nd["rows"][proj[nd["rows"], d] > float(th)]
        lid, rid = len(out) + len(nodes), len(out) + len(nodes) + 1
        nd["split"] = {"direction": d, "threshold": th, "left": lid, "right": rid}
        nodes.append({"id": lid, "parent": nd["id"], "depth": d + 1, "cons": nd["cons"] + [(dirs[d], th, +1)], "rows": left})
        nodes.append({"id": rid, "parent": nd["id"], "depth": d + 1, "cons": nd["cons"] + [(dirs[d], th, -1)], "rows": right})
    out.sort(key=lambda n: n["id"])
    return dirs, out


def route_pca(nodes, dirs, x, max_depth):
    n = nodes[0]
    path = [0]
    while n["split"] is not None and n["depth"] < max_depth:
        s = n["split"]
        pr = sum((a * b for a, b in zip(dirs[s["direction"]], x)), Z)
        n = nodes[s["left"] if pr <= s["threshold"] else s["right"]]
        path.append(n["id"])
    return path


_TREES = {}


def _pca_node_job(args):
    ds, depth, nid, verifier = args
    c = ctx_for(ds); m, p = c["model"], c["fast"]
    if (ds, depth) not in _TREES:
        _TREES[(ds, depth)] = build_pca_tree(c, depth)
    dirs, nodes = _TREES[(ds, depth)]
    nd = nodes[nid]
    b, t = certify_region(m, p, m.lower, m.upper, nd["cons"], verifier)
    return nid, b, t


# --------------------------------------------------------- anchor design
def kmeans_anchors(train_f, k, seed=0, iters=50):
    rng = np.random.default_rng(seed)
    n = len(train_f)
    if k >= n:
        return list(range(n))
    cent = train_f[rng.choice(n, size=k, replace=False)].copy()
    for _ in range(iters):
        d = ((train_f[:, None, :] - cent[None, :, :]) ** 2).sum(-1) if n * k < 4_000_000 else None
        if d is None:
            lab = np.empty(n, dtype=int)
            for s0 in range(0, n, 512):
                lab[s0:s0 + 512] = ((train_f[s0:s0 + 512, None, :] - cent[None]) ** 2).sum(-1).argmin(1)
        else:
            lab = d.argmin(1)
        new = np.array([train_f[lab == j].mean(0) if (lab == j).any() else cent[j] for j in range(k)])
        if np.allclose(new, cent):
            break
        cent = new
    idx = []
    for j in range(k):
        i = int(((train_f - cent[j]) ** 2).sum(1).argmin())
        if i not in idx:
            idx.append(i)
    return sorted(idx)


def _anchor_box_job(args):
    ds, anchor_idx, rad, verifier = args
    c = ctx_for(ds); m, p = c["model"], c["fast"]
    r = F(rad); a = c["train"][anchor_idx]
    lo = tuple(max(l, t - r) for l, t in zip(m.lower, a)); hi = tuple(min(h, t + r) for h, t in zip(m.upper, a))
    pl, pu, t = certify(m, p, lo, hi, verifier, 1)
    return anchor_idx, (pl, pu), t


def route_anchor(anchors_f, r_f, x_f):
    d = np.abs(anchors_f - x_f[None, :]).max(1)
    j = int(d.argmin())                     # first index on ties
    return j if d[j] <= r_f else None       # dyadic data: float distances are exact


# ------------------------------------------------------------ evaluation
def evaluate(rows, bound_for, eta):
    acc_d = acc_s = dis = viol = 0
    for rid, x, g, f in rows:
        L, U = bound_for(x)
        ad, w, _ = gate(g, L, U, eta, "directional")
        as_, _, _ = gate(g, L, U, eta, "symmetric")
        fw = max(range(len(f)), key=f.__getitem__)
        acc_d += ad; acc_s += as_
        if (ad or as_) and w != fw:
            dis += 1
        k = len(g)
        for i in range(k):
            for j in range(i + 1, k):
                dd = (f[i] - f[j]) - (g[i] - g[j])
                viol += not (L[i][j] <= dd <= U[i][j])
    return {"n": len(rows), "accepted_directional": acc_d, "accepted_symmetric": acc_s,
            "accepted_disagreements": dis, "pair_bound_violations": viol}


def audit_points(rows_xf, bound_for):
    """Exact d_ij of (x, g, f) rows against the routed bound; a test, never a proof."""
    viol = 0
    for x, g, f in rows_xf:
        L, U = bound_for(x)
        k = len(g)
        for i in range(k):
            for j in range(i + 1, k):
                dd = (f[i] - f[j]) - (g[i] - g[j])
                viol += not (L[i][j] <= dd <= U[i][j])
    return viol


def pair_payload(L, U):
    k = len(L)
    return {f"{i},{j}": [fs(L[i][j]), fs(U[i][j])] for i in range(k) for j in range(i + 1, k)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--smoke", action="store_true", help="tiny grid for a code check (scratch output only)")
    a = ap.parse_args()
    global DEPTHS, KS, RADII
    if a.smoke:
        DEPTHS, KS, RADII = (1, 2), (16,), ("1/8",)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    out.mkdir(parents=True)
    (out / "public").mkdir()
    summary = {"stage": 6, "preregistration": "notes/stage06_preregistration.md",
               "evidence": "VERIFIED_APPROXIMATION bounds; ideal polynomial scores; exact strict gate; exploratory, dev/val only",
               "byte_budget": BUDGET, "datasets": {}}
    configs = []
    pool = ProcessPoolExecutor(a.workers)
    for ds in a.datasets:
        t_ds = time.perf_counter()
        c = ctx_for(ds); m, p = c["model"], c["fast"]; eta = p.eta
        dev = rows_for(c, "dev"); val = rows_for(c, "val")
        valall = scored(m, p, c["valall"])
        train_pts = [(x, tuple(eval_polynomial(m, p, x)), tuple(eval_reference(m, x))) for x in c["train"]]
        dev_pts = [(x, g, f) for _, x, g, f in dev] + [(x, g, f) for _, x, g, f in valall]
        # consistency: frozen val subset rows equal the corresponding full-val rows
        vids = c["val_ids"]
        assert all(valall[i][1] == r[1] and valall[i][2] == r[2] for i, r in zip(vids, val)), "val subset mismatch"
        agree = {nm: sum(max(range(10), key=g.__getitem__) == max(range(10), key=f.__getitem__) for _, _, g, f in rows)
                 for nm, rows in (("dev", dev), ("val", val), ("valall", valall))}
        root_c, root_t = certify(m, p, m.lower, m.upper, "interval", 1)[:2], None
        root = round_pub(*root_c)
        root_art_bytes = len(canonical_bytes({"base": pair_payload(*root)}))
        dsum = {"n_dev": len(dev), "n_val": len(val), "n_valall": len(valall), "n_train": len(train_pts),
                "agreement": agree, "root": {"dev": evaluate(dev, lambda x: root, eta),
                                              "val": evaluate(val, lambda x: root, eta),
                                              "valall": evaluate(valall, lambda x: root, eta)}}
        print(ds, "root", dsum["root"], flush=True)

        # ---------------- (a) PCA tree: certify every node of the depth-8 tree once
        maxd = min(max(DEPTHS), m.input_dim)
        dirs, nodes = build_pca_tree(c, maxd)
        res = list(pool.map(_pca_node_job, [(ds, maxd, n["id"], "interval") for n in nodes], chunksize=4))
        ncert = {nid: b for nid, b, _ in res}; ntime = {nid: t for nid, _, t in res}
        for depth in DEPTHS:
            if depth > maxd:
                continue
            leaf_b = {}
            def bfor(x, depth=depth):
                path = route_pca(nodes, dirs, x, depth)
                leaf = path[-1]
                if leaf not in leaf_b:
                    b = root_c
                    for nid in path[1:]:
                        b = intersect(b, ncert[nid])
                    leaf_b[leaf] = round_pub(*b)
                return leaf_b[leaf]
            used = [n for n in nodes if n["depth"] <= depth]
            leaves = [n for n in used if n["depth"] == depth or n["split"] is None]
            leaf_ids = {n["id"] for n in leaves}
            for lf in leaves:   # materialize every leaf bound (bytes count all leaves)
                path, n = [], lf
                while n["parent"] is not None:
                    path.append(n["id"]); n = nodes[n["parent"]]
                b = root_c
                for nid in reversed(path):
                    b = intersect(b, ncert[nid])
                leaf_b[lf["id"]] = round_pub(*b)
            art = {"schema": "selective-he/stage6-pca-tree-v0", "model_id": m.model_id, "profile_id": p.profile_id,
                   "eta": fs(eta), "base": pair_payload(*root),
                   "directions": [[fs(t) for t in v] for v in dirs[:depth]],
                   "nodes": [{"id": n["id"], "parent": n["parent"],
                              "split": None if (n["split"] is None or n["depth"] >= depth) else
                              {"direction": n["split"]["direction"], "threshold": fs(n["split"]["threshold"]),
                               "left": n["split"]["left"], "right": n["split"]["right"]},
                              "bounds": pair_payload(*leaf_b[n["id"]]) if n["id"] in leaf_ids else {}} for n in used]}
            nbytes = len(canonical_bytes(art))
            t0 = time.perf_counter()
            for _, x, g, f in val:
                gate(g, *bfor(x), eta, "directional")
            client = (time.perf_counter() - t0) / len(val)
            rec = {"dataset": ds, "design": "pca", "depth": depth, "regions": len(leaves), "bytes": nbytes,
                   "within_budget": nbytes <= BUDGET, "proof_seconds": sum(ntime[n["id"]] for n in used),
                   "proof_calls": len(used), "client_seconds_per_input": client,
                   "dev": evaluate(dev, bfor, eta), "val": evaluate(val, bfor, eta), "valall": evaluate(valall, bfor, eta),
                   "audit_train_dev_val_violations": audit_points(train_pts + dev_pts, bfor),
                   "audit_points": len(train_pts) + len(dev_pts)}
            # how much tighter than the root: median over leaves of the winner-free mean pair width ratio
            ratios = []
            for lf in leaves:
                L, U = leaf_b[lf["id"]]
                ratios.append(statistics.mean(float(U[i][j] - L[i][j]) / float(root[1][i][j] - root[0][i][j])
                                              for i in range(10) for j in range(i + 1, 10)))
            rec["leaf_width_ratio_median"] = statistics.median(ratios)
            configs.append(rec); print({k: v for k, v in rec.items() if k not in ("dev", "valall")}, flush=True)
            if depth == maxd:
                save_json(out / "public" / f"{ds}_pca_d{depth}.json", art)

        # ---------------- (b) anchor cover
        sets = {k: kmeans_anchors(c["train_f"], k) for k in KS}
        if not a.smoke:
            sets["all"] = list(range(len(c["train"])))
        for kname, idx in sets.items():
            anchors_f = c["train_f"][idx]
            for rad in RADII:
                res = list(pool.map(_anchor_box_job, [(ds, i, rad, "interval") for i in idx], chunksize=16))
                bx = {i: round_pub(*intersect(root_c, b)) for i, b, _ in res}
                ptime = sum(t for _, _, t in res)
                r_f = float(F(rad)); inside = {"dev": 0, "val": 0, "valall": 0}

                def bfor(x, idx=idx, bx=bx, anchors_f=anchors_f, r_f=r_f):
                    j = route_anchor(anchors_f, r_f, np.array([float(v) for v in x]))
                    return root if j is None else bx[idx[j]]
                for nm, rows in (("dev", dev), ("val", val), ("valall", valall)):
                    inside[nm] = sum(route_anchor(anchors_f, r_f, np.array([float(v) for v in x])) is not None
                                     for _, x, _, _ in rows)
                art = {"schema": "selective-he/stage6-anchor-cover-v0", "model_id": m.model_id,
                       "profile_id": p.profile_id, "eta": fs(eta), "base": pair_payload(*root), "radius": rad,
                       "anchors": [[fs(v) for v in c["train"][i]] for i in idx],
                       "bounds": [pair_payload(*bx[i]) for i in idx]}
                nbytes = len(canonical_bytes(art))
                t0 = time.perf_counter()
                for _, x, g, f in val:
                    gate(g, *bfor(x), eta, "directional")
                client = (time.perf_counter() - t0) / len(val)
                rec = {"dataset": ds, "design": "anchor", "k": kname, "anchors": len(idx), "radius": rad,
                       "regions": len(idx), "bytes": nbytes, "within_budget": nbytes <= BUDGET,
                       "proof_seconds": ptime, "proof_calls": len(idx), "client_seconds_per_input": client,
                       "inside": inside,
                       "dev": evaluate(dev, bfor, eta), "val": evaluate(val, bfor, eta), "valall": evaluate(valall, bfor, eta),
                       "audit_train_dev_val_violations": audit_points(train_pts + dev_pts, bfor),
                       "audit_points": len(train_pts) + len(dev_pts)}
                configs.append(rec); print({k: v for k, v in rec.items() if k not in ("dev", "valall")}, flush=True)
                if kname == 256:
                    save_json(out / "public" / f"{ds}_anchor_k256_r{rad.replace('/', '_')}.json", art)
        dsum["seconds"] = time.perf_counter() - t_ds
        summary["datasets"][ds] = dsum
        summary["configs"] = configs
        save_json(out / "stage6_summary.json", summary)
    pool.shutdown()
    summary["configs"] = configs
    save_json(out / "stage6_summary.json", summary)
    with (out / "stage6_configs.csv").open("w", newline="") as fh:
        cols = ["dataset", "design", "depth", "k", "anchors", "radius", "regions", "bytes", "within_budget",
                "proof_calls", "proof_seconds", "client_seconds_per_input",
                "dev_acc", "val_acc", "valall_acc", "val_acc_sym", "val_inside", "valall_inside",
                "accepted_disagreements", "audit_violations"]
        wr = csv.DictWriter(fh, fieldnames=cols); wr.writeheader()
        for r in configs:
            wr.writerow({"dataset": r["dataset"], "design": r["design"], "depth": r.get("depth"), "k": r.get("k"),
                         "anchors": r.get("anchors"), "radius": r.get("radius"), "regions": r["regions"],
                         "bytes": r["bytes"], "within_budget": r["within_budget"], "proof_calls": r["proof_calls"],
                         "proof_seconds": round(r["proof_seconds"], 3),
                         "client_seconds_per_input": round(r["client_seconds_per_input"], 6),
                         "dev_acc": r["dev"]["accepted_directional"], "val_acc": r["val"]["accepted_directional"],
                         "valall_acc": r["valall"]["accepted_directional"],
                         "val_acc_sym": r["val"]["accepted_symmetric"],
                         "val_inside": r.get("inside", {}).get("val"), "valall_inside": r.get("inside", {}).get("valall"),
                         "accepted_disagreements": sum(r[s]["accepted_disagreements"] for s in ("dev", "val", "valall")),
                         "audit_violations": r["audit_train_dev_val_violations"]})


if __name__ == "__main__":
    main()
