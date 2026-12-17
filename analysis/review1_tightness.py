#!/usr/bin/env python3
"""Review round 1, X4: verifier tightness bracket (notes/review_round_1_preregistration.md).
For the blocking pair (fast winner c, competitor j with the smallest root slack) of each of the 64 development rows,
on the root box and on l_inf boxes of radius 1/16, 1/8, 1/4 around the row:
  upper = certified sup bound of q(x) = (p_c - p_j)(x) - (f_c - f_j)(x)  (starter interval verifier, exact)
  lower = q at the best point found by search (float projected-gradient ascent from 1 + 20 random starts,
          100 steps; the point is then evaluated exactly, so the lower bound is exact).
Run from SelectiveHE/:  python ../analysis/review1_tightness.py --out runs/guide/review1/tightness.json
"""
from __future__ import annotations
import argparse, statistics, sys
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path.cwd()))
from stage1_lib import load_run, rows_for, certify, gate  # noqa: E402
from selective_he.exact import F, save_json  # noqa: E402
from selective_he.model import eval_polynomial, eval_reference  # noqa: E402

RADII = ["1/16", "1/8", "1/4", "root"]
_C = {}


def ctx(ds):
    if ds not in _C:
        c = load_run(Path("runs/guide") / ds); m, p = c["model"], c["fast"]
        c["W1"] = np.array([[float(v) for v in r] for r in m.w1]); c["B1"] = np.array([float(v) for v in m.b1])
        c["W2"] = np.array([[float(v) for v in r] for r in m.w2])
        c["P"] = [np.array([float(v) for v in co]) for co in p.coefficients]
        _C[ds] = c
    return _C[ds]


def q_float(c, X, ci, j):
    Z = X @ c["W1"].T + c["B1"]
    relu = np.maximum(Z, 0)
    poly = np.stack([np.polyval(c["P"][h][::-1], Z[:, h]) for h in range(Z.shape[1])], 1)
    dw = c["W2"][ci] - c["W2"][j]
    return (poly - relu) @ dw


def grad_float(c, X, ci, j):
    Z = X @ c["W1"].T + c["B1"]
    dpoly = np.stack([np.polyval(np.polyder(c["P"][h][::-1]), Z[:, h]) for h in range(Z.shape[1])], 1)
    drelu = (Z > 0).astype(float)
    dw = c["W2"][ci] - c["W2"][j]
    return ((dpoly - drelu) * dw) @ c["W1"]


def search(c, lo, hi, ci, j, x0, seed):
    rng = np.random.default_rng(seed)
    starts = np.vstack([x0[None, :], lo + (hi - lo) * rng.random((20, len(lo)))])
    X = starts.copy(); step = 0.05 * (hi - lo).max()
    for _ in range(100):
        X = np.clip(X + step * np.sign(grad_float(c, X, ci, j)), lo, hi)
        step *= 0.97
    best = X[int(np.argmax(q_float(c, X, ci, j)))]
    return best


def job(args):
    ds, k = args
    c = ctx(ds); m, p = c["model"], c["fast"]
    rid, x, g, f = rows_for(c, "dev")[k]
    pl0, pu0, _ = certify(m, p, m.lower, m.upper, "interval", 1)
    ok, ci, sl = gate(g, pl0, pu0, p.eta, "directional")
    j = min(sl, key=sl.get)
    out = {"row": rid, "pair": [ci, j], "boxes": {}}
    xf = np.array([float(v) for v in x])
    for rad in RADII:
        if rad == "root":
            lo, hi = m.lower, m.upper
        else:
            r = F(rad); lo = tuple(max(a, t - r) for a, t in zip(m.lower, x)); hi = tuple(min(b, t + r) for b, t in zip(m.upper, x))
        pl, pu, _ = certify(m, p, lo, hi, "interval", 1)
        upper = -pl[ci][j]                      # sup of (p_c-p_j)-(f_c-f_j) = -(inf of d_cj)
        best = search(c, np.array([float(v) for v in lo]), np.array([float(v) for v in hi]), ci, j, xf, 1000 + k)
        bx = tuple(Fraction(v) for v in best)
        bx = tuple(min(max(v, a), b) for v, a, b in zip(bx, lo, hi))
        gp, fr = eval_polynomial(m, p, bx), eval_reference(m, bx)
        lower = (gp[ci] - gp[j]) - (fr[ci] - fr[j])
        at_row = (g[ci] - g[j]) - (f[ci] - f[j])
        lower = max(lower, at_row)
        if lower > upper:
            raise AssertionError("search value above certified bound: soundness failure")
        out["boxes"][rad] = {"certified_upper": float(upper), "found_lower": float(lower),
                             "ratio": float(upper / lower) if lower > 0 else None, "value_at_row": float(at_row)}
    return ds, out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=20)
    a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit("refusing to overwrite")
    jobs = [(ds, k) for ds in ("optdigits", "pendigits") for k in range(64)]
    with Pool(a.workers) as pool:
        res = pool.map(job, jobs)
    summ = {}
    for ds in ("optdigits", "pendigits"):
        rows = [o for d, o in res if d == ds]
        summ[ds] = {}
        for rad in RADII:
            r = [o["boxes"][rad]["ratio"] for o in rows if o["boxes"][rad]["ratio"] is not None]
            gaps = [o["boxes"][rad]["certified_upper"] - o["boxes"][rad]["found_lower"] for o in rows]
            summ[ds][rad] = {"n": len(rows), "n_positive_lower": len(r),
                             "ratio_median": statistics.median(r) if r else None, "ratio_min": min(r) if r else None,
                             "ratio_max": max(r) if r else None,
                             "certified_median": statistics.median(o["boxes"][rad]["certified_upper"] for o in rows),
                             "found_median": statistics.median(o["boxes"][rad]["found_lower"] for o in rows),
                             "gap_median": statistics.median(gaps)}
    save_json(a.out, {"evidence": "certified upper bound (VERIFIED_APPROXIMATION) vs exact value at a searched point (DIAG)",
                      "summary": summ, "rows": [{"dataset": d, **o} for d, o in res]})
    print(summ)


if __name__ == "__main__":
    main()
