#!/usr/bin/env python3
"""Review round 1, X6: minimax degree-2 fast polynomial on the verified root preactivation ranges
(notes/review_round_1_preregistration.md). Same frozen reference and eta. Per hidden unit with a non-degenerate
root preactivation interval [a, b]: Lawson iteration (weighted least squares, 300 iterations) on a 4,001-point
grid for min max |ReLU(z) - p(z)|; coefficients rounded to 2^-30 dyadics. Units with a == b keep their frozen
coefficients. The root pair bounds of both profiles are certified with the starter verifier; acceptance uses the
starter gate on ideal scores (128-row validation subset and all validation rows). No HE run (same degree).
Run from SelectiveHE/:  python ../analysis/review1_minimax.py --out runs/guide/review1/minimax.json
"""
from __future__ import annotations
import argparse, sys
from fractions import Fraction
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path.cwd()))
from stage1_lib import load_run, global_artifact  # noqa: E402
from selective_he.artifact import check_scores  # noqa: E402
from selective_he.data import load_role  # noqa: E402
from selective_he.exact import F, fs, save_json  # noqa: E402
from selective_he.model import Profile, eval_polynomial, eval_reference  # noqa: E402
from selective_he.verify import verify_box, _relu_residual_range  # noqa: E402


def lawson(a, b, iters=300, n=4001):
    z = np.linspace(a, b, n); y = np.maximum(z, 0); V = np.vander(z, 3, increasing=True)
    w = np.ones(n) / n
    for _ in range(iters):
        sw = np.sqrt(w)
        c, *_ = np.linalg.lstsq(V * sw[:, None], y * sw, rcond=None)
        e = np.abs(y - V @ c)
        w = w * e; s = w.sum()
        if s == 0:
            break
        w /= s
    return c


def evaluate(m, prof, X, Xv, refw_sub, refw_all):
    cert = verify_box(m, prof)
    art = global_artifact(m, prof, cert.pair_lower, cert.pair_upper, "directional")
    out = {}
    for name, xs, refw in (("val128", X, refw_sub), ("val_all", Xv, refw_all)):
        g = [eval_polynomial(m, prof, x) for x in xs]
        win = [max(range(len(s)), key=s.__getitem__) for s in g]
        acc = [check_scores(art, x, s)["accepted"] for x, s in zip(xs, g)]
        out[name] = {"n": len(xs), "agree": sum(w == r for w, r in zip(win, refw)), "accepted": sum(acc),
                     "accepted_wrong_reference": sum(1 for ok, w, r in zip(acc, win, refw) if ok and w != r)}
    res = [_relu_residual_range(c, a, b, 1) for c, a, b in zip(prof.coefficients, cert.preactivation_lower,
                                                               cert.preactivation_upper)]
    out["residual_sup_per_unit"] = [float(max(-lo, hi)) for lo, hi in res]
    out["root_pair_abs_median"] = float(sorted(cert.pair_abs[i][j] for i in range(m.n_classes)
                                               for j in range(i + 1, m.n_classes))[22])
    return out, cert


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit("refusing to overwrite")
    result = {"evidence": "VERIFIED_APPROXIMATION root bounds; ideal polynomial scores; validation rows", "datasets": {}}
    for ds in ("optdigits", "pendigits"):
        run = Path("runs/guide") / ds
        ctx = load_run(run); m, p0 = ctx["model"], ctx["fast"]
        X = [tuple(F(v) for v in r["x"]) for r in ctx["cache"]["records"]]
        refw_sub = [max(range(10), key=eval_reference(m, x).__getitem__) for x in X]
        xv, _, _ = load_role(run / "dataset", "val")
        Xv = [tuple(F(v) for v in r) for r in xv.tolist()]
        refw_all = [max(range(10), key=eval_reference(m, x).__getitem__) for x in Xv]
        base, cert0 = evaluate(m, p0, X, Xv, refw_sub, refw_all)
        coeffs = []
        for c0, lo, hi in zip(p0.coefficients, cert0.preactivation_lower, cert0.preactivation_upper):
            if hi <= lo:
                coeffs.append(tuple(c0)); continue
            c = lawson(float(lo), float(hi))
            coeffs.append(tuple(Fraction(int(round(v * (1 << 30))), 1 << 30) for v in c))
        p1 = Profile(model_id=m.model_id, coefficients=coeffs, eta=p0.eta, name="fast_minimax",
                     execution_evidence=p0.execution_evidence, execution_model_id=p0.execution_model_id)
        new, _ = evaluate(m, p1, X, Xv, refw_sub, refw_all)
        result["datasets"][ds] = {"frozen_fast": base, "minimax_fast": new,
                                  "minimax_coefficients": [[fs(v) for v in c] for c in coeffs],
                                  "root_preactivation_intervals": [[float(a_), float(b_)] for a_, b_ in
                                                                   zip(cert0.preactivation_lower, cert0.preactivation_upper)]}
        print(ds, {k: base[k] for k in ("val128", "val_all", "root_pair_abs_median")},
              {k: new[k] for k in ("val128", "val_all", "root_pair_abs_median")}, flush=True)
    save_json(a.out, result)


if __name__ == "__main__":
    main()
