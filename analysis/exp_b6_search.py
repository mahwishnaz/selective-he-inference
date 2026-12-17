#!/usr/bin/env python3
"""B6 — partition search with hand-selected development splits.

Step 1 (do useful verified splits exist?): rank features on development data
by first-layer influence x development spread, split at the development
median, and grow a hand tree to depth D (every leaf split on the next ranked
feature). Each node box is certified with the fixed verifier; the forecast is
the directional/symmetric client gate on development rows routed to leaves.
Step 2 (does the search find them?): feed the SAME candidate features and
thresholds to the starter's dense_greedy and sparse_bundle constructors
(wrapper only; starter files unchanged) with the starter's verifier, and
compare stop reasons, proof calls and installed actions with the default
seeded candidate pool. Validation coverage is reported, not used to choose.

Run from SelectiveHE/:
  python ../analysis/exp_b6_search.py --run runs/guide/optdigits --out runs/guide/stage1/optdigits/b6
"""
from __future__ import annotations

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage1_lib import load_run, rows_for, certify, gate, nbytes  # noqa: E402
from selective_he.exact import F, fs, load_json, save_json  # noqa: E402
from selective_he.experiments import evaluate_artifact  # noqa: E402
import selective_he.compiler as C  # noqa: E402


def ranked_features(ctx):
    m = ctx["model"]; dev = ctx["dev"]; d = m.input_dim
    score = []
    for t in range(d):
        vals = sorted(x[t] for x in dev)
        spread = vals[(3 * len(vals)) // 4] - vals[len(vals) // 4]
        score.append((sum(abs(row[t]) for row in m.w1) * spread, -t))
    order = [-s[1] for s in sorted(score, reverse=True)]
    med = {t: sorted(x[t] for x in dev)[len(dev) // 2] for t in range(d)}
    return order, med


def hand_tree(ctx, feats, med, depth, verifier, sub):
    """Return per-depth forecast on dev rows using leaf-box certificates (intersected with ancestors)."""
    m, pr = ctx["model"], ctx["fast"]; eta = pr.eta
    dev = rows_for(ctx, "dev")
    root = (tuple(m.lower), tuple(m.upper))
    pl, pu, s = certify(m, pr, *root, verifier, sub)
    leaves = [(root[0], root[1], pl, pu, dev)]
    calls, secs, out = 1, s, []
    for level in range(depth + 1):
        acc_d = acc_s = 0
        for lo, hi, L, U, rows in leaves:
            for rid, x, g, f in rows:
                acc_d += gate(g, L, U, eta, "directional")[0]; acc_s += gate(g, L, U, eta, "symmetric")[0]
        out.append({"depth": level, "leaves": len(leaves), "proof_calls": calls, "proof_seconds": secs,
                    "dev_accepted_directional": acc_d, "dev_accepted_symmetric": acc_s})
        if level == depth:
            break
        t = feats[level]; th = med[t]
        new = []
        for lo, hi, L, U, rows in leaves:
            if not lo[t] < th < hi[t]:
                new.append((lo, hi, L, U, rows)); continue
            h1 = list(hi); h1[t] = th; l2 = list(lo); l2[t] = th
            for blo, bhi, part in ((lo, tuple(h1), [r for r in rows if r[1][t] <= th]),
                                   (tuple(l2), hi, [r for r in rows if r[1][t] > th])):
                cl, cu, s = certify(m, pr, blo, bhi, verifier, sub); calls += 1; secs += s
                k = m.n_classes
                cl = [[max(cl[i][j], L[i][j]) for j in range(k)] for i in range(k)]
                cu = [[min(cu[i][j], U[i][j]) for j in range(k)] for i in range(k)]
                new.append((blo, bhi, cl, cu, part))
        leaves = new
    return out


def compile_with(ctx, method, opts, hand=None):
    """Starter compiler; optionally with an identical hand-selected candidate pool."""
    orig_init, orig_thr = C._Search.__init__, C._thresholds
    try:
        if hand is not None:
            feats, med = hand
            def init(self, *a, **k):
                orig_init(self, *a, **k); self.features = list(feats)
            def thr(leaf, feature, indices, inputs, options):
                t = med[feature]
                return [t] if leaf.lower[feature] < t < leaf.upper[feature] else []
            C._Search.__init__ = init; C._thresholds = thr
        art, log = C.compile_artifact(ctx["model"], ctx["fast"], ctx["dev"], {**opts, "method": method})
    finally:
        C._Search.__init__, C._thresholds = orig_init, orig_thr
    return art, log


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--depth", type=int, default=8); ap.add_argument("--k", type=int, default=8)
    a = ap.parse_args(); out = Path(a.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    out.mkdir(parents=True)
    ctx = load_run(a.run)
    feats, med = ranked_features(ctx)
    res = {"run": str(ctx["run"]), "hand_features": feats[:max(a.depth, a.k)],
           "hand_thresholds": {str(t): fs(med[t]) for t in feats[:max(a.depth, a.k)]},
           "selection": "first-layer influence x development IQR; threshold = development median",
           "step1_hand_tree": {}, "step2_constructors": {}}
    for v, (kind, sub) in {"interval_s1": ("interval", 1), "linear_s1": ("linear", 1)}.items():
        res["step1_hand_tree"][v] = hand_tree(ctx, feats, med, a.depth, kind, sub)
        print(v, res["step1_hand_tree"][v][-1], flush=True)
    base = dict(load_json(ctx["run"] / "run_manifest.private.json")["configuration"]["compiler"])
    for pool in ("default", "hand"):
        for method in ("dense_greedy", "sparse_bundle"):
            opts = dict(base)
            hand = None
            if pool == "hand":
                opts["max_features"] = a.k; hand = (feats[:a.k], med)
            art, log = compile_with(ctx, method, opts, hand)
            save_json(out / "public" / f"{method}_{pool}.json", art)
            save_json(out / "public" / f"{method}_{pool}.private.json", log)
            val = evaluate_artifact(art, ctx["cache"])
            e = {k: log[k] for k in ("stop_reason", "verify_calls", "main_verify_calls", "lookahead_verify_calls",
                                     "verify_budget_skips", "verifier_seconds", "candidate_actions_generated",
                                     "candidate_actions_scored", "initial_forecast_accepted", "final_forecast_accepted",
                                     "nodes", "final_bytes", "feature_order")}
            e["installed_actions"] = log["installed_actions"]
            e["val_accepted"] = val["n_accepted"]; e["val_n"] = val["n_attempted"]
            res["step2_constructors"][f"{method}/{pool}"] = e
            print(method, pool, {k: e[k] for k in ("stop_reason", "verify_calls", "candidate_actions_generated",
                                                   "final_forecast_accepted", "val_accepted", "nodes")}, flush=True)
    save_json(out / "b6_summary.json", res)


if __name__ == "__main__":
    main()
