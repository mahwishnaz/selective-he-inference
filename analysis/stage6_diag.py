#!/usr/bin/env python3
"""Stage 6 diagnostic (DIAG, not a bound): (1) l_inf distance from each frozen
val-subset row to its nearest training row (the best any anchor cover with
training anchors can do); (2) PCA depth-8 leaf pair-interval widths relative to
the root; (3) preactivation interval width relative to the box on depth-8 leaves.
Run from SelectiveHE/:  python ../analysis/stage6_diag.py --out runs/guide/stage6/diag.json
"""
import argparse, sys, statistics
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path.cwd()))
import stage6_probe as s6
from stage1_lib import rows_for, certify
from selective_he.exact import load_json, save_json, F
from selective_he.verify import _affine_interval

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
if Path(a.out).exists(): raise SystemExit("refusing to overwrite")
res = {"evidence": "DIAG (distances and ratios of proved bounds); not a bound"}
for ds in s6.DATASETS:
    c = s6.ctx_for(ds); m = c["model"]
    val = rows_for(c, "val")
    X = np.array([[float(v) for v in x] for _, x, _, _ in val])
    d = np.array([np.abs(c["train_f"] - x).max(1).min() for x in X])
    q = lambda v, p: float(np.quantile(v, p))
    art = load_json(Path(f"runs/guide/stage6/public/{ds}_pca_d8.json"))
    root = {k: F(v[1]) - F(v[0]) for k, v in art["base"].items()}
    ratios = [float((F(v[1]) - F(v[0])) / root[k]) for n in art["nodes"] if n["bounds"] for k, v in n["bounds"].items()]
    dirs, nodes = s6.build_pca_tree(c, 8)
    lof = np.array([float(v) for v in m.lower]); hif = np.array([float(v) for v in m.upper])
    pre = []
    for nd in nodes:
        if nd["depth"] != 8: continue
        for row, b in zip(m.w1, m.b1):
            a0 = _affine_interval(row, m.lower, m.upper, b); w0 = a0[1] - a0[0]
            if w0 == 0: continue
            a1 = s6.affine_range(row, b, m.lower, m.upper, nd["cons"], lof, hif)
            pre.append(float((a1[1] - a1[0]) / w0))
    res[ds] = {"val_nn_linf_to_train": {"min": float(d.min()), "p10": q(d, .1), "median": q(d, .5), "p90": q(d, .9), "max": float(d.max()),
                                        "share_le_1_16": float((d <= 1/16).mean()), "share_le_1_8": float((d <= 1/8).mean()), "share_le_1_4": float((d <= 1/4).mean())},
               "pca_d8_leaf_pair_width_over_root": {"min": min(ratios), "median": statistics.median(ratios), "n": len(ratios),
                                                    "share_below_1": sum(r < 1 for r in ratios) / len(ratios)},
               "pca_d8_leaf_preactivation_width_over_box": {"min": min(pre), "median": statistics.median(pre), "max": max(pre), "n": len(pre)}}
    print(ds, res[ds], flush=True)
save_json(a.out, res)
