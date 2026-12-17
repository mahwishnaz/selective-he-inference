#!/usr/bin/env python3
"""Stage 3 diagnostic: how much do compiled tree boxes tighten class-gap bounds?

For the largest compiled dense tree of each dataset (deep setting, 131072 B,
129 calls, `uniform`, Arm A; the same topology as Arm B), certify every node
box with the interval verifier (Arm A) and the linear∩interval verifier (Arm B)
and compare |d_ij| bounds with the root, over all class pairs and, separately,
over the pairs that block development rows at the root. Also reports the
ℓ∞ half-width profile of the boxes (number of split coordinates and the
narrowest side). Bounds are PROVED; nothing here is sampled.

Run from SelectiveHE/:
  python ../analysis/stage3_box_tightening.py --out runs/guide/stage3/box_tightening.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path.cwd()))
from stage1_lib import load_run, certify, node_boxes  # noqa: E402
from selective_he.exact import load_json  # noqa: E402

Z = Fraction(0)


def depth_of(art, n):
    d = 0
    while art["nodes"][n]["parent"] is not None:
        n = art["nodes"][n]["parent"]; d += 1
    return d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    result = {"evidence": "PROVED bounds (VERIFIED_APPROXIMATION); diagnostic, not a method", "datasets": {}}
    for ds in ("optdigits", "pendigits"):
        ctx = load_run(Path("runs/guide") / ds); m, p = ctx["model"], ctx["fast"]
        base = Path(f"runs/guide/stage3/{ds}/A/deep/b131072_c129/uniform")
        art = load_json(base / "artifact.json")
        k = m.n_classes; pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
        rescue = load_json(base / "rescue.private.json")["actions"]
        # blocking pairs at the root for dev rows, from the root (global_pair_abs) dev evaluation
        dev_eval = load_json(Path(f"runs/guide/stage3/{ds}/A/deep/b131072_c129/global_pair_abs/dev.evaluation.private.json"))
        blocking = sorted({tuple(bp) if isinstance(bp, list) else tuple(map(int, str(bp).split(",")))
                           for o in dev_eval["outcomes"] for bp in o["blocking_pairs"]})
        blocking = [(min(i, j), max(i, j)) for i, j in blocking]
        boxes = node_boxes(art)
        cert = {}
        for v in ("interval", "linear"):
            cert[v] = {n: certify(m, p, lo, hi, v, 1)[:2] for n, (lo, hi) in boxes.items()}
        def absb(v, n, i, j):
            pl, pu = cert[v][n]; return max(-pl[i][j], pu[i][j], Z)
        per_depth = {}
        tighter_B = 0; total = 0; ratios = {"interval": [], "linear": []}; ratios_block = {"interval": [], "linear": []}
        for n, (lo, hi) in boxes.items():
            d = depth_of(art, n)
            split = sum(1 for t in range(m.input_dim) if (lo[t], hi[t]) != (m.lower[t], m.upper[t]))
            for v in ("interval", "linear"):
                for (i, j) in pairs:
                    r0 = absb("interval", 0, i, j)
                    r = absb(v, n, i, j) / r0 if r0 else Fraction(1)
                    if n != 0:
                        ratios[v].append(float(r))
                        if (i, j) in blocking: ratios_block[v].append(float(r))
                    per_depth.setdefault(d, {}).setdefault(v, []).append(float(r))
            for (i, j) in pairs:
                total += 1; tighter_B += absb("linear", n, i, j) < absb("interval", n, i, j)
            per_depth[d].setdefault("split_coords", []).append(split)
            per_depth[d].setdefault("min_side", []).append(float(min(h - l for l, h in zip(lo, hi))))
        def q(v):
            v = sorted(v); return {"min": v[0], "p50": statistics.median(v), "max": v[-1], "n": len(v)} if v else None
        result["datasets"][ds] = {
            "artifact": str(base / "artifact.json"), "nodes": len(art["nodes"]), "input_dim": m.input_dim,
            "dev_blocking_pairs_at_root": [f"{i},{j}" for i, j in blocking],
            "ratio_node_over_root_all_pairs": {v: q(ratios[v]) for v in ratios},
            "ratio_node_over_root_blocking_pairs": {v: q(ratios_block[v]) for v in ratios_block},
            "box_pairs_where_linear_strictly_tighter": tighter_B, "box_pairs_total": total,
            "by_depth": {d: {"interval": q(x["interval"]), "linear": q(x["linear"]),
                             "split_coords_max": max(x["split_coords"]), "min_side_min": min(x["min_side"])}
                         for d, x in sorted(per_depth.items())},
            "installed_actions": len(rescue),
            "installed_dev_blocker_pairs_removed": sum(r["dev_blocker_pairs_removed"] for r in rescue)}
    Path(a.out).write_text(json.dumps(result, indent=1))
    for ds, r in result["datasets"].items():
        print(ds, r["nodes"], "all", r["ratio_node_over_root_all_pairs"], "blocking", r["ratio_node_over_root_blocking_pairs"],
              "B tighter", r["box_pairs_where_linear_strictly_tighter"], "/", r["box_pairs_total"])
        for d, x in r["by_depth"].items():
            print("  depth", d, "int p50 %.3f min %.3f" % (x["interval"]["p50"], x["interval"]["min"]),
                  "lin p50 %.3f min %.3f" % (x["linear"]["p50"], x["linear"]["min"]), "split coords", x["split_coords_max"],
                  "min side", x["min_side_min"])


if __name__ == "__main__":
    main()
