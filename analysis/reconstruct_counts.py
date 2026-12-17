#!/usr/bin/env python3
"""Reconstruct the three Stage-1 counts (Document 4, p.1-2) by exact arithmetic.

agree     : argmax of ideal polynomial g == unique argmax of exact reference f
signed    : same with the signed d in place of |d| (directional ceiling)
pointwise : for the winner w of g, every competitor j has
            gap = g[w]-g[j] > err + 2*eta, err = |(f[w]-f[j]) - gap|
            (offline diagnostic; the client never sees err)
public    : the stored sparse_bundle evaluation outcome "accepted"

Reads scores_fast.private.json and <method>.evaluation.private.json, joins by
input index, uses only Fraction arithmetic. Evidence tier: exact reproduction.

Usage (from SelectiveHE/):
  python ../analysis/reconstruct_counts.py --run runs/guide/optdigits/experiment \
      --out runs/guide/optdigits/experiment/stage1_counts.private.json
"""
from __future__ import annotations

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from selective_he.exact import F, fs, load_json, save_json  # noqa: E402


def unique_argmax(v):
    w = max(range(len(v)), key=v.__getitem__)
    return w, all(v[w] > v[j] for j in range(len(v)) if j != w)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True)
    p.add_argument("--method", default="sparse_bundle")
    p.add_argument("--out")
    a = p.parse_args()
    root = Path(a.run)
    cache = load_json(root / "scores_fast.private.json")
    report = load_json(root / f"{a.method}.evaluation.private.json")
    if report["cache_id"] != cache["cache_id"]:
        raise SystemExit("evaluation report was not produced from this score cache")
    eta = F(cache["eta"])
    outcomes = {o["index"]: o for o in report["outcomes"]}
    rows = []
    for r in cache["records"]:
        f = [F(v) for v in r["reference"]]
        g = [F(v) for v in r["ideal_polynomial"]]
        w, g_unique = unique_argmax(g)
        rw, f_unique = unique_argmax(f)
        agree = g_unique and f_unique and w == rw
        slacks = []
        for j in range(len(g)):
            if j == w:
                continue
            gap = g[w] - g[j]
            err = abs((f[w] - f[j]) - gap)
            slacks.append((gap - err - 2 * eta, j, gap, err))
        smin = min(slacks)
        pointwise = g_unique and smin[0] > 0
        # signed analogue: the exact d replaces |d| (gap + d = reference gap)
        signed = g_unique and all(gap + ((f[w] - f[j]) - gap) > 2 * eta for _, j, gap, _ in slacks)
        o = outcomes[r["index"]]
        rows.append({"index": r["index"], "label": r["label"], "poly_winner": w, "reference_winner": rw,
                     "agree": agree, "pointwise_pass": pointwise, "pointwise_signed_pass": signed, "public_pass": o["accepted"],
                     "pointwise_min_slack": fs(smin[0]), "pointwise_min_slack_float": float(smin[0]),
                     "pointwise_closest_competitor": smin[1], "public_blocking_pairs": o["blocking_pairs"]})
    n = len(rows)
    counts = {"n": n, "agree": sum(r["agree"] for r in rows),
              "pointwise": sum(r["pointwise_pass"] for r in rows),
              "public": sum(r["public_pass"] for r in rows),
              "pointwise_signed": sum(r["pointwise_signed_pass"] for r in rows),
              "pointwise_but_disagree": sum(r["pointwise_pass"] and not r["agree"] for r in rows),
              "public_but_not_pointwise": sum(r["public_pass"] and not r["pointwise_pass"] for r in rows)}
    result = {"schema": "stage1-counts-v1", "run": str(root), "method": a.method,
              "cache_id": cache["cache_id"], "artifact_id": report["artifact_id"],
              "model_id": cache["model_id"], "profile_id": cache["profile_id"], "eta": cache["eta"],
              "evidence": "exact reproduction (Fraction arithmetic) on ideal polynomial scores",
              "counts": counts, "rows": rows}
    if a.out:
        save_json(a.out, result)
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
