#!/usr/bin/env python3
"""B5b — certified width vs sampled actual range of d on the same boxes.

For the winner pair rows of development inputs, compare the certified
interval width (interval s=1 and linear s=1) with max-min of the actual
discrepancy d_wj(x) over random exact points in the same box (plus the
centre). The sampled range is an inner estimate of the true range: a
diagnostic that can show looseness, never a bound and never published.
ratio = certified / sampled; near 1 means the enclosure is already tight
and the region itself is too large; >> 1 means verifier looseness.

Run from SelectiveHE/:
  python ../analysis/exp_b5b_gap.py --run runs/guide/optdigits --out runs/guide/stage1/optdigits/b5b_gap.json
"""
from __future__ import annotations

import argparse
import random
import statistics
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage1_lib import load_run, rows_for, certify  # noqa: E402
from selective_he.exact import F, save_json  # noqa: E402
from selective_he.model import eval_reference, eval_polynomial  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=200); ap.add_argument("--rows", type=int, default=16)
    a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit("refusing to overwrite")
    ctx = load_run(a.run); m, pr = ctx["model"], ctx["fast"]
    dev = rows_for(ctx, "dev")[:a.rows]
    rng = random.Random(7)
    res = {"run": str(ctx["run"]), "rows": a.rows, "samples_per_box": a.samples,
           "scope": "sampled range is a diagnostic inner estimate, never a bound", "radii": {}}
    for rad in ["1/64", "1/16", "1/8", "1/4", "1"]:
        r = F(rad); ratios = {"interval": [], "linear": []}; widths = {"interval": [], "linear": [], "sampled": []}
        for rid, x, g, f in dev:
            lo = tuple(max(l, t - r) for l, t in zip(m.lower, x)); hi = tuple(min(h, t + r) for h, t in zip(m.upper, x))
            w = max(range(len(g)), key=g.__getitem__)
            pts = [x] + [tuple(l + (h - l) * Fraction(rng.randrange(1 << 12), 1 << 12) for l, h in zip(lo, hi))
                         for _ in range(a.samples)]
            ds = {j: [] for j in range(len(g)) if j != w}
            for p in pts:
                fp, gp = eval_reference(m, p), eval_polynomial(m, pr, p)
                for j in ds:
                    ds[j].append((fp[w] - fp[j]) - (gp[w] - gp[j]))
            for kind in ("interval", "linear"):
                L, U, _ = certify(m, pr, lo, hi, kind, 1)
                for j, v in ds.items():
                    s = float(max(v) - min(v)); c = float(U[w][j] - L[w][j])
                    widths[kind].append(c)
                    if kind == "interval":
                        widths["sampled"].append(s)
                    if s > 0:
                        ratios[kind].append(c / s)
        res["radii"][rad] = {"median_certified_width_interval": statistics.median(widths["interval"]),
                             "median_certified_width_linear": statistics.median(widths["linear"]),
                             "median_sampled_range": statistics.median(widths["sampled"]),
                             "median_ratio_interval": statistics.median(ratios["interval"]),
                             "median_ratio_linear": statistics.median(ratios["linear"])}
        print(rad, {k: round(v, 3) for k, v in res["radii"][rad].items()}, flush=True)
    save_json(a.out, res)


if __name__ == "__main__":
    main()
