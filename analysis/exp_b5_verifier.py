#!/usr/bin/env python3
"""B5 — verifier tightness on common boxes, plus a region-size diagnostic.

Fixed: frozen model, fast profile, sign convention (directional gate shown,
symmetric reported alongside), the box families below, bound_bits=20.
Varied: only the enclosure used on each box.
  V0 interval s=1 (starter)      V1 interval s=4/8/12 (Bernstein subdivision)
  V1b interval + input bisection (2^4, 2^8 sub-boxes)
  V2 linear class-gap bound keeping shared-input dependence (s=1)
Box families (all chosen without validation data):
  root  : the whole domain
  leaves: the 16 leaves of the starter's width-priority tree
  ball_r: the l_inf box of radius r around each development row, clipped
          to the domain (a diagnostic of how local a region must be; it is
          not a publishable partition)
Published artifacts (global + width tree) are built for V1(s=12) and V2 and
audited: owner recheck (interval verifier) and a sampled falsification test.

Run from SelectiveHE/:
  python ../analysis/exp_b5_verifier.py --run runs/guide/optdigits --out runs/guide/stage1/optdigits/b5
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage1_lib import (load_run, rows_for, certify, gate, row_record, global_artifact,  # noqa: E402
                        dense_tree_artifact, node_boxes, leaf_boxes, nbytes, Z)
from selective_he.exact import F, fs, load_json, save_json  # noqa: E402
from selective_he.experiments import score_cache, evaluate_artifact  # noqa: E402
from selective_he.artifact import lookup_bounds  # noqa: E402
from selective_he.model import eval_reference, eval_polynomial  # noqa: E402

VARIANTS = {"V0_interval_s1": ("interval", 1, 0), "V1_interval_s4": ("interval", 4, 0),
            "V1_interval_s8": ("interval", 8, 0), "V1_interval_s12": ("interval", 12, 0),
            "V1b_bisect4_s1": ("bisect", 1, 4), "V1b_bisect8_s1": ("bisect", 1, 8),
            "V1c_bisect4_monotone_s1": ("bisect_monotone", 1, 4), "V1c_bisect8_monotone_s1": ("bisect_monotone", 1, 8),
            "V2_linear_s1": ("linear", 1, 0)}
RADII = ["0", "1/64", "1/32", "1/16", "1/8", "1/4", "1/2"]


def inside(x, lo, hi):
    return all(a <= t <= b for t, a, b in zip(x, lo, hi))


def winner_width(g, pl, pu):
    w = max(range(len(g)), key=g.__getitem__)
    return sum(float(pu[w][j] - pl[w][j]) for j in range(len(g)) if j != w) / (len(g) - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--skip-bisect8-balls", action="store_true", default=True)
    ap.add_argument("--variants", help="comma list; default = all except the monotone supplement")
    ap.add_argument("--no-publish", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    out.mkdir(parents=True)
    ctx = load_run(a.run); m, pr = ctx["model"], ctx["fast"]; eta = pr.eta
    dev, val = rows_for(ctx, "dev"), rows_for(ctx, "val")
    topo = load_json(ctx["run"] / "experiment/public/width.json")
    leaves = leaf_boxes(topo)
    result = {"run": str(ctx["run"]), "model_id": m.model_id, "profile_id": pr.profile_id,
              "evidence": "VERIFIED_APPROXIMATION enclosures; ideal polynomial scores; exact strict gate",
              "families": {}}
    rows_out = {}

    def family(name, boxes_with_rows, variants):
        fam = {}
        for v in variants:
            kind, s, dep = VARIANTS[v]
            acc_d = acc_s = n = 0; widths = []; secs = 0.0; calls = 0
            recs = []
            for lo, hi, members in boxes_with_rows:
                if not members:
                    continue
                pl, pu, t = certify(m, pr, lo, hi, kind, s, dep); secs += t; calls += 1
                for rid, x, g, f in members:
                    ad, w, sl = gate(g, pl, pu, eta, "directional")
                    as_, _, _ = gate(g, pl, pu, eta, "symmetric")
                    acc_d += ad; acc_s += as_; n += 1; widths.append(winner_width(g, pl, pu))
                    recs.append(row_record(rid, g, f, ad, w, sl, {"symmetric_accepted": as_, "box_seconds": t}))
            widths.sort()
            fam[v] = {"rows": n, "boxes": calls, "accepted_directional": acc_d, "accepted_symmetric": acc_s,
                      "winner_pair_width_median": widths[len(widths) // 2] if widths else None,
                      "proof_seconds_total": secs, "proof_seconds_per_box": secs / calls if calls else None}
            rows_out[f"{name}/{v}"] = recs
            print(name, v, fam[v], flush=True)
        result["families"][name] = fam

    allv = a.variants.split(",") if a.variants else [v for v in VARIANTS if "monotone" not in v]
    root = (tuple(m.lower), tuple(m.upper))
    family("root/dev", [(root[0], root[1], dev)], allv)
    family("root/val", [(root[0], root[1], val)], allv)
    leafsets = [(lo, hi, [r for r in dev if inside(r[1], lo, hi)]) for _, lo, hi in leaves]
    # rows on a split boundary follow the tree's routing (<= goes left); use lookup to be exact
    routed = {}
    for r in dev:
        routed.setdefault(lookup_bounds(topo, r[1])["path"][-1], []).append(r)
    leafsets = [(lo, hi, routed.get(nid, [])) for nid, lo, hi in leaves]
    family("width_leaves/dev", leafsets, allv)
    for rad in RADII:
        r = F(rad)
        balls = [(tuple(max(lo, t - r) for lo, t in zip(m.lower, row[1])),
                  tuple(min(hi, t + r) for hi, t in zip(m.upper, row[1])), [row]) for row in dev]
        vs = [v for v in allv if not ("bisect8" in v and r != 0 and a.skip_bisect8_balls)]
        family(f"ball_{rad}/dev", balls, vs)

    if a.no_publish:
        save_json(out / "b5_summary.json", result); save_json(out / "b5_rows.private.json", rows_out); return
    # ---- published artifacts for the tightest interval and the linear verifier
    caches = {"dev": score_cache(m, pr, ctx["dev"], ctx["dev_labels"], "ideal",
                                 provenance={"role": "dev", "indices_within_role": ctx["dev_ids"]}),
              "val": ctx["cache"]}
    boxes = node_boxes(topo)
    pubs = {}
    for v in ("V0_interval_s1", "V1_interval_s12", "V2_linear_s1"):
        kind, s, dep = VARIANTS[v]
        nb = {n: certify(m, pr, lo, hi, kind, s, dep)[:2] for n, (lo, hi) in boxes.items()}
        for sign in ("symmetric", "directional"):
            pubs[f"global_{sign}_{v}"] = (global_artifact(m, pr, *nb[0], sign), s)
            pubs[f"width_{sign}_{v}"] = (dense_tree_artifact(m, pr, topo, nb, sign), s)
    pub_summary = {}
    rng = random.Random(20261127)
    for name, (art, s) in pubs.items():
        path = out / "public" / f"{name}.json"; save_json(path, art)
        rc = subprocess.run([sys.executable, "scripts/recheck_public.py", "--model", str(ctx["run"] / "model/model.json"),
                             "--profile", str(ctx["run"] / "model/fast.json"), "--artifact", str(path),
                             "--subdivisions", str(s), "--output", str(out / f"{name}.recheck.private.json")],
                            capture_output=True, text=True)
        entry = {"public_bytes": nbytes(art), "owner_recheck_status": load_json(out / f"{name}.recheck.private.json")["status"],
                 "owner_recheck_subdivisions": s}
        for role in ("dev", "val"):
            rep = evaluate_artifact(art, caches[role])
            entry[role] = {"accepted": rep["n_accepted"], "n": rep["n_attempted"],
                           "accepted_wrong_reference": rep["accepted_wrong_reference"],
                           "approximation_point_violations": rep["approximation_point_violations"]}
        if "V2" in name:
            # Falsification test only (never a bound): random points in every leaf box.
            viol = 0; pts = 0
            for nid, lo, hi in leaf_boxes(art):
                for _ in range(200):
                    x = tuple(lo_ + (hi_ - lo_) * Fraction(rng.randrange(1 << 16), 1 << 16) for lo_, hi_ in zip(lo, hi))
                    b = lookup_bounds(art, x)
                    f = eval_reference(m, x); g = eval_polynomial(m, pr, x)
                    k = len(f)
                    for i in range(k):
                        for j in range(i + 1, k):
                            d = (f[i] - f[j]) - (g[i] - g[j])
                            viol += not (b["pair_lower"][i][j] <= d <= b["pair_upper"][i][j])
                    pts += 1
            entry["sampled_falsification"] = {"points": pts, "pair_violations": viol,
                                              "scope": "random exact points; a test that could refute, never a proof"}
        pub_summary[name] = entry
        print(name, entry, flush=True)
    result["published"] = pub_summary
    save_json(out / "b5_summary.json", result)
    save_json(out / "b5_rows.private.json", rows_out)


if __name__ == "__main__":
    main()
