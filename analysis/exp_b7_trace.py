#!/usr/bin/env python3
"""B7 — trace one missed and one recovered decision from scores to the public bound.

Missed: a validation input whose ideal fast winner agrees with the reference
and passes the offline pointwise check, but fails the published sparse_bundle
gate (smallest such failing slack is shown, i.e. the closest miss).
Recovered: an input rejected by the starter root certificate (interval, s=1)
but accepted after the single change "Bernstein subdivision s=1 -> s=4" on the
same root box and directional publication (B5, root/val).
For each, every competitor j is listed with decoded gap, published L, the
true discrepancy d (diagnostic only), and slack = gap + L - 2 eta.

Run from SelectiveHE/:
  python ../analysis/exp_b7_trace.py --run runs/guide/optdigits --out runs/guide/stage1/optdigits/b7_trace.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage1_lib import load_run, rows_for, certify  # noqa: E402
from selective_he.exact import F, fs, load_json, save_json  # noqa: E402
from selective_he.artifact import lookup_bounds  # noqa: E402


def trace(rid, x, g, f, L, U, eta):
    w = max(range(len(g)), key=g.__getitem__)
    comp = []
    for j in range(len(g)):
        if j == w:
            continue
        gap = g[w] - g[j]; d = (f[w] - f[j]) - gap
        comp.append({"competitor": j, "decoded_gap": float(gap), "published_L": float(L[w][j]),
                     "published_U": float(U[w][j]), "true_d_diagnostic": float(d),
                     "slack": float(gap + L[w][j] - 2 * eta), "slack_exact": fs(gap + L[w][j] - 2 * eta)})
    comp.sort(key=lambda c: c["slack"])
    return {"id_within_val_role": rid, "winner": w, "reference_winner": max(range(len(f)), key=f.__getitem__),
            "eta": fs(eta), "accepted": all(c["slack"] > 0 for c in comp), "closest_blocking": comp[0]["competitor"],
            "min_slack": comp[0]["slack"], "n_blocking": sum(c["slack"] <= 0 for c in comp), "competitors": comp}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--b5", required=True)
    a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit("refusing to overwrite")
    ctx = load_run(a.run); m, pr = ctx["model"], ctx["fast"]; eta = pr.eta
    rows = {r[0]: r for r in rows_for(ctx, "val")}
    counts = {r["index"]: r for r in load_json(ctx["run"] / "experiment/stage1_counts.private.json")["rows"]}
    art = load_json(ctx["run"] / "experiment/public/sparse_bundle.json")
    out = {"run": str(ctx["run"]), "artifact_id": art["artifact_id"],
           "evidence": "VERIFIED_APPROXIMATION bounds; ideal scores; true d is an offline diagnostic the client never sees"}
    missed = []
    for idx, c in counts.items():
        if c["agree"] and c["pointwise_pass"] and not c["public_pass"]:
            rid = ctx["val_ids"][idx]; _, x, g, f = rows[rid]
            b = lookup_bounds(art, x)
            missed.append(trace(rid, x, g, f, b["pair_lower"], b["pair_upper"], eta))
    missed.sort(key=lambda t: -t["min_slack"])
    out["missed_count_agree_pointwise_not_public"] = len(missed)
    out["missed_closest"] = missed[0] if missed else None
    b5 = load_json(Path(a.b5) / "b5_rows.private.json")
    base = {r["id"]: r for r in b5["root/val/V0_interval_s1"]}
    tight = {r["id"]: r for r in b5["root/val/V1_interval_s4"]}
    rec = [i for i in tight if tight[i]["accepted"] and not base[i]["accepted"]]
    lost = [i for i in base if base[i]["accepted"] and not tight[i]["accepted"]]
    out["recovered_by_s4_ids"] = rec; out["lost_by_s4_ids"] = lost
    root = (tuple(m.lower), tuple(m.upper))
    L0, U0, t0 = certify(m, pr, *root, "interval", 1); L4, U4, t4 = certify(m, pr, *root, "interval", 4)
    out["recovered"] = []
    for i in rec:
        _, x, g, f = rows[i]
        out["recovered"].append({"before_s1": trace(i, x, g, f, L0, U0, eta), "after_s4": trace(i, x, g, f, L4, U4, eta),
                                 "proof_seconds_s1": t0, "proof_seconds_s4": t4})
    save_json(a.out, out)
    if missed:
        mc = missed[0]
        print("missed", mc["id_within_val_role"], "winner", mc["winner"], "closest", mc["closest_blocking"],
              "min_slack", round(mc["min_slack"], 3), "blocking", mc["n_blocking"], "of", len(mc["competitors"]))
    for r in out["recovered"]:
        print("recovered", r["after_s4"]["id_within_val_role"], "slack s1", round(r["before_s1"]["min_slack"], 4),
              "-> s4", round(r["after_s4"]["min_slack"], 4), "closest", r["after_s4"]["closest_blocking"])
    print("lost", lost)


if __name__ == "__main__":
    main()
