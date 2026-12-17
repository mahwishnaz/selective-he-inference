#!/usr/bin/env python3
"""B4 — bound representation: symmetric vs directional from the SAME intervals.

Fixed: frozen model, fast profile, interval verifier (subdivisions=1),
bound_bits=20, development/validation rows of the pilot run, region topology.
Varied: only the publication form (pair_abs vs pair_interval).
Regions: (a) the root box (global); (b) the starter's 31-node width-priority
tree, reused verbatim, dense all-pairs leaves (regional directional is the
extension to the starter).

Run from SelectiveHE/:
  python ../analysis/exp_b4_representation.py --run runs/guide/optdigits --out runs/guide/stage1/optdigits/b4
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage1_lib import (load_run, rows_for, certify, gate, row_record, global_artifact,  # noqa: E402
                        dense_tree_artifact, node_boxes, nbytes)
from selective_he.exact import F, load_json, save_json  # noqa: E402
from selective_he.experiments import score_cache, evaluate_artifact  # noqa: E402
from selective_he.artifact import lookup_bounds  # noqa: E402


def evaluate_rows(ctx, art, role, proof_seconds):
    eta = ctx["fast"].eta
    out = []
    for rid, x, g, f in rows_for(ctx, role):
        b = lookup_bounds(art, x)
        acc, w, sl = gate(g, b["pair_lower"], b["pair_upper"], eta, "directional")  # gate on published values
        out.append(row_record(rid, g, f, acc, w, sl, {"path": b["path"],
                   "proof_seconds_on_path": sum(proof_seconds.get(n, 0.0) for n in b["path"])}))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True); p.add_argument("--out", required=True)
    p.add_argument("--topology", default="width")
    a = p.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    out.mkdir(parents=True)
    ctx = load_run(a.run); m, pr = ctx["model"], ctx["fast"]
    pub = ctx["run"] / "experiment/public"
    dev_cache = score_cache(m, pr, ctx["dev"], ctx["dev_labels"], "ideal",
                            provenance={"role": "dev", "indices_within_role": ctx["dev_ids"]})
    caches = {"dev": dev_cache, "val": ctx["cache"]}

    topo = load_json(pub / f"{a.topology}.json")
    boxes = node_boxes(topo)
    node_bounds, secs = {}, {}
    for n, (lo, hi) in sorted(boxes.items()):
        pl, pu, s = certify(m, pr, lo, hi, "interval", 1)
        node_bounds[n] = (pl, pu); secs[n] = s
    arts = {
        "global_symmetric": global_artifact(m, pr, *node_bounds[0], "symmetric"),
        "global_directional": global_artifact(m, pr, *node_bounds[0], "directional"),
        f"{a.topology}_symmetric": dense_tree_artifact(m, pr, topo, node_bounds, "symmetric"),
        f"{a.topology}_directional": dense_tree_artifact(m, pr, topo, node_bounds, "directional"),
    }
    # Reproduction checks against the starter's own artifacts (same intervals).
    checks = {
        "global_symmetric==starter global_pair_abs": arts["global_symmetric"]["artifact_id"] == load_json(pub / "global_pair_abs.json")["artifact_id"],
        "global_directional==starter global_pair_interval": arts["global_directional"]["artifact_id"] == load_json(pub / "global_pair_interval.json")["artifact_id"],
        f"{a.topology}_symmetric==starter {a.topology}": arts[f"{a.topology}_symmetric"]["artifact_id"] == topo["artifact_id"],
    }
    summary = {"run": str(ctx["run"]), "model_id": m.model_id, "profile_id": pr.profile_id,
               "verifier": "interval, subdivisions=1", "bound_bits": 20, "topology": a.topology,
               "topology_nodes": len(topo["nodes"]), "reproduction_checks": checks,
               "proof_seconds_total": sum(secs.values()), "proof_calls": len(secs),
               "evidence": "VERIFIED_APPROXIMATION bounds; ideal polynomial scores; exact gate", "variants": {}}
    per_row = {}
    for name, art in arts.items():
        save_json(out / "public" / f"{name}.json", art)
        rec = subprocess.run([sys.executable, "scripts/recheck_public.py", "--model", str(ctx["run"] / "model/model.json"),
                              "--profile", str(ctx["run"] / "model/fast.json"), "--artifact", str(out / "public" / f"{name}.json"),
                              "--output", str(out / f"{name}.recheck.private.json")], capture_output=True, text=True)
        v = {"public_bytes": nbytes(art), "nodes": len(art["nodes"]), "owner_recheck_exit": rec.returncode,
             "owner_recheck_status": load_json(out / f"{name}.recheck.private.json")["status"]}
        for role in ("dev", "val"):
            report = evaluate_artifact(art, caches[role])  # starter evaluator incl. pointwise audit
            rows = evaluate_rows(ctx, art, role, secs if "global" not in name else {0: secs[0]})
            if sum(r["accepted"] for r in rows) != report["n_accepted"]:
                raise AssertionError("analysis gate disagrees with the starter evaluator")
            v[role] = {"n": report["n_attempted"], "accepted": report["n_accepted"],
                       "accepted_wrong_reference": report["accepted_wrong_reference"],
                       "approximation_point_violations": report["approximation_point_violations"]}
            per_row[(name, role)] = rows
        summary["variants"][name] = v
    # gained / lost inputs between representations on the same regions
    for scope in ("global", a.topology):
        for role in ("dev", "val"):
            s = {r["id"]: r for r in per_row[(f"{scope}_symmetric", role)]}
            d = {r["id"]: r for r in per_row[(f"{scope}_directional", role)]}
            gained = [i for i in d if d[i]["accepted"] and not s[i]["accepted"]]
            lost = [i for i in d if s[i]["accepted"] and not d[i]["accepted"]]
            summary.setdefault("directional_vs_symmetric", {})[f"{scope}/{role}"] = {
                "gained_ids": gained, "lost_ids": lost,
                "gained_records": [d[i] for i in gained],
                "median_min_slack_symmetric": sorted(r["min_slack_float"] for r in s.values())[len(s) // 2],
                "median_min_slack_directional": sorted(r["min_slack_float"] for r in d.values())[len(d) // 2]}
    save_json(out / "b4_summary.json", summary)
    save_json(out / "b4_rows.private.json", {f"{k[0]}/{k[1]}": v for k, v in per_row.items()})
    print(json.dumps({k: v for k, v in summary.items() if k != "directional_vs_symmetric"}, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "gained_records"}
                      for k, v in summary["directional_vs_symmetric"].items()}, indent=1))


if __name__ == "__main__":
    main()
