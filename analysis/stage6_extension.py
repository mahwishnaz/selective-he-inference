#!/usr/bin/env python3
"""Stage 6 extension (pre-registered, secondary): the linear class-gap verifier
(Stage 1 B5 V2) on the dev-selected configuration of each design and dataset.
Selection: highest dev directional pass count within the 1 MiB budget, ties to
fewer bytes; read from stage6_summary.json. One change: the verifier.

Run from SelectiveHE/:
  python ../analysis/stage6_extension.py --summary runs/guide/stage6/stage6_summary.json \
      --out runs/guide/stage6/extension_linear.json --workers 20
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path.cwd()))
import stage6_probe as s6  # noqa: E402
from stage1_lib import rows_for, certify, gate  # noqa: E402
from selective_he.exact import F, load_json, save_json  # noqa: E402


def select(configs, ds, design):
    c = [r for r in configs if r["dataset"] == ds and r["design"] == design and r["within_budget"]]
    return sorted(c, key=lambda r: (-r["dev"]["accepted_directional"], r["bytes"]))[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--posthoc", action="store_true",
                    help="POST HOC (not pre-registered): largest in-budget configurations, PCA depth 8 and anchors k=256, r=1/8 and 1/4")
    a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    summ = load_json(a.summary)
    pool = ProcessPoolExecutor(a.workers)
    out = {"verifier": "linear class-gap bound intersected with the interval bound (Stage 1 B5 V2), s = 1",
           "selection": "highest dev directional count within budget, ties fewer bytes", "rows": []}
    for ds in s6.DATASETS:
        c = s6.ctx_for(ds); m, p = c["model"], c["fast"]; eta = p.eta
        dev = rows_for(c, "dev"); val = rows_for(c, "val"); valall = s6.scored(m, p, c["valall"])
        root_lin = certify(m, p, m.lower, m.upper, "linear", 1)[:2]
        root = s6.round_pub(*root_lin)
        out["rows"].append({"dataset": ds, "design": "root", "verifier": "linear",
                            "dev": s6.evaluate(dev, lambda x: root, eta), "val": s6.evaluate(val, lambda x: root, eta),
                            "valall": s6.evaluate(valall, lambda x: root, eta)})
        if a.posthoc:
            out["selection"] = "POST HOC, chosen after seeing the interval results: largest in-budget configurations"
            picks = [r for r in summ["configs"] if r["dataset"] == ds and (
                (r["design"] == "pca" and r["depth"] == 8) or
                (r["design"] == "anchor" and r["k"] == 256 and r["radius"] in ("1/8", "1/4")))]
        else:
            picks = [select(summ["configs"], ds, d) for d in ("pca", "anchor")]
        for sel in picks:
            design = sel["design"]
            t0 = time.perf_counter()
            if design == "pca":
                depth = sel["depth"]
                dirs, nodes = s6.build_pca_tree(c, depth)
                res = list(pool.map(s6._pca_node_job, [(ds, depth, n["id"], "linear") for n in nodes], chunksize=4))
                ncert = {nid: b for nid, b, _ in res}; ptime = sum(t for _, _, t in res)
                cache = {}

                def bfor(x):
                    path = s6.route_pca(nodes, dirs, x, depth)
                    if path[-1] not in cache:
                        b = root_lin
                        for nid in path[1:]:
                            b = s6.intersect(b, ncert[nid])
                        cache[path[-1]] = s6.round_pub(*b)
                    return cache[path[-1]]
                params = {"depth": depth}
            else:
                idx = s6.kmeans_anchors(c["train_f"], sel["k"]) if sel["k"] != "all" else list(range(len(c["train"])))
                assert len(idx) == sel["anchors"]
                res = list(pool.map(s6._anchor_box_job, [(ds, i, sel["radius"], "linear") for i in idx], chunksize=16))
                bx = {i: s6.round_pub(*s6.intersect(root_lin, b)) for i, b, _ in res}; ptime = sum(t for _, _, t in res)
                anchors_f = c["train_f"][idx]; r_f = float(F(sel["radius"]))

                def bfor(x):
                    j = s6.route_anchor(anchors_f, r_f, np.array([float(v) for v in x]))
                    return root if j is None else bx[idx[j]]
                params = {"k": sel["k"], "radius": sel["radius"]}
            rec = {"dataset": ds, "design": design, "verifier": "linear", **params,
                   "interval_val": sel["val"]["accepted_directional"], "interval_dev": sel["dev"]["accepted_directional"],
                   "bytes_interval_artifact": sel["bytes"], "proof_seconds": ptime,
                   "dev": s6.evaluate(dev, bfor, eta), "val": s6.evaluate(val, bfor, eta),
                   "valall": s6.evaluate(valall, bfor, eta), "seconds": time.perf_counter() - t0}
            out["rows"].append(rec)
            print({k: v for k, v in rec.items() if k not in ("dev", "valall")}, flush=True)
    pool.shutdown()
    save_json(a.out, out)


if __name__ == "__main__":
    main()
