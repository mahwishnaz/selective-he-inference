#!/usr/bin/env python3
"""Review round 1, X7 timing controls [COST] (notes/review_round_1_preregistration.md).
(a) b = 128: one warm server with 128 slots; 4 repetitions x (fast, precise) on all 128 validation rows.
(b) zero-weight control: the OptDigits model export with every exactly-zero entry of w1 and w2 replaced by
    2^-30 (export file only; reference, profiles and gates unchanged; outputs not gated); b = 16,
    2 repetitions x 8 batches x (fast, precise), alternating order as in Stage 4.
Run from SelectiveHE/:  python ../analysis/review1_timing.py --out runs/guide/review1/timing
"""
from __future__ import annotations
import argparse, sys, time, platform
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path.cwd()))
import stage4_lib as L  # noqa: E402
from selective_he.exact import save_json  # noqa: E402

TINY = "9.31322574615478515625e-10"  # 2^-30
_orig_export = L.export_model


def _export_nonzero(model, profile, path):
    meta = _orig_export(model, profile, path)
    lines = Path(path).read_text().splitlines()
    d, h, k, _ = map(int, lines[1].split())
    weight_lines = list(range(2, 2 + h)) + list(range(2 + h + 1, 2 + h + 1 + k))   # w1 rows, w2 rows
    replaced = 0
    for i in weight_lines:
        toks = lines[i].split()
        new = []
        for t in toks:
            if float(t) == 0.0:
                new.append(TINY); replaced += 1
            else:
                new.append(t)
        lines[i] = " ".join(new)
    Path(path).write_text("\n".join(lines) + "\n", encoding="ascii")
    meta = dict(meta); meta["zero_weights_replaced"] = replaced
    return meta


def rec(srv, profile, rows, phase):
    t0 = time.perf_counter(); r = srv.run(profile, rows); S = time.perf_counter() - t0
    return {"phase": phase, "profile": profile, "n": len(rows), "service_seconds": S,
            "server_seconds": sum(v for kk, v in r["timings_seconds"].items()
                                  if kk in ("server_deserialize_inputs", "server_evaluate", "server_serialize_outputs")),
            "timings": r["timings_seconds"], "bytes": r["serialized_bytes"], "parameters": r["parameters"]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True); a = ap.parse_args()
    if a.out.exists():
        raise SystemExit("refusing to overwrite")
    ctx = L.load_context()
    result = {"host": platform.node(), "evidence": "COST (warm batches, one host, single thread)", "parts": {}}
    # (a) b = 128
    recs = []
    srv = L.WarmServer(ctx, 128, a.out / "b128")
    try:
        rows = list(range(128))
        recs += [rec(srv, p, rows, "warmup") for p in ("fast", "precise")]
        for rep in range(4):
            order = ("fast", "precise") if rep % 2 == 0 else ("precise", "fast")
            recs += [rec(srv, p, rows, "measure") for p in order]
            print(time.strftime("%H:%M:%S"), "b128 rep", rep, flush=True)
    finally:
        srv.close()
    result["parts"]["b128"] = {"ready": srv.ready, "records": recs}
    # (b) zero-weight control, b = 16
    L.export_model = _export_nonzero
    recs = []
    for rep in (1, 2):
        srv = L.WarmServer(ctx, 16, a.out / f"nonzero_b16_rep{rep}")
        try:
            recs += [rec(srv, p, list(range(16)), "warmup") for p in ("fast", "precise")]
            for j in range(8):
                rows = list(range(16 * j, 16 * j + 16))
                order = ("fast", "precise") if (j + rep) % 2 == 0 else ("precise", "fast")
                recs += [dict(rec(srv, p, rows, "measure"), rep=rep) for p in order]
        finally:
            srv.close()
        result["parts"].setdefault("nonzero_b16", {"exports": srv.export, "ready": []})["ready"].append(srv.ready)
        print(time.strftime("%H:%M:%S"), "nonzero rep", rep, flush=True)
    result["parts"]["nonzero_b16"]["records"] = recs
    L.export_model = _orig_export
    save_json(a.out / "timing.json", result)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
