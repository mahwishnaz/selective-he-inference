#!/usr/bin/env python3
"""Evidence for dependable inference (Document 4 p. 8), from existing runs only (no test data, no new HE runs).

(a) Approximation certificate validation: exact reference f vs exact polynomial g. For every dev and val row of
    the frozen pilots, the signed class-gap residual d_ij = (f_i - f_j) - (g_i - g_j) must lie inside the published
    [L_ij, U_ij] of the row's leaf. Fast profile: root table (global_pair_abs); precise: precise_global. Plus an
    owner recheck (fresh certificate, outward-rounded publication) of both artifacts. CNN: starter audit counters.
(b) Execution error: decoded OpenFHE scores vs the same exact polynomial, per profile and per run scope
    (Stage 2 cold runs, Stage 4 warm campaign, Stage 4/4b live runs, smoke batches). eta, max, exceedances.
(c) Boundary checks: gate slack on real CKKS scores vs observed error, reference ties, constructed strict-margin,
    tie, routing-boundary and out-of-domain cases.
Writes runs/guide/evidence/evidence_summary.json. Run from SelectiveHE/:
  python ../analysis/evidence_audit.py --out runs/guide/evidence
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path.cwd()))
from stage1_lib import load_run  # noqa: E402
from selective_he.artifact import check_scores, lookup_bounds  # noqa: E402
from selective_he.exact import F, load_json, save_json  # noqa: E402
from selective_he.model import Profile, argmax_exact, eval_polynomial, eval_reference  # noqa: E402
from selective_he.verify import verify_box  # noqa: E402

G = Path("runs/guide")
ART = {"fast": "global_pair_abs.json", "precise": "precise_global.json"}


def fl(x):
    return float(x)


def _recheck():
    spec = importlib.util.spec_from_file_location("recheck_public", Path("scripts/recheck_public.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ (a) approximation
def approx_audit(ds):
    ctx = load_run(G / ds)
    m = ctx["model"]
    prof = {"fast": ctx["fast"], "precise": Profile.from_dict(load_json(G / ds / "model/precise.json"))}
    caches = {"fast": load_json(G / ds / "experiment/scores_fast.private.json"),
              "precise": load_json(G / ds / "experiment/scores_precise.private.json")}
    out = {}
    rc = _recheck()
    for p in ("fast", "precise"):
        art = load_json(G / ds / "experiment/public" / ART[p])
        rows = [("val", tuple(F(v) for v in r["x"]), [F(v) for v in r["reference"]], [F(v) for v in r["ideal_polynomial"]])
                for r in caches[p]["records"]]
        rows += [("dev", x, eval_reference(m, x), eval_polynomial(m, prof[p], x)) for x in ctx["dev"]]
        k = m.n_classes
        viol, n_pairs, min_slack, max_abs_d, max_ratio = 0, 0, None, Fraction(0), Fraction(0)
        for role, x, f, g in rows:
            b = lookup_bounds(art, x)
            for i in range(k):
                for j in range(i + 1, k):
                    d = (f[i] - f[j]) - (g[i] - g[j])
                    lo, hi = b["pair_lower"][i][j], b["pair_upper"][i][j]
                    n_pairs += 1
                    viol += not (lo <= d <= hi)
                    s = min(d - lo, hi - d)
                    min_slack = s if min_slack is None else min(min_slack, s)
                    max_abs_d = max(max_abs_d, abs(d))
                    bound = max(-lo, hi)
                    if bound: max_ratio = max(max_ratio, abs(d) / bound)
        # outward rounding: published bound vs a fresh root certificate
        cert = verify_box(m, prof[p])
        b0 = lookup_bounds(art, rows[0][1])
        gaps = [b0["pair_abs"][i][j] - cert.pair_abs[i][j] for i in range(k) for j in range(i + 1, k)]
        rcs = rc.recheck_public(m, prof[p], art, 1)
        ev = load_json(G / ds / "experiment" / (("global_pair_abs" if p == "fast" else "precise") + ".evaluation.private.json"))
        out[p] = {"artifact": ART[p], "artifact_nodes": len(art["nodes"]), "bound_kind": art["bound_kind"],
                  "eta": str(prof[p].eta), "rows": {"val": sum(r[0] == "val" for r in rows), "dev": sum(r[0] == "dev" for r in rows)},
                  "pairs_checked": n_pairs, "violations": viol, "min_slack": fl(min_slack),
                  "max_abs_residual": fl(max_abs_d), "max_residual_over_bound": fl(max_ratio),
                  "max_published_abs_bound": fl(max(b0["pair_abs"][i][j] for i in range(k) for j in range(i + 1, k))),
                  "outward_rounding_min_gap": fl(min(gaps)), "outward_rounding_all_nonnegative": min(gaps) >= 0,
                  "owner_recheck": rcs["status"],
                  "starter_val_audit_point_violations": ev["approximation_point_violations"],
                  "domain_supported_val_rows": sum(_supported(art, r[1]) for r in rows if r[0] == "val")}
    return out


def _supported(art, x):
    try:
        lookup_bounds(art, x); return True
    except (ValueError, TypeError):
        return False


def cnn_counters():
    out = {}
    for p, name in (("fast", "global_pair_abs"), ("precise", "precise")):
        e = load_json(G / "optdigits_cnn/experiment" / f"{name}.evaluation.private.json")
        out[p] = {"val_rows": e["n_attempted"], "starter_val_audit_point_violations": e["approximation_point_violations"],
                  "accepted": e["n_accepted"], "accepted_wrong_reference": e["accepted_wrong_reference"]}
    return out


# ------------------------------------------------------------------ (b) execution
class Exact:
    def __init__(self):
        self.ctx = load_run(G / "optdigits")
        self.prof = {"fast": self.ctx["fast"], "precise": Profile.from_dict(load_json(G / "optdigits/model/precise.json"))}
        self.x = [tuple(F(v) for v in r["x"]) for r in self.ctx["cache"]["records"]]
        self.memo = {}

    def poly(self, p, row):
        if (p, row) not in self.memo:
            self.memo[(p, row)] = eval_polynomial(self.ctx["model"], self.prof[p], self.x[row])
        return self.memo[(p, row)]

    def err(self, p, row, scores):
        return max(abs(F(a) - b) for a, b in zip(scores, self.poly(p, row)))


def scope_add(acc, scope, p, errs, eta):
    s = acc.setdefault(f"{scope}|{p}", {"scope": scope, "profile": p, "eta": fl(eta), "executions": 0, "rows": 0,
                                        "max_error": 0.0, "exceedances": 0})
    s["executions"] += 1; s["rows"] += len(errs)
    s["max_error"] = max(s["max_error"], max(fl(e) for e in errs))
    s["exceedances"] += sum(e > eta for e in errs)


def execution_audit(ex):
    acc = {}
    eta = {p: ex.prof[p].eta for p in ("fast", "precise")}
    # Stage 2 (cold processes; starter `he` and `he-policy`); errors stored exactly in the decoded caches
    for f in sorted(glob.glob(str(G / "stage2/b*/rep*/*/*cache.private.json"))):
        route = Path(f).parent.name
        p = "fast" if (route == "fast_only" or Path(f).name.startswith("fast")) else "precise"
        scope = f"Stage 2 cold, {'policy leg' if route == 'policy' else route.replace('_', '-')}"
        d = load_json(Path(f))
        scope_add(acc, scope, p, [F(r["execution_error"]) for r in d["records"]], eta[p])
    # Stage 4 warm campaign (exact errors recomputed from the saved decoded scores)
    for f in sorted(glob.glob(str(G / "stage4/measure/b*/rep*/records.json"))):
        for r in load_json(Path(f))["records"]:
            sc = load_json(Path(r["result_file"]))["scores"]
            scope = "Stage 4 warm campaign" + (" (warm-up)" if r["phase"] == "warmup" else "")
            scope_add(acc, scope, r["profile"], [ex.err(r["profile"], row, s) for row, s in zip(r["rows"], sc)], eta[r["profile"]])
    # live runs (Stage 4 and 4b)
    for tag, path in (("Stage 4 live", G / "stage4/live/live_runs.json"), ("Stage 4b live", G / "stage4b/live/live_runs.json")):
        for run in load_json(path)["runs"]:
            for b in run["log"]:
                sc = load_json(Path(b["result_file"]))["scores"]
                scope_add(acc, tag, b["stage"], [ex.err(b["stage"], row, s) for row, s in zip(b["rows"], sc)], eta[b["stage"]])
    # smoke batches (not used in any result)
    for f in sorted(glob.glob(str(G / "stage4_smoke/*_*.result.json"))):
        d = load_json(Path(f)); p = d["profile"]
        scope_add(acc, "Stage 4 smoke (unused)", p, [ex.err(p, row, s) for row, s in zip(range(16), d["scores"])], eta[p])
    tot = {}
    for p in ("fast", "precise"):
        xs = [v for v in acc.values() if v["profile"] == p]
        tot[p] = {"executions": sum(v["executions"] for v in xs), "rows": sum(v["rows"] for v in xs),
                  "max_error": max(v["max_error"] for v in xs), "exceedances": sum(v["exceedances"] for v in xs),
                  "eta": fl(eta[p])}
    return {"scopes": list(acc.values()), "total": tot}


# ------------------------------------------------------------------ (c) boundary
def boundary(ex, max_err):
    ctx, x = ex.ctx, ex.x
    art = {"fast": load_json(G / "optdigits/experiment/public/global_pair_abs.json"),
           "precise": load_json(G / "optdigits/experiment/public/precise_global.json")}
    out = {}
    # gate slack on real CKKS scores, Stage 4 campaign repetition 1 (all 128 rows, both profiles)
    d = load_json(G / "stage4/measure/b16/rep1/records.json")
    for p in ("fast", "precise"):
        slacks = []
        for r in d["records"]:
            if r["phase"] != "measure" or r["profile"] != p: continue
            for row, s in zip(r["rows"], load_json(Path(r["result_file"]))["scores"]):
                y = [F(v) for v in s]; c = argmax_exact(y)
                b = lookup_bounds(art[p], x[row]); eta = ex.prof[p].eta
                slacks.append((min(y[c] - y[j] + b["pair_lower"][c][j] - 2 * eta for j in range(len(y)) if j != c), row))
        acc = [s for s, _ in slacks if s > 0]
        out[f"gate_slack_{p}"] = {"rows": len(slacks), "accepted": len(acc),
                                  "min_abs_slack": fl(min(abs(s) for s, _ in slacks)),
                                  "min_positive_slack": fl(min(acc)) if acc else None,
                                  "max_negative_slack": fl(max(s for s, _ in slacks if s <= 0)),
                                  "rows_within_2x_max_observed_error": sum(abs(s) <= 2 * max_err[p] for s, _ in slacks),
                                  "two_x_max_observed_error": 2 * max_err[p]}
    # reference ties and margins on the val rows (exact reference)
    margins = []
    for r in ctx["cache"]["records"]:
        f = sorted((F(v) for v in r["reference"]), reverse=True); margins.append(f[0] - f[1])
    out["reference"] = {"val_rows": len(margins), "unique": sum(r["reference_unique"] for r in ctx["cache"]["records"]),
                        "min_top2_margin": fl(min(margins))}
    # constructed strict-margin and tie tests on val row 1 (a fast-accepted row), root table
    a = art["fast"]; row = 1; b = lookup_bounds(a, x[row]); eta = ex.prof["fast"].eta
    g = list(ex.poly("fast", row)); c = argmax_exact(g); k = len(g)
    # every competitor exactly at the gate threshold: y_c - y_j = -L_cj + 2 eta  ->  must be rejected (strict)
    y_eq = [y if j == c else g[c] + b["pair_lower"][c][j] - 2 * eta for j, y in enumerate(g)]
    eps = Fraction(1, 2 ** 60)
    y_in = [y if j == c else yj - eps for j, (y, yj) in enumerate(zip(g, y_eq))]
    y_tie = list(g); j2 = max((j for j in range(k) if j != c), key=lambda j: g[j]); y_tie[j2] = y_tie[c]
    out["strict_margin_test"] = {
        "row": row, "at_exact_threshold_accepted": check_scores(a, x[row], y_eq)["accepted"],
        "threshold_plus_2^-60_accepted": check_scores(a, x[row], y_in)["accepted"],
        "exact_tie_top2_accepted": check_scores(a, x[row], y_tie)["accepted"],
        "exact_tie_candidate": check_scores(a, x[row], y_tie)["candidate"], "tie_pair": [c, j2],
        "tie_rule": "argmax_exact returns the lowest index among equal maxima; acceptance then still needs "
                    "0 + L_cj > 2 eta for the tied competitor"}
    # out-of-domain
    lo = [F(v) for v in a["domain"]["lower"]]; hi = [F(v) for v in a["domain"]["upper"]]
    xo = list(x[row]); xo[0] = hi[0] + Fraction(1, 16)
    r_out = check_scores(a, xo, g)
    out["out_of_domain"] = {"domain_lower_min": fl(min(lo)), "domain_upper_max": fl(max(hi)),
                            "constructed_reason": r_out["reason"], "constructed_accepted": r_out["accepted"],
                            "val_rows_outside_fast_domain": sum(not _supported(a, xx) for xx in x),
                            "val_rows_outside_precise_domain": sum(not _supported(art["precise"], xx) for xx in x),
                            "policy_rule": "fast-unsupported & precise-supported -> direct to precise (not a retry); "
                                           "neither -> UNSUPPORTED; failed execution -> EXECUTION_FAILURE; all stay in "
                                           "the denominator (starter he_policy)"}
    # tree routing at a split boundary (a Stage 3 compiled tree; the deployed root table has no splits)
    t = load_json(G / "stage3/optdigits/A/deep/b131072_c129/uniform/artifact.json")
    sp = t["nodes"][0]["split"]
    xb = list(x[row]); xb[sp["feature"]] = F(sp["threshold"])
    path = lookup_bounds(t, xb)["path"]
    out["split_boundary"] = {"artifact": "stage3 optdigits deep uniform (129 nodes)", "feature": sp["feature"],
                             "threshold": sp["threshold"], "point_on_threshold_goes_to": "left" if path[1] == sp["left"] else "right",
                             "rule": "x[f] <= t -> left (closed); thresholds are dyadic rationals compared exactly; the "
                                     "left child's certified box is closed at t, so the boundary point is covered",
                             "deployed_root_table_nodes": len(a["nodes"])}
    out["public_sizes_bytes"] = {"fast_artifact": len(json.dumps(a, separators=(",", ":"))),
                                 "precise_artifact": len(json.dumps(art["precise"], separators=(",", ":")))}
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True); a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    approx = {ds: approx_audit(ds) for ds in ("optdigits", "pendigits")}
    approx["optdigits_cnn"] = cnn_counters()
    ex = Exact()
    exe = execution_audit(ex)
    bnd = boundary(ex, {p: exe["total"][p]["max_error"] for p in ("fast", "precise")})
    out = {"schema": "evidence-v1", "approximation": approx, "execution": exe, "boundary": bnd,
           "formal_eta_validated": False,
           "evidence": {"approximation": "VERIFIED_APPROXIMATION (exact rational check of published bounds)",
                        "execution": "EMPIRICAL_HE (observed on executed rows only; no uniform bound proved)",
                        "boundary": "constructed exact checks of the starter gate and lookup (ANALYTIC/unit level)"}}
    save_json(a.out / "evidence_summary.json", out)
    print(json.dumps({"approx": {d: {p: {k: v for k, v in x.items() if k in ("violations", "pairs_checked", "max_residual_over_bound", "owner_recheck", "outward_rounding_all_nonnegative", "starter_val_audit_point_violations")} for p, x in y.items()} for d, y in approx.items()},
                      "exec_total": exe["total"], "boundary": bnd}, indent=1, default=str))


if __name__ == "__main__":
    main()
