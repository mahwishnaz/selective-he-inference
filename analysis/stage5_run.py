#!/usr/bin/env python3
"""Stage 5 — frozen final evaluation (notes/stage05_preregistration.md, Amendments 1-2).

Steps (pre-registration section 4), one sub-command each, plus `all` in the declared order:
  train    1-2  pipeline per (dataset, seed): train the reference, fit profiles, compile on dev (pilot budgets, Arm A)
  freeze   3    low-margin thresholds from the dev role, SHA-256 list of every frozen input; writes FREEZE.json
  ideal    4    exact ideal evaluation on the reporting rows: reference accuracy, agreement ceiling, every method's
                fast gate, precise gate (all three architectures; CNN = ideal polynomial evaluation only, no HE)
  he-full  5    MLPs: every reporting row through the warm OpenFHE harness, fast and precise, b = 16
  timing   6    MLPs: timing campaign (Stage 4 protocol) on the first 128 reporting rows
  gates    7    client gate of every method's artifact on the SAME decoded CKKS scores (offline, never latency)
  des      8    trace-driven simulation of P1, P2, P3, ORACLE_P2, ORACLE_P3 on the seed's own measured pool/outcomes
  live     9    seed 7 only: live wall-clock validation, b = 16, rho = 0.5, W = 30 s
Reporting rows: --role test (all official test rows; only after a verified freeze) or --role val (dry run: the
128-row validation subset of the pilot rule). Any accepted disagreement under the claimed premises writes a
COUNTEREXAMPLE record and exits with status 3 (Handbook 17.2).
Run from SelectiveHE/:
  python ../analysis/stage5_run.py all --root runs/stage5 --role test --seeds 7 8 9
  python ../analysis/stage5_run.py all --root runs/stage5_dryrun --role val --seeds 7 --dry
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import statistics
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path.cwd()))
import stage4_lib as L  # noqa: E402
import stage4_measure as M  # noqa: E402
from stage4_des import metrics  # noqa: E402
from selective_he.cli import _select, run_pipeline  # noqa: E402
from selective_he.exact import F, load_json, save_json  # noqa: E402
from selective_he.experiments import evaluate_artifact, paired_coverage_bootstrap, score_cache  # noqa: E402
from selective_he.model import Model, Profile, argmax_exact, eval_reference  # noqa: E402

DATASETS = ["optdigits", "pendigits", "optdigits_cnn"]
HE_DATASETS = ["optdigits", "pendigits"]          # CNN: ideal polynomial evaluation only, no HE execution
PILOT_CFG = {d: Path(f"configs/{d}_pilot.json") for d in DATASETS}
POLICIES = ["P1", "P2", "P3", "ORACLE_P2", "ORACLE_P3"]
RHOS = [0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.5, 2.0, 3.0]
SIM_SEEDS = [1, 2, 3, 4, 5]
W_PRIMARY, W_SECONDARY = 30.0, 10.0
ROOT_ART, PRECISE_ART = "global_pair_abs.json", "precise_global.json"
FROZEN_CODE = ["../analysis/stage5_run.py", "../analysis/stage4_lib.py", "../analysis/stage4_measure.py",
               "../analysis/stage4_des.py", "../analysis/stage4_live.py", "../analysis/stage1_lib.py",
               "../analysis/stage4_server/build/stage4_server", "MANIFEST.json"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def run_dir(root, ds, seed):
    return Path(root) / ds / f"seed{seed}"


def stop_counterexample(where, info):
    save_json(Path(where) / "COUNTEREXAMPLE.private.json", info)
    print("STOP: accepted disagreement under claimed premises:", where, flush=True)
    sys.exit(3)


# ------------------------------------------------------------------ step 1-2: train + compile
def _train(job):
    root, ds, seed = job
    d = run_dir(root, ds, seed)
    if (d / "experiment/comparison.json").exists():
        return str(d), "exists"
    cfg = load_json(PILOT_CFG[ds]); cfg["training"]["seed"] = seed
    cfg["output"] = str(d)
    d.mkdir(parents=True, exist_ok=True); save_json(d / "config.json", cfg)
    t0 = time.perf_counter()
    run_pipeline(d / "config.json", d)
    return str(d), f"{time.perf_counter() - t0:.1f}s"


def step_train(a):
    jobs = [(a.root, ds, s) for s in a.seeds for ds in DATASETS]
    with Pool(min(len(jobs), 9)) as pool:
        for d, msg in pool.imap_unordered(_train, jobs):
            print("trained", d, msg, flush=True)


# ------------------------------------------------------------------ step 3: freeze
def _dev_margin_threshold(d):
    m = Model.from_dict(load_json(d / "model/model.json"))
    x, _, _, _ = _select(d / "dataset", "dev")
    margins = []
    for row in x.tolist():
        f = sorted(eval_reference(m, tuple(F(v) for v in row)), reverse=True)
        margins.append(f[0] - f[1])
    return statistics.median(margins), len(margins)


def step_freeze(a):
    root = Path(a.root)
    if (root / "FREEZE.json").exists():
        print("already frozen", flush=True); return
    entries, thresholds = {}, {}
    for ds in DATASETS:
        for s in a.seeds:
            d = run_dir(root, ds, s)
            thr, n = _dev_margin_threshold(d)
            thresholds[f"{ds}|{s}"] = {"low_margin_threshold": str(thr), "float": float(thr), "dev_rows": n,
                                       "rule": "median exact reference top-2 margin over the full dev role"}
            files = [d / "config.json", d / "run_manifest.private.json", d / "dataset/manifest.json"]
            files += sorted((d / "model").glob("*.json")) + sorted((d / "experiment/public").glob("*.json"))
            for f in files:
                entries[str(f)] = sha(f)
    save_json(root / "thresholds.json", thresholds); entries[str(root / "thresholds.json")] = sha(root / "thresholds.json")
    for f in FROZEN_CODE:
        entries[f] = sha(f)
    freeze = {"frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "role": a.role, "seeds": a.seeds,
              "datasets": DATASETS, "he_datasets": HE_DATASETS, "files": entries,
              "statement": "reporting rows are opened only after this file is written and re-verified"}
    save_json(root / "FREEZE.json", freeze)
    (root / "SHA256SUMS.freeze").write_text("".join(f"{h}  {p}\n" for p, h in sorted(entries.items())))
    print("frozen", len(entries), "files", flush=True)


def verify_freeze(root):
    fz = load_json(Path(root) / "FREEZE.json")
    bad = [p for p, h in fz["files"].items() if sha(p) != h]
    if bad:
        raise SystemExit(f"FREEZE verification failed: {bad[:5]}")
    return fz


# ------------------------------------------------------------------ reporting rows
def reporting_rows(root, d, role):
    """Open the reporting rows. Test rows only after a verified freeze."""
    verify_freeze(root)
    if role == "test":
        x, y, _, ids = _select(d / "dataset", "test")
    else:
        x, y, _, ids = _select(d / "dataset", "val", 128, 101)
    return [tuple(F(v) for v in r) for r in x.tolist()], [int(v) for v in y.tolist()], ids


def he_context(root, ds, seed, role):
    """A stage4_lib-compatible context. ctx['val_x'] holds the REPORTING rows, followed by 16 val rows that are
    used only for the discarded warm-up batches (indices n .. n+15)."""
    d = run_dir(root, ds, seed)
    xs, ys, ids = reporting_rows(root, d, role)
    m = Model.from_dict(load_json(d / "model/model.json"))
    prof = {p: Profile.from_dict(load_json(d / f"model/{p}.json")) for p in ("fast", "precise")}
    wx, _, _, _ = _select(d / "dataset", "val", 16, 202)
    ideal = load_json(d / "stage5/ideal/scores_fast.private.json")
    ref = [r["reference_winner"] if r["reference_unique"] else None for r in ideal["records"]]
    ctx = {"model": m, "fast": prof["fast"], "precise": prof["precise"], "profiles": prof,
           "artifact": {"fast": load_json(d / "experiment/public" / ROOT_ART),
                        "precise": load_json(d / "experiment/public" / PRECISE_ART)},
           "val_x": xs + [tuple(F(v) for v in r) for r in wx.tolist()], "val_ref": ref + [None] * 16,
           "n_report": len(xs), "labels": ys, "ids": ids, "dir": d}
    return ctx


# ------------------------------------------------------------------ step 4: ideal evaluation
def _ideal(job):
    root, ds, seed, role = job
    d = run_dir(root, ds, seed); out = d / "stage5/ideal"
    if (out / "summary.json").exists():
        return str(d), "exists"
    out.mkdir(parents=True, exist_ok=True)
    xs, ys, ids = reporting_rows(root, d, role)
    m = Model.from_dict(load_json(d / "model/model.json"))
    prof = {p: Profile.from_dict(load_json(d / f"model/{p}.json")) for p in ("fast", "precise")}
    t0 = time.perf_counter()
    caches = {p: score_cache(m, prof[p], xs, ys, "ideal", provenance={"role": role, "indices_within_role": ids})
              for p in ("fast", "precise")}
    for p, c in caches.items():
        save_json(out / f"scores_{p}.private.json", c)
    arts = sorted(f for f in (d / "experiment/public").glob("*.json") if not f.name.endswith(".private.json"))
    summ = {"role": role, "n": len(xs), "methods": {}}
    for f in arts:
        art = load_json(f)
        p = "precise" if f.name == PRECISE_ART else "fast"
        ev = evaluate_artifact(art, caches[p]); save_json(out / f"eval_{f.stem}.private.json", ev)
        summ["methods"][f.stem] = {k: ev[k] for k in ("n_attempted", "n_accepted", "n_supported", "accepted_wrong_reference",
                                                       "approximation_point_violations", "public_bytes", "tree_nodes",
                                                       "reference_ties")}
        if ev["accepted_wrong_reference"]:
            stop_counterexample(out, {"step": "ideal", "artifact": str(f), "report": {k: v for k, v in ev.items() if k != "outcomes"}})
    rec = caches["fast"]["records"]
    summ["reference_accuracy"] = sum(r["reference_winner"] == r["label"] for r in rec) / len(rec)
    summ["reference_ties"] = sum(not r["reference_unique"] for r in rec)
    summ["fast_agreement_ceiling"] = sum(r["reference_unique"] and r["returned_winner"] == r["reference_winner"]
                                         for r in rec) / len(rec)
    summ["seconds"] = time.perf_counter() - t0
    save_json(out / "summary.json", summ)
    return str(d), f"{summ['seconds']:.0f}s"


def step_ideal(a):
    jobs = [(a.root, ds, s, a.role) for s in a.seeds for ds in DATASETS]
    with Pool(min(len(jobs), 9)) as pool:
        for d, msg in pool.imap_unordered(_ideal, jobs):
            print("ideal", d, msg, flush=True)


# ------------------------------------------------------------------ step 5: full HE pass
def step_he_full(a, ds, seed):
    ctx = he_context(a.root, ds, seed, a.role)
    out = ctx["dir"] / "stage5/he_full"
    if (out / "records.json").exists():
        print("he-full exists", out, flush=True); return
    n = ctx["n_report"]
    srv = L.WarmServer(ctx, 16, out)
    recs = []
    try:
        warm = list(range(n, n + 16))
        recs += [M.batch_record(ctx, srv, p, warm, "warmup") for p in ("fast", "precise")]
        for j in range((n + 15) // 16):
            rows = list(range(16 * j, min(16 * j + 16, n)))
            order = ("fast", "precise") if j % 2 == 0 else ("precise", "fast")
            for p in order:
                r = M.batch_record(ctx, srv, p, rows, "measure"); recs.append(r)
                for i, acc in enumerate(r["accepted"]):
                    if acc and ctx["val_ref"][rows[i]] is not None and not r["agrees"][i] and not r["exceeds_eta"][i]:
                        save_json(out / "records.partial.json", {"records": recs})
                        stop_counterexample(out, {"step": "he-full", "profile": p, "row": rows[i], "record": r})
    finally:
        srv.close()
    save_json(out / "records.json", {"ds": ds, "seed": seed, "role": a.role, "n": n, "ready": srv.ready,
                                     "model_exports": srv.export, "records": recs})
    print(time.strftime("%H:%M:%S"), "he-full done", ds, seed, flush=True)


# ------------------------------------------------------------------ step 6: timing campaign
def step_timing(a, ds, seed):
    ctx = he_context(a.root, ds, seed, a.role)
    out = ctx["dir"] / "stage5/timing"
    reps = 1 if a.dry else 5
    for rep in range(1, reps + 1):
        for b in (16, 1):
            M.run_rep(ctx, b, rep, out)
    print(time.strftime("%H:%M:%S"), "timing done", ds, seed, flush=True)


# ------------------------------------------------------------------ step 7: every artifact on the decoded scores
def outcomes_from_full(d):
    full = load_json(d / "stage5/he_full/records.json")
    oc = {"fast": {}, "precise": {}}
    scores = {"fast": {}, "precise": {}}
    for r in full["records"]:
        if r["phase"] != "measure": continue
        sc = load_json(Path(r["result_file"]))["scores"]
        for i, row in enumerate(r["rows"]):
            oc[r["profile"]][row] = {"accepted": r["accepted"][i], "candidate": r["candidate"][i], "agrees": r["agrees"][i]}
            scores[r["profile"]][row] = sc[i]
    return oc, scores, full


def step_gates(a, ds, seed):
    d = run_dir(a.root, ds, seed); out = d / "stage5/gates_decoded"
    if (out / "summary.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    xs, ys, ids = reporting_rows(a.root, d, a.role)
    m = Model.from_dict(load_json(d / "model/model.json"))
    prof = {p: Profile.from_dict(load_json(d / f"model/{p}.json")) for p in ("fast", "precise")}
    _, scores, _ = outcomes_from_full(d)
    caches = {p: score_cache(m, prof[p], xs, ys, "decoded", decoded_scores=[scores[p][i] for i in range(len(xs))],
                             provenance={"backend": "OpenFHE warm harness (stage 5 full pass)", "role": a.role,
                                         "indices_within_role": ids}) for p in ("fast", "precise")}
    summ = {"methods": {}}
    for f in sorted(f for f in (d / "experiment/public").glob("*.json") if not f.name.endswith(".private.json")):
        p = "precise" if f.name == PRECISE_ART else "fast"
        ev = evaluate_artifact(load_json(f), caches[p]); save_json(out / f"eval_{f.stem}.private.json", ev)
        summ["methods"][f.stem] = {k: ev[k] for k in ("n_attempted", "n_accepted", "n_supported", "accepted_wrong_reference",
                                                       "execution_eta_exceedances", "observed_max_execution_error_float",
                                                       "approximation_point_violations", "public_bytes", "tree_nodes")}
        if ev["accepted_wrong_reference"]:
            stop_counterexample(out, {"step": "gates", "artifact": str(f), "report": {k: v for k, v in ev.items() if k != "outcomes"}})
    save_json(out / "summary.json", summ)


def step_paired(a, ds, seed):
    """Paired coverage within the seed: every fast method vs the root and vs global_pair_interval (ideal and decoded)."""
    d = run_dir(a.root, ds, seed)
    out = {}
    for kind, sub in (("ideal", "stage5/ideal"), ("decoded", "stage5/gates_decoded")):
        if not (d / sub).exists(): continue
        evs = {f.name[5:-13]: load_json(f) for f in sorted((d / sub).glob("eval_*.private.json"))
               if not f.name.startswith("eval_precise")}
        for base in ("global_pair_abs", "global_pair_interval"):
            if base not in evs: continue
            for mth, ev in evs.items():
                if mth == base: continue
                a_ = [o["accepted"] for o in ev["outcomes"]]; b_ = [o["accepted"] for o in evs[base]["outcomes"]]
                bs = paired_coverage_bootstrap(ev, evs[base], seed=123, repetitions=2000 if not a.dry else 200)
                out[f"{kind}|{mth}|{base}"] = {"discordant_method_only": sum(x and not y for x, y in zip(a_, b_)),
                                               "discordant_base_only": sum(y and not x for x, y in zip(a_, b_)), **bs}
    save_json(d / "stage5/paired.json", out)


# ------------------------------------------------------------------ step 8: simulation
_SIM = {}


def _sim_init(pools, oc, n):
    _SIM.update(pools=pools, oc=oc, n=n)


def simulate(policy, b, W, arrivals, rows, draw_seed, pools=None, oc=None):
    pools = pools or _SIM["pools"]; oc = oc or _SIM["oc"]
    rng = random.Random(draw_seed); clock = L.VirtualClock()
    oracle = L.POLICIES[policy]["gate"] == "oracle"

    def execute(stage, rids):
        rec = rng.choice(pools[(stage, b)])
        clock.advance(rec["service_seconds"])
        outs = [oc[stage][rows[r]] for r in rids]
        acc = [o["agrees"] if (oracle and stage == "fast") else o["accepted"] for o in outs]
        return acc, {"service_seconds": rec["service_seconds"], "server_seconds": rec["server_seconds"],
                     "bytes": rec["bytes"]["input_ciphertexts_total"] + rec["bytes"]["output_ciphertexts_total"],
                     "detail": [{"candidate": o["candidate"], "agrees": o["agrees"]} for o in outs]}
    final, log, extra = L.run_policy(policy, b, W, arrivals, rows, execute, clock)
    return final, log, extra


def _sim_job(job):
    policy, b, W, rho, seed, Pbar = job
    lam = rho * b / Pbar
    arrivals, rows = L.make_stream(seed, 1, lam, n_rows=_SIM["n"])
    final, log, extra = simulate(policy, b, W, arrivals, rows, 10_000 + seed)
    mm = metrics(final, log, extra, len(rows))
    mm.pop("accepted_rows", None)
    lat = [f["latency"] for f in final]
    return {"policy": policy, "b": b, "W": W, "rho": rho, "seed": seed, "lambda": lam, **mm,
            "raw_latency_sha256": hashlib.sha256(json.dumps(lat).encode()).hexdigest(), "raw_latency": lat}


def campaign_pools(d):
    pools = {}
    for f in sorted((d / "stage5/timing").glob("b*/rep*/records.json")):
        dd = load_json(f)
        for r in dd["records"]:
            if r["phase"] == "measure":
                pools.setdefault((r["profile"], dd["b"]), []).append(r)
    return pools


def step_des(a, ds, seed):
    d = run_dir(a.root, ds, seed); out = d / "stage5/des"
    if (out / "des_rows.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    pools = campaign_pools(d); oc, _, full = outcomes_from_full(d)
    n = full["n"]
    Pbar = {b: statistics.mean(r["service_seconds"] for r in pools[("precise", b)]) for b in (1, 16)}
    rhos, seeds = ([0.5, 1.5], [1]) if a.dry else (RHOS, SIM_SEEDS)
    jobs = [(p, 16, W, r, s, Pbar[16]) for p in POLICIES for W in (W_PRIMARY, W_SECONDARY) for r in rhos for s in seeds]
    jobs += [(p, 1, 0.0, r, s, Pbar[1]) for p in POLICIES for r in rhos for s in seeds]
    with Pool(20, initializer=_sim_init, initargs=(pools, oc, n)) as pool:
        rows = pool.map(_sim_job, jobs)
    import numpy as np
    lat = {f"{r['policy']}|{r['b']}|{r['W']}|{r['rho']}|{r['seed']}": np.asarray(r.pop("raw_latency"), dtype=np.float64)
           for r in rows}
    np.savez_compressed(out / "raw_latency.private.npz", **lat)
    save_json(out / "des_rows.json", {"Pbar": Pbar, "n": n, "rows": rows,
                                      "evidence": "COST-SIM on this seed's measured warm batches and CKKS outcomes"})
    print(time.strftime("%H:%M:%S"), "des done", ds, seed, len(rows), flush=True)


# ------------------------------------------------------------------ step 9: live validation (seed 7)
def step_live(a, ds, seed):
    import stage4_live as LV
    d = run_dir(a.root, ds, seed); out = d / "stage5/live"
    if (out / "live_runs.json").exists():
        return
    ctx = he_context(a.root, ds, seed, a.role)
    pools = campaign_pools(d); oc, _, full = outcomes_from_full(d)
    Pbar = statistics.mean(r["service_seconds"] for r in pools[("precise", 16)])
    lam = 0.5 * 16 / Pbar
    nreq = 32 if a.dry else 128
    arrivals, rows = L.make_stream(1, 1, lam, n_rows=full["n"])
    arrivals, rows = arrivals[:nreq], rows[:nreq]
    runs = []
    for pol in ["P1", "P2", "P3", "ORACLE_P3"]:
        print(time.strftime("%H:%M:%S"), "live start", ds, pol, flush=True)
        r = LV.live_run(ctx, pol, arrivals, rows, out / pol, W_PRIMARY)
        runs.append(r)
        if r["metrics"]["accepted_wrong_reference"] and pol in ("P1", "P2", "P3"):
            save_json(out / "live_runs.partial.json", {"runs": runs})
            stop_counterexample(out, {"step": "live", "policy": pol})
    save_json(out / "live_runs.json", {"b": 16, "rho": 0.5, "lambda": lam, "W": W_PRIMARY, "seed": 1, "n_requests": nreq,
                                       "runs": runs, "evidence": "COST (real wall clock, one host), EMPIRICAL_HE"})
    val = []
    for r in runs:
        sims = [metrics(*simulate(r["policy"], 16, W_PRIMARY, arrivals, rows, 20_000 + k, pools, oc), nreq)
                for k in range(200)]
        pred = {k: statistics.mean(s[k] for s in sims) for k in ("latency_mean", "latency_p95", "throughput")}
        obs = {k: r["metrics"][k] for k in pred}
        err = {k: (pred[k] - obs[k]) / obs[k] for k in pred}
        val.append({"policy": r["policy"], "predicted": pred, "observed": obs, "relative_error": err,
                    "pass": abs(err["latency_mean"]) <= .10 and abs(err["latency_p95"]) <= .10 and abs(err["throughput"]) <= .05})
    save_json(out / "des_validation.json", {"criterion": "mean/p95 within 10%, throughput within 5%", "replicates": 200,
                                            "results": val})
    print(time.strftime("%H:%M:%S"), "live done", ds, seed, [(v["policy"], v["pass"]) for v in val], flush=True)


# ------------------------------------------------------------------ orchestration
def step_all(a):
    step_train(a)
    step_freeze(a)
    verify_freeze(a.root)
    print(time.strftime("%H:%M:%S"), "FREEZE verified; opening reporting rows:", a.role, flush=True)
    step_ideal(a)
    for s in a.seeds:                       # HE steps one at a time, OptDigits then PenDigits per seed
        for ds in HE_DATASETS:
            step_he_full(a, ds, s)
            step_timing(a, ds, s)
    if 7 in a.seeds:
        for ds in HE_DATASETS:
            step_live(a, ds, 7)
    for s in a.seeds:
        for ds in HE_DATASETS:
            step_gates(a, ds, s)
            step_des(a, ds, s)
        for ds in DATASETS:
            step_paired(a, ds, s)
    print(time.strftime("%H:%M:%S"), "ALL_DONE", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["train", "freeze", "ideal", "he-full", "timing", "gates", "paired", "des", "live", "all"])
    ap.add_argument("--root", required=True); ap.add_argument("--role", choices=["val", "test"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--ds", choices=DATASETS); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if a.role == "test" and a.dry:
        raise SystemExit("a dry run must use --role val")
    if a.role == "val" and "dryrun" not in a.root:
        raise SystemExit("val-role runs must go to a *dryrun* root, never the Stage 5 root")
    if a.role == "test" and a.seeds != [7, 8, 9]:
        raise SystemExit("Stage 5 test runs use the frozen seeds 7 8 9")
    Path(a.root).mkdir(parents=True, exist_ok=True)
    one = {"he-full": step_he_full, "timing": step_timing, "gates": step_gates, "paired": step_paired,
           "des": step_des, "live": step_live}
    if a.step == "all": step_all(a)
    elif a.step in ("train", "freeze", "ideal"): {"train": step_train, "freeze": step_freeze, "ideal": step_ideal}[a.step](a)
    else:
        for s in a.seeds: one[a.step](a, a.ds, s)


if __name__ == "__main__":
    main()
