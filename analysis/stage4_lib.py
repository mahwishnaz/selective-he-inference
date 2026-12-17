"""Stage 4 shared code: warm CKKS server client, client gates, and the batch scheduler.

The scheduler (`run_policy`) is used unchanged by the trace-driven discrete-event simulation
(virtual clock, sampled service times) and by the real wall-clock runs (real clock, real warm
OpenFHE batches), so the live run validates the timing model, not a second copy of the policy logic.

Policies (declared in notes/stage04_preregistration.md):
  P1      always precise, precise gate (starter check_scores on the precise artifact)
  P2      selective, batch-local retries: failed rows of a fast batch are run as one precise batch
          immediately after it (starter behaviour; R once per retry batch)
  P3      selective, pooled retries: failed rows enter a retry queue; a precise batch is dispatched when
          the queue holds b rows or its oldest row has waited W seconds (R once per retry batch)
  ORACLE  P3 (or P2) shape, but the fast "gate" accepts exactly the rows whose fast winner equals the
          reference winner. NOT a client-verifiable policy: it uses free access to correct decisions.
Batch formation for first-stage batches: dispatch when b requests wait, or the oldest has waited W.
Server choice among ready batches: batch-local retry first; otherwise the batch whose oldest request
arrived earliest (FIFO). One server, one batch at a time (single-threaded OpenFHE build, one host).
"""
from __future__ import annotations

import collections
import json
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path.cwd()))
from stage1_lib import load_run  # noqa: E402
from selective_he.artifact import check_scores, lookup_bounds  # noqa: E402
from selective_he.exact import F, load_json  # noqa: E402
from selective_he.model import Profile, argmax_exact, eval_polynomial  # noqa: E402
from selective_he.openfhe import export_inputs, export_model  # noqa: E402

RUN = Path("runs/guide/optdigits")
BIN = Path(__file__).resolve().parent / "stage4_server/build/stage4_server"
SETTINGS = {"fast": load_json(Path("configs/he_fast.json")), "precise": load_json(Path("configs/he_precise.json"))}


def load_context(run=RUN, fast_artifact="sparse_bundle.json"):
    """Defaults = Stage 4 (OptDigits; its sparse_bundle.json is byte-identical to the root global_pair_abs.json)."""
    run = Path(run)
    ctx = load_run(run)
    ctx["precise"] = Profile.from_dict(load_json(run / "model/precise.json"))
    ctx["artifact"] = {"fast": load_json(run / "experiment/public" / fast_artifact),
                       "precise": load_json(run / "experiment/public/precise_global.json")}
    ctx["run_dir"], ctx["fast_artifact_name"] = str(run), fast_artifact
    recs = ctx["cache"]["records"]
    ctx["val_x"] = [tuple(F(v) for v in r["x"]) for r in recs]
    ctx["val_ref"] = [r["reference_winner"] if r["reference_unique"] else None for r in recs]
    ctx["profiles"] = {"fast": ctx["fast"], "precise": ctx["precise"]}
    ctx["supported"] = {p: [_supported(ctx["artifact"][p], x) for x in ctx["val_x"]] for p in ("fast", "precise")}
    return ctx


def _supported(artifact, x):
    try:
        lookup_bounds(artifact, x)
    except (ValueError, TypeError):
        return False
    return True


# ------------------------------------------------------------------ warm server
class WarmServer:
    """One long-lived OpenFHE process holding both profiles' contexts and keys."""

    def __init__(self, ctx, slots, workdir):
        self.ctx, self.slots, self.dir = ctx, slots, Path(workdir)
        self.dir.mkdir(parents=True, exist_ok=True)
        args = [str(BIN)]
        self.export = {}
        for p in ("fast", "precise"):
            path = self.dir / f"{p}.model.txt"
            self.export[p] = export_model(ctx["model"], ctx["profiles"][p], path)
            s = SETTINGS[p]
            args += [f"--{p}", str(path), str(s["depth"]), str(s["scale_bits"]), str(s["first_mod_bits"])]
        args += ["--slots", str(slots)]
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.ready = json.loads(self.proc.stdout.readline())
        self.ready["driver_process_start_to_ready_seconds"] = time.perf_counter() - t0
        self.n = 0

    def run(self, profile, rows):
        """Execute one batch; returns dict with scores, harness timings and driver-side timings."""
        self.n += 1
        tag = f"{self.n:05d}_{profile}"
        t0 = time.perf_counter()
        inp = self.dir / f"{tag}.inputs.txt"
        export_inputs(self.ctx["model"], [self.ctx["val_x"][i] for i in rows], inp)
        t1 = time.perf_counter()
        out = self.dir / f"{tag}.result.json"
        self.proc.stdin.write(f"RUN {profile} {inp} {out}\n"); self.proc.stdin.flush()
        line = self.proc.stdout.readline().strip()
        t2 = time.perf_counter()
        res = json.loads(out.read_text())
        t3 = time.perf_counter()
        if not line.startswith("DONE") or res.get("status") != "ok":
            raise RuntimeError(f"warm batch failed: {line} {res.get('message')}")
        res["driver_seconds"] = {"export_inputs": t1 - t0, "harness_call": t2 - t1, "parse_result": t3 - t2}
        res["rows"] = list(rows); res["result_file"] = str(out)
        return res

    def close(self):
        try:
            self.proc.stdin.write("QUIT\n"); self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            pass
        self.proc.wait(timeout=60)


def gate(ctx, profile, rows, scores):
    """Starter client gate (exact, all competitors). Returns per-row outcome dicts and its wall time."""
    t0 = time.perf_counter()
    out = [check_scores(ctx["artifact"][profile], ctx["val_x"][i], s) for i, s in zip(rows, scores)]
    return out, time.perf_counter() - t0


def audit(ctx, profile, rows, scores):
    """Not on the timed path: reference agreement and observed CKKS error vs the exact polynomial."""
    prof = ctx["profiles"][profile]
    res = []
    for i, s in zip(rows, scores):
        exact = eval_polynomial(ctx["model"], prof, ctx["val_x"][i])
        err = max(abs(F(a) - b) for a, b in zip(s, exact))
        res.append({"row": i, "winner": argmax_exact(s), "reference": ctx["val_ref"][i],
                    "agrees": argmax_exact(s) == ctx["val_ref"][i], "obs_error": float(err),
                    "exceeds_eta": err > prof.eta})
    return res


# ------------------------------------------------------------------ scheduler
POLICIES = {
    "P1": {"first": "precise", "retry": None, "gate": "verifiable"},
    "P2": {"first": "fast", "retry": "local", "gate": "verifiable"},
    "P3": {"first": "fast", "retry": "pooled", "gate": "verifiable"},
    "ORACLE_P2": {"first": "fast", "retry": "local", "gate": "oracle"},
    "ORACLE_P3": {"first": "fast", "retry": "pooled", "gate": "oracle"},
}


def run_policy(policy, b, W, arrivals, rows, execute, clock):
    """Serve one request stream.

    arrivals: request arrival times (s, nondecreasing); rows: val row of each request.
    execute(stage, rids) -> (accepted flags per rid, record): runs one batch; in the DES it advances the
        virtual clock by a sampled service time, live it blocks for the real batch.
    clock: object with now() and wait_until(t) (virtual or real).
    Returns per-request final records and the batch log.
    """
    spec = POLICIES[policy]
    n = len(arrivals)
    nxt = 0
    q_new, q_retry = collections.deque(), collections.deque()   # (rid, time entered)
    local = None
    final = [None] * n
    log = []
    max_q = {"new": 0, "retry": 0}
    coord = []   # measured retry coordination seconds (R), one per retry batch formed
    while True:
        t = clock.now()
        while nxt < n and arrivals[nxt] <= t:
            q_new.append((nxt, arrivals[nxt])); nxt += 1
        max_q["new"] = max(max_q["new"], len(q_new)); max_q["retry"] = max(max_q["retry"], len(q_retry))
        batch = None
        if local is not None:
            batch, local = ("precise", local, "retry_local"), None
        else:
            cands = []
            if q_new and (len(q_new) >= b or t >= q_new[0][1] + W):
                cands.append((arrivals[q_new[0][0]], 0, "first"))
            if q_retry and (len(q_retry) >= b or t >= q_retry[0][1] + W):
                cands.append((arrivals[q_retry[0][0]], -1, "retry_pooled"))
            if cands:
                kind = min(cands)[2]
                q = q_new if kind == "first" else q_retry
                rids = [q.popleft()[0] for _ in range(min(b, len(q)))]
                batch = (spec["first"] if kind == "first" else "precise", rids, kind)
        if batch is None:
            events = [arrivals[nxt]] if nxt < n else []
            if q_new: events.append(q_new[0][1] + W)
            if q_retry: events.append(q_retry[0][1] + W)
            if not events:
                break
            clock.wait_until(min(events))
            continue
        stage, rids, kind = batch
        start = clock.now()
        accepted, rec = execute(stage, rids)
        end = clock.now()
        detail = rec.pop("detail", None) or [{} for _ in rids]
        log.append({"stage": stage, "kind": kind, "rids": rids, "start": start, "end": end, **rec})
        failed = []
        for rid, ok, det in zip(rids, accepted, detail):
            if stage == "precise":
                final[rid] = {"state": "ACCEPT_PRECISE" if ok else "INCONCLUSIVE", "end": end,
                              "retried": kind != "first", "direct_precise": kind == "first", **det}
            elif ok:
                final[rid] = {"state": "ACCEPT_FAST", "end": end, "retried": False, "direct_precise": False, **det}
            else:
                failed.append(rid)
        if failed:
            c0 = time.perf_counter()
            if spec["retry"] == "local":
                local = list(failed)
            else:
                now = clock.now()
                q_retry.extend((rid, now) for rid in failed)
            coord.append(time.perf_counter() - c0)
            clock.advance(coord[-1])
    for rid in range(n):
        final[rid].update(arrival=arrivals[rid], latency=final[rid]["end"] - arrivals[rid], row=rows[rid])
    return final, log, {"max_queue": max_q, "retry_coordination_seconds": coord}


class VirtualClock:
    def __init__(self): self.t = 0.0
    def now(self): return self.t
    def wait_until(self, t): self.t = max(self.t, t)
    def advance(self, dt): self.t += dt


class RealClock:
    def __init__(self): self.t0 = time.perf_counter()
    def now(self): return time.perf_counter() - self.t0
    def wait_until(self, t):
        d = t - self.now()
        if d > 0: time.sleep(d)
    def advance(self, dt): pass   # real time already elapsed


def summarize(final, log, n_attempted):
    lat = sorted(f["latency"] for f in final)
    p95 = lat[min(len(lat) - 1, int(-(-0.95 * len(lat) // 1)) - 1)]   # nearest-rank
    makespan = max(f["end"] for f in final) - min(f["arrival"] for f in final)
    states = collections.Counter(f["state"] for f in final)
    return {"n_attempted": n_attempted, "states": dict(states),
            "accepted": states["ACCEPT_FAST"] + states["ACCEPT_PRECISE"],
            "retried": sum(f["retried"] for f in final),
            "direct_precise": sum(f["direct_precise"] for f in final),
            "latency_mean": sum(lat) / len(lat), "latency_p95": p95, "latency_max": lat[-1],
            "makespan": makespan, "throughput": n_attempted / makespan,
            "batches": dict(collections.Counter(f"{x['stage']}:{x['kind']}" for x in log)),
            "batch_rows": {k: sum(len(x["rids"]) for x in log if f"{x['stage']}:{x['kind']}" == k)
                           for k in {f"{x['stage']}:{x['kind']}" for x in log}},
            }


# ------------------------------------------------------------------ streams and measured pools
def make_stream(seed, n_perm, rate, n_rows=128):
    """Rows: n_perm independent permutations of the val rows; Poisson arrivals at `rate`.
    Separate RNGs make every prefix independent of the stream length (the live stream is a prefix)."""
    import random
    rr, ra = random.Random(seed * 1000 + 1), random.Random(seed * 1000 + 2)
    rows = []
    for _ in range(n_perm):
        p = list(range(n_rows)); rr.shuffle(p); rows += p
    t, arrivals = 0.0, []
    for _ in rows:
        t += ra.expovariate(rate); arrivals.append(t)
    return arrivals, rows


def load_campaign(measure_dir):
    """Measured warm batch records and per-row gate outcomes from the step-1 campaign."""
    measure_dir = Path(measure_dir)
    pools, outcomes, setups, ready = collections.defaultdict(list), {}, [], {}
    for f in sorted(measure_dir.glob("b*/rep*/records.json")):
        d = load_json(f); b, rep = d["b"], d["rep"]
        ready[(b, rep)] = d["ready"]
        for r in d["records"]:
            if r["phase"] != "measure": continue
            pools[(r["profile"], b)].append(r)
            if b == 16:
                o = outcomes.setdefault(rep, {"fast": {}, "precise": {}})
                for i, row in enumerate(r["rows"]):
                    o[r["profile"]][row] = {"accepted": r["accepted"][i], "candidate": r["candidate"][i],
                                            "agrees": r["agrees"][i]}
    return {"pools": dict(pools), "outcomes": outcomes, "ready": ready}


def mean_service(camp, profile, b):
    v = [r["service_seconds"] for r in camp["pools"][(profile, b)]]
    return sum(v) / len(v)


def batch_cost(log):
    """Work, bytes and batch counts of an executed batch log."""
    return {"service_seconds": sum(x["service_seconds"] for x in log),
            "server_seconds": sum(x["server_seconds"] for x in log),
            "bytes": sum(x["bytes"] for x in log),
            "fast_batches": sum(x["stage"] == "fast" for x in log),
            "precise_batches": sum(x["stage"] == "precise" for x in log),
            "precise_retry_batches": sum(x["stage"] == "precise" and x["kind"] != "first" for x in log),
            "precise_rows": sum(len(x["rids"]) for x in log if x["stage"] == "precise"),
            "mean_rows_per_batch": sum(len(x["rids"]) for x in log) / len(log)}
