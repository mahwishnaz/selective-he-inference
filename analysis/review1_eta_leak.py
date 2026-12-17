#!/usr/bin/env python3
"""Review round 1, X3: eta sensitivity of gate decisions and retry-bit dependence on class
(notes/review_round_1_preregistration.md). Validation rows only; the starter gate (check_scores) is used with the
frozen artifacts, whose eta field is replaced by multiples of the frozen eta (artifact re-sealed; bounds unchanged).
Scores: ideal polynomial scores (all validation rows) and decoded CKKS scores from the measured b = 16 campaigns
(OptDigits Stage 4, 5 repetitions; PenDigits Stage 5 step 0, 2 repetitions).
Run from SelectiveHE/:  python ../analysis/review1_eta_leak.py --out runs/guide/review1/eta_leak.json
"""
from __future__ import annotations
import argparse, collections, json, math, sys
from copy import deepcopy
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path.cwd()))
from stage1_lib import load_run  # noqa: E402
from selective_he.artifact import check_scores, seal_artifact  # noqa: E402
from selective_he.exact import F, fs, load_json, save_json  # noqa: E402
from selective_he.model import Profile, eval_polynomial, eval_reference  # noqa: E402
from selective_he.data import load_role  # noqa: E402

MULTS = [0] + [2 ** k for k in range(0, 11)]
CAMPAIGNS = {"optdigits": "runs/guide/stage4/measure", "pendigits": "runs/guide/stage5_step0/pendigits_measure"}


def with_eta(art, eta):
    a = deepcopy(art); a["eta"] = fs(eta); return seal_artifact(a)


def mi_bits(xs, ys):
    n = len(xs); cx, cy, cxy = collections.Counter(xs), collections.Counter(ys), collections.Counter(zip(xs, ys))
    return sum(c / n * math.log2((c / n) / ((cx[x] / n) * (cy[y] / n))) for (x, y), c in cxy.items())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit("refusing to overwrite")
    res = {"evidence": "VERIFIED_APPROXIMATION bounds with ideal scores; EMPIRICAL_HE decoded scores; validation rows only",
           "multiples": MULTS, "datasets": {}}
    for ds in ("optdigits", "pendigits"):
        run = Path("runs/guide") / ds
        ctx = load_run(run); m = ctx["model"]
        prof = {"fast": ctx["fast"], "precise": Profile.from_dict(load_json(run / "model/precise.json"))}
        arts = {"fast": load_json(run / "experiment/public/sparse_bundle.json"),
                "precise": load_json(run / "experiment/public/precise_global.json")}
        xv, yv, _ = load_role(run / "dataset", "val")
        X = [tuple(F(v) for v in r) for r in xv.tolist()]
        ref = [eval_reference(m, x) for x in X]
        refw = [max(range(len(f)), key=f.__getitem__) for f in ref]
        ideal = {p: [eval_polynomial(m, prof[p], x) for x in X] for p in prof}
        d = {"n_val_all": len(X), "eta": {p: fs(prof[p].eta) for p in prof}, "ideal": {}, "decoded": {}, "leak": {}}
        # eta sensitivity, ideal scores, all validation rows
        for p in ("fast", "precise"):
            row = {}
            for k in MULTS:
                art = with_eta(arts[p], prof[p].eta * k)
                acc = [check_scores(art, x, s)["accepted"] for x, s in zip(X, ideal[p])]
                wrong = sum(1 for ok, s, w in zip(acc, ideal[p], refw) if ok and max(range(len(s)), key=s.__getitem__) != w)
                row[str(k)] = {"accepted": sum(acc), "accepted_wrong_reference": wrong}
            d["ideal"][p] = row
        # decoded CKKS scores from the measured campaigns (rows are val-subset positions)
        val_x = [tuple(F(v) for v in r["x"]) for r in ctx["cache"]["records"]]
        val_ref = [r["reference_winner"] for r in ctx["cache"]["records"]]
        dec = collections.defaultdict(list)
        for f in sorted(Path(CAMPAIGNS[ds]).glob("b16/rep*/records.json")):
            for r in load_json(f)["records"]:
                if r["phase"] != "measure":
                    continue
                sc = load_json(Path(r["result_file"]))["scores"]
                for row, s in zip(r["rows"], sc):
                    dec[r["profile"]].append((row, [F(v) for v in s]))
        for p in ("fast", "precise"):
            row = {}
            for k in MULTS:
                art = with_eta(arts[p], prof[p].eta * k)
                acc = [(check_scores(art, val_x[i], s)["accepted"], i, s) for i, s in dec[p]]
                wrong = sum(1 for ok, i, s in acc if ok and max(range(len(s)), key=s.__getitem__) != val_ref[i])
                row[str(k)] = {"accepted": sum(ok for ok, _, _ in acc), "executions": len(acc), "accepted_wrong_reference": wrong}
            d["decoded"][p] = row
        # retry bit (fast gate fails -> retry) vs reference class and true label, all validation rows, ideal scores
        art = arts["fast"]
        retry_v = [not check_scores(art, x, s)["accepted"] for x, s in zip(X, ideal["fast"])]
        fastw = [max(range(len(s)), key=s.__getitem__) for s in ideal["fast"]]
        retry_o = [fw != w for fw, w in zip(fastw, refw)]
        labels = [int(v) for v in yv.tolist()]
        for name, rb in (("verifiable_fast_gate", retry_v), ("oracle_gate", retry_o)):
            per = {c: [b for b, w in zip(rb, refw) if w == c] for c in sorted(set(refw))}
            d["leak"][name] = {"retry_rate": sum(rb) / len(rb),
                               "pass_rate_by_reference_class": {str(c): 1 - sum(v) / len(v) for c, v in per.items()},
                               "mi_bits_reference_class": mi_bits(rb, refw), "mi_bits_true_label": mi_bits(rb, labels),
                               "entropy_bits_retry": mi_bits(rb, rb)}
        res["datasets"][ds] = d
        print(ds, json.dumps({k: d[k] for k in ("ideal", "leak")})[:1500], flush=True)
    save_json(a.out, res)


if __name__ == "__main__":
    main()
