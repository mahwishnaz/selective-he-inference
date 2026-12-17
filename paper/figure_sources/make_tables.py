#!/usr/bin/env python3
"""Generate LaTeX tables for Paper 3 from SelectiveHE run outputs.

Usage (from work/ on <HOST>):
    python paper/figure_sources/make_tables.py --runs SelectiveHE/runs/guide --out paper/tables

Inputs (all under --runs; produced by the commands in notes/stage01_02.md):
  <pilot>/experiment/comparison.csv                    pilot coverage
  <pilot>/experiment/stage1_counts_signed.private.json Stage 1 counts
  stage1/<ds>/{b4,b5,b5_monotone,b6}/*_summary.json   Stage 1 interventions
  stage1/<ds>/b5b_gap.json                             certified vs sampled width
  stage2/stage2_summary.json                           Stage 2 costs
  stage2/b*/rep*/**/*cache.private.json                Stage 2 max observed error (all runs)
  stage3/stage3_rows.csv, stage3/grid.json             Stage 3 coverage and budget use
  stage3/box_tightening.json                           Stage 3 node/root bound ratios
  stage3b/stage3b_summary.json                         Stage 3b lookahead and synthetic control
  stage4/stage4_summary.json                           Stage 4 policy comparison
  stage4b/stage4b_summary.json                         Stage 4b wait-limit comparison
  evidence/evidence_summary.json                       evidence section (approximation, execution)
  ../stage5/stage5_summary.json                        Stage 5 frozen evaluation (runs/stage5, sibling of --runs)
  stage6/stage6_summary.json, stage6/extension_linear*.json  Stage 6 exploratory region-family probe
Only aggregate numbers are written; private per-input traces stay in runs/.
Every table is a standalone .tex file in the style of the earlier
manuscripts (booktabs, footnotesize, tabcolsep 4pt, arraystretch 1.12, note
minipage under the tabular), included with \\input{tables/<name>}. Do not
edit generated files by hand; change this script and regenerate.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

METHOD_ORDER = [
    ("global_uniform", "Global uniform"),
    ("global_coordinate", "Global coordinate"),
    ("global_pair_abs", "Global absolute pair"),
    ("global_pair_interval", "Global directional pair"),
    ("uniform", "Uniform dense tree"),
    ("width", "Width-priority dense tree"),
    ("dense_greedy", "Adaptive dense tree"),
    ("sparse_single", "Sparse single-pair"),
    ("sparse_bundle", "Sparse bundle (proposed)"),
]

# run directory under --runs -> display name
PILOTS = [
    ("synthetic", "Synth."),
    ("pendigits", "PenD. MLP"),
    ("optdigits", "OptD. MLP"),
    ("optdigits_cnn", "OptD. CNN"),
]
SHORT = {"Width-priority dense tree": "Width-priority tree", "Uniform dense tree": "Uniform tree",
         "Adaptive dense tree": "Adaptive dense", "Global directional pair": "Global dir.\\ pair",
         "Global absolute pair": "Global abs.\\ pair", "Sparse bundle (proposed)": "Sparse bundle (prop.)"}

HEAD = [r"\begin{table}[!htbp]", r"\centering", r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}", r"\renewcommand{\arraystretch}{1.12}"]


CNN_LABEL = (r"CNN: ideal polynomial evaluation only, no HE execution (its expanded circuit is not an HE "
             r"benchmark).")


def note(text: str) -> str:
    return r"\par\smallskip\begin{minipage}{\columnwidth}\footnotesize " + text + r"\end{minipage}"


def load(path: Path):
    return json.loads(path.read_text())


def read_comparison(run_dir: Path) -> dict[str, dict[str, str]]:
    path = run_dir / "experiment" / "comparison.csv"
    if not path.exists():
        return {}
    with path.open(newline="") as fh:
        return {row["method"]: row for row in csv.DictReader(fh)}


def cell(row: dict[str, str] | None) -> str:
    return "--" if row is None else f"{row['n_accepted']}/{row['n_attempted']}"


def table_pilot_coverage(runs: Path) -> str:
    data = {key: read_comparison(runs / key) for key, _ in PILOTS}
    head = " & ".join(rf"\shortstack{{{name.replace(' ', r'\\')}}}" for _, name in PILOTS)
    lines = HEAD + [
        r"\caption{Fast-gate acceptance of the starter pilots (accepted/attempted) and public "
        r"artifact size on the synthetic task. Validation subsets (128 rows; 32 for the CNN), one "
        r"training seed, starter budgets; ideal polynomial scores for the real-data tasks and bounded "
        r"synthetic disturbances for the synthetic task. Feasibility results, not final benchmarks.}",
        r"\label{tab-pilot-coverage}",
        r"\begin{tabular}{@{}l" + "c" * len(PILOTS) + r"r@{}}",
        r"\toprule",
        rf"Method & {head} & \shortstack{{Synth.\\bytes}} \\",
        r"\midrule",
    ]
    syn = data["synthetic"]
    for key, name in METHOD_ORDER:
        cells = " & ".join(cell(data[p].get(key)) for p, _ in PILOTS)
        size = syn.get(key, {}).get("public_bytes", "--")
        size = f"{int(size):,}" if size not in ("", "--") else "--"
        lines.append(rf"{SHORT.get(name, name)} & {cells} & {size} \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              note(r"--: method not run in that pilot configuration. Every accepted output agreed with the "
                   r"unique exact reference winner. Evidence: VERIFIED\_APPROXIMATION bounds; no HE execution "
                   r"in these rows. " + CNN_LABEL + r" Code: SelectiveHE 0.1.0 (manifest-clean); runs \texttt{runs/guide/<pilot>}."),
              r"\end{table}", ""]
    return "\n".join(lines)


def table_stage1_counts(runs: Path) -> str:
    rows = [("optdigits", "OptDigits MLP"), ("pendigits", "PenDigits MLP"), ("optdigits_cnn", "OptDigits CNN")]
    lines = HEAD + [
        r"\caption{Where validation coverage is lost (Stage 1). Counts out of the validation subset; ideal "
        r"fast polynomial (degree 2) against the frozen ReLU reference; exact rational arithmetic.}",
        r"\label{tab-stage1-counts}",
        r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
        r"Pilot & $n$ & Agree & \shortstack{Signed\\pointwise} & \shortstack{Symmetric\\pointwise} & Public \\",
        r"\midrule"]
    for key, name in rows:
        c = load(runs / key / "experiment/stage1_counts_signed.private.json")["counts"]
        lines.append(rf"{name} & {c['n']} & {c['agree']} & {c['pointwise_signed']} & {c['pointwise']} & {c['public']} \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              note(r"Agree: winner of the ideal polynomial equals the unique reference winner. Pointwise columns "
                   r"give the checker the true class-gap discrepancy $d$ of each input (an offline ceiling the "
                   r"client cannot use): signed uses $d$, symmetric uses $|d|$; both keep $2\eta$. Public: "
                   r"published sparse\_bundle artifact. " + CNN_LABEL + r" Evidence: exact reproduction of bundle 0.1.0 counts."),
              r"\end{table}", ""]
    return "\n".join(lines)


def table_stage1_interventions(runs: Path) -> str:
    ds = [("optdigits", "OptDigits"), ("pendigits", "PenDigits")]
    S = {d: {k: load(runs / f"stage1/{d}/{k}/{k.split('_')[0]}_summary.json")
             for k in ("b4", "b5", "b5_monotone", "b6")} for d, _ in ds}

    def b4(d, name, role):
        return S[d]["b4"]["variants"][name][role]["accepted"]

    def b5(d, fam, var, kind="directional"):
        return S[d]["b5"]["families"][fam][var][f"accepted_{kind}"]

    def b5m(d, fam, var):
        return S[d]["b5_monotone"]["families"][fam][var]["accepted_directional"]

    def b5p(d, name, role):
        return S[d]["b5"]["published"][name][role]["accepted"]

    def b6(d, depth, ver):
        return S[d]["b6"]["step1_hand_tree"][ver][depth]["dev_accepted_directional"]

    def b6c(d, key, field):
        return S[d]["b6"]["step2_constructors"][key][field]

    rows = []
    for (label, f) in [
        ("Baseline: global symmetric (root)", lambda d: (b4(d, "global_symmetric", "dev"), b4(d, "global_symmetric", "val"))),
        ("B4 global directional, same interval", lambda d: (b4(d, "global_directional", "dev"), b4(d, "global_directional", "val"))),
        ("B4 31-node tree, symmetric", lambda d: (b4(d, "width_symmetric", "dev"), b4(d, "width_symmetric", "val"))),
        ("B4 31-node tree, directional", lambda d: (b4(d, "width_directional", "dev"), b4(d, "width_directional", "val"))),
        ("B5 Bernstein $s{=}12$ (root, dir.)", lambda d: (b5p(d, "global_directional_V1_interval_s12", "dev"), b5p(d, "global_directional_V1_interval_s12", "val"))),
        ("B5 bisection $2^8$, monotone (root)", lambda d: (b5m(d, "root/dev", "V1c_bisect8_monotone_s1"), b5m(d, "root/val", "V1c_bisect8_monotone_s1"))),
        ("B5 linear class-gap bound (root)", lambda d: (b5p(d, "global_directional_V2_linear_s1", "dev"), b5p(d, "global_directional_V2_linear_s1", "val"))),
        ("B5 linear bound, 31-node tree", lambda d: (b5p(d, "width_directional_V2_linear_s1", "dev"), b5p(d, "width_directional_V2_linear_s1", "val"))),
        ("B6 hand tree, depth 8, interval", lambda d: (b6(d, 8, "interval_s1"), None)),
        ("B6 hand tree, depth 8, linear", lambda d: (b6(d, 8, "linear_s1"), None)),
        ("B6 dense\\_greedy, hand candidates", lambda d: (b6c(d, "dense_greedy/hand", "final_forecast_accepted"), b6c(d, "dense_greedy/hand", "val_accepted"))),
        ("B6 sparse\\_bundle, hand candidates", lambda d: (b6c(d, "sparse_bundle/hand", "final_forecast_accepted"), b6c(d, "sparse_bundle/hand", "val_accepted"))),
    ]:
        cells = []
        for d, _ in ds:
            dv, vv = f(d)
            cells += [str(dv), "--" if vv is None else str(vv)]
        rows.append(f"{label} & " + " & ".join(cells) + r" \\")
    n_dev = S["optdigits"]["b4"]["variants"]["global_symmetric"]["dev"]["n"]
    n_val = S["optdigits"]["b4"]["variants"]["global_symmetric"]["val"]["n"]
    lines = HEAD + [
        r"\caption{One change at a time on publishable regions (Stage 1). Accepted inputs on development "
        rf"({n_dev}) and validation ({n_val}) rows; frozen reference, degree-2 profile and rows; "
        r"directional client gate unless stated.}",
        r"\label{tab-stage1-interventions}",
        r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
        r" & \multicolumn{2}{c}{OptDigits} & \multicolumn{2}{c}{PenDigits} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Change & Dev & Val & Dev & Val \\", r"\midrule"] + rows + [
        r"\bottomrule", r"\end{tabular}",
        note(r"Every published bound was re-established by the model owner's exact verifier (linear-bound artifacts "
             r"coincide with the interval ones at these region sizes) with zero pointwise violations. "
             r"Hand tree: development-chosen features and median thresholds, 511 proofs; validation not used (--). "
             r"Evidence: VERIFIED\_APPROXIMATION bounds, ideal polynomial scores; no HE execution."),
        r"\end{table}", ""]
    return "\n".join(lines)


def table_verifier_looseness(runs: Path) -> str:
    ds = [("optdigits", "OptDigits"), ("pendigits", "PenDigits")]
    G = {d: load(runs / f"stage1/{d}/b5b_gap.json") for d, _ in ds}
    radii = list(G["optdigits"]["radii"])
    lines = HEAD + [
        r"\caption{Certified width of the winner class-gap discrepancy versus its sampled range on the same "
        r"box (median over development rows and competitors). Box: $\ell_\infty$ ball of radius $r$ around a "
        r"development row, clipped to $[0,1]^d$; $r=1$ is the whole domain.}",
        r"\label{tab-verifier-looseness}",
        r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
        r" & \multicolumn{3}{c}{OptDigits} & \multicolumn{3}{c}{PenDigits} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"$r$ & Interval & Linear & Sampled & Interval & Linear & Sampled \\", r"\midrule"]
    for r in radii:
        cells = []
        for d, _ in ds:
            v = G[d]["radii"][r]
            cells += [f"{v['median_certified_width_interval']:.2f}", f"{v['median_certified_width_linear']:.2f}",
                      f"{v['median_sampled_range']:.2f}"]
        lines.append(f"${r}$ & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              note(rf"Sampled: max$-$min of the exact $d$ over the row and {G['optdigits']['samples_per_box']} random "
                   rf"exact points ({G['optdigits']['rows']} rows); an inner estimate used only as a diagnostic, never "
                   r"as a bound. Interval/linear: VERIFIED\_APPROXIMATION enclosures (score units)."),
              r"\end{table}", ""]
    return "\n".join(lines)


def stage2_max_error(runs: Path) -> dict[str, float]:
    """Max |execution error| over every Stage 2 CKKS execution, read from the raw score caches
    (fast-only, precise-only and both legs of he-policy; batch 1 and 16; 5 repetitions)."""
    from fractions import Fraction
    fast_id = load(runs / "optdigits/model/fast.json")["profile_id"]
    out = {"fast": 0.0, "precise": 0.0}
    for f in (runs / "stage2").glob("b*/rep*/**/*cache.private.json"):
        c = load(f)
        k = "fast" if c["profile_id"] == fast_id else "precise"
        out[k] = max(out[k], max(float(Fraction(r["execution_error"])) for r in c["records"]))
    return out


def table_stage2_cost(runs: Path) -> str:
    s = load(runs / "stage2/stage2_summary.json")["batches"]
    b1, b16 = s["1"], s["16"]
    lf, lp = b1["ledger"]["fast"], b1["ledger"]["precise"]
    max_err = stage2_max_error(runs)

    def ms(x):
        return f"{x['mean']:.2f} $\\pm$ {x['sd']:.2f}" if x["sd"] is not None else f"{x['mean']:.2f}"

    def par(l):
        q, r = l["requested"], l["resolved"]
        return (f"{q['depth']}/{q['scale_bits']}/{q['first_mod_bits']}",
                f"$2^{{{r['ring_dimension'].bit_length() - 1}}}$, {r['ciphertext_modulus_bits']}")
    rows = [
        ("Requested depth/scale/first mod.", par(lf)[0], par(lp)[0]),
        ("Resolved $N$, $\\log_2 Q$", par(lf)[1], par(lp)[1]),
        ("Max.\\ observed error, all runs", f"{max_err['fast']:.2e}", f"{max_err['precise']:.2e}"),
    ]
    lines = HEAD + [
        r"\caption{Cost of a retry on real OpenFHE (Stage 2), OptDigits MLP, validation inputs. Seconds of "
        r"single-thread C++ work per invocation, mean $\pm$ s.d.\ over 5 cold repetitions on one host.}",
        r"\label{tab-stage2-cost}",
        r"\begin{tabular}{@{}lcc@{}}", r"\toprule",
        r" & Fast (deg.\ 2) & Precise (deg.\ 6) \\", r"\midrule"]
    lines += [f"{a} & {b} & {c} \\\\" for a, b, c in rows]
    lines += [r"\midrule", r" & Batch 1 & Batch 16 \\", r"\midrule",
              f"Active / padded slots & {lf['packing']['used_slots']} / {lf['packing']['padding_slots']} & "
              f"{b16['ledger']['fast']['packing']['used_slots']} / {b16['ledger']['fast']['packing']['padding_slots']} \\\\",
              f"$F$ (fast route + check) & {ms(b1['F_seconds'])} & {ms(b16['F_seconds'])} \\\\",
              f"$P$ (precise route + check) & {ms(b1['P_seconds'])} & {ms(b16['P_seconds'])} \\\\",
              f"$R$ (retry coordination) & {b1['R_seconds']['mean']:.3f} & {b16['R_seconds']['mean']:.3f} \\\\",
              f"Cold setup fast / precise & {b1['cold_setup_fast_seconds']['mean']:.2f} / {b1['cold_setup_precise_seconds']['mean']:.2f} & "
              f"{b16['cold_setup_fast_seconds']['mean']:.2f} / {b16['cold_setup_precise_seconds']['mean']:.2f} \\\\",
              f"Precise batches executed (of 5) & {sum(b1['precise_batches_executed_per_rep'])} & {sum(b16['precise_batches_executed_per_rep'])} \\\\",
              f"Selective, warm & {ms(b1['selective_warm_seconds'])} & {ms(b16['selective_warm_seconds'])} \\\\",
              f"Always-precise, warm & {ms(b1['always_precise_warm_seconds'])} & {ms(b16['always_precise_warm_seconds'])} \\\\",
              f"Break-even acceptance $a^\\ast$ & {b1['break_even_single_request_a_gt']:.3f} & "
              f"{b16['break_even_batch_all_rows_fast_a_gt']:.3f} \\\\",
              f"Observed fast acceptance & {b1['observed_fast_acceptance']:.2f} & {b16['observed_fast_acceptance']:.2f} \\\\",
              f"Ceiling (reference agreement) & {b1['agree_count']}/{b1['n']} & {b16['agree_count']}/{b16['n']} \\\\",
              r"\bottomrule", r"\end{tabular}",
              note(r"Warm work excludes context and key generation (reported as cold setup). "
                   r"$a^\ast=(F+R)/(P+R)$ for one request; for 16 rows sharing one precise batch whose cost does not "
                   r"shrink with the retried rows, saving requires all rows to pass, $a^{16}>F/P$. "
                   r"Evidence: measured cost (local single-process harness, no network); scores EMPIRICAL\_HE, the "
                   r"allowance $\eta$ is assumed, not proved. Security HEStd\_128\_classic, OpenFHE 1.5.1."),
              r"\end{table}", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------ Stage 3
S3_VARIANTS = [(m, lab) for m, lab in METHOD_ORDER] + [
    ("dense_greedy__nolook", "Adaptive dense, no lookahead"),
    ("sparse_single__nolook", "Sparse single, no lookahead"),
    ("sparse_bundle__nolook", "Sparse bundle, no lookahead")]
S3_STOP = {"global_only": "G", "max_depth_reached": "D",
           "no_admissible_action_with_remaining_verification_budget": "V",
           "no_admissible_action_with_remaining_byte_budget": "B", "no_positive_action_found": "N"}
S3_DS = [("optdigits", "OptDigits"), ("pendigits", "PenDigits")]


def s3_rows(runs: Path) -> list[dict[str, str]]:
    with (runs / "stage3/stage3_rows.csv").open(newline="") as fh:
        return list(csv.DictReader(fh))


def s3_span(values) -> str:
    v = sorted(set(int(x) for x in values))
    return str(v[0]) if len(v) == 1 else f"{v[0]}--{v[-1]}"


def s3_label(lab: str) -> str:
    return SHORT.get(lab, lab)


def table_stage3_coverage(runs: Path) -> str:
    rows = s3_rows(runs)
    grid = load(runs / "stage3/grid.json")
    n_val = int(rows[0]["val_n"])
    au = load(runs / "stage3/stage3_summary.json")["audits"]
    nb, nc = len(grid["max_bytes"]), len(grid["max_verify_calls"])
    body = []
    for m, lab in S3_VARIANTS:
        cells = []
        for d, _ in S3_DS:
            for st in ("pilot", "deep"):
                cells.append(s3_span(r["val_accepted"] for r in rows
                                     if r["dataset"] == d and r["setting"] == st and r["variant"] == m))
        body.append(f"{s3_label(lab)} & " + " & ".join(cells) + r" \\")
        if m == "global_pair_interval" or m == "sparse_bundle":
            body.append(r"\midrule")
    resc = s3_span(r["installed_dev_rows_rescued"] for r in rows)
    pairs = s3_span(r["installed_dev_blocker_pairs_removed"] for r in rows)
    st = grid["settings"]
    lines = HEAD + [
        r"\caption{What the compiler adds (Stage 3): validation inputs accepted by the fast gate, of "
        rf"{n_val}, for every method, budget and verifier arm. Each cell is the range over {nb} byte budgets "
        rf"$\times$ {nc} proof-call budgets $\times$ 2 verifier arms; a single number means all "
        rf"{2 * nb * nc} compiles agree.}}",
        r"\label{tab-stage3-coverage}",
        r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
        r" & \multicolumn{2}{c}{OptDigits} & \multicolumn{2}{c}{PenDigits} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Method & Pilot & Deep & Pilot & Deep \\", r"\midrule"] + body + [
        r"\bottomrule", r"\end{tabular}",
        note(rf"Pilot: depth {st['pilot']['max_depth']}, {st['pilot']['max_features']} candidate features; deep: "
             rf"depth {st['deep']['max_depth']}, {st['deep']['max_features']}. Bytes "
             + ", ".join(f"{b:,}".replace(",", "{,}") for b in grid["max_bytes"]) + "; proof calls "
             + ", ".join(str(c) for c in grid["max_verify_calls"]) + r". Construction on 64 development rows, "
             r"reporting on the frozen validation subset (official test untouched). Arm A: starter interval "
             r"verifier; Arm B (extension): interval $\cap$ linear class-gap bound. Root baseline: global absolute "
             rf"pair. Development rows rescued by installed actions: {resc}; blocking pairs removed: {pairs}. "
             rf"Owner recheck with the arm's verifier: {au['recheck_arm'].get('REESTABLISHED', 0)} of "
             rf"{au['n_compiles']} re-established; pointwise violations {au['point_violations']}; accepted "
             rf"disagreements {au['val_accepted_wrong_reference']}. Evidence: VERIFIED\_APPROXIMATION (Arm B: extension verifier), ideal polynomial "
             r"scores; no HE execution."),
        r"\end{table}", ""]
    return "\n".join(lines)


def _table_stage3_budget(runs: Path, d: str, title: str) -> str:
    rows = [r for r in s3_rows(runs) if r["dataset"] == d]
    grid = load(runs / "stage3/grid.json")
    B, Cs = grid["max_bytes"], grid["max_verify_calls"]
    au = load(runs / "stage3/stage3_summary.json")["audits"]
    ident = (au["arm_A_B_identical_artifacts"], au["arm_A_B_pairs"])
    body = []
    for m, lab in S3_VARIANTS:
        cells = []
        for st in ("pilot", "deep"):
            sel = [r for r in rows if r["setting"] == st and r["variant"] == m]
            def one(field, b=None, c=None):
                v = [r[field] for r in sel if (b is None or int(r["max_bytes"]) == b)
                     and (c is None or int(r["max_verify_calls"]) == c)]
                return s3_span(v)  # range over arms (and budgets not fixed)
            cells += [one("public_bytes", b, Cs[-1]) for b in B]
            cells += [one("verify_calls", B[-1], c) for c in Cs]
            cells += [s3_span(r["installed_actions"] for r in sel),
                      "".join(sorted({S3_STOP[r["stop_reason"]] for r in sel}))]
        body.append(f"{s3_label(lab)} & " + " & ".join(cells) + r" \\")
    hb = " & ".join(f"{b // 1024}K" for b in B)
    hc = " & ".join(f"$c{{=}}{c}$" for c in Cs)
    sub = f"{hb} & {hc} & Act. & Stop"
    lines = [r"\begin{table*}[!htbp]", r"\centering", r"\footnotesize",
             r"\setlength{\tabcolsep}{4pt}", r"\renewcommand{\arraystretch}{1.12}",
             rf"\caption{{Budget use by the compiler (Stage 3), {title} MLP. Realized public bytes at each byte "
             rf"budget (proof calls {Cs[-1]}), proof calls used at each call budget (bytes "
             + f"{B[-1]:,}".replace(",", "{,}") + r"), installed actions and stop reasons; ranges over both verifier arms and the remaining budget.}",
             rf"\label{{tab-stage3-budget-{d}}}",
             r"\begin{tabular}{@{}l" + "rrrrrcc" * 2 + r"@{}}", r"\toprule",
             r" & \multicolumn{7}{c}{Pilot region budget} & \multicolumn{7}{c}{Deep region budget} \\",
             r"\cmidrule(lr){2-8}\cmidrule(lr){9-15}",
             r" & \multicolumn{3}{c}{Bytes} & \multicolumn{2}{c}{Calls} & & & \multicolumn{3}{c}{Bytes} & "
             r"\multicolumn{2}{c}{Calls} & & \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){9-11}\cmidrule(lr){12-13}",
             f"Method & {sub} & {sub} \\\\", r"\midrule"] + body + [
        r"\bottomrule", r"\end{tabular}",
        r"\par\smallskip\begin{minipage}{\textwidth}\footnotesize Stop reasons: G global method (one proof); "
        r"D maximum depth reached; V no admissible action within the remaining proof-call budget (lookahead reserve "
        r"exhausted or child proofs refused); B no admissible action within the byte budget; N no action with "
        r"positive development gain. Lookahead reserves 1/10 of the call budget. "
        + ("Arms A and B produced byte-identical artifacts in all {a} of {n} paired compiles. " if ident[0] == ident[1]
           else "Arms A and B produced identical artifacts in {a} of {n} paired compiles. ").format(a=ident[0], n=ident[1])
        + r"Validation acceptance for every row is in Table~\ref{tab-stage3-coverage}. "
        r"Evidence: VERIFIED\_APPROXIMATION; compile statistics.\end{minipage}",
        r"\end{table*}", ""]
    return "\n".join(lines)


def table_stage3_budget_optdigits(runs: Path) -> str:
    return _table_stage3_budget(runs, "optdigits", "OptDigits")


def table_stage3_budget_pendigits(runs: Path) -> str:
    return _table_stage3_budget(runs, "pendigits", "PenDigits")


def table_stage3_tightening(runs: Path) -> str:
    t = load(runs / "stage3/box_tightening.json")["datasets"]
    depths = sorted({int(k) for d, _ in S3_DS for k in t[d]["by_depth"]} - {0})
    body = []
    for k in depths:
        cells = []
        for d, _ in S3_DS:
            x = t[d]["by_depth"].get(str(k))
            cells += ["--", "--", "--"] if x is None else [
                str(x["split_coords_max"]), f"{x['interval']['p50']:.3f}", f"{x['interval']['min']:.3f}"]
        body.append(f"{k} & " + " & ".join(cells) + r" \\")
    o, p_ = t["optdigits"], t["pendigits"]
    lines = HEAD + [
        r"\caption{Why the trees add nothing (Stage 3): fresh certified $|d_{ij}|$ bound on each node box of the "
        r"largest compiled tree divided by the root bound, all class pairs. Values $\ge 1$ mean the smaller box "
        r"certifies no tighter than the whole domain.}",
        r"\label{tab-stage3-tightening}",
        r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
        r" & \multicolumn{3}{c}{OptDigits} & \multicolumn{3}{c}{PenDigits} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Depth & Split & Median & Min & Split & Median & Min \\", r"\midrule"] + body + [
        r"\bottomrule", r"\end{tabular}",
        note(rf"Tree: uniform, deep setting, {o['nodes']} nodes (both datasets), largest budget. Split: coordinates "
             rf"restricted on the deepest path (of {o['input_dim']} and {p_['input_dim']}), each halved once. "
             r"Arm B (linear $\cap$ interval) is strictly tighter on "
             rf"{o['box_pairs_where_linear_strictly_tighter'] + p_['box_pairs_where_linear_strictly_tighter']} of "
             + f"{o['box_pairs_total'] + p_['box_pairs_total']:,}".replace(",", "{,}") + r" node--pair bounds, so its columns are identical. "
             r"Because the compiler keeps the minimum of parent and child, every leaf inherits the root bound. "
             r"Evidence: VERIFIED\_APPROXIMATION (proved bounds), diagnostic."),
        r"\end{table}", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------ Stage 3b
def s3b(runs: Path) -> dict:
    return load(runs / "stage3b/stage3b_summary.json")


def table_stage3b_lookahead(runs: Path) -> str:
    s = s3b(runs)
    p1, st = s["part1_lookahead"], s["grid"]["settings"]
    E = s["expectations"]["part1_lookahead"]
    body = []
    for setting, slab in (("pilot_la", "Pilot"), ("deep_la", "Deep")):
        for m, lab in METHOD_ORDER[6:]:
            cells = []
            for d, _ in S3_DS:
                sel = [x for x in p1 if x["cell"][0] == d and x["cell"][1] == setting and x["method"] == m]
                cells += [s3_span(x["calls_on_main"] for x in sel) + "/" + s3_span(x["calls_on_lookahead"] for x in sel),
                          s3_span(x["lookahead_skips_on"] for x in sel),
                          s3_span(x["installed_on"] for x in sel) + "/" + s3_span(x["installed_off"] for x in sel),
                          s3_span(x["val_on"] for x in sel) + "/" + s3_span(x["val_off"] for x in sel)
                          + " (" + s3_span(x["root_val"] for x in sel) + ")",
                          "".join(sorted({S3_STOP[x["stop_on"]] for x in sel}))
                          + "/" + "".join(sorted({S3_STOP[x["stop_off"]] for x in sel}))]
            body.append(f"{slab} & {s3_label(lab)} & " + " & ".join(cells) + r" \\")
        if setting == "pilot_la":
            body.append(r"\midrule")
    cpl = {c[0]: c[2] for c in s["grid"]["part1_lookahead"]["cells"]}
    lines = [r"\begin{table*}[!htbp]", r"\centering", r"\footnotesize",
             r"\setlength{\tabcolsep}{4pt}", r"\renewcommand{\arraystretch}{1.12}",
             r"\caption{Lookahead with a reserve that covers one full two-step expansion (Stage 3b), Arm A. "
             r"Proof calls used by the lookahead-on compile (main/lookahead), lookahead calls refused for budget, "
             r"installed actions (on/off), validation inputs accepted (on/off, root in parentheses) and stop "
             r"reasons (on/off). Ranges over three byte budgets.}",
             r"\label{tab-stage3b-lookahead}",
             r"\begin{tabular}{@{}ll" + "ccccc" * 2 + r"@{}}", r"\toprule",
             r" & & \multicolumn{5}{c}{OptDigits} & \multicolumn{5}{c}{PenDigits} \\",
             r"\cmidrule(lr){3-7}\cmidrule(lr){8-12}",
             r"Region & Method & Calls & Refused & Act. & Val. & Stop & Calls & Refused & Act. & Val. & Stop \\",
             r"\midrule"] + body + [
        r"\bottomrule", r"\end{tabular}",
        r"\par\smallskip\begin{minipage}{\textwidth}\footnotesize "
        rf"Pilot: depth {st['pilot_la']['max_depth']}, {st['pilot_la']['max_features']} features, "
        rf"{cpl['pilot_la']} proof calls; deep: depth {st['deep_la']['max_depth']}, {st['deep_la']['max_features']} "
        rf"features, " + f"{cpl['deep_la']:,}".replace(",", "{,}") + r" calls; lookahead fraction "
        rf"{st['pilot_la']['lookahead_fraction']} in both (declared before running so that the reserve covers the "
        r"$4f^2$ upper bound on lookahead proofs and the main pool covers the $1+2f$ root level). Bytes "
        + ", ".join(f"{b:,}".replace(",", "{,}") for b in sorted({c[1] for c in s["grid"]["part1_lookahead"]["cells"]}))
        + rf". Complete expansions: {E['complete']} of {E['compiles_on']}; lookahead-on and -off artifacts identical "
        rf"in {E['same_artifact_on_off']} of {E['compiles_on']} cells. Stop: N no action with positive development "
        r"gain. Construction on 64 development rows, reporting on the frozen validation subset of 128. "
        r"Evidence: VERIFIED\_APPROXIMATION, ideal polynomial scores; no HE execution.\end{minipage}",
        r"\end{table*}", ""]
    return "\n".join(lines)


def table_stage3b_synthetic(runs: Path) -> str:
    s = s3b(runs)
    p2, E = s["part2_synthetic"], s["expectations"]["part2_synthetic_control"]
    body = []
    for m, lab in S3_VARIANTS:
        a = [x for x in p2 if x["variant"] == m and x["cell"][1] == "pilot"]
        h = [x for x in p2 if x["variant"] == m and x["cell"][1] == "handbook"]
        hb = E["handbook_expected"].get(m)
        body.append(f"{s3_label(lab).replace(', no lookahead', ', no LA')} & {s3_span(x['val_accepted'] for x in a)} & "
                    f"{s3_span(x['public_bytes'] for x in a)} & {s3_span(x['nodes'] for x in a)} & "
                    f"{s3_span(x['installed_dev_rows_rescued'] for x in a)} & "
                    f"{s3_span(x['val_accepted'] for x in h)} & {'--' if hb is None else hb}" + r" \\")
        if m in ("global_pair_interval", "sparse_bundle"):
            body.append(r"\midrule")
    d = s["part2_ratio_diag"]["all"]
    pilot_cells = sorted({(c[1], c[2]) for c in [x["cell"][1:] for x in p2 if x["cell"][1] == "pilot"]})
    lines = HEAD + [
        r"\caption{Positive control (Stage 3b): the Stage 3 pipeline on the synthetic pilot, Arm A. Validation "
        r"inputs accepted of 128, realized bytes, nodes and development rows rescued by installed actions "
        r"(ranges over the Stage 3 byte and call budgets), and the Handbook reproduction cell.}",
        r"\label{tab-stage3b-synthetic}",
        r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
        r" & \multicolumn{4}{c}{Stage 3 pilot budgets} & \multicolumn{2}{c}{Handbook cell} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}",
        r"Method & Val. & Bytes & Nodes & Resc. & Val. & Exp. \\", r"\midrule"] + body + [
        r"\bottomrule", r"\end{tabular}",
        note(rf"Stage 3 pilot budgets: depth 4, at most 4 features (the input has 2), {len(pilot_cells)} byte "
             r"$\times$ call cells (bytes 8{,}192, 32{,}768, 131{,}072; calls 33, 129). Handbook cell: the synthetic "
             r"pilot's own options (16{,}384 bytes, 65 calls, depth 5, 2 features, lookahead on); "
             r"LA: lookahead. "
             rf"Exp.: Handbook value; reproduced: {'yes' if E['handbook_reproduced'] else 'no'}. Fresh node bound / root bound on the "
             rf"largest uniform tree: median {d['p50']:.2f}, minimum {d['min']:.2f}, below 1 for "
             rf"{100 * d['share_below_1']:.0f}\,\% of node--pair bounds (OptDigits/PenDigits: never below 1, "
             r"Table~\ref{tab-stage3-tightening}). Evidence: VERIFIED\_APPROXIMATION bounds; acceptance on the "
             r"pilot's frozen \emph{bounded} simulated validation scores (not CKKS)."),
        r"\end{table}", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------ Stage 4
POLICY_LABEL = {"P1": "P1 always precise", "P2": "P2 selective, batch-local", "P3": "P3 selective, pooled",
                "ORACLE_P2": "Oracle, batch-local$^\\dagger$", "ORACLE_P3": "Oracle, pooled$^\\dagger$"}


SHORT_POLICY = {"P1": "P1", "P2": "P2", "P3": "P3", "ORACLE_P2": "Oracle P2$^\\dagger$", "ORACLE_P3": "Oracle P3$^\\dagger$"}


def s4(runs: Path) -> dict:
    return load(runs / "stage4/stage4_summary.json")


def fmt_int(x) -> str:
    return f"{int(round(x)):,}".replace(",", "{,}")


def table_stage4_service(runs: Path) -> str:
    s = s4(runs)
    c = s["campaign"]
    cols = ["fast_b1", "precise_b1", "fast_b16", "precise_b16"]
    groups = [("C: pack, encrypt", ["client_read_pack", "client_encode_encrypt"]),
              ("C: serialize inputs", ["client_serialize_inputs"]),
              ("S: deserialize inputs", ["server_deserialize_inputs"]),
              ("S: first affine", ["server_first_affine"]),
              ("S: activation poly.", ["server_activation_polynomial"]),
              ("S: output affine", ["server_output_affine"]),
              ("S/C: outputs (de)ser.", ["server_serialize_outputs", "client_deserialize_outputs"]),
              ("C: decrypt, decode", ["client_decrypt_decode"]),
              ("C: gate, driver I/O", ["client_gate", "driver_export_parse", "unattributed"])]
    body = []
    for lab, keys in groups:
        body.append(lab + " & " + " & ".join(f"{sum(c['phases'][k]['seconds'][p] for p in keys):.3f}" for k in cols) + r" \\")
    body.append(r"\midrule")
    body.append(r"Service time $S$, mean & " + " & ".join(f"{c['service'][k]['S']['mean']:.2f}" for k in cols) + r" \\")
    body.append(r"Service time $S$, sd & " + " & ".join(f"{c['service'][k]['S']['sd']:.3f}" for k in cols) + r" \\")
    body.append("Server work (S rows) & " + " & ".join(f"{c['service'][k]['server']['mean']:.2f}" for k in cols) + r" \\")
    body.append("Ciphertext MB (in+out) & " + " & ".join(
        f"{(c['bytes'][k]['input'] + c['bytes'][k]['output']) / 1e6:.0f}" for k in cols) + r" \\")
    body.append("Batches measured & " + " & ".join(str(c["service"][k]["S"]["n"]) for k in cols) + r" \\")
    su = c["setup"]
    fsh = c["phases"]["fast_b16"]["share_of_S"]
    enc_share = fsh["client_read_pack"] + fsh["client_encode_encrypt"] + fsh["client_serialize_inputs"] + fsh["server_deserialize_inputs"]
    lines = HEAD + [
        r"\caption{Warm service cost per batch on real OpenFHE (Stage 4 campaign), OptDigits MLP, seconds of "
        r"single-thread work on one host. Batch 1 = one request (8 slots), batch 16 = 16 requests (16 slots).}",
        r"\label{tab-stage4-service}",
        r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
        r" & \multicolumn{2}{c}{Batch 1} & \multicolumn{2}{c}{Batch 16} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Phase (mean s) & Fast & Prec. & Fast & Prec. \\", r"\midrule"] + body + [
        r"\bottomrule", r"\end{tabular}",
        note(r"C: client side, S: server side (same host). Contexts and keys are built once per server (cold setup, separate: fast "
             rf"{su['fast']['total_mean']:.2f}\,s, precise {su['precise']['total_mean']:.2f}\,s; evaluation keys "
             rf"{su['fast']['key_bytes']['evaluation_mult_keys'] / 1e6:.1f} and "
             rf"{su['precise']['key_bytes']['evaluation_mult_keys'] / 1e6:.1f}\,MB). $S$ runs from input export to the "
             r"end of the client gate and includes encryption, serialization and deserialization of every ciphertext "
             r"(no network; bytes are what would cross a link). Input-side work (pack, encrypt, serialize, "
             rf"deserialize) is {100 * enc_share:.0f}\,\% of the fast batch time. Server RSS after both setups "
             rf"{su['rss_kb_after_setup']['mean'] / 1024:.0f}\,MiB; peak "
             rf"{max(v['peak_rss_kb_max'] for v in c['rss'].values()) / 1024:.0f}\,MiB. "
             r"HEStd\_128\_classic, FLEXIBLEAUTO, $N=2^{15}$; OpenFHE 1.5.1, OpenMP off. Evidence: measured cost "
             r"(COST), validation rows only."),
        r"\end{table}", ""]
    return "\n".join(lines)


def table_stage4_policies(runs: Path) -> str:
    s = s4(runs)
    d = s["des"]
    agg, rel = d["agg"], d["relative_to_P1"]
    sel = [(16, r) for r in (0.3, 0.7, 1.1)] + [(1, 0.5)]
    body = []
    for b, rho in sel:
        for pol in ("P1", "P2", "P3", "ORACLE_P2", "ORACLE_P3"):
            a = agg[f"{pol}|{b}|{rho}"]; r = rel[f"{pol}|{b}|{rho}"]
            stt = a["states"]
            body.append(f"{b} & {rho} & {POLICY_LABEL[pol]} & {stt['ACCEPT_FAST']:.0f} & {stt['ACCEPT_PRECISE']:.0f} & "
                        f"{stt['INCONCLUSIVE']:.0f} & {a['retried']['mean']:.0f} & "
                        f"{a['work_seconds_per_request']['mean']:.2f} ({r['work_seconds_per_request']['mean']:.2f}) & "
                        f"{a['server_seconds_per_request']['mean']:.2f} & {a['bytes_per_request']['mean'] / 1e6:.0f} & "
                        f"{a['throughput']['mean']:.3f} & {a['latency_mean']['mean']:.1f} & {a['latency_p95']['mean']:.1f}"
                        + r" \\")
        body.append(r"\midrule")
    body = body[:-1]
    g = d["grid"]
    ov = d["accepted_overlap_vs_P1"]
    wrong = max(a["accepted_wrong_reference"]["max"] for k, a in agg.items() if not k.startswith("ORACLE"))
    unsup = max(a["states"]["UNSUPPORTED"] for a in agg.values())
    fail = max(a["states"]["EXECUTION_FAILURE"] for a in agg.values())
    lines = [r"\begin{table*}[!htbp]", r"\centering", r"\footnotesize",
             r"\setlength{\tabcolsep}{4pt}", r"\renewcommand{\arraystretch}{1.12}",
             r"\caption{Value of selection on a request stream (Stage 4, trace-driven simulation on measured warm "
             r"OpenFHE batches), OptDigits MLP. Final states per 512 attempted requests, retried requests, work and "
             r"server work per attempted request (s; ratio to P1 in parentheses), ciphertext MB per request, "
             r"throughput (requests/s) and arrival-to-response latency (s). Means over 5 seeds.}",
             r"\label{tab-stage4-policies}",
             r"\begin{tabular}{@{}cclrrrrrrrrrr@{}}", r"\toprule",
             r"$b$ & $\rho$ & Policy & Fast & Prec. & Inc. & Retr. & Work/req & Server/req & MB/req & Thru. & "
             r"Mean lat. & p95 lat. \\", r"\midrule"] + body + [
        r"\bottomrule", r"\end{tabular}",
        r"\par\smallskip\begin{minipage}{\textwidth}\footnotesize "
        r"$\rho$: arrival rate as a fraction of P1's full-batch capacity $b/\bar P_b$. "
        rf"Stream: {128 * g['n_perm']} requests ({g['n_perm']} permutations of the 128 validation rows), Poisson "
        rf"arrivals; wait limit $W={g['W']['16']:.0f}$\,s at $b=16$. Fast and precise artifacts: root table and "
        r"precise global table; the proposed and the best simple selective policy use the same root artifact (Stage 3), "
        r"so they tie and are reported once as P2/P3. "
        rf"Largest mean count over all {len(agg)} policy/load cells: UNSUPPORTED {unsup:.0f}, EXECUTION\_FAILURE {fail:.0f}. "
        r"Accepted-set overlap with P1 at $b=16$: P2 "
        rf"{ov['P2|16']['only_policy'][1]} extra / {ov['P2|16']['only_P1'][1]} missing rows at most, P3 "
        rf"{ov['P3|16']['only_policy'][1]} / {ov['P3|16']['only_P1'][1]}; accepted disagreements with the reference "
        rf"(client-verifiable policies): {wrong}. $^\dagger$Oracle: the fast gate accepts exactly the inputs whose fast "
        r"winner equals the reference winner; it is \emph{not} client-verifiable and only shows the ceiling. "
        r"Evidence: COST-SIM (validated against real wall-clock runs, Table~\ref{tab-stage4-live}); final states "
        r"from measured CKKS scores (EMPIRICAL\_HE).\end{minipage}",
        r"\end{table*}", ""]
    return "\n".join(lines)


def table_stage4_live(runs: Path) -> str:
    s = s4(runs)
    lv = s["live"]
    body = []
    for v in lv["des_validation"]["results"]:
        pol = v["policy"]
        rr = [r for r in lv["runs"] if r["policy"] == pol]
        o, p, e = v["observed_live_mean_of_reps"], v["predicted"], v["relative_error"]
        stt = collections_counter_mean([r["states"] for r in rr])
        body.append(f"{POLICY_LABEL[pol]} & {stt.get('ACCEPT_FAST', 0):.0f}/{stt.get('ACCEPT_PRECISE', 0):.0f}/"
                    f"{stt.get('INCONCLUSIVE', 0):.0f} & "
                    f"{o['latency_mean']:.1f} & {p['latency_mean']:.1f} & {100 * e['latency_mean']:+.1f} & "
                    f"{o['latency_p95']:.1f} & {p['latency_p95']:.1f} & {100 * e['latency_p95']:+.1f} & "
                    f"{o['throughput']:.3f} & {100 * e['throughput']:+.1f} & {'yes' if v['pass'] else 'no'}" + r" \\")
    R = s["R_measured"]
    lines = [r"\begin{table*}[!htbp]", r"\centering", r"\footnotesize",
             r"\setlength{\tabcolsep}{4pt}", r"\renewcommand{\arraystretch}{1.12}",
             r"\caption{Real wall-clock policy runs on the warm OpenFHE server versus the trace-driven simulation on the "
             rf"same arrival trace (Stage 4 validation), $b=16$, $\rho={lv['rho']}$, {lv['n_requests']} validation "
             r"requests. Live values are means of two repetitions; latencies in seconds; errors in \%.}",
             r"\label{tab-stage4-live}",
             r"\begin{tabular}{@{}lcrrrrrrrrc@{}}", r"\toprule",
             r" & & \multicolumn{3}{c}{Mean latency} & \multicolumn{3}{c}{p95 latency} & \multicolumn{2}{c}{Throughput} & \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}",
             r"Policy & Fast/Prec./Inc. & Live & Sim. & Err. & Live & Sim. & Err. & Live & Err. & Pass \\",
             r"\midrule"] + body + [
        r"\bottomrule", r"\end{tabular}",
        r"\par\smallskip\begin{minipage}{\textwidth}\footnotesize "
        rf"Declared criterion: mean and p95 latency within $\pm$10\,\%, throughput within $\pm$5\,\% "
        rf"(simulation: {lv['des_validation']['replicates']} service-draw replicates). Arrival rate "
        rf"{lv['lambda']:.3f} requests/s; wait limit {lv['W']:.0f}\,s. Measured retry coordination $R$ (scheduler "
        rf"bookkeeping per retry batch, batch-local and pooled): at most {1e6 * R['used_in_model']:.0f}\,$\mu$s. "
        r"One host, single-threaded OpenFHE; no network, so no network-latency claim. $^\dagger$Not "
        r"client-verifiable. Evidence: COST (live), COST-SIM (simulation).\end{minipage}",
        r"\end{table*}", ""]
    return "\n".join(lines)


def collections_counter_mean(dicts):
    keys = {k for d in dicts for k in d}
    return {k: sum(d.get(k, 0) for d in dicts) / len(dicts) for k in keys}


def table_stage4_amortized(runs: Path) -> str:
    s = s4(runs)
    am = s["amortized"]
    Hs = [1, 128, 10000]
    body = []
    for b in (16, 1):
        for pol in ("P1", "P2", "P3", "ORACLE_P3"):
            x = am[f"{pol}|{b}"]
            body.append(f"{b} & {SHORT_POLICY[pol]} & {x['setup_seconds']:.2f} & {x['key_bytes'] / 1e6:.0f} & "
                        + " & ".join(f"{x['work_per_request_at_H'][str(H)]:.2f}" for H in Hs) + r" \\")
        if b == 16:
            body.append(r"\midrule")
    lines = HEAD + [
        r"\caption{Cold setup, reported separately and amortized (Stage 4): work per attempted request (s) "
        r"including setup spread over a horizon of $H$ requests, at $\rho=0.5$.}",
        r"\label{tab-stage4-amortized}",
        r"\begin{tabular}{@{}clrrrrr@{}}", r"\toprule",
        r"$b$ & Policy & Setup s & Keys MB & " + " & ".join(f"$H={fmt_int(H)}$" for H in Hs) + r" \\",
        r"\midrule"] + body + [
        r"\bottomrule", r"\end{tabular}",
        note(r"Setup = context + key generation + evaluation-key serialization for each profile the policy uses "
             r"(P1: precise only). Keys: public + evaluation keys that a client would send once. Warm work from the "
             r"simulation (Table~\ref{tab-stage4-policies}). $^\dagger$Not client-verifiable. Evidence: COST, COST-SIM."),
        r"\end{table}", ""]
    return "\n".join(lines)


def table_stage4b_wait(runs: Path) -> str:
    s = load(runs / "stage4b/stage4b_summary.json")
    A, Rl, E = s["agg"], s["relative_to_P1"], s["expectations"]
    Ws = s["W"]
    rhos = [0.1, 0.3, 0.5, 0.9, 1.5, 3.0]
    body = []
    for rho in rhos:
        cells = []
        for w in Ws:
            p1, p3 = A[f"{w}|P1|{rho}"], A[f"{w}|P3|{rho}"]
            cells += [f"{p1['work_seconds_per_request']['mean']:.2f}", f"{p3['work_seconds_per_request']['mean']:.2f}",
                      f"{Rl[f'{w}|P3|{rho}']['work_seconds_per_request']['mean']:.2f}",
                      f"{p1['latency_p95']['mean']:.0f}", f"{p3['latency_p95']['mean']:.0f}"]
        body.append(f"{rho} & " + " & ".join(cells) + r" \\")
    adv = E["P3_work_advantage_rhos_by_W"]
    val = s["validation"]["results"]
    verr = max(max(abs(x["relative_error"][k]) for k in x["relative_error"]) for x in val)
    head = " & ".join(rf"\multicolumn{{5}}{{c}}{{$W={w}$\,s}}" for w in Ws)
    cm = "".join(rf"\cmidrule(lr){{{2 + 5 * i}-{6 + 5 * i}}}" for i in range(len(Ws)))
    sub = " & ".join(["P1 & P3 & Ratio & P1 & P3"] * len(Ws))
    lines = [r"\begin{table*}[!htbp]", r"\centering", r"\footnotesize",
             r"\setlength{\tabcolsep}{4pt}", r"\renewcommand{\arraystretch}{1.12}",
             r"\caption{Longer wait limit (Stage 4b), $b=16$, OptDigits MLP: work per attempted request (s), P3/P1 "
             r"work ratio and p95 latency (s) for always-precise (P1) and pooled selective (P3) at three wait limits. "
             r"Means over 5 seeds of 512 validation requests.}",
             r"\label{tab-stage4b-wait}",
             r"\begin{tabular}{@{}c" + "rrrrr" * len(Ws) + r"@{}}", r"\toprule",
             rf" & {head} \\", cm,
             rf"$\rho$ & {sub} \\", r"\midrule"] + body + [
        r"\bottomrule", r"\end{tabular}",
        r"\par\smallskip\begin{minipage}{\textwidth}\footnotesize Columns per wait limit: work of P1 and P3, their "
        r"ratio (mean of per-seed ratios), then p95 latency of P1 and P3. P3 does less work than P1 at "
        + "; ".join(rf"$W={w}$\,s: " + (", ".join(f"$\\rho={r}$" for r in adv[str(w)]) if adv[str(w)] else "no load")
                    for w in Ws)
        + rf". Live validation ($W=30$\,s, $\rho={s['live']['rho']}$, P1 and P3): largest simulation error "
        rf"{100 * verr:.1f}\,\%. Same measured service pool, gate outcomes, arrival streams and seeds as "
        r"Table~\ref{tab-stage4-policies}; only $W$ differs. Evidence: COST-SIM, validated by COST.\end{minipage}",
        r"\end{table*}", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------ evidence
def ev(runs: Path) -> dict:
    return load(runs / "evidence/evidence_summary.json")


def table_evidence_approximation(runs: Path) -> str:
    s = ev(runs)["approximation"]
    body = []
    for ds, lab in (("optdigits", "OptDigits MLP"), ("pendigits", "PenDigits MLP")):
        for p in ("fast", "precise"):
            a = s[ds][p]
            body.append(f"{lab} & {p.capitalize()} & {a['rows']['dev']}+{a['rows']['val']} & {fmt_int(a['pairs_checked'])} & "
                        f"{a['violations']} & {a['max_abs_residual']:.2f} & {a['max_published_abs_bound']:.2f} & "
                        f"{a['max_residual_over_bound']:.2f} & {a['min_slack']:.2f} & "
                        f"{'yes' if a['outward_rounding_all_nonnegative'] else 'no'} & {a['owner_recheck'].lower()}" + r" \\")
    for p in ("fast", "precise"):
        c = s["optdigits_cnn"][p]
        body.append(f"OptDigits CNN & {p.capitalize()} & 0+{c['val_rows']} & -- & "
                    f"{c['starter_val_audit_point_violations']} & -- & -- & -- & -- & -- & --" + r" \\")
    lines = [r"\begin{table*}[!htbp]", r"\centering", r"\footnotesize",
             r"\setlength{\tabcolsep}{4pt}", r"\renewcommand{\arraystretch}{1.12}",
             r"\caption{Approximation certificate validation: exact reference against the exact polynomial. For every "
             r"development and validation row, each signed class-gap residual $d_{ij}=(f_i-f_j)-(p_i-p_j)$ must lie in "
             r"the published interval of its leaf.}",
             r"\label{tab-evidence-approximation}",
             r"\begin{tabular}{@{}llrrrrrrrcc@{}}", r"\toprule",
             r"Model & Profile & Rows (dev+val) & Pair checks & Viol. & Max $|d|$ & Max bound & Max $|d|$/bound & "
             r"Min slack & Outward & Recheck \\", r"\midrule"] + body + [
        r"\bottomrule", r"\end{tabular}",
        r"\par\smallskip\begin{minipage}{\textwidth}\footnotesize Fast artifact: root table (absolute pair bounds); "
        r"precise artifact: precise global table. Exact rational arithmetic; residuals of the frozen pilot rows "
        r"(official test untouched). Outward: every published bound is at least the freshly certified bound "
        r"(dyadic outward rounding). Recheck: starter owner recheck re-establishes the public artifact from a fresh "
        r"certificate. CNN: starter audit counter on its 32 validation rows only; " + CNN_LABEL + r" Evidence: VERIFIED\_APPROXIMATION "
        r"(a proof over the whole supported domain; the rows are a consistency check, not the proof).\end{minipage}",
        r"\end{table*}", ""]
    return "\n".join(lines)


def table_evidence_execution(runs: Path) -> str:
    e = ev(runs)["execution"]
    order = ["Stage 2 cold, fast-only", "Stage 2 cold, precise-only", "Stage 2 cold, policy leg",
             "Stage 4 warm campaign (warm-up)", "Stage 4 warm campaign", "Stage 4 live", "Stage 4b live",
             "Stage 4 smoke (unused)"]
    sc = {(x["scope"], x["profile"]): x for x in e["scopes"]}
    short = {"Stage 2 cold, fast-only": "S2 cold, fast-only", "Stage 2 cold, precise-only": "S2 cold, precise-only",
             "Stage 2 cold, policy leg": "S2 cold, policy leg", "Stage 4 warm campaign (warm-up)": "S4 warm-ups",
             "Stage 4 warm campaign": "S4 warm campaign", "Stage 4 live": "S4 live", "Stage 4b live": "S4b live",
             "Stage 4 smoke (unused)": "S4 smoke (unused)"}
    body = []
    for p in ("fast", "precise"):
        body.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{{p.capitalize()} profile}}}} \\")
        for o in order:
            x = sc.get((o, p))
            if x is None: continue
            body.append(f"{short[o]} & {x['executions']} & {x['rows']} & {x['max_error']:.2e} & "
                        f"{100 * x['max_error'] / x['eta']:.2f} & {x['exceedances']}" + r" \\")
        t = e["total"][p]
        body.append(rf"All scopes & {t['executions']} & {fmt_int(t['rows'])} & "
                    rf"{t['max_error']:.2e} & {100 * t['max_error'] / t['eta']:.2f} & {t['exceedances']}" + r" \\")
        if p == "fast": body.append(r"\midrule")
    eta = {p: e["total"][p]["eta"] for p in ("fast", "precise")}
    lines = HEAD + [
        r"\caption{Execution error: decoded OpenFHE scores against the same exact polynomial, per profile and run "
        r"scope (OptDigits MLP, validation rows). Maximum over executed rows and classes.}",
        r"\label{tab-evidence-execution}",
        r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
        r"Scope & Batches & Rows & Max error & \% of $\eta$ & Exceed. \\", r"\midrule"] + body + [
        r"\bottomrule", r"\end{tabular}",
        note(rf"Configured allowance $\eta$: fast $2^{{-16}}$ ({eta['fast']:.2e}), precise $2^{{-20}}$ "
             rf"({eta['precise']:.2e}). An exceedance is a row whose largest class error exceeds $\eta$. Errors include "
             r"the binary64 conversion of inputs and coefficients. $\eta$ is an assumption "
             r"(\texttt{formal\_eta\_validated: false}); these observations support conditional agreement on the "
             r"executed rows only, not a uniform bound. S2/S4/S4b: Stage 2, 4, 4b. Cold: fresh process and keys per run; "
             r"warm: one server process. "
             r"Evidence: EMPIRICAL\_HE."),
        r"\end{table}", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------ Stage 5
S5_DS = [("optdigits", "OptDigits MLP"), ("pendigits", "PenDigits MLP"), ("optdigits_cnn", "OptDigits CNN$^\\ast$")]
S5_ROOT = "stage5"   # under --runs/..; Stage 5 runs live in SelectiveHE/runs/stage5


def s5(runs: Path) -> dict:
    return load(runs.parent / S5_ROOT / "stage5_summary.json")


def pct(x) -> str:
    return "--" if x is None else f"{100 * x:.1f}"


def table_stage5_coverage(runs: Path) -> str:
    s = s5(runs)
    body = []
    for ds, lab in S5_DS:
        for sd, b in s["per_seed"][ds].items():
            n = b["n"]
            if "ckks" in b:
                c = b["ckks"]
                fast = f"{c['fast_accepted']} ({pct(c['fast_coverage_all'])})"
                elig = pct(c["fast_coverage_eligible"])
                ceil = pct(c["agreement_ceiling"])
                p1 = pct(c["final_P1"]); sel = pct(c["final_selective"])
                wr = sum(c["accepted_wrong_reference"].values())
                acc_n = c["fast_accepted"] + c["precise_accepted"]
            else:
                r = b["ideal"]["global_pair_abs"]; p = b["ideal"]["precise_global"]
                fast = f"{r['accepted']} ({pct(r['coverage_all'])})"
                elig = pct(r["coverage_eligible"]); ceil = pct(b["agreement_ceiling_ideal"])
                p1 = pct(p["coverage_all"]); sel = pct(b["ideal_final_selective"])
                wr = r["accepted_wrong_reference"] + p["accepted_wrong_reference"]
                acc_n = r["accepted"] + p["accepted"]
            body.append(f"{lab} & {sd} & {fmt_int(n)} & {pct(b['reference_accuracy'])} & {pct(b['val_accuracy'])} & "
                        f"{b['reference_ties']} & {ceil} & {fast} & {elig} & {p1} & {sel} & {wr}/{acc_n}" + r" \\")
        body.append(r"\midrule")
    body = body[:-1]
    lines = [r"\begin{table*}[!t]", r"\centering", r"\footnotesize",
             r"\setlength{\tabcolsep}{4pt}", r"\renewcommand{\arraystretch}{1.12}",
             r"\caption{Frozen final evaluation (Stage 5) on the official person-separated UCI test splits, three "
             r"training seeds. Reference accuracy, fast-agreement ceiling, fast gate (root table) with both "
             r"denominators, final coverage of always-precise (P1) and of selective execution, and accepted "
             r"disagreements over accepted labels. Percentages of all attempted test inputs unless noted.}",
             r"\label{tab-stage5-coverage}",
             r"\begin{tabular}{@{}lcrrrrrrrrrr@{}}", r"\toprule",
             r" & & & \multicolumn{2}{c}{Accuracy} & & & \multicolumn{2}{c}{Fast gate} & \multicolumn{2}{c}{Final} & \\",
             r"\cmidrule(lr){4-5}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
             r"Model & Seed & $n$ & Ref. & Val & Ties & Ceil. & Passes (\%) & /elig. & P1 & Sel. & Disagr. \\", r"\midrule"] + body + [
        r"\bottomrule", r"\end{tabular}",
        r"\par\smallskip\begin{minipage}{\textwidth}\footnotesize MLP rows: gates applied to decoded OpenFHE scores of "
        r"every test input (EMPIRICAL\_HE; acceptance is CONDITIONAL\_AGREEMENT under the configured $\eta$, "
        r"\texttt{formal\_eta\_validated: false}). $^\ast$CNN: ideal polynomial evaluation only, no HE execution; its "
        r"columns use ideal polynomial scores (VERIFIED\_APPROXIMATION). Ceiling: fast winner equals the unique "
        r"reference winner. Fast gate /elig.: fast passes over fast-eligible inputs (inside the artifact domain). "
        r"Final Sel.: selective execution, fast pass or precise pass. Disagr.: accepted labels differing from the unique reference / accepting gate evaluations, "
        r"that is, final accepted requests plus fast passes (a request that passes both gates is counted twice; "
        rf"OptDigits seed 7: {s['per_seed']['optdigits']['7']['ckks']['precise_accepted']} + "
        rf"{s['per_seed']['optdigits']['7']['ckks']['fast_accepted']} = "
        rf"{s['per_seed']['optdigits']['7']['ckks']['precise_accepted'] + s['per_seed']['optdigits']['7']['ckks']['fast_accepted']}). Val: same seed's floating reference on the full validation role. Ties: "
        r"inputs without a unique reference winner. Models trained, profiles fitted and artifacts compiled on the "
        r"training partition only, frozen (SHA-256) before the test rows were opened.\end{minipage}",
        r"\end{table*}", ""]
    return "\n".join(lines)


def table_stage5_methods(runs: Path) -> str:
    s = s5(runs)
    seeds = s["seeds"]
    body = []
    for m, lab in METHOD_ORDER:
        cells = []
        for ds, _ in S5_DS:
            v = [s["per_seed"][ds][str(sd)]["ideal"].get(m) for sd in seeds]
            if any(x is None for x in v):
                cells += ["--", "--"]; continue
            cov = [x["coverage_all"] for x in v]; by = [x["public_bytes"] for x in v]
            cells += [f"{pct(statistics.mean(cov))} [{pct(min(cov))}, {pct(max(cov))}]",
                      fmt_int(statistics.mean(by))]
        body.append(f"{SHORT.get(lab, lab)} & " + " & ".join(cells) + r" \\")
        if m == "global_pair_interval":
            body.append(r"\midrule")
    pr = []
    for ds, lab in S5_DS:
        for sd in seeds:
            p = s["per_seed"][ds][str(sd)].get("paired", {})
            for k, v in p.items():
                kind, mth, base = k.split("|")
                if kind == "ideal" and base == "global_pair_abs" and mth in ("uniform", "width", "dense_greedy", "sparse_single", "sparse_bundle"):
                    pr.append((lab, sd, mth, v["coverage_a_minus_b"], v["row_bootstrap_95_interval"]))
    big = max(pr, key=lambda t: abs(t[3])) if pr else None
    vs = []   # proposed vs strong baseline (global_pair_interval), every seed and model
    for ds, lab in S5_DS:
        for sd in seeds:
            v = s["per_seed"][ds][str(sd)].get("paired", {}).get("ideal|sparse_bundle|global_pair_interval")
            if v:
                vs.append((lab, sd, v["coverage_a_minus_b"], v["row_bootstrap_95_interval"]))
    neg = [x for x in vs if x[2] < 0]
    worst = min(vs, key=lambda t: t[2]) if vs else None
    lines = [r"\begin{table*}[!t]", r"\centering", r"\footnotesize",
             r"\setlength{\tabcolsep}{4pt}", r"\renewcommand{\arraystretch}{1.12}",
             r"\caption{Compiler methods on the frozen test splits (Stage 5): fast-gate coverage (\% of all test inputs; "
             r"mean [min, max] over three seeds) on ideal polynomial scores, and realized public bytes (mean). "
             r"Artifacts compiled on development rows at the pilot budgets.}",
             r"\label{tab-stage5-methods}",
             r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{OptDigits MLP} & \multicolumn{2}{c}{PenDigits MLP} & \multicolumn{2}{c}{OptDigits CNN$^\ast$} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
             r"Method & Coverage & Bytes & Coverage & Bytes & Coverage & Bytes \\", r"\midrule"] + body + [
        r"\bottomrule", r"\end{tabular}",
        r"\par\smallskip\begin{minipage}{\textwidth}\footnotesize --: method not in that pilot configuration (CNN: five "
        r"methods). Paired coverage within each seed (row bootstrap, 2{,}000 resamples, seed 123; trained models fixed, "
        r"no writer clustering): "
        + (rf"largest difference of a tree from the root table {100 * big[3]:+.2f}\,pp ({big[2].replace('_', chr(92) + '_')}, "
           rf"{big[0]}, seed {big[1]}; 95\,\% interval [{100 * big[4][0]:.2f}, {100 * big[4][1]:.2f}])" if big else "n/a")
        + (rf". Sparse bundle minus global directional pair (strong baseline, more bytes): below it in {len(neg)} of "
           rf"{len(vs)} model--seed cells, largest gap {100 * worst[2]:+.2f}\,pp ({worst[0]}, seed {worst[1]}; 95\,\% "
           rf"interval [{100 * worst[3][0]:.2f}, {100 * worst[3][1]:.2f}])" if worst else "")
        + r". $^\ast$CNN: ideal polynomial evaluation only, no HE execution. Evidence: VERIFIED\_APPROXIMATION on "
          r"ideal polynomial scores; official test split.\end{minipage}",
        r"\end{table*}", ""]
    return "\n".join(lines)


def table_stage5_cost(runs: Path) -> str:
    s = s5(runs)
    seeds = [str(x) for x in s["seeds"]]
    first = s["per_seed"]["optdigits"][seeds[0]]["des"]["agg"]
    rhos_av = sorted({float(k.split("|")[3]) for k in first})
    pick = [r for r in (0.3, 0.9, 1.5) if r in rhos_av] or rhos_av
    body = []
    for ds, lab in S5_DS[:2]:
        for b, W, rhos in ((16, 30.0, pick), (1, 0.0, [0.5] if 0.5 in rhos_av else rhos_av[:1])):
            for rho in rhos:
                for pol in ("P1", "P2", "P3", "ORACLE_P3"):
                    v = [s["per_seed"][ds][sd]["des"]["agg"][f"{pol}|{b}|{W}|{rho}"] for sd in seeds]
                    wr = [x["work_ratio_P1"] for x in v]
                    body.append(f"{lab} & {b} & {rho} & {POLICY_LABEL[pol]} & "
                                f"{statistics.mean(x['work_seconds_per_request'] for x in v):.2f} & "
                                f"{statistics.mean(wr):.2f} [{min(wr):.2f}, {max(wr):.2f}] & "
                                f"{statistics.mean(x['latency_mean'] for x in v):.1f} & "
                                f"{statistics.mean(x['latency_p95'] for x in v):.1f} & "
                                f"{statistics.mean(x['throughput'] for x in v):.3f}" + r" \\")
            body.append(r"\midrule")
    body = body[:-1]
    n_req = {ds: s["per_seed"][ds][seeds[0]]["n"] for ds, _ in S5_DS[:2]}
    lv = {ds: s["per_seed"][ds].get("7", {}).get("live_validation") for ds, _ in S5_DS[:2]}
    verr = max((max(abs(e) for e in x["relative_error"].values()) for v in lv.values() if v for x in v
                if x["policy"] in ("P1", "P2", "P3")), default=None)
    fails = [(ds, x["policy"], k, e) for ds, v in lv.items() if v for x in v if not x["pass"]
             for k, e in x["relative_error"].items() if abs(e) > (.05 if k == "throughput" else .10)]
    lines = [r"\begin{table*}[!t]", r"\centering", r"\footnotesize",
             r"\setlength{\tabcolsep}{4pt}", r"\renewcommand{\arraystretch}{1.12}",
             r"\caption{Value of selection on the frozen test streams (Stage 5, simulation on each seed's measured warm "
             r"OpenFHE batches and CKKS gate outcomes): work per attempted request (s), ratio to P1 (mean [min, max] "
             r"over seeds), mean and p95 latency (s) and throughput (requests/s). Wait limit 30\,s at $b=16$.}",
             r"\label{tab-stage5-cost}",
             r"\begin{tabular}{@{}lcclrrrrr@{}}", r"\toprule",
             r"Model & $b$ & $\rho$ & Policy & Work/req & Ratio to P1 & Mean lat. & p95 lat. & Thru. \\", r"\midrule"] + body + [
        r"\bottomrule", r"\end{tabular}",
        r"\par\smallskip\begin{minipage}{\textwidth}\footnotesize Stream: every test input once per simulation seed "
        rf"({fmt_int(n_req['optdigits'])} OptDigits, {fmt_int(n_req['pendigits'])} PenDigits requests; p95 over all "
        r"of them), Poisson arrivals, 5 simulation seeds per training seed; means over 3 training seeds. $\rho$: "
        r"fraction of P1's full-batch capacity. $^\dagger$Oracle: not client-verifiable (ceiling only). Live "
        r"wall-clock validation (seed 7, $b=16$, $\rho=0.5$, 128 requests, four policies per MLP): largest simulation "
        + (rf"error of P1--P3 {100 * verr:.1f}\,\%" if verr is not None else "error n/a")
        + "".join(rf"; {DSN[ds]} {pol.replace('ORACLE_P3', 'oracle')} {k.replace('_', ' ')} ${100 * e:+.1f}$\,\% (outside the criterion; a "
                  r"retry deadline falling a fraction of a second either side of the last arrival decides whether the last retry waits $W$)"
                  for ds, pol, k, e in fails)
        + r". One host; no network. CNN: ideal polynomial evaluation only, no HE execution, hence no cost rows. "
          r"Evidence: COST-SIM, validated by COST.\end{minipage}",
        r"\end{table*}", ""]
    return "\n".join(lines)


DSN = {"optdigits": "OptDigits", "pendigits": "PenDigits", "optdigits_cnn": "OptDigits CNN"}


def table_stage5_expectations(runs: Path) -> str:
    E = s5(runs)["expectations"]
    def verdict(d):
        ok = [v["ok"] for v in d.values()]
        return f"{sum(ok)}/{len(ok)} cells hold"
    rows = [
        ("1", r"Reference accuracy within 4\,pp of validation", verdict(E["E1_accuracy_within_4pp"])),
        ("2", r"Fast coverage $\le$ 5/2/5\,\%; ceiling $\ge$ 85/80/85\,\% (OptD./PenD./CNN$^\ast$)", verdict(E["E2_fast_coverage_and_ceiling"])),
        ("3", r"No tree method above root by $>1$\,\% of rows; sparse = dense", verdict(E["E3_compiler"])),
        ("4", r"P1 final coverage OptD.\ 40--65\,\%, PenD.\ 10--35\,\%", verdict(E["E4_precise_final"])),
        ("5", r"Accepted disagreement 0", f"total {E['E5_accepted_disagreement']['total']}"),
        ("6", r"0 $\eta$ exceedances; max error $\le$ 5\,\% of $\eta$",
         "fast {:.1f}\\,\\%, precise {:.1f}\\,\\% of $\\eta$; {} exceedances".format(
             100 * E["E6_eta"]["share_of_eta"]["fast"], 100 * E["E6_eta"]["share_of_eta"]["precise"],
             sum(E["E6_eta"]["exceedances"].values())) + ("" if E["E6_eta"]["ok"] else " (miss)")),
        ("7", r"P2, P3 $\ge 1.25\times$ P1 work ($\rho\ge0.9$); P3/P1 $\ge1$ all $\rho$; oracle $<$ P1 (OptD.)", verdict(E["E7_value_of_selection"])),
        ("8", r"Simulation passes live validation (seed 7)", ", ".join(f"{DSN[k]}: {'pass' if v else 'miss (oracle thru.)'}" for k, v in E["E8_live_validation"].items())),
    ]
    sup = E["headline_selection_saves_work_supported"]
    body = [f"{a} & {b} & {c}" + r" \\" for a, b, c in rows]
    lines = HEAD + [
        r"\caption{Pre-registered Stage 5 expectations and outcomes (declared before the test splits were opened).}",
        r"\label{tab-stage5-expectations}",
        r"\begin{tabular}{@{}cp{0.52\columnwidth}p{0.38\columnwidth}@{}}", r"\toprule", r"\# & Expectation & Outcome \\", r"\midrule"] + body + [
        r"\bottomrule", r"\end{tabular}",
        note(r"Cells: dataset $\times$ seed. Headline ``client-verifiable selection saves work'' (P3 below P1 in work in "
             r"$\ge2$ of 3 seeds): " + ", ".join(f"{k}: {'supported' if v else 'not supported'}" for k, v in sup.items())
             + r". $^\ast$CNN: ideal polynomial evaluation only, no HE execution. Evidence tiers as in "
               r"Tables~\ref{tab-stage5-coverage}--\ref{tab-stage5-cost}."),
        r"\end{table}", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------ Stage 6
def table_stage6_probe(runs: Path) -> str:
    s = load(runs / "stage6/stage6_summary.json")
    ext = load(runs / "stage6/extension_linear.json")["rows"]
    post = load(runs / "stage6/extension_linear_posthoc.json")["rows"]
    cfg = s["configs"]; dss = ["optdigits", "pendigits"]
    n = {d: s["datasets"][d]["n_val"] for d in dss}

    def kb(v):
        if v >= 100_000:                              # whole kB, round half up
            return f"{(v + 500) // 1000:,}".replace(",", "{,}")
        tenths = (v + 50) // 100                      # round half up to 0.1 kB
        return f"{tenths // 10:,}.{tenths % 10}".replace(",", "{,}")

    def span(vals):
        lo, hi = min(vals), max(vals)
        return f"{lo:,}".replace(",", "{,}") if lo == hi else (f"{lo:,}--{hi:,}".replace(",", "{,}"))

    def bspan(rows):
        lo, hi = min(r["bytes"] for r in rows), max(r["bytes"] for r in rows)
        return f"{kb(lo)}--{kb(hi)}"

    def best(rows, d):
        return max(r["val"]["accepted_directional"] for r in rows if r["dataset"] == d)

    def cells(rows):
        return " & ".join(str(best(rows, d)) for d in dss)

    root_b = {d: int(read_comparison(runs / d)["global_pair_abs"]["public_bytes"]) for d in dss}
    dir_b = {d: int(read_comparison(runs / d)["global_pair_interval"]["public_bytes"]) for d in dss}
    root_v = {d: int(read_comparison(runs / d)["global_pair_abs"]["n_accepted"]) for d in dss}
    dir_v = {d: int(read_comparison(runs / d)["global_pair_interval"]["n_accepted"]) for d in dss}
    pca = [r for r in cfg if r["design"] == "pca"]
    anc = [r for r in cfg if r["design"] == "anchor" and r["within_budget"]]
    over = [r for r in cfg if r["design"] == "anchor" and not r["within_budget"]]
    ks = sorted({r["k"] for r in anc}); radii = sorted({r["radius"] for r in anc}, key=lambda x: eval(x))
    ext_sel = [r for r in ext if r["design"] != "root"]
    post_sel = [r for r in post if r["design"] != "root"]
    pb = max(post_sel, key=lambda r: r["val"]["accepted_directional"])
    agree = {d: s["datasets"][d]["agreement"]["val"] for d in dss}
    inside = {d: max(r["inside"]["val"] for r in anc if r["dataset"] == d) for d in dss}
    tot = (len(pca) + len(anc) + len(over)) // len(dss)
    viol = sum(r["audit_train_dev_val_violations"] for r in cfg)
    dis = sum(r[x]["accepted_disagreements"] for r in cfg for x in ("dev", "val", "valall"))
    dis += sum(r[x]["accepted_disagreements"] for r in ext + post for x in ("dev", "val", "valall"))
    ap = sum(r["audit_points"] for r in cfg)
    body = [
        rf"Root table (abs.\ pair) & 1 & {kb(root_b['optdigits'])} / {kb(root_b['pendigits'])} & {root_v['optdigits']} & {root_v['pendigits']} \\",
        rf"Global dir.\ pair & 1 & {kb(dir_b['optdigits'])} / {kb(dir_b['pendigits'])} & {dir_v['optdigits']} & {dir_v['pendigits']} \\",
        r"\midrule",
        rf"(a) PCA tree, $d={min(r['depth'] for r in pca)}$--${max(r['depth'] for r in pca)}$ & {span([r['regions'] for r in pca])} & {bspan(pca)} & {cells(pca)} \\",
        rf"(b) Anchors, $k\le {max(ks)}$ & {span([r['regions'] for r in anc])} & {bspan(anc)} & {cells(anc)} \\",
        rf"(b) Anchors, over budget & {span([r['regions'] for r in over])} & {bspan(over)} & {cells(over)} \\",
        r"\midrule",
        rf"Linear, dev-selected & -- & -- & {cells(ext_sel)} \\",
        rf"Linear, largest in budget\textsuperscript{{a}} & -- & -- & {cells(post_sel)} \\",
        r"\midrule",
        rf"Fast agrees with ref. & -- & -- & {agree['optdigits']} & {agree['pendigits']} \\",
    ]
    lines = HEAD + [
        r"\caption{Exploratory probe of client-routable region families (Stage 6) on validation rows; the test splits "
        rf"were not used. Largest number of the {n['optdigits']} validation inputs per MLP that pass the fast gate "
        r"over all configurations of a row, with the bytes of the public artifact. "
        r"Evidence: VERIFIED\_APPROXIMATION (proved bounds), ideal polynomial scores, exploratory.}",
        r"\label{tab-stage6-probe}",
        r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
        r"Design & Regions & kB (OptD./PenD.) & OptD. & PenD. \\", r"\midrule"] + body + [
        r"\bottomrule", r"\end{tabular}",
        note(rf"{tot} configurations per MLP; budget 1\,MiB. Routing uses the plaintext input only. "
             rf"(a): public principal directions of the training inputs, median splits, depth $d$. (b): training rows as anchors "
             rf"(nearest to $k$-means centres), $\ell_\infty$ box of radius $r={radii[0]}$--${radii[-1]}$, root bound outside every box; "
             rf"over budget: $k=1{{,}}024$ or every training row (diagnostic). At most "
             rf"{inside['optdigits']} (OptD.) and {inside['pendigits']} (PenD.) of {n['optdigits']} validation inputs fall in a box. \textsuperscript{{a}}Chosen after the interval results (post hoc): "
             rf"best is PenD.\ $k={pb['k']}$, $r={pb['radius']}$. Accepted disagreements: {dis}; bound violations in "
             + f"{ap:,}".replace(",", "{,}") + rf" row--region checks on training, development and validation rows: {viol}."),
        r"\end{table}", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------ claims map
CLAIMS = [
    (r"Lemma~1: conditional soundness (premises: verified bounds, $\eta$ holds, honest execution)", "--",
     r"Section~\ref{sec:rule}, \ref{tab-evidence-approximation}, \ref{tab-evidence-execution}", r"VA, CA"),
    ("OBSERVED_SOUNDNESS", "5", r"\ref{tab-stage5-coverage}", r"HE"),
    ("Fast network agrees on most inputs; the table certifies few", "1, 5",
     r"\ref{tab-stage1-counts}, \ref{tab-stage5-coverage}", r"VA; HE"),
    ("No compiler method beats the root table on the MLPs (a comparison at a floor)", "3, 3b, 5",
     r"\ref{tab-stage3-coverage}, \ref{tab-stage5-methods}, Suppl.\ S1", r"VA"),
    ("On the synthetic control trees help, and the global directional pair beats the bundle", "3b",
     r"Section~\ref{sec:stage3}", r"VA (simulated scores)"),
    ("A retry costs a full precise batch; break-even pass rates", "2, 4",
     r"\ref{tab-stage2-cost}, Fig.~\ref{fig:breakeven}", r"COST + model"),
    ("With a verifiable gate, selection does not save work", "4, 4b, 5",
     r"\ref{tab-stage4-policies}, \ref{tab-stage4b-wait}, \ref{tab-stage5-cost}, Suppl.\ S1, Figs.~\ref{fig:work}, \ref{fig:latency}",
     r"COST; COST-SIM"),
    ("An oracle gate would save work", "4, 5", r"\ref{tab-stage4-policies}, \ref{tab-stage5-cost}",
     r"COST-SIM (not verifiable)"),
    (r"Observed CKKS error stays within the allowance $\eta$", "2, 4, 5",
     r"\ref{tab-evidence-execution}, \ref{tab-stage5-expectations}", r"HE (observed)"),
    ("Principal-direction and anchor regions do not help", "6", r"\ref{tab-stage6-probe}",
     r"VA, exploratory"),
]


def table_claims(runs: Path) -> str:
    s = s5(runs)
    mlp = [b["ckks"] for ds in ("optdigits", "pendigits") for b in s["per_seed"][ds].values()]
    n_eval = sum(c["fast_accepted"] + c["precise_accepted"] for c in mlp)
    n_fast = sum(c["fast_accepted"] for c in mlp)
    n_wrong = sum(sum(c["accepted_wrong_reference"].values()) for c in mlp)
    observed = (f"Observed: {n_wrong} accepted disagreements in {fmt_int(n_eval)} accepting gate evaluations "
                f"({n_fast} fast)")
    body = [rf"{observed if c == 'OBSERVED_SOUNDNESS' else c} & {st} & {t} & {e} \\" for c, st, t, e in CLAIMS]
    lines = HEAD + [
        r"\caption{Headline claims, the stage that supports each, where the evidence is shown and its evidence tier. "
        r"CNN results are ideal polynomial evaluation only.}",
        r"\label{tab-claims}",
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.36\columnwidth}>{\raggedright\arraybackslash}p{0.08\columnwidth}>{\raggedright\arraybackslash}p{0.26\columnwidth}>{\raggedright\arraybackslash}p{0.16\columnwidth}@{}}",
        r"\toprule", r"Claim & Stage & Evidence & Tier \\", r"\midrule"] + body + [
        r"\bottomrule", r"\end{tabular}",
        note(r"Stages: 1 coverage diagnosis, 2 retry cost, 3/3b compiler, 4/4b service, 5 frozen test evaluation, "
             r"6 exploratory region probe. VA (VERIFIED\_APPROXIMATION): proved approximation bounds; CA "
             r"(CONDITIONAL\_AGREEMENT): agreement conditional on the execution allowance; HE (EMPIRICAL\_HE): observed "
             r"OpenFHE execution; COST: measured; COST-SIM: simulation on measured costs."),
        r"\end{table}", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------ review round 1 robustness analyses
def table_review1(runs: Path) -> str:
    R = runs / "review1"
    pr = load(R / "passrate.json"); sm = pr["summary"]; cr = pr["smallest_a_with_work_below_P1"]
    val = load(R / "des_validation/des_validation.json")
    live = load(R / "live/live_runs.json")
    el = load(R / "eta_leak.json")["datasets"]
    ti = load(R / "tightness.json")["summary"]
    bd = load(R / "bigdev/bigdev_summary.json")["rows"]
    mm = load(R / "minimax.json")["datasets"]
    tm = load(R / "timing/timing.json")["parts"]
    s4 = load(runs / "stage4/stage4_summary.json")["analytic"]

    def rng(vals, f="{:.2f}"):
        lo, hi = min(vals), max(vals)
        return f.format(lo) if f.format(lo) == f.format(hi) else f.format(lo) + "--" + f.format(hi)
    rhos = pr["rhos"]
    p3w = [sm[f"independent|16|{r}|P3|0.5"]["work"]["mean"] for r in rhos]
    p3l = [sm[f"independent|16|{r}|P3|0.5"]["latency_p95"]["mean"] for r in rhos]
    blk = sorted({cr[f"block|16|{r}|P2"] for r in rhos})
    p2i = sorted({cr[f"independent|16|{r}|P2"] for r in rhos})
    b1 = sorted({cr[f"independent|1|{r}|P3"] for r in rhos})
    errs = [abs(x["relative_error"][k]) for x in val["results"] for k in ("latency_mean", "latency_p95")]
    terr = [abs(x["relative_error"]["throughput"]) for x in val["results"]]
    nreq = len(live["runs"][0]["rows"]); reps = len(live["runs"]) // len({r["policy"] for r in live["runs"]})
    mults = el["optdigits"]["ideal"]["fast"].keys()
    unchanged = all(len({(v["accepted"]) for v in el[d][k][p].values()}) == 1
                    for d in el for k in ("ideal", "decoded") for p in ("fast", "precise"))
    mx = max(int(m) for m in mults)
    lv = {d: el[d]["leak"]["verifiable_fast_gate"]["mi_bits_reference_class"] for d in el}
    lo = {d: el[d]["leak"]["oracle_gate"]["mi_bits_reference_class"] for d in el}
    resc = sum(r.get("installed_dev_rows_rescued", 0) for r in bd)
    devn = {r["dataset"]: r["dev_n"] for r in bd}
    valb = {r["dataset"]: max(r["val_accepted"] for r in bd if r["dataset"] == r["dataset"]) for r in bd}
    valb = {d: sorted({r["val_accepted"] for r in bd if r["dataset"] == d}) for d in devn}
    mmo, mmp = mm["optdigits"], mm["pendigits"]
    tmb = [r for r in tm["b128"]["records"] if r["phase"] == "measure"]
    tnz = [r for r in tm["nonzero_b16"]["records"] if r["phase"] == "measure"]
    mean = lambda rs, prof: sum(r["service_seconds"] for r in rs if r["profile"] == prof) / sum(1 for r in rs if r["profile"] == prof)
    nzf, nzp = mean(tnz, "fast") / s4["F16"] - 1, mean(tnz, "precise") / s4["P16"] - 1
    body = [
        rf"X1 & Pass-rate sweep, synthetic gate, $b=16$, $W=30$\,s, $\rho\le 0.7$ & P3 below P1 work from $a=0.5$ ({rng(p3w)} of P1, p95 {rng(p3l, '{:.1f}')}$\times$); P2 only at $a={p2i[0]:.1f}$, or $a={blk[0]:.1f}$--${blk[-1]:.1f}$ if outcomes are correlated in blocks of 16; $b=1$: $a={b1[0]:.1f}$ & COST-SIM \\",
        rf"X2 & Live check at $\rho=0.9$, $W=30$\,s, {nreq} requests, {reps} runs per policy & P1, P3 pass; error $\le {100*max(errs):.1f}$\% (latency), $\le {100*max(terr):.1f}$\% (throughput) & COST \\",
        rf"X3 & $\eta\times0$ to $\times{mx}$; retry bit vs class & {'no decision changes' if unchanged else 'decisions change'}; $I$ = {lv['optdigits']:.3f} / {lv['pendigits']:.3f} bit (oracle gate {lo['optdigits']:.3f} / {lo['pendigits']:.3f}) & HE, DIAG \\",
        rf"X4 & Certified / found supremum of the pair residual & root {ti['optdigits']['root']['ratio_median']:.2f} / {ti['pendigits']['root']['ratio_median']:.2f}; $\ell_\infty$ boxes $r\le 1/4$: {rng([ti[d][r]['ratio_median'] for d in ti for r in ('1/16','1/8','1/4')], '{:.1f}')} (medians) & VA, DIAG \\",
        rf"X5 & Compiler with full dev role (" + f"{devn['optdigits']:,} / {devn['pendigits']:,}".replace(",", "{,}") + rf" rows) & {resc} rows rescued; val {valb['optdigits'][0]} / {valb['pendigits'][0]} as before & VA \\",
        rf"X6 & Minimax degree-2 fit on root ranges & agreement {mmo['frozen_fast']['val128']['agree']}$\to${mmo['minimax_fast']['val128']['agree']} / {mmp['frozen_fast']['val128']['agree']}$\to${mmp['minimax_fast']['val128']['agree']}; accepted {mmo['frozen_fast']['val128']['accepted']}$\to${mmo['minimax_fast']['val128']['accepted']} / {mmp['frozen_fast']['val128']['accepted']}$\to${mmp['minimax_fast']['val128']['accepted']} & VA \\",
        rf"X7 & $b=128$; zero weights replaced by $2^{{-30}}$ & $b=128$: {mean(tmb,'fast'):.2f}\,s / {mean(tmb,'precise'):.2f}\,s; zero control: +{100*nzf:.0f}\% / +{100*nzp:.0f}\% & COST \\",
    ]
    R2 = runs / "review2"
    if (R2 / "analyses_part2.json").exists():
        a1 = load(R2 / "analyses_part1.json"); a2 = load(R2 / "analyses_part2.json")
        y1, y2, y3, y4, y6 = a2["y1"], a1["y2"], a1["y3"], a1["y4"], a1["y6"]
        vb1 = load(R2 / "des_validation_b1/des_validation.json")
        e1 = [abs(x["relative_error"][k]) for x in vb1["results"] for k in ("latency_mean", "latency_p95")]
        t1 = [abs(x["relative_error"]["throughput"]) for x in vb1["results"]]
        npar_some = sum(1 for v in y1["pareto"].values() if v["P3_W_dominating_some_P1"])
        lw1 = min(v["min_work_P1"] for v in y1["pareto"].values())
        lw3 = min(v["min_work_P3"] for v in y1["pareto"].values())
        sw = [y1["points"][k]["work"] / y1["points"]["P1|" + k.split("|", 1)[1]]["work"]
              for k in y1["points"] if k.startswith("P3|") and float(k.split("|")[2]) <= 0.7]
        sw_lo, sw_hi = min(sw), max(sw)
        y3o, y3p = y3["optdigits"], y3["pendigits"]
        body += [
            r"\midrule",
            rf"X8 & Work vs p95 over $W\in\{{0,5,10,30,90\}}$\,s, with an ungated baseline & a P3 point with less work and lower p95 than some P1 point in {npar_some} of {len(y1['pareto'])} loads $\rho\le0.7$; least work {lw1:.2f} (P1) vs {lw3:.2f}\,s (P3) per request; at equal $W$, P3/P1 work {sw_lo:.2f}--{sw_hi:.2f}; client gate {100*y1['P0_vs_P1_gate_share']:.2f}\% of a precise batch & COST-SIM \\",
            rf"X9 & Break-even vs $F/P$, $R$, $b$; dual upload & pooled $a^*=(F+R)/P$; $b=128$ batch-local {y2['measured_local_b128']:.3f}; dual upload raises pooled $a^*$ to {y2['dual_upload']['pooled']:.2f} & model on COST \\",
            rf"X10 & CKKS error distribution, warm validation campaigns ($b=1,16$) & max {100*y3o['fast']['rowmax_over_eta']['max']:.1f} / {100*y3o['precise']['rowmax_over_eta']['max']:.1f}\% of $\eta$ (OptD.\ fast / precise), {100*y3p['fast']['rowmax_over_eta']['max']:.1f} / {100*y3p['precise']['rowmax_over_eta']['max']:.1f}\% (PenD.); s.d.\ $\le {100*max(y3[d][q]['sd_over_eta'] for d in y3 for q in y3[d]):.2f}$\% of $\eta$ & HE, DIAG \\",
            rf"X11 & Methods vs root, margin $\pm1$ point & {y4['n_equivalent']} of {y4['n_comparisons']} comparisons equivalent; all tree methods in every cell & VA \\",
            rf"X12 & Live check at $b=1$, $W=0$, $\rho=0.5$, 128 requests & P1, P3 {'pass' if all(x['pass'] for x in vb1['results']) else 'do not all pass'}; error $\le {100*max(e1):.1f}$\% (latency), $\le {100*max(t1):.1f}$\% (throughput) & COST \\",
            rf"X13 & Domain = range of training data & {y6['optdigits']['features_narrowed']} / {y6['pendigits']['features_narrowed']} features narrowed; accepted {y6['optdigits']['val128']['accepted_data_domain']} / {y6['pendigits']['val128']['accepted_data_domain']} (root table: {y6['optdigits']['val128']['accepted_full_domain_directional']} / {y6['pendigits']['val128']['accepted_full_domain_directional']}) & VA \\",
        ]
    R3 = runs / "review3"
    if (R3 / "analyses_a.json").exists() and (R3 / "analyses_des.json").exists():
        za, zd = load(R3 / "analyses_a.json"), load(R3 / "analyses_des.json")
        bw = za["z1"]["bandwidth"]; z2 = za["z2"]; z5 = zd["z5"]; z6 = zd["z6"]; z7 = zd["z7"]
        vals = []
        for r in ("0.3", "0.7", "1.1"):
            f = R3 / f"des_validation_W30_rho{r}" / "des_validation.json"
            if f.exists():
                vals += [(r, x) for x in load(f)["results"]]
        if vals:
            le = max(abs(x["relative_error"][k]) for _, x in vals for k in ("latency_mean", "latency_p95"))
            te = max(abs(x["relative_error"]["throughput"]) for _, x in vals)
            npass = sum(1 for _, x in vals if x["pass"])
            fails = ", ".join(f"{x['policy']} at $\\rho={r}$" for r, x in vals if not x["pass"])
            x14 = (rf"{npass} of {len(vals)} runs pass; error $\le {100*le:.1f}$\% (latency), $\le {100*te:.1f}$\% (throughput)"
                   + (rf"; fail: {fails}" if fails else ""))
        else:
            x14 = "not available"
        r57 = [v for k, v in z5["P3_over_P1_work_same_bW"].items() if k.startswith("128|")]
        s7 = z7["P3_over_P1"]
        w10 = [v["work"] for k, v in s7.items() if k.startswith("10.0|")]; w30 = [v["work"] for k, v in s7.items() if k.startswith("30.0|")]
        p7 = [v["p95"] for v in s7.values()]
        a_le = {v["smallest_a_P3_below_least_P1_work"] for v in z6.values()}; a_dom = {v["smallest_a_P3_dominates_every_P1"] for v in z6.values()}
        fmt = lambda xs: "/".join(f"{x:g}" for x in sorted(xs, key=lambda y: (y is None, y)))
        body += [
            r"\midrule",
            rf"X14 & Live check at $W=30$\,s, $\rho\in\{{0.3,0.7,1.1\}}$, 1{{,}}024 requests & {x14} & COST \\",
            rf"X15 & Break-even with transfer of the measured bytes & pooled {bw['10.0']['pooled']:.2f} / {bw['1.0']['pooled']:.2f} / {bw['0.1']['pooled']:.2f} at 10 / 1 / 0.1\,Gb/s (none: {bw['inf']['pooled']:.2f}); batch-local up to {bw['0.1']['local_b16']:.3f} & model on COST \\",
            rf"X16 & Batch size $b\in\{{1,16,128\}}$, 2{{,}}048 requests & least work P1 {min(v['least_work_P1'] for v in z5['least'].values()):.3f}\,s vs P3 {min(v['least_work_P3'] for v in z5['least'].values()):.3f}\,s ($b=128$); P3/P1 at $b=128$: {min(r57):.2f}--{max(r57):.2f} & COST-SIM \\",
            rf"X17 & Pass rate needed vs a tuned P1 (any $W$) & less work than the least-work P1 from $a={fmt(a_le)}$; better on work and p95 than every P1 point only at $a={fmt(a_dom)}$ & COST-SIM \\",
            rf"X18 & Bursty (two-state) arrivals & P3/P1 work {min(w10):.2f}--{max(w10):.2f} ($W=10$\,s), {min(w30):.2f}--{max(w30):.2f} ($W=30$\,s); p95 {min(p7):.1f}--{max(p7):.1f}$\times$ & COST-SIM \\",
            rf"X19 & Retry bit vs margin quartile & $I$ = {z2['optdigits']['verifiable_fast_gate']['margin_quartile']['miller_madow']:.3f} / {z2['pendigits']['verifiable_fast_gate']['margin_quartile']['miller_madow']:.3f} bit (oracle gate {z2['optdigits']['oracle_gate']['margin_quartile']['miller_madow']:.3f} / {z2['pendigits']['oracle_gate']['margin_quartile']['miller_madow']:.3f}; class {z2['optdigits']['oracle_gate']['class']['miller_madow']:.3f} / {z2['pendigits']['oracle_gate']['class']['miller_madow']:.3f}) & DIAG \\",
        ]
    lines = HEAD + [
        r"\caption{Additional robustness analyses on development and validation rows (OptDigits / PenDigits where two values are given; X1, X2, X7--X9, X12, X14--X18 OptDigits). Test splits not opened; X11 re-reads the frozen Stage 5 paired intervals.}",
        r"\label{tab-review1}",
        r"\begin{tabular}{@{}l>{\raggedright\arraybackslash}p{0.27\columnwidth}>{\raggedright\arraybackslash}p{0.47\columnwidth}>{\raggedright\arraybackslash}p{0.10\columnwidth}@{}}",
        r"\toprule", r"& Analysis & Result & Tier \\", r"\midrule"] + body + [
        r"\bottomrule", r"\end{tabular}",
        note(r"$a$: fast pass rate; work and p95 relative to P1 on the same stream, mean over 5 simulation seeds and $\rho\in\{0.3,0.5,0.7\}$. "
             r"$I$: mutual information between the retry bit and the reference class (X3) or the quartile of the reference margin (X19) on all validation rows, X19 Miller--Madow corrected. "
             r"X4: 64 development rows, starter interval verifier against the exact value at a point found by search. "
             r"X7: mean batch time, fast / precise; zero control relative to the warm $b=16$ campaign. Tiers: VA verified approximation; HE observed OpenFHE execution; COST measured; COST-SIM simulation on measured costs; DIAG diagnostic."),
        r"\end{table}", ""]
    return "\n".join(lines)


TABLES = {"pilot_coverage": table_pilot_coverage, "stage1_counts": table_stage1_counts,
          "stage1_interventions": table_stage1_interventions, "verifier_looseness": table_verifier_looseness,
          "stage2_cost": table_stage2_cost, "stage3_coverage": table_stage3_coverage,
          "stage3_budget_optdigits": table_stage3_budget_optdigits,
          "stage3_budget_pendigits": table_stage3_budget_pendigits, "stage3_tightening": table_stage3_tightening,
          "stage3b_lookahead": table_stage3b_lookahead, "stage3b_synthetic": table_stage3b_synthetic,
          "stage4_service": table_stage4_service, "stage4_policies": table_stage4_policies,
          "stage4_live": table_stage4_live, "stage4_amortized": table_stage4_amortized,
          "stage4b_wait": table_stage4b_wait, "evidence_approximation": table_evidence_approximation,
          "evidence_execution": table_evidence_execution, "stage5_coverage": table_stage5_coverage,
          "stage5_methods": table_stage5_methods, "stage5_cost": table_stage5_cost,
          "stage5_expectations": table_stage5_expectations, "stage6_probe": table_stage6_probe, "claims": table_claims, "review1": table_review1}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, fn in TABLES.items():
        target = args.out / f"{name}.tex"
        target.write_text(fn(args.runs))
        print(f"wrote {target}")


if __name__ == "__main__":
    main()
