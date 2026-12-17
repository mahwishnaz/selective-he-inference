#!/usr/bin/env python3
"""Generate figures for Paper 3 from SelectiveHE run outputs.

Usage (from work/ on <HOST>):
    python paper/figure_sources/make_figures.py --runs SelectiveHE/runs/guide --out paper/figures/main

Style follows the earlier manuscripts: Palatino-family serif text (TeX Gyre
Pagella, matching the paper), 9 pt labels, Okabe--Ito colours, light grid,
vector PDF plus a 600 dpi PNG. Every figure is sized for ONE column of the
Elsevier 5p double-column layout (3.4 in wide) and is included at
width=\\columnwidth. Do not edit the PDFs by hand; change this script.

Inputs (under --runs):
  synthetic/experiment/comparison.csv           fig_pilot_frontier
  stage1/<ds>/b5/b5_summary.json                fig_region_size
  stage1/<ds>/{optdigits,pendigits} counts      (agreement reference line)
  stage2/stage2_summary.json                    fig_stage2_cost
  stage3/stage3_rows.csv                        fig_stage3_frontier
  stage3/box_tightening.json                    fig_stage3_tightening
  stage3b/stage3b_summary.json (+ stage3)       fig_stage3b_ratio
  stage4/stage4_summary.json                    fig_stage4_breakeven, fig_stage4_latency
  stage4b/stage4b_summary.json                  fig_stage4b_wait
  ../stage5/stage5_summary.json                 fig_stage5_work (Stage 5 runs, sibling of --runs)
"""
from __future__ import annotations

import argparse
import csv
import json
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

GREY, BLUE, ORANGE, GREEN, SKY, VERM = "#9CA3AF", "#0072B2", "#E69F00", "#009E73", "#56B4E9", "#D55E00"
COL_W = 3.4  # inches, one column of elsarticle 5p

GROUPS = {
    "global_uniform": ("Global uniform", GREY, "o"),
    "global_coordinate": ("Global coordinate", GREY, "s"),
    "global_pair_abs": ("Global absolute pair", GREY, "^"),
    "global_pair_interval": ("Global directional pair", GREY, "D"),
    "uniform": ("Uniform dense tree", BLUE, "o"),
    "width": ("Width-priority dense tree", BLUE, "s"),
    "dense_greedy": ("Adaptive dense tree", BLUE, "^"),
    "sparse_single": ("Sparse single-pair", GREEN, "s"),
    "sparse_bundle": ("Sparse bundle (proposed)", VERM, "D"),
}


def set_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["TeX Gyre Pagella", "Palatino Linotype", "Palatino", "URW Palladio L", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": "#E5E7EB", "grid.linewidth": 0.5, "pdf.fonttype": 42, "savefig.bbox": "tight",
    })


def save(fig, out: Path, name: str) -> None:
    for ext, kwargs in (("pdf", {}), ("png", {"dpi": 600})):
        fig.savefig(out / f"{name}.{ext}", **kwargs)
    plt.close(fig)
    print(f"wrote {out / (name + '.pdf')}")


def fig_pilot_frontier(runs: Path, out: Path) -> None:
    with (runs / "synthetic" / "experiment" / "comparison.csv").open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    fig, ax = plt.subplots(figsize=(COL_W, 2.9))
    for row in rows:
        label, colour, marker = GROUPS[row["method"]]
        ax.scatter(int(row["public_bytes"]), int(row["n_accepted"]) / int(row["n_attempted"]), s=30,
                   color=colour, marker=marker, edgecolor="black", linewidth=0.4, label=label, zorder=3)
    ax.set_xscale("log")
    ticks = [500, 1000, 2000, 5000, 10000]
    ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(450, 11000); ax.set_ylim(0, 1)
    ax.set_xlabel("Public artifact size (bytes, log scale)")
    ax.set_ylabel("Fast-gate acceptance (of 128)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False, columnspacing=0.8,
              handletextpad=0.3)
    save(fig, out, "fig_pilot_frontier")


def fig_region_size(runs: Path, out: Path) -> None:
    ds = [("optdigits", "OptDigits MLP"), ("pendigits", "PenDigits MLP")]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 2.35), sharey=True)
    series = [("V0_interval_s1", "directional", "Interval, signed", BLUE, "-", "o"),
              ("V0_interval_s1", "symmetric", "Interval, symmetric", BLUE, ":", "o"),
              ("V2_linear_s1", "directional", "Linear, signed", VERM, "-", "D"),
              ("V2_linear_s1", "symmetric", "Linear, symmetric", VERM, ":", "D")]
    for ax, (d, title) in zip(axes, ds):
        fam = json.loads((runs / f"stage1/{d}/b5/b5_summary.json").read_text())["families"]
        keys = [k for k in fam if k.startswith("ball_") and k != "ball_0/dev"]
        radii = sorted(keys, key=lambda k: Fraction(k.split("_")[1].split("/dev")[0]))
        xs = [float(Fraction(k[5:-4])) for k in radii] + [1.0]
        n = fam["root/dev"]["V0_interval_s1"]["rows"]
        for var, kind, label, c, ls, mk in series:
            ys = [fam[k][var][f"accepted_{kind}"] / n for k in radii] + [fam["root/dev"][var][f"accepted_{kind}"] / n]
            ax.plot(xs, ys, ls=ls, color=c, marker=mk, ms=3, lw=1, label=label)
        ceil = fam["ball_0/dev"]["V0_interval_s1"]["accepted_directional"] / n
        ax.axhline(ceil, color=GREY, lw=0.8, ls="--")
        ax.text(1.0, ceil + 0.02, "signed pointwise", ha="right", va="bottom", fontsize=7, color="#4B5563")
        ax.set_xscale("log", base=2)
        ax.set_xticks([1 / 64, 1 / 16, 1 / 4, 1], ["1/64", "1/16", "1/4", "1"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_ylim(0, 1.05); ax.set_title(title, loc="left")
        ax.set_xlabel(r"Box radius $r$ ($\ell_\infty$)")
    axes[0].set_ylabel(f"Dev. acceptance (of {n})")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=2, frameon=False)
    save(fig, out, "fig_region_size")


def fig_stage2_cost(runs: Path, out: Path) -> None:
    s = json.loads((runs / "stage2/stage2_summary.json").read_text())["batches"]
    import numpy as np
    a = np.linspace(0, 1, 201)
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 2.35), sharey=False)
    for ax, key in zip(axes, ("1", "16")):
        b = s[key]; n = b["n"]
        F, P, R = b["F_seconds"]["mean"], b["P_seconds"]["mean"], b["R_seconds"]["mean"]
        if n == 1:
            sel = F + (1 - a) * (P + R); be = b["break_even_single_request_a_gt"]
        else:
            sel = (F + (1 - a ** n) * (P + R)) / n; P = P / n; be = b["break_even_batch_all_rows_fast_a_gt"]
        ax.plot(a, sel, color=VERM, lw=1.2, label="Selective (fast, then precise)")
        ax.axhline(P, color=BLUE, lw=1.2, label="Always precise")
        obs, ceil = b["observed_fast_acceptance"], b["agree_count"] / n
        ax.axvline(be, color=GREY, lw=0.8, ls="--")
        ax.plot([obs], [sel[0] if obs == 0 else np.interp(obs, a, sel)], "o", color="black", ms=4,
                label="Observed acceptance", zorder=4)
        ax.axvline(ceil, color=GREEN, lw=1, ls=":", label="Ceiling: ref. agreement")
        ax.text(be, ax.get_ylim()[1] if False else max(sel) * 0.98, f" $a^*$={be:.2f}", fontsize=7, va="top",
                ha="right" if be > 0.8 else "left")
        ax.set_xlim(0, 1.02); ax.set_ylim(0, max(sel) * 1.08)
        ax.set_xlabel("Fast acceptance $a$")
        ax.set_title(f"Batch {n}" + (" (per request)" if n > 1 else ""), loc="left")
    axes[0].set_ylabel("Warm work per request (s)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=2, frameon=False)
    save(fig, out, "fig_stage2_cost")


def fig_stage3_frontier(runs: Path, out: Path) -> None:
    with (runs / "stage3/stage3_rows.csv").open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["arm"] == "A"]  # Arm B artifacts are byte-identical
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 2.45), sharey=True)
    seen = set()
    for ax, (d, title) in zip(axes, [("optdigits", "OptDigits MLP"), ("pendigits", "PenDigits MLP")]):
        sel = [r for r in rows if r["dataset"] == d]
        n = int(sel[0]["val_n"])
        root = next(int(r["val_accepted"]) for r in sel if r["variant"] == "global_pair_abs")
        ax.axhline(root / n, color=GREY, lw=0.8, ls="--", zorder=1)
        for m, (label, colour, marker) in GROUPS.items():
            pts = sorted({(int(r["public_bytes"]), int(r["val_accepted"])) for r in sel if r["variant"] == m})
            ax.scatter([b for b, _ in pts], [v / n for _, v in pts], s=22, color=colour, marker=marker,
                       edgecolor="black", linewidth=0.4, zorder=3, label=None if label in seen else label)
            seen.add(label)
        ax.set_xscale("log")
        ax.set_xticks([1000, 10000, 100000], ["1k", "10k", "100k"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlim(700, 200000); ax.set_ylim(0, 0.1)
        ax.set_title(title, loc="left"); ax.set_xlabel("Realized public bytes")
        ax.text(200000, root / n + 0.003, "root bound", ha="right", va="bottom", fontsize=7, color="#4B5563")
    axes[0].set_ylabel(f"Val. acceptance (of {n})")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=2, frameon=False, columnspacing=0.8,
               handletextpad=0.3)
    save(fig, out, "fig_stage3_frontier")


def fig_stage3_tightening(runs: Path, out: Path) -> None:
    t = json.loads((runs / "stage3/box_tightening.json").read_text())["datasets"]
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    for (d, label, colour, marker) in [("optdigits", "OptDigits", BLUE, "o"), ("pendigits", "PenDigits", VERM, "D")]:
        bd = {int(k): v for k, v in t[d]["by_depth"].items() if int(k) > 0}
        ks = sorted(bd)
        ax.plot(ks, [bd[k]["interval"]["p50"] for k in ks], color=colour, marker=marker, ms=3.5, lw=1.2,
                label=f"{label}, median pair")
        ax.plot(ks, [bd[k]["interval"]["min"] for k in ks], color=colour, marker=marker, ms=3.5, lw=1, ls=":",
                mfc="white", label=f"{label}, tightest pair")
    ax.axhline(1.0, color=GREY, lw=0.8, ls="--")
    ax.text(1, 0.999, "root bound", fontsize=7, color="#4B5563", va="top")
    ax.set_xlabel("Node depth (input coordinates halved)")
    ax.set_ylabel("Node bound / root bound")
    ax.set_ylim(0.98, 1.07)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False)
    save(fig, out, "fig_stage3_tightening")


def fig_stage3b_ratio(runs: Path, out: Path) -> None:
    """Median fresh node/root class-gap bound by depth: synthetic control vs the two digit MLPs."""
    t = json.loads((runs / "stage3/box_tightening.json").read_text())["datasets"]
    syn = json.loads((runs / "stage3b/stage3b_summary.json").read_text())["part2_ratio_diag"]["by_depth"]
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    series = [("Synthetic (control)", {int(k): v["p50"] for k, v in syn.items()}, GREEN, "s")]
    for d, label, colour, marker in [("optdigits", "OptDigits", BLUE, "o"), ("pendigits", "PenDigits", VERM, "D")]:
        series.append((label, {int(k): v["interval"]["p50"] for k, v in t[d]["by_depth"].items() if int(k) > 0},
                       colour, marker))
    for label, bd, colour, marker in series:
        ks = sorted(bd)
        ax.plot(ks, [bd[k] for k in ks], color=colour, marker=marker, ms=3.5, lw=1.2, label=label)
    ax.axhline(1.0, color=GREY, lw=0.8, ls="--")
    ax.text(7, 0.993, "root bound", fontsize=7, color="#4B5563", va="top", ha="right")
    ax.set_xlabel("Node depth (input coordinates halved)")
    ax.set_ylabel("Median node bound / root")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, frameon=False)
    save(fig, out, "fig_stage3b_ratio")


def fig_stage4_breakeven(runs: Path, out: Path) -> None:
    """[MODEL] cost per 16 inputs vs fast pass rate, measured warm F, P, R."""
    an = json.loads((runs / "stage4/stage4_summary.json").read_text())["analytic"]
    a = an["a"]
    fig, ax = plt.subplots(figsize=(COL_W, 2.4))
    ax.axhline(an["always_precise_per16"], color=GREY, lw=1.2, label="P1 always precise")
    ax.plot(a, an["whole_batch_per16"], color=BLUE, lw=1.4, label="Selective, batch-local retry")
    ax.plot(a, an["pooled_per16"], color=VERM, lw=1.4, label="Selective, pooled retry")
    for x, colour in ((an["break_even_whole_batch"], BLUE), (an["break_even_pooled"], VERM)):
        ax.plot([x], [an["always_precise_per16"]], marker="o", ms=4, color=colour, zorder=5)
        ax.annotate(f"{x:.3f}", (x, an["always_precise_per16"]), xytext=(5, 5) if x < 0.5 else (-5, 5),
                    textcoords="offset points", fontsize=7, ha="left" if x < 0.5 else "right", va="bottom",
                    color=colour)
    for x, lab, ls in ((an["observed_pass_rate_ckks"], "observed", "--"),
                       (an["agreement_ceiling_ideal"], "agreement ceiling", ":")):
        ax.axvline(x, color="#4B5563", lw=0.8, ls=ls)
        left = x < 0.5
        ax.text(x + (0.012 if left else -0.012), 0.55, f"{lab}\n{x:.3f}", fontsize=7, color="#4B5563",
                ha="left" if left else "right", transform=ax.get_xaxis_transform())
    ax.set_xlabel("Fast pass rate $a$ (fraction of inputs accepted fast)")
    ax.set_ylabel("Seconds per 16 inputs")
    ax.set_xlim(0, 1); ax.set_ylim(0, None)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False)
    save(fig, out, "fig_stage4_breakeven")


def fig_stage4_latency(runs: Path, out: Path) -> None:
    """[COST-SIM] work per request and p95 latency vs load, b = 16."""
    d = json.loads((runs / "stage4/stage4_summary.json").read_text())["des"]
    rhos = d["grid"]["rhos"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(COL_W, 3.6), sharex=True)
    styles = [("P1", "P1 always precise", GREY, "o", "-"), ("P2", "P2 batch-local", BLUE, "s", "-"),
              ("P3", "P3 pooled", VERM, "D", "-"), ("ORACLE_P2", "Oracle batch-local (not verifiable)", BLUE, "s", ":"),
              ("ORACLE_P3", "Oracle pooled (not verifiable)", VERM, "D", ":")]
    for pol, lab, colour, marker, ls in styles:
        w = [d["agg"][f"{pol}|16|{r}"]["work_seconds_per_request"]["mean"] for r in rhos]
        p = [d["agg"][f"{pol}|16|{r}"]["latency_p95"]["mean"] for r in rhos]
        mfc = "white" if ls == ":" else colour
        ax1.plot(rhos, w, color=colour, marker=marker, ms=3.2, lw=1.1, ls=ls, mfc=mfc, label=lab)
        ax2.plot(rhos, p, color=colour, marker=marker, ms=3.2, lw=1.1, ls=ls, mfc=mfc)
    ax1.set_ylabel("Work per request (s)")
    ax2.set_ylabel("p95 latency (s)")
    ax2.set_yscale("log")
    ax2.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([10, 20, 50, 100, 200, 500]))
    ax2.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax2.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.set_xlabel(r"Offered load $\rho$ (fraction of P1 capacity)")
    for ax in (ax1, ax2):
        ax.axvline(1.0, color="#4B5563", lw=0.7, ls="--")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -1.55), ncol=2, frameon=False)
    save(fig, out, "fig_stage4_latency")


def fig_stage4b_wait(runs: Path, out: Path) -> None:
    """[COST-SIM] P3/P1 work ratio and p95 latency vs load for W = 10, 30, 90 s (b = 16)."""
    sm = json.loads((runs / "stage4b/stage4b_summary.json").read_text())
    rhos, A, R = sm["rhos"], sm["agg"], sm["relative_to_P1"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(COL_W, 3.6), sharex=True)
    for w, colour, marker in zip(sm["W"], (GREY, BLUE, VERM), ("o", "s", "D")):
        ax1.plot(rhos, [R[f"{w}|P3|{r}"]["work_seconds_per_request"]["mean"] for r in rhos], color=colour,
                 marker=marker, ms=3.2, lw=1.1, label=f"$W={w}$ s")
        ax2.plot(rhos, [A[f"{w}|P1|{r}"]["latency_p95"]["mean"] for r in rhos], color=colour, marker=marker, ms=3.2,
                 lw=1.1, ls=":", mfc="white")
        ax2.plot(rhos, [A[f"{w}|P3|{r}"]["latency_p95"]["mean"] for r in rhos], color=colour, marker=marker, ms=3.2,
                 lw=1.1)
    ax1.axhline(1.0, color="#4B5563", lw=0.8, ls="--")
    ax1.text(3.0, 1.01, "P3 = P1", fontsize=7, color="#4B5563", ha="right", va="bottom")
    ax1.set_ylabel("Work, P3 / P1")
    ax2.set_yscale("log")
    ax2.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([10, 20, 50, 100, 200, 500]))
    ax2.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax2.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.set_ylabel("p95 latency (s)")
    ax2.set_xlabel(r"Offered load $\rho$ (fraction of P1 capacity)")
    ax2.plot([], [], color="#4B5563", lw=1.1, label="P3 pooled")
    ax2.plot([], [], color="#4B5563", lw=1.1, ls=":", label="P1 always precise")
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3, frameon=False)
    save(fig, out, "fig_stage4b_wait")


S5_ROOT = "stage5"


def fig_stage5_work(runs: Path, out: Path) -> None:
    """[COST-SIM] Stage 5: work per request relative to P1 vs load, b = 16, W = 30 s; mean and range over 3 seeds."""
    sm = json.loads((runs.parent / S5_ROOT / "stage5_summary.json").read_text())
    seeds = [str(x) for x in sm["seeds"]]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 2.3), sharey=True)
    for ax, (ds, title) in zip(axes, [("optdigits", "OptDigits MLP"), ("pendigits", "PenDigits MLP")]):
        agg = [sm["per_seed"][ds][sd]["des"]["agg"] for sd in seeds]
        rhos = sorted({float(k.split("|")[3]) for k in agg[0]})
        for pol, lab, colour, marker, ls in (("P2", "P2 batch-local", BLUE, "s", "-"), ("P3", "P3 pooled", VERM, "D", "-"),
                                             ("ORACLE_P3", "Oracle pooled (not verifiable)", GREEN, "o", ":")):
            v = [[a[f"{pol}|16|30.0|{r}"]["work_ratio_P1"] for a in agg] for r in rhos]
            ax.fill_between(rhos, [min(x) for x in v], [max(x) for x in v], color=colour, alpha=0.18, lw=0)
            ax.plot(rhos, [sum(x) / len(x) for x in v], color=colour, marker=marker, ms=3, lw=1.1, ls=ls,
                    mfc="white" if ls == ":" else colour, label=lab)
        ax.axhline(1.0, color=GREY, lw=1.0)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel(r"Load $\rho$")
    axes[0].set_ylabel("Work per request / P1")
    axes[0].text(0.97, 1.02, "P1", fontsize=7, color="#4B5563", transform=axes[0].get_yaxis_transform(), va="bottom", ha="right")
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.05, -0.3), ncol=2, frameon=False)
    save(fig, out, "fig_stage5_work")


def fig_stage5_latency(runs: Path, out: Path) -> None:
    """[COST-SIM] Stage 5: mean and p95 latency vs load, b = 16, W = 30 s; mean and range over 3 seeds."""
    sm = json.loads((runs.parent / S5_ROOT / "stage5_summary.json").read_text())
    seeds = [str(x) for x in sm["seeds"]]
    fig, axes = plt.subplots(2, 2, figsize=(COL_W, 3.5), sharex=True, sharey=True)
    for col, (ds, title) in enumerate([("optdigits", "OptDigits MLP"), ("pendigits", "PenDigits MLP")]):
        agg = [sm["per_seed"][ds][sd]["des"]["agg"] for sd in seeds]
        rhos = sorted({float(k.split("|")[3]) for k in agg[0]})
        for row, (key, ylab) in enumerate((("latency_mean", "Mean latency (s)"), ("latency_p95", "p95 latency (s)"))):
            ax = axes[row][col]
            for pol, lab, colour, marker, ls in (("P1", "P1 always precise", GREY, "o", "-"),
                                                 ("P2", "P2 batch-local", BLUE, "s", "-"),
                                                 ("P3", "P3 pooled", VERM, "D", "-"),
                                                 ("ORACLE_P3", "Oracle pooled (not verifiable)", GREEN, "o", ":")):
                v = [[a[f"{pol}|16|30.0|{r}"][key] for a in agg] for r in rhos]
                ax.fill_between(rhos, [min(x) for x in v], [max(x) for x in v], color=colour, alpha=0.18, lw=0)
                ax.plot(rhos, [sum(x) / len(x) for x in v], color=colour, marker=marker, ms=2.5, lw=1.0, ls=ls,
                        mfc="white" if ls == ":" else colour, label=lab)
            ax.set_yscale("log")
            if row == 0:
                ax.set_title(title, fontsize=8)
            else:
                ax.set_xlabel(r"Load $\rho$")
            if col == 0:
                ax.set_ylabel(ylab)
    axes[1][0].legend(loc="upper center", bbox_to_anchor=(1.05, -0.32), ncol=2, frameon=False)
    save(fig, out, "fig_stage5_latency")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    set_style()
    fig_pilot_frontier(args.runs, args.out)
    fig_region_size(args.runs, args.out)
    fig_stage2_cost(args.runs, args.out)
    fig_stage3_frontier(args.runs, args.out)
    fig_stage3_tightening(args.runs, args.out)
    fig_stage3b_ratio(args.runs, args.out)
    fig_stage4_breakeven(args.runs, args.out)
    fig_stage4_latency(args.runs, args.out)
    fig_stage4b_wait(args.runs, args.out)
    if (args.runs.parent / S5_ROOT / "stage5_summary.json").exists():
        fig_stage5_work(args.runs, args.out)
        fig_stage5_latency(args.runs, args.out)


if __name__ == "__main__":
    main()
