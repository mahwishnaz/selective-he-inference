"""Shared exact-arithmetic helpers for the Stage 1 controlled experiments.

Nothing here edits the starter bundle. Every bound produced here is a sound
enclosure derived with exact rationals; no sampled or measured maximum is ever
used as a bound. Run scripts from SelectiveHE/ so ``selective_he`` imports.

Verifiers on a box B (all sound for every x in B):
  interval   starter ``verify_box`` (independent hidden residual intervals)
  linear     per hidden unit h, a sound affine sandwich
                 alpha_h z + beta_lo_h <= ReLU(z) - p_h(z) <= alpha_h z + beta_hi_h
             on the exact preactivation interval, with alpha_h the secant slope.
             The class-gap residual d_ij(x) = sum_h c_h phi_h(z_h(x)) is then
             bounded by an affine function of x minimized/maximized exactly on
             B, so all hidden units keep their shared dependence on x.
             The published interval is intersected with the interval bound
             (intersection of two sound enclosures is sound).
  bisect     the interval verifier applied on 2^k input sub-boxes, union taken
             (a tighter enclosure for the same published box).
"""
from __future__ import annotations

import sys
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from selective_he.exact import F, fs, load_json, floor_dyadic, ceil_dyadic  # noqa: E402
from selective_he.model import Model, Profile, polynomial_value, eval_polynomial, eval_reference  # noqa: E402
from selective_he.verify import verify_box, bernstein_range, _affine_interval  # noqa: E402
from selective_he.artifact import seal_artifact, validate_artifact, artifact_bytes, make_global_artifact  # noqa: E402

Z = Fraction(0)


# ----------------------------------------------------------------- loading
def load_run(run_dir):
    """Frozen model, fast profile, development rows and validation cache of a pilot run."""
    from selective_he.cli import _select
    run = Path(run_dir)
    model = Model.from_dict(load_json(run / "model/model.json"))
    fast = Profile.from_dict(load_json(run / "model/fast.json"))
    manifest = load_json(run / "run_manifest.private.json")
    cfg = manifest["configuration"]
    xd, yd, _, dev_ids = _select(run / "dataset", "dev", cfg.get("development_limit"), cfg.get("subset_seed", 101))
    if dev_ids != manifest["development_indices_within_role"]:
        raise SystemExit("development rows differ from the frozen manifest")
    dev = [tuple(F(v) for v in row) for row in xd.tolist()]
    cache = load_json(run / "experiment/scores_fast.private.json")
    val_ids = manifest["evaluation_indices_within_role"]
    return {"run": run, "model": model, "fast": fast, "manifest": manifest, "cache": cache,
            "dev": dev, "dev_labels": [int(v) for v in yd.tolist()], "dev_ids": dev_ids, "val_ids": val_ids}


def rows_for(ctx, role):
    """(within-role id, x, ideal scores g, reference scores f) for dev or val."""
    m, p = ctx["model"], ctx["fast"]
    if role == "val":
        return [(ctx["val_ids"][r["index"]], tuple(F(v) for v in r["x"]),
                 tuple(F(v) for v in r["ideal_polynomial"]), tuple(F(v) for v in r["reference"]))
                for r in ctx["cache"]["records"]]
    return [(i, x, tuple(eval_polynomial(m, p, x)), tuple(eval_reference(m, x)))
            for i, x in zip(ctx["dev_ids"], ctx["dev"])]


# --------------------------------------------------------------- verifiers
def _shift_linear(coefficients, delta):
    c = list(coefficients)
    while len(c) < 2:
        c.append(Z)
    c[1] += delta
    return c


def _phi_affine_sandwich(coefficients, a, b, subdivisions):
    """alpha, beta_lo, beta_hi with alpha z+beta_lo <= ReLU(z)-p(z) <= alpha z+beta_hi on [a,b]."""
    def phi(z):
        return max(Z, z) - polynomial_value(coefficients, z)
    alpha = (phi(b) - phi(a)) / (b - a) if b > a else Z
    neg = [-c for c in coefficients]          # z<=0 piece: -p(z)
    pieces = []
    if a <= 0:
        pieces.append(bernstein_range(_shift_linear(neg, -alpha), a, min(b, Z), subdivisions))
    if b >= 0:
        pieces.append(bernstein_range(_shift_linear(neg, 1 - alpha), max(a, Z), b, subdivisions))
    return alpha, min(v[0] for v in pieces), max(v[1] for v in pieces)


def certify(model, profile, lo, hi, verifier="interval", subdivisions=1, bisect_depth=0):
    """Return (pair_lower, pair_upper) KxK exact matrices for d_ij on the box, plus seconds."""
    t0 = time.perf_counter()
    lo, hi = tuple(lo), tuple(hi)
    if verifier in ("bisect", "bisect_monotone"):
        pl, pu = _bisect(model, profile, lo, hi, subdivisions, bisect_depth, verifier == "bisect_monotone")
        return pl, pu, time.perf_counter() - t0
    cert = verify_box(model, profile, lo, hi, subdivisions=subdivisions)
    k = model.n_classes
    pl = [list(r) for r in cert.pair_lower]
    pu = [list(r) for r in cert.pair_upper]
    if verifier == "linear":
        sand = [_phi_affine_sandwich(c, za, zb, subdivisions) for c, za, zb in
                zip(profile.coefficients, cert.preactivation_lower, cert.preactivation_upper)]
        for i in range(k):
            for j in range(i + 1, k):
                c = [a - b for a, b in zip(model.w2[i], model.w2[j])]
                v = [Z] * model.input_dim
                k_lo = k_hi = Z
                for h, (ch, (al, bl, bh)) in enumerate(zip(c, sand)):
                    if ch == 0:
                        continue
                    s = ch * al
                    if s != 0:
                        row = model.w1[h]
                        for t in range(model.input_dim):
                            if row[t]:
                                v[t] += s * row[t]
                    k_lo += s * model.b1[h] + (ch * bl if ch > 0 else ch * bh)
                    k_hi += s * model.b1[h] + (ch * bh if ch > 0 else ch * bl)
                a_lo, a_hi = _affine_interval(v, lo, hi)
                low, up = a_lo + k_lo, a_hi + k_hi
                low, up = max(low, pl[i][j]), min(up, pu[i][j])
                if low > up:
                    raise AssertionError("two sound enclosures are disjoint: arithmetic error")
                pl[i][j], pu[i][j] = low, up
                pl[j][i], pu[j][i] = -up, -low
    elif verifier != "interval":
        raise ValueError(verifier)
    return pl, pu, time.perf_counter() - t0


def _bisect(model, profile, lo, hi, subdivisions, depth, monotone=False):
    """Union over 2^depth sub-boxes. ``monotone`` intersects every sub-box bound
    with its parent's (both sound), so refinement can never loosen a bound."""
    c = verify_box(model, profile, lo, hi, subdivisions=subdivisions)
    own = [list(r) for r in c.pair_lower], [list(r) for r in c.pair_upper]
    if depth == 0:
        return own
    sub = _bisect_children(model, profile, lo, hi, subdivisions, depth, monotone)
    if sub is None:
        return own
    if not monotone:
        return sub
    k = model.n_classes
    return ([[max(own[0][i][j], sub[0][i][j]) for j in range(k)] for i in range(k)],
            [[min(own[1][i][j], sub[1][i][j]) for j in range(k)] for i in range(k)])


def _bisect_children(model, profile, lo, hi, subdivisions, depth, monotone):
    """Split the coordinate with the largest first-layer influence times width."""
    widths = [b - a for a, b in zip(lo, hi)]
    score = [sum(abs(row[t]) for row in model.w1) * widths[t] for t in range(len(lo))]
    t = max(range(len(lo)), key=score.__getitem__)
    if widths[t] == 0:
        return None
    mid = (lo[t] + hi[t]) / 2
    hi1 = list(hi); hi1[t] = mid
    lo2 = list(lo); lo2[t] = mid
    a = _bisect(model, profile, lo, tuple(hi1), subdivisions, depth - 1, monotone)
    b = _bisect(model, profile, tuple(lo2), hi, subdivisions, depth - 1, monotone)
    k = model.n_classes
    return ([[min(a[0][i][j], b[0][i][j]) for j in range(k)] for i in range(k)],
            [[max(a[1][i][j], b[1][i][j]) for j in range(k)] for i in range(k)])


# -------------------------------------------------------------------- gate
def gate(g, pl, pu, eta, kind):
    """Client gate on ideal scores g with (directional | symmetric) bounds. Exact, strict.

    Returns (accepted, winner, slacks{j: exact slack}). Symmetric uses
    B = max(-L, U, 0) from the same interval, i.e. gap > B + 2 eta.
    """
    w = max(range(len(g)), key=g.__getitem__)
    slacks = {}
    for j in range(len(g)):
        if j == w:
            continue
        gap = g[w] - g[j]
        if kind == "directional":
            slacks[j] = gap + pl[w][j] - 2 * eta
        else:
            slacks[j] = gap - max(-pl[w][j], pu[w][j], Z) - 2 * eta
    return all(s > 0 for s in slacks.values()), w, slacks


def row_record(rid, g, f, accepted, w, slacks, extra=None):
    j = min(slacks, key=slacks.get)
    fw = max(range(len(f)), key=f.__getitem__)
    rec = {"id": rid, "winner": w, "reference_winner": fw, "agree": w == fw,
           "competitors": sorted(slacks), "accepted": accepted,
           "closest_competitor": j, "min_slack": fs(slacks[j]), "min_slack_float": float(slacks[j]),
           "slacks_float": {str(k): float(v) for k, v in sorted(slacks.items())}}
    if extra:
        rec.update(extra)
    return rec


# ---------------------------------------------------------------- artifacts
def _rounded(pl, pu, i, j, bits):
    return floor_dyadic(pl[i][j], bits), ceil_dyadic(pu[i][j], bits)


def global_artifact(model, profile, pl, pu, kind, bits=20):
    """Global symmetric (pair_abs) or directional (pair_interval) artifact from given bounds."""
    k = model.n_classes
    if kind == "directional":
        values = {f"{i},{j}": [fs(a), fs(b)] for i in range(k) for j in range(i + 1, k)
                  for a, b in [_rounded(pl, pu, i, j, bits)]}
        bkind, bound_kind = "pair_interval", "directional"
    else:
        values = {f"{i},{j}": fs(ceil_dyadic(max(-pl[i][j], pu[i][j], Z), bits))
                  for i in range(k) for j in range(i + 1, k)}
        bkind, bound_kind = "pair_abs", "absolute"
    art = {"schema": "selective-he/public-v1", "model_id": model.model_id, "profile_id": profile.profile_id,
           "preprocess_id": model.preprocess_id, "n_features": model.input_dim, "n_classes": k,
           "class_labels": list(model.class_labels),
           "domain": {"lower": [fs(v) for v in model.lower], "upper": [fs(v) for v in model.upper]},
           "eta": fs(profile.eta), "execution_evidence": profile.execution_evidence,
           "execution_model_id": profile.execution_model_id, "approximation_evidence": "VERIFIED_APPROXIMATION",
           "bound_kind": bound_kind, "base": {"kind": bkind, "values": values},
           "nodes": [{"id": 0, "parent": None, "split": None, "bounds": {}}]}
    art = seal_artifact(art)
    validate_artifact(art, model.model_id, profile.profile_id)
    return art


def leaf_boxes(artifact):
    """[(node_id, lo, hi)] for every leaf of an artifact's tree."""
    lo0 = tuple(F(v) for v in artifact["domain"]["lower"])
    hi0 = tuple(F(v) for v in artifact["domain"]["upper"])
    out, stack = [], [(0, lo0, hi0)]
    while stack:
        n, lo, hi = stack.pop()
        s = artifact["nodes"][n]["split"]
        if s is None:
            out.append((n, lo, hi)); continue
        t, th = s["feature"], F(s["threshold"])
        h1 = list(hi); h1[t] = th
        l2 = list(lo); l2[t] = th
        stack.append((s["right"], tuple(l2), hi)); stack.append((s["left"], lo, tuple(h1)))
    return sorted(out)


def node_boxes(artifact):
    """{node_id: (lo, hi)} for every node of an artifact's tree."""
    lo0 = tuple(F(v) for v in artifact["domain"]["lower"])
    hi0 = tuple(F(v) for v in artifact["domain"]["upper"])
    out, stack = {}, [(0, lo0, hi0)]
    while stack:
        n, lo, hi = stack.pop()
        out[n] = (lo, hi)
        s = artifact["nodes"][n]["split"]
        if s is None:
            continue
        t, th = s["feature"], F(s["threshold"])
        h1 = list(hi); h1[t] = th
        l2 = list(lo); l2[t] = th
        stack.append((s["right"], tuple(l2), hi)); stack.append((s["left"], lo, tuple(h1)))
    return out


def dense_tree_artifact(model, profile, topology, node_bounds, kind, bits=20):
    """Dense tree on a given topology: all pairs at every leaf, internal nodes empty.

    ``topology`` is an existing artifact whose splits are reused verbatim.
    ``node_bounds[id] = (pl, pu)`` holds the certificate of every node box.
    Leaf values combine all certificates on the root-to-leaf path, as the
    starter does: symmetric = min of path absolute bounds (reproduces the
    starter dense tree), directional = intersection of path intervals.
    """
    base = global_artifact(model, profile, *node_bounds[0], kind, bits)
    k = model.n_classes
    leaves = {n for n, _, _ in leaf_boxes(topology)}
    parent = {n["id"]: n["parent"] for n in topology["nodes"]}
    nodes = []
    for node in topology["nodes"]:
        bounds = {}
        if node["id"] in leaves:
            path, n = [], node["id"]
            while n is not None:
                path.append(node_bounds[n]); n = parent[n]
            for i in range(k):
                for j in range(i + 1, k):
                    if kind == "directional":
                        a = max(pl[i][j] for pl, _ in path); b = min(pu[i][j] for _, pu in path)
                        bounds[f"{i},{j}"] = [fs(floor_dyadic(a, bits)), fs(ceil_dyadic(b, bits))]
                    else:
                        v = min(max(-pl[i][j], pu[i][j], Z) for pl, pu in path)
                        bounds[f"{i},{j}"] = fs(ceil_dyadic(v, bits))
        nodes.append({"id": node["id"], "parent": node["parent"], "split": node["split"], "bounds": bounds})
    art = dict(base); art["nodes"] = nodes
    art = seal_artifact(art)
    validate_artifact(art, model.model_id, profile.profile_id)
    return art


def nbytes(artifact):
    return len(artifact_bytes(artifact))
