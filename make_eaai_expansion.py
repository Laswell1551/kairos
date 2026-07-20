"""Regenerate EAAI-expansion statistics and figures from completed result files only.

The script refuses to produce a partial table or figure.  It adds two pieces of
evidence to the established campaign: (i) IQL as the decentralised no-CTDE
value-learning control for VDN/QMIX, and (ii) a KM2 component study that
separates action gating from change-point loss weighting at M=12 and M=18.

Run after `run_eaai_expansion.py` has printed ALL DONE:
    python make_eaai_expansion.py
"""
import glob
import json
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

import figstyle
from figstyle import COL1, COL2, panel, save, trim

figstyle.apply_style()

DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(DIR, "eaai_expansion_results")
K = 4
IQL_CONTROLS = ["iql", "vdn", "qmix"]
KM2 = ["ppo_none", "ppo_km2_gate", "ppo_km2_weight", "ppo_km2_both"]
KM2_LABEL = {"ppo_none": "neither", "ppo_km2_gate": "gate only",
             "ppo_km2_weight": "weight only", "ppo_km2_both": "gate + weight"}
# Okabe-Ito / neutral palette: the markers and direct labels retain the meaning
# if this figure is printed in grayscale.
COLORS = {"iql": "#0072B2", "vdn": "#D55E00", "qmix": "#666666",
          "ppo_km2_gate": "#0072B2", "ppo_km2_weight": "#009E73",
          "ppo_km2_both": "#D55E00"}


def read_runs(pattern):
    runs = {}
    for path in glob.glob(os.path.join(OUT, pattern)):
        d = json.load(open(path, encoding="utf-8"))
        runs[d["seed"]] = d
    return runs


def endpoint(hist, metric="reward"):
    return float(np.mean([row[metric] for row in hist[-K:]]))


def boot_ci(x, draws=10000):
    rng = np.random.default_rng(20260718)
    means = np.mean(rng.choice(x, size=(draws, len(x)), replace=True), axis=1)
    return tuple(float(v) for v in np.percentile(means, [2.5, 97.5]))


def holm(raw_p):
    """Holm adjustment, preserving key order."""
    ranked = sorted(raw_p.items(), key=lambda kv: kv[1])
    adjusted, running = {}, 0.0
    m = len(ranked)
    for rank, (key, p) in enumerate(ranked):
        running = max(running, min(1.0, p * (m - rank)))
        adjusted[key] = running
    return adjusted


def require_full_campaign():
    # IQL main seeds 0..9, cross/scale are also required because the job set is
    # intentionally one coherent campaign. KM2 cells require all 10 seeds at
    # both scales.
    expected = []
    for s in range(10):
        expected.append(f"iql_main__iql__main__s{s}.json")
    for sc in ["wind5__e5", "speed15__e10", "alt180__calm"]:
        for s in range(5):
            expected.append(f"iql_cross__iql__scenario-{sc}__s{s}.json")
    for M, N in [(6, 60), (18, 180)]:
        for s in range(5):
            expected.append(f"iql_scale__iql__M-{M}__N-{N}__s{s}.json")
    for M, N in [(12, 120), (18, 180)]:
        for a in KM2:
            for s in range(10):
                expected.append(f"km2_components__{a}__M-{M}__N-{N}__s{s}.json")
    missing = [p for p in expected if not os.path.exists(os.path.join(OUT, p))]
    if missing:
        raise SystemExit(f"FRESHNESS GUARD: {len(missing)}/{len(expected)} results missing; refusing partial analysis")
    # Existence alone is not sufficient: an interrupted process could leave a
    # syntactically valid but incomplete JSON file.  The campaign contract is
    # exactly 20 periodic evaluations through the 1,200-update endpoint.
    bad = []
    for name in expected:
        try:
            d = json.load(open(os.path.join(OUT, name), encoding="utf-8"))
            hist = d.get("hist", [])
            valid = (d.get("updates") == 1200 and len(hist) == 20 and
                     hist[-1].get("update") == 1200 and
                     all(math.isfinite(float(row["reward"])) for row in hist))
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            valid = False
        if not valid:
            bad.append(name)
    if bad:
        raise SystemExit(f"INTEGRITY GUARD: {len(bad)} incomplete or invalid result files; refusing analysis")


def old_main(algo):
    path = os.path.join(DIR, f"final_{algo}_s{{}}.json")
    out = {}
    for s in range(10):
        p = path.format(s)
        if not os.path.exists(p):
            raise SystemExit(f"Missing existing baseline result: {p}")
        out[s] = json.load(open(p, encoding="utf-8"))
    return out


def old_supp(pattern):
    """Existing VDN/QMIX robustness results, keyed by seed."""
    out = {}
    for p in glob.glob(os.path.join(DIR, pattern)):
        d = json.load(open(p, encoding="utf-8"))
        out[d["seed"]] = d
    if set(out) != set(range(5)):
        raise SystemExit(f"Incomplete existing robustness control: {pattern}")
    return out


def greedy():
    p = os.path.join(DIR, "greedy_ref.json")
    d = json.load(open(p, encoding="utf-8"))
    return {int(k): v for k, v in d.items()}


def iql_control_figure(iql, controls, g):
    """Paired endpoint differences, which are comparable despite seed-specific scenarios."""
    fig, ax = plt.subplots(figsize=(COL1 * 1.28, 2.9))
    rng = np.random.default_rng(8)
    summary = {}
    for y, algo in enumerate(IQL_CONTROLS):
        runs = iql if algo == "iql" else controls[algo]
        d = np.array([endpoint(runs[s]["hist"]) - g[s]["reward"] for s in range(10)])
        p = wilcoxon(d).pvalue if np.any(d) else 1.0
        med = float(np.median(d))
        ci = boot_ci(d)
        c = COLORS[algo]
        ax.scatter(d, y + rng.uniform(-.14, .14, len(d)), s=12, color=c, alpha=.45,
                   edgecolors="none", zorder=2)
        ax.plot([ci[0], ci[1]], [y, y], color=c, lw=2.0, solid_capstyle="round", zorder=3)
        ax.plot(np.mean(d), y, "o", color=c, ms=5, zorder=4)
        summary[algo] = {"median_delta_greedy": med, "mean_delta_greedy": float(np.mean(d)),
                         "ci95": ci, "wilcoxon_p": float(p), "beats_greedy": int((d > 0).sum())}
    ax.axvline(0, color="#333333", lw=.9, zorder=1)
    ax.set_yticks(range(3), ["IQL (new)", "VDN", "QMIX"])
    ax.set_xlabel("utility minus greedy (paired held-out scenarios)")
    ax.set_xlim(-125, 115); ax.set_ylim(-.55, 2.55)
    ax.grid(axis="x", alpha=.3); ax.grid(axis="y", alpha=0)
    trim(ax)
    save(fig, "fig_iql_control")
    return summary


def km2_component_figure():
    summary = {}
    fig, axes = plt.subplots(1, 2, figsize=(COL2 * .94, 2.75), sharey=True)
    for ax, (M, N) in zip(axes, [(12, 120), (18, 180)]):
        runs = {a: read_runs(f"km2_components__{a}__M-{M}__N-{N}__s*.json") for a in KM2}
        baseline = np.array([endpoint(runs["ppo_none"][s]["hist"]) for s in range(10)])
        raw, diffs = {}, {}
        for algo in KM2[1:]:
            d = np.array([endpoint(runs[algo][s]["hist"]) for s in range(10)]) - baseline
            diffs[algo] = d
            raw[algo] = wilcoxon(d).pvalue if np.any(d) else 1.0
        adj = holm(raw)
        rows = {}
        for y, algo in enumerate(KM2[1:]):
            d = diffs[algo]; mean = float(np.mean(d)); lo, hi = boot_ci(d)
            c = COLORS[algo]; sig = adj[algo] < .05
            ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle="round", zorder=3)
            ax.plot(mean, y, marker="o", ms=5.5, mec=c, mfc=c if sig else "white", mew=1.1, zorder=4)
            ax.text(70, y, f"$p_{{Holm}}$={adj[algo]:.3f}", va="center", fontsize=6.7, color=c)
            rows[algo] = {"effect_vs_neither": mean, "ci95": (lo, hi),
                          "wilcoxon_p": float(raw[algo]), "holm_p": float(adj[algo]),
                          "median": float(np.median(d))}
        ax.axvline(0, color="#333333", lw=.9, zorder=1)
        ax.set_title(f"M={M}, N={N}", fontsize=8)
        ax.set_yticks(range(3), [KM2_LABEL[a] for a in KM2[1:]])
        ax.set_xlim(-75, 135); ax.set_ylim(-.55, 2.55)
        ax.set_xlabel("utility difference vs neither (paired)")
        ax.grid(axis="x", alpha=.28); ax.grid(axis="y", alpha=0)
        trim(ax)
        panel(ax, "(a)" if M == 12 else "(b)")
        summary[f"M{M}"] = rows
    save(fig, "fig_km2_components")
    return summary


def paired_summary(runs, g):
    d = np.array([endpoint(runs[s]["hist"]) - g[str(s)]["reward"] for s in sorted(runs)])
    return {"median_delta_greedy": float(np.median(d)), "mean_delta_greedy": float(np.mean(d)),
            "ci95": boot_ci(d), "wilcoxon_p": float(wilcoxon(d).pvalue if np.any(d) else 1.0),
            "beats_greedy": int((d > 0).sum()), "n": int(len(d))}


def iql_robustness_summary():
    """Cross-condition and scale coverage for the new baseline, as a table artifact.

    Five-seed condition rows are descriptive (the two-sided Wilcoxon floor is
    0.0625).  The three cross-condition rows are also pooled below for a
    powered 15-pair test.
    """
    refs = json.load(open(os.path.join(DIR, "greedy_ref_supp.json"), encoding="utf-8"))
    out, pooled = {"cross": {}, "scale": {}}, {a: [] for a in IQL_CONTROLS}
    for sc in ["wind5__e5", "speed15__e10", "alt180__calm"]:
        group = {"iql": read_runs(f"iql_cross__iql__scenario-{sc}__s*.json"),
                 "vdn": old_supp(f"supp_cross_vdn__{sc}_s*.json"),
                 "qmix": old_supp(f"supp_cross_qmix__{sc}_s*.json")}
        ref = refs[f"cross:{sc}"]
        out["cross"][sc] = {}
        for algo, runs in group.items():
            row = paired_summary(runs, ref)
            out["cross"][sc][algo] = row
            pooled[algo].extend([endpoint(runs[s]["hist"]) - ref[str(s)]["reward"] for s in range(5)])
    out["cross_pooled"] = {}
    for algo, d in pooled.items():
        d = np.asarray(d)
        out["cross_pooled"][algo] = {"median_delta_greedy": float(np.median(d)),
                                      "mean_delta_greedy": float(np.mean(d)), "ci95": boot_ci(d),
                                      "wilcoxon_p": float(wilcoxon(d).pvalue),
                                      "beats_greedy": int((d > 0).sum()), "n": int(len(d))}
    for M, N in [(6, 60), (18, 180)]:
        group = {"iql": read_runs(f"iql_scale__iql__M-{M}__N-{N}__s*.json"),
                 "vdn": old_supp(f"supp_scale_vdn_{M}x{N}_s*.json"),
                 "qmix": old_supp(f"supp_scale_qmix_{M}x{N}_s*.json")}
        ref = refs[f"scale:{M}x{N}"]
        out["scale"][f"M{M}"] = {a: paired_summary(runs, ref) for a, runs in group.items()}
    return out


def latex_row(name, d):
    return (f"{name} & {d['median_delta_greedy']:+.1f} & {d['beats_greedy']}/10 & "
            f"{d['wilcoxon_p']:.3f} " + r"\\")


def main():
    require_full_campaign()
    iql = read_runs("iql_main__iql__main__s*.json")
    controls = {a: old_main(a) for a in ("vdn", "qmix")}
    g = greedy()
    iql_summary = iql_control_figure(iql, controls, g)
    km2_summary = km2_component_figure()
    robustness = iql_robustness_summary()
    out = {"iql_controls": iql_summary, "iql_robustness": robustness, "km2_components": km2_summary}
    with open(os.path.join(OUT, "eaai_expansion_summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(OUT, "eaai_expansion_tables.tex"), "w", encoding="utf-8") as f:
        f.write("% Generated by make_eaai_expansion.py from complete result files only.\n")
        f.write("% IQL row for the main-baseline table (columns: method, Delta greedy, beat, p).\n")
        f.write(latex_row("IQL", iql_summary["iql"]) + "\n")
        f.write("% KM2 component effects vs neither: mean [95% CI], Holm p.\n")
        for scale, rows in km2_summary.items():
            for algo, row in rows.items():
                lo, hi = row["ci95"]
                f.write(f"% {scale} {KM2_LABEL[algo]}: {row['effect_vs_neither']:+.1f} "
                        f"[{lo:+.1f},{hi:+.1f}], p_Holm={row['holm_p']:.3f}\n")
        f.write("% IQL robustness: paired utility minus condition-specific greedy.\n")
        for scope in ["cross_pooled", "scale"]:
            f.write(f"% {scope}\n")
            groups = robustness[scope]
            if scope == "cross_pooled":
                groups = {"pooled cross": groups}
            for condition, rows in groups.items():
                for algo, row in rows.items():
                    f.write(f"% {condition} {algo}: median {row['median_delta_greedy']:+.1f}, "
                            f"mean {row['mean_delta_greedy']:+.1f}, n={row['n']}, "
                            f"p={row['wilcoxon_p']:.4f}\n")
    print(json.dumps(out, indent=2))
    print("Wrote figs/fig_iql_control.pdf, figs/fig_km2_components.pdf and expansion summary.")


if __name__ == "__main__":
    main()
