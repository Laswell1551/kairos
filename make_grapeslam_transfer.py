"""Integrity-checked analysis for Urban Drone Traffic -> GrapeSLAM transfer."""
import glob
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

import figstyle
from figstyle import COL1, save, trim

figstyle.apply_style()
DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(DIR, "grapeslam_transfer_results")
ALGOS = ("ppo_none", "ppo_kairos", "vdn")
LABELS = {"ppo_none": "prior-free PPO", "ppo_kairos": "KAIROS", "vdn": "VDN"}
COLORS = {"ppo_none": "#666666", "ppo_kairos": "#0072B2", "vdn": "#D55E00"}


def endpoint(hist):
    return float(np.mean([x["reward"] for x in hist[-4:]]))


def bootstrap_ci(x, draws=10000):
    rng = np.random.default_rng(20260720)
    means = np.mean(rng.choice(x, size=(draws, len(x)), replace=True), axis=1)
    return tuple(float(v) for v in np.percentile(means, [2.5, 97.5]))


def load_all():
    out = {}
    for a in ALGOS:
        runs = {}
        for path in glob.glob(os.path.join(OUT, f"transfer__{a}__s*.json")):
            d = json.load(open(path, encoding="utf-8"))
            valid = (d.get("updates") == 1200 and len(d.get("hist", [])) == 20 and
                     d["hist"][-1].get("update") == 1200 and
                     all(math.isfinite(float(x["reward"])) for x in d["hist"]))
            if not valid:
                raise SystemExit(f"INTEGRITY GUARD: invalid or incomplete {os.path.basename(path)}")
            runs[int(d["seed"])] = d
        if set(runs) != set(range(10)):
            missing = sorted(set(range(10)) - set(runs))
            raise SystemExit(f"FRESHNESS GUARD: {a} missing seeds {missing}")
        out[a] = runs
    return out


def main():
    runs = load_all()
    summary = {"protocol": "train: Urban Drone Traffic; evaluation: disjoint GrapeSLAM real-flight mobility; demand: Urban Drone Traffic",
               "algorithms": {}}
    diffs = {}
    for a in ALGOS:
        d = np.asarray([endpoint(runs[a][s]["hist"]) - runs[a][s]["greedy"]["reward"]
                        for s in range(10)])
        diffs[a] = d
        summary["algorithms"][a] = {"median_delta_greedy": float(np.median(d)),
                                    "mean_delta_greedy": float(np.mean(d)),
                                    "ci95_mean": bootstrap_ci(d),
                                    "wilcoxon_p": float(wilcoxon(d).pvalue if np.any(d) else 1.0),
                                    "wins_vs_greedy": int((d > 0).sum()), "n": 10}
    k_minus_none = np.asarray([endpoint(runs["ppo_kairos"][s]["hist"]) - endpoint(runs["ppo_none"][s]["hist"])
                               for s in range(10)])
    summary["kairos_minus_priorfree"] = {"mean": float(np.mean(k_minus_none)), "median": float(np.median(k_minus_none)),
                                           "ci95_mean": bootstrap_ci(k_minus_none),
                                           "wilcoxon_p": float(wilcoxon(k_minus_none).pvalue if np.any(k_minus_none) else 1.0),
                                           "wins": int((k_minus_none > 0).sum()), "n": 10}
    with open(os.path.join(OUT, "grapeslam_transfer_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    fig, ax = plt.subplots(figsize=(COL1 * 1.15, 2.8))
    rng = np.random.default_rng(7)
    for y, a in enumerate(ALGOS):
        d = diffs[a]; c = COLORS[a]; lo, hi = bootstrap_ci(d)
        ax.scatter(d, y + rng.uniform(-.14, .14, len(d)), s=13, color=c, alpha=.48, edgecolors="none")
        ax.plot([lo, hi], [y, y], color=c, lw=2.0, solid_capstyle="round")
        ax.plot(np.mean(d), y, "o", color=c, ms=5)
    ax.axvline(0, color="#333333", lw=.9)
    ax.set_yticks(range(3), [LABELS[a] for a in ALGOS])
    ax.set_xlabel("utility minus matched greedy reference")
    ax.set_title("Urban Drone Traffic training to GrapeSLAM mobility", fontsize=8)
    ax.grid(axis="x", alpha=.28); ax.grid(axis="y", alpha=0); trim(ax)
    save(fig, "fig_grapeslam_transfer")

    tex = os.path.join(OUT, "grapeslam_transfer_fragment.tex")
    with open(tex, "w", encoding="utf-8") as f:
        row_end = r"\\" + "\n"
        f.write("\\begin{table}[tbp]\\centering\\small\n")
        f.write("\\caption{Out-of-source mobility transfer. Models train on Urban Drone Traffic and are evaluated with disjoint GrapeSLAM flight telemetry substituted only for UAV mobility; the public Urban Drone Traffic demand field and the modeled channel are retained. Values are paired with the greedy policy on the same held-out environments; CI is a bootstrap 95\\% CI for the mean difference.}\\label{tbl:grapeslam}\n")
        f.write("\\begin{tabular}{lrrrr}\\toprule\n")
        f.write("Method & Median $\\Delta$greedy & Mean $\\Delta$greedy & 95\\% CI & win / 10 " + row_end)
        f.write("\\midrule\n")
        for a in ALGOS:
            q = summary["algorithms"][a]; lo, hi = q["ci95_mean"]
            f.write(f"{LABELS[a]} & {q['median_delta_greedy']:+.1f} & {q['mean_delta_greedy']:+.1f} & [{lo:+.1f}, {hi:+.1f}] & {q['wins_vs_greedy']}/10 " + row_end)
        f.write("\\bottomrule\\end{tabular}\\end{table}\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
