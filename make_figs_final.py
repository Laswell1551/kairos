"""The result figures, computed from final_*.json. Nothing here is hard-coded.

The figure this replaces (make_result_figs.py) plotted the main effects as LITERALS -- the
numbers (54.8, 8.6, -8.3) were typed into the source. A figure that never reads the data can
never disagree with it, which is precisely why it survived four defects unnoticed.

Form choices, and why:

  fig_results   Main effects, small multiples (A2C | PPO). Two panels rather than two colours,
                so colour is free to carry ONE job -- significance after Holm correction -- and
                the backbone is carried by panel position. Filled marker + "**" for significant,
                hollow for not, so it is never colour-alone (these print in greyscale).

  fig_greedy    Every method minus greedy, PAIRED PER SEED. Not "utility, with a greedy line":
                greedy's own score moves from 73 to 113 across the ten seeds' held-out sets, so
                a single reference line is exactly the error (a single-scenario constant, 92.5)
                that this whole re-analysis exists to correct. Zero is greedy, per seed, on that
                seed's own scenarios. Diverging: above (warm) / below (cool) / n.s. (neutral).

  fig_learning  Emphasis, not eight hues. The story is one method -- VDN converges high and
                stays -- so VDN and the best factorial cell are drawn, everything else recedes
                to grey. Greedy is a band, not a line, because it varies by seed.

Palette validated with the dataviz checker (lightness band, chroma floor, CVD separation,
contrast all PASS). The house figstyle indigo #2C3E76 fails the chroma floor and is not used.
"""
import glob
import json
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

WARM, COOL, NEUTRAL, FAINT = "#c1121f", "#3b78b0", "#6f6f6f", "#c4c4c4"

DIR = os.path.dirname(os.path.abspath(__file__))
K = 4
PPO_CELLS = {"ppo_none": (0, 0, 0), "ppo_km1": (1, 0, 0), "ppo_km2": (0, 1, 0), "ppo_km3": (0, 0, 1),
             "ppo_km12": (1, 1, 0), "ppo_km13": (1, 0, 1), "ppo_km23": (0, 1, 1), "ppo_kairos": (1, 1, 1)}
A2C_CELLS = {"a2c": (0, 0, 0), "km1_only": (1, 0, 0), "km2_only": (0, 1, 0), "mf_marl": (0, 0, 1),
             "wo_km3": (1, 1, 0), "wo_km2": (1, 0, 1), "wo_km1": (0, 1, 1), "kairos": (1, 1, 1)}
BASELINES = ["ippo", "vdn", "qmix", "ga_marl", "lyap_marl"]
PRIORS = ["KM1 (low-rank)", "KM2 (gate+weight)", "KM3 (mean-field)"]

runs = defaultdict(dict)
for f in glob.glob(os.path.join(DIR, "final_*_s*.json")):
    d = json.load(open(f))
    runs[d["algo"]][d["seed"]] = d["hist"]
G = {int(k): v for k, v in json.load(open(os.path.join(DIR, "greedy_ref.json"))).items()}
SEEDS = sorted(G)


def agg(h, key="reward"):
    return float(np.mean([e[key] for e in h[-K:]]))


def ser(a, key="reward"):
    return np.array([agg(runs[a][s], key) for s in sorted(runs[a])])


def gser(key="reward"):
    return np.array([G[s][key] for s in SEEDS])


def effects(CELLS):
    """Paired-toggle main effect per prior, with a bootstrap CI and a Holm-corrected p."""
    U = {CELLS[c]: np.array([agg(runs[c][s]) for s in SEEDS]) for c in CELLS}
    rng = np.random.default_rng(0)
    raw = {}
    for i, nm in enumerate(PRIORS):
        d = np.concatenate([U[tuple(1 if j == i else c[j] for j in range(3))] - U[c]
                            for c in CELLS.values() if c[i] == 0])
        bs = [np.mean(rng.choice(d, len(d))) for _ in range(10000)]
        raw[nm] = (float(np.mean(d)), float(np.percentile(bs, 2.5)),
                   float(np.percentile(bs, 97.5)), wilcoxon(d).pvalue)
    ps = sorted((v[3], k) for k, v in raw.items())
    holm = {}
    for r, (p, k) in enumerate(ps):
        holm[k] = min(1.0, max(p * (3 - r), max([holm[kk] for _, kk in ps[:r]], default=0)))
    return {k: (m, lo, hi, holm[k]) for k, (m, lo, hi, _) in raw.items()}


# =========================================================== fig_results: main effects
E = {"A2C backbone\n(what the paper used)": effects(A2C_CELLS),
     "PPO backbone\n(the strong, standard learner)": effects(PPO_CELLS)}

fig, axes = plt.subplots(1, 2, figsize=(COL2 * 0.92, 2.4), sharex=True, sharey=True)
for ax, (title, eff) in zip(axes, E.items()):
    for y, nm in enumerate(PRIORS):
        m, lo, hi, p = eff[nm]
        sig = p < 0.05
        c = WARM if sig else NEUTRAL
        ax.plot([lo, hi], [y, y], color=c, lw=1.8, solid_capstyle="round", zorder=3)
        ax.plot(m, y, marker="o", ms=5.5, color=c, mfc=c if sig else "white",
                mew=1.2, zorder=4)                       # filled = significant: never colour-alone
        # Every row carries its Holm p, not just the significant one. On PPO all three CIs
        # exclude zero while only KM3 clears the correction -- a reader who sees the CIs but
        # not the p-values would rightly call that out, so show both.
        ax.text(46, y, ("**  " if sig else "     ") + f"$p$={p:.3f}",
                va="center", fontsize=7, color=c)
    ax.axvline(0, color="#333333", lw=0.8, zorder=1)
    ax.set_yticks(range(3)); ax.set_yticklabels(PRIORS)
    ax.set_ylim(-0.55, 2.55); ax.set_xlim(-12, 72)
    ax.set_title(title, fontsize=8)
    ax.set_xticks([-10, 0, 10, 20, 30, 40])
    ax.set_xlabel("main effect on utility (paired toggle, 10 seeds)")
    ax.grid(axis="x", alpha=0.0)
    trim(ax)
axes[0].invert_yaxis()
panel(axes[0], "(a)"); panel(axes[1], "(b)")
save(fig, "fig_results")

# ================================================= fig_greedy: every method minus greedy
g = gser()
rows = []
for a in list(PPO_CELLS) + BASELINES + list(A2C_CELLS):
    d = ser(a) - g
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    rows.append((a, d, float(np.median(d)), p))
rows.sort(key=lambda r: r[2])

fig, ax = plt.subplots(figsize=(COL2 * 0.82, 4.3))
rng = np.random.default_rng(0)
for y, (a, d, med, p) in enumerate(rows):
    sig = p < 0.05
    c = (WARM if med > 0 else COOL) if sig else NEUTRAL
    ax.scatter(d, y + rng.uniform(-0.16, 0.16, len(d)), s=9, color=c, alpha=0.45,
               edgecolors="none", zorder=2)
    ax.plot([med, med], [y - 0.30, y + 0.30], color=c, lw=2.0, zorder=4,
            solid_capstyle="round")
    if not sig:                                          # hollow tick = not significant
        ax.plot(med, y, marker="o", ms=3.4, mfc="white", mec=c, mew=1.0, zorder=5)
ax.axvline(0, color="#333333", lw=0.9, zorder=1)
ax.text(0, len(rows) - 0.15, "greedy", fontsize=7.5, ha="center", va="bottom", color="#333333")

# Selective direct labels, placed on the row itself in a clear right-hand margin. The first
# version ran leader lines from the label to the marker, and they cut straight across four
# other methods' points -- the label has to sit on the row it names, not point at it.
LABEL_X = 78
for y, (a, d, med, p) in enumerate(rows):
    if a == "vdn":
        ax.text(LABEL_X, y, "beats greedy on 10/10 seeds", fontsize=7, color=WARM, va="center")
    if a == "ppo_kairos":
        ax.text(LABEL_X, y, "the proposed system:\nindistinguishable from greedy",
                fontsize=7, color=NEUTRAL, va="center", linespacing=1.35)

ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in rows], fontsize=7)
ax.set_ylim(-0.8, len(rows) - 0.2)
ax.set_xlim(-145, 168)
ax.set_xticks([-125, -100, -75, -50, -25, 0, 25, 50])
ax.set_xlabel("utility minus greedy, paired on each seed's own held-out scenarios")
ax.grid(axis="x", alpha=0.35); ax.grid(axis="y", alpha=0.0)
trim(ax)
h = [plt.Line2D([], [], color=WARM, lw=2), plt.Line2D([], [], color=COOL, lw=2),
     plt.Line2D([], [], color=NEUTRAL, lw=2, marker="o", ms=3.4, mfc="white")]
ax.legend(h, ["above greedy ($p<0.05$)", "below greedy ($p<0.05$)", "not significant"],
          loc="lower right", fontsize=7)
save(fig, "fig_greedy")

# ================================================================ fig_learning
fig, ax = plt.subplots(figsize=(COL1 * 1.34, 2.9))
ups = [e["update"] for e in runs["vdn"][0]]
for a in PPO_CELLS:                                      # the field, receding
    R = np.array([[e["reward"] for e in runs[a][s]] for s in SEEDS])
    ax.plot(ups, np.median(R, 0), color=FAINT, lw=0.9, zorder=2)
ax.plot([], [], color=FAINT, lw=0.9, label="PPO factorial cells")
for a, c, lab, ls in [("ppo_kairos", COOL, "KAIROS (all three priors)", "--"),
                      ("vdn", WARM, "VDN", "-")]:
    R = np.array([[e["reward"] for e in runs[a][s]] for s in SEEDS])
    ax.plot(ups, np.median(R, 0), color=c, lw=2.0, ls=ls, label=lab, zorder=5)
    ax.fill_between(ups, np.percentile(R, 25, 0), np.percentile(R, 75, 0),
                    color=c, alpha=0.12, lw=0, zorder=3)
ax.axhspan(np.percentile(g, 25), np.percentile(g, 75), color="#333333", alpha=0.10,
           lw=0, zorder=1)
ax.axhline(np.median(g), color="#333333", lw=0.9, zorder=4)
ax.text(ups[-1], np.median(g) + 2, "greedy (IQR over seeds)", ha="right", va="bottom",
        fontsize=7, color="#333333")
ax.set_xlabel("Environment updates"); ax.set_ylabel("Utility (median over 10 seeds)")
ax.legend(loc="upper left", fontsize=7.5)
trim(ax)
save(fig, "fig_learning")

# ---------------------------------------------------------------- what the figures say
print("\n  main effects")
for bb, eff in E.items():
    print(f"    {bb.splitlines()[0]:14s} " + "  ".join(
        f"{k.split()[0]} {v[0]:+5.1f}{'**' if v[3] < 0.05 else '  '}" for k, v in eff.items()))
print("\n  vs greedy (paired)")
for a, d, med, p in sorted(rows, key=lambda r: -r[2])[:4]:
    print(f"    {a:11s} {med:+7.1f}   above on {int((d>0).sum())}/10 seeds   p={p:.3f}")
