"""Two result panels for the headline finding: (a) main-effects forest plot with 95% CIs,
(b) per-cell utility over 10 seeds, coloured by whether mean-field coordination (KM3) is on."""
import glob, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.grid": True, "grid.alpha": 0.25})

CELLS = {"a2c": (0, 0, 0), "km1_only": (1, 0, 0), "km2_only": (0, 1, 0), "mf_marl": (0, 0, 1),
         "wo_km3": (1, 1, 0), "wo_km2": (1, 0, 1), "wo_km1": (0, 1, 1), "kairos": (1, 1, 1)}
R = defaultdict(list)
for f in glob.glob("full_*_s*.json"):
    d = json.load(open(f))
    if d["algo"] in CELLS:
        R[d["algo"]].append(np.mean([e["reward"] for e in d["hist"][-4:]]))

fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.1, 3.0), gridspec_kw={"width_ratios": [1, 1.25]})

# (a) forest plot of main effects (effect, lo, hi)
effs = [("KM3 (mean-field)", 54.8, 35.4, 73.0), ("KM2 (change gate)", 8.6, -4.4, 22.0),
        ("KM1 (low-rank)", -8.3, -31.4, 14.9)]
for y, (nm, e, lo, hi) in enumerate(effs):
    sig = lo > 0 or hi < 0
    c = "#c1121f" if sig else "#666666"
    axL.plot([lo, hi], [y, y], color=c, lw=2.2, zorder=3)
    axL.plot(e, y, "o", color=c, ms=6, zorder=4)
axL.axvline(0, color="k", ls=":", lw=1)
axL.set_yticks(range(len(effs))); axL.set_yticklabels([e[0] for e in effs])
axL.set_ylim(-0.6, 2.6); axL.set_xlabel("main effect on utility")
axL.set_title("(a) main-effect estimates (95% CI)", fontsize=9)

# (b) per-cell utility strip, coloured by KM3
order = ["kairos", "wo_km2", "wo_km1", "mf_marl", "km2_only", "wo_km3", "km1_only", "a2c"]
labels = ["/".join(map(str, CELLS[a])) for a in order]
rng = np.random.default_rng(0)
for x, a in enumerate(order):
    c = "#c1121f" if CELLS[a][2] else "#3b78b0"
    v = np.array(R[a])
    axR.scatter(x + rng.uniform(-0.13, 0.13, len(v)), v, color=c, s=16, alpha=0.6, zorder=3, edgecolors="none")
    axR.plot([x - 0.25, x + 0.25], [np.median(v)] * 2, color=c, lw=2.2, zorder=4)
axR.axhline(92.5, color="k", ls=":", lw=1)
axR.text(len(order) - 0.5, 96, "greedy ref.", fontsize=7, ha="right")
axR.set_xticks(range(len(order))); axR.set_xticklabels(labels, rotation=0, fontsize=7)
axR.set_xlabel("configuration (KM1/KM2/KM3)"); axR.set_ylabel("utility (10 seeds)")
axR.set_title("(b) red = with KM3, blue = without", fontsize=9)
fig.tight_layout()
fig.savefig("figs/fig_results.pdf"); fig.savefig("figs/fig_results.png", dpi=160)
print("saved figs/fig_results.pdf")
