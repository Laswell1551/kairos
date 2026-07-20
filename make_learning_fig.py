"""Learning-curve figure from the factorial campaign (full_*.json): aggregate utility
vs environment updates, median over 10 seeds, grouped by whether mean-field coordination
(KM3) is active. The grouping shows the two bands of Table 'tbl:main' over training time."""
import glob, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import figstyle  # noqa: F401
except Exception:
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.grid": True,
                         "grid.alpha": 0.3, "figure.dpi": 120})
from collections import defaultdict

runs = defaultdict(list)
for f in glob.glob("full_*_s*.json"):
    d = json.load(open(f)); runs[d["algo"]].append(d["hist"])

# (algo, label, has_KM3, color, lw)
series = [
    ("kairos",   "KAIROS (1/1/1)", 1, "#c1121f", 2.6),
    ("wo_km2",   "KM1+KM3",        1, "#e34a33", 1.4),
    ("wo_km1",   "KM2+KM3",        1, "#fb6a4a", 1.4),
    ("mf_marl",  "KM3 only",       1, "#fc9272", 1.4),
    ("km2_only", "KM2 only",       0, "#6baed6", 1.3),
    ("wo_km3",   "KM1+KM2",        0, "#9ecae1", 1.3),
    ("km1_only", "KM1 only",       0, "#bdbdbd", 1.3),
    ("a2c",    "none (A2C)",     0, "#7f7f7f", 1.3),
]
fig, ax = plt.subplots(figsize=(5.6, 3.7))
for algo, label, km3, color, lw in series:
    if algo not in runs:
        continue
    hs = runs[algo]
    ups = [e["update"] for e in hs[0]]
    R = np.array([[e["reward"] for e in h] for h in hs])     # (seeds, checkpoints)
    med = np.median(R, 0)
    ls = "-" if km3 else "--"
    z = 5 if algo == "kairos" else (3 if km3 else 2)
    ax.plot(ups, med, color=color, ls=ls, lw=lw, label=label, zorder=z)
    if algo == "kairos":
        ax.fill_between(ups, np.percentile(R, 25, 0), np.percentile(R, 75, 0),
                        color=color, alpha=0.13, lw=0, zorder=1)

ax.axhline(92.5, color="k", ls=":", lw=1.0, zorder=1)
ax.text(ups[-1], 96, "greedy ref.", ha="right", va="bottom", fontsize=6.5, color="k")
ax.set_xlabel("Environment updates")
ax.set_ylabel("Aggregate utility (reward)")
ax.set_title("solid = with coordination (KM3)   |   dashed = without", fontsize=7.5)
ax.legend(fontsize=6.6, ncol=2, loc="lower right", framealpha=0.92)
fig.tight_layout()
fig.savefig("figs/fig_learning.pdf")
fig.savefig("figs/fig_learning.png", dpi=160)
print("saved figs/fig_learning.pdf  (KAIROS median final = %.1f)"
      % np.median([h[-1]["reward"] for h in runs["kairos"]]))
