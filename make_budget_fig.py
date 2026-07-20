"""The budget figure -- the evidence that "VDN >> proposed system" was a training-budget
artifact, and that the priors' real payoff is overfitting-robustness.

(a) Learning curves to 4000 updates. VDN saturates by ~200 and then DECAYS; ppo_kairos is
    still climbing well past the paper's 1200-update budget and meets VDN's band by ~2800.
    A vertical rule marks the old budget so the reader sees the comparison was read off at
    the one point where the gap is widest.
(b) Held-out utility at 1200 vs 4000 updates. The priorless learners fall (overfitting);
    the full system rises. This is the positive finding, so it gets its own panel.

Palette validated with the dataviz checker (warm/cool pair + neutral, all checks pass).
"""
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import figstyle
from figstyle import COL2, panel, save, trim

figstyle.apply_style()
WARM, COOL, NEUTRAL, FAINT = "#c1121f", "#3b78b0", "#6f6f6f", "#c4c4c4"

DIR = os.path.dirname(os.path.abspath(__file__))
runs = defaultdict(dict)
for f in glob.glob(os.path.join(DIR, "budget_*_s*.json")):
    d = json.load(open(f))
    runs[d["algo"]][d["seed"]] = d["hist"]
G = {int(k): v for k, v in json.load(open(os.path.join(DIR, "greedy_ref.json"))).items()}
g = np.array([G[s]["reward"] for s in sorted(G)])

fig, (axA, axB) = plt.subplots(1, 2, figsize=(COL2, 2.7), gridspec_kw={"width_ratios": [1.55, 1]})

# ---- (a) learning curves to 4000 -----------------------------------------------------
ups = [e["update"] for e in runs["vdn"][0]]
CURVES = [("vdn", WARM, "-", "VDN (additive value decomposition)"),
          ("ppo_kairos", COOL, "--", "proposed system (all priors)"),
          ("ppo_none", NEUTRAL, ":", "PPO, no priors")]
for a, c, ls, lab in CURVES:
    R = np.array([[e["reward"] for e in runs[a][s]] for s in sorted(runs[a])])
    axA.plot(ups, np.median(R, 0), color=c, ls=ls, lw=1.9, label=lab, zorder=4)
    if a in ("vdn", "ppo_kairos"):
        axA.fill_between(ups, np.percentile(R, 25, 0), np.percentile(R, 75, 0),
                         color=c, alpha=0.11, lw=0, zorder=2)
axA.axhspan(np.percentile(g, 25), np.percentile(g, 75), color="#333333", alpha=0.09, lw=0, zorder=1)
axA.axhline(np.median(g), color="#333333", lw=0.8, zorder=3)
axA.text(3980, np.median(g) - 3, "greedy", ha="right", va="top", fontsize=7, color="#333333")
# the paper's budget, where the comparison was read off
axA.axvline(1200, color="#333333", lw=0.8, ls=(0, (4, 3)), zorder=3)
axA.text(1250, 20, "the paper's\n1200-update budget", fontsize=6.6, color="#333333", va="bottom")
axA.set_xlabel("Environment updates"); axA.set_ylabel("Held-out utility (median, 10 seeds)")
axA.set_xlim(0, 4050); axA.legend(loc="lower right", fontsize=6.8)
trim(axA); panel(axA, "(a)")

# ---- (b) overfitting: 1200 vs 4000 ---------------------------------------------------
def med_at(a, frac):
    out = []
    for s in sorted(runs[a]):
        h = runs[a][s]; n = len(h); i = max(4, int(round(frac * n)))
        out.append(np.mean([e["reward"] for e in h[i - 4:i]]))
    return float(np.median(out))

methods = [("vdn", "VDN"), ("ppo_none", "PPO\nno priors"), ("ppo_kairos", "proposed\n(all priors)")]
x = np.arange(len(methods)); w = 0.36
u12 = [med_at(a, 1200 / 4000) for a, _ in methods]
u40 = [med_at(a, 1.0) for a, _ in methods]
# Left bar = the paper's budget (grey reference); right bar = 3.3x, coloured by the DIRECTION
# of the change, because that direction is the whole point of the panel. The legend names the
# colours by what they mean, so the red "proposed" bar is not contradicted by a "blue=4000"
# key (which is the mistake in the first draft).
axB.bar(x - w / 2, u12, w, color=FAINT, zorder=3)
axB.bar(x + w / 2, u40, w, color=[WARM if v >= u12[i] else COOL for i, v in enumerate(u40)],
        zorder=3)
for i in range(len(methods)):
    dv = u40[i] - u12[i]
    axB.annotate(f"{dv:+.0f}", (x[i] + w / 2, u40[i]), textcoords="offset points",
                 xytext=(0, 3 if dv >= 0 else -11), ha="center", fontsize=7,
                 color=WARM if dv >= 0 else COOL)
axB.axhline(np.median(g), color="#333333", lw=0.8, zorder=2)
axB.text(len(methods) - 0.5, np.median(g) + 1.5, "greedy", ha="right", va="bottom",
         fontsize=7, color="#333333")
axB.set_xticks(x); axB.set_xticklabels([m[1] for m in methods], fontsize=7)
axB.set_ylabel("Held-out utility (median)")
handles = [plt.Rectangle((0, 0), 1, 1, color=FAINT),
           plt.Rectangle((0, 0), 1, 1, color=WARM),
           plt.Rectangle((0, 0), 1, 1, color=COOL)]
axB.legend(handles, ["at 1200 updates", "3.3x: improved", "3.3x: degraded"],
           loc="upper right", fontsize=6.6)
trim(axB); panel(axB, "(b)")

save(fig, "fig_budget")
print(f"  VDN {u12[0]:.0f}->{u40[0]:.0f}   PPO-none {u12[1]:.0f}->{u40[1]:.0f}   "
      f"proposed {u12[2]:.0f}->{u40[2]:.0f}")
