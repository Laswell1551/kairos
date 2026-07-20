"""The main effects vs network scale -- the figure for the overfitting/hardness story.

KM3's effect grows from M=6 to M=18; KM1's grows too; KM2's turns negative at the largest
scale. The reading that ties the paper together: structural priors matter most where the
task is hardest and the priorless baseline is closest to collapse (cf. VDN degrading with
scale, and every priorless learner overfitting at 3.3x budget). Reads from the corrected
campaigns: M=12 from final_*, M=6/18 from supp_scale_*.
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
from figstyle import COL1, save, trim

figstyle.apply_style()
WARM, COOL, NEUTRAL = "#c1121f", "#3b78b0", "#6f6f6f"

DIR = os.path.dirname(os.path.abspath(__file__))
K = 4
PPO = {"ppo_none": (0, 0, 0), "ppo_km1": (1, 0, 0), "ppo_km2": (0, 1, 0), "ppo_km3": (0, 0, 1),
       "ppo_km12": (1, 1, 0), "ppo_km13": (1, 0, 1), "ppo_km23": (0, 1, 1), "ppo_kairos": (1, 1, 1)}


def agg(h):
    return float(np.mean([e["reward"] for e in h[-K:]]))


def eff(runs, seeds):
    U = {PPO[c]: np.array([agg(runs[c][s]) for s in seeds]) for c in PPO}
    return [float(np.mean(np.concatenate(
        [U[tuple(1 if j == i else c[j] for j in range(3))] - U[c]
         for c in PPO.values() if c[i] == 0]))) for i in range(3)]


def load(pat):
    out = defaultdict(dict)
    for f in glob.glob(os.path.join(DIR, pat)):
        d = json.load(open(f))
        out[d["algo"]][d["seed"]] = d["hist"]
    return out


scales = [("M=6\nN=60", load("supp_scale_*_6x60_s*.json"), list(range(5))),
          ("M=12\nN=120", load("final_*_s*.json"), list(range(10))),
          ("M=18\nN=180", load("supp_scale_*_18x180_s*.json"), list(range(5)))]
E = np.array([eff(r, s) for _, r, s in scales])            # (3 scales, 3 priors)
x = np.arange(len(scales))

fig, ax = plt.subplots(figsize=(COL1 * 1.12, 2.7))
ax.axhline(0, color="#333333", lw=0.8, zorder=2)
for i, (c, mk, lab, z, lw) in enumerate([
        (COOL, "s", "KM1 (low-rank)", 3, 1.4),
        (NEUTRAL, "^", "KM2 (gate+weight)", 3, 1.4),
        (WARM, "o", "KM3 (mean-field)", 5, 2.0)]):
    ax.plot(x, E[:, i], marker=mk, color=c, lw=lw, ms=6, label=lab, zorder=z,
            mfc=c if i == 2 else "white", mew=1.2)
# annotate the endpoints that carry the story
ax.annotate(f"{E[-1,2]:+.0f}", (x[-1], E[-1, 2]), textcoords="offset points", xytext=(6, -2),
            fontsize=7.5, color=WARM, va="center")
ax.annotate(f"{E[-1,1]:+.0f}", (x[-1], E[-1, 1]), textcoords="offset points", xytext=(6, 0),
            fontsize=7.5, color=NEUTRAL, va="center")
ax.set_xticks(x); ax.set_xticklabels([s[0] for s in scales])
ax.set_ylabel("main effect on utility")
ax.set_xlabel("network scale")
ax.set_xlim(-0.3, len(scales) - 0.3)
ax.legend(fontsize=7, loc="upper left")
trim(ax)
save(fig, "fig_scale")
print("  KM1 %s   KM2 %s   KM3 %s" % (list(E[:, 0].round(1)), list(E[:, 1].round(1)),
                                      list(E[:, 2].round(1))))
