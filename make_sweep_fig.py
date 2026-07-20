"""Hyperparameter sensitivity of the three main effects, on the PPO factorial.

Reads supp_sweep_*.json (the corrected campaign; the old version read full_*.json, the
void archive). Now includes cw_eps -- KM2's change-aware weighting constant, added when
that half of KM2 was finally implemented -- so the sweep covers every knob, not all but one.

The claim the figure has to support has changed with the data: KM3 is the LARGEST and most
consistently positive effect but not the only positive one, so the honest reading is a
gradient (KM3 > KM1 > KM2 in stability), not "only KM3 works". The figure shows all three
bands and lets the reader see that KM1 and KM2 cross zero while KM3 does not.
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
    have = [c for c in PPO if len(runs.get(c, {})) >= len(seeds)]
    if len(have) < 8:
        return None
    U = {PPO[c]: np.array([agg(runs[c][s]) for s in seeds]) for c in PPO}
    return [float(np.mean(np.concatenate(
        [U[tuple(1 if j == i else c[j] for j in range(3))] - U[c]
         for c in PPO.values() if c[i] == 0]))) for i in range(3)]


def load(pat, cap=None):
    out = defaultdict(dict)
    for f in glob.glob(os.path.join(DIR, pat)):
        d = json.load(open(f))
        if cap is None or d["seed"] < cap:
            out[d["algo"]][d["seed"]] = d["hist"]
    return out


TAGS = [("default", "default"), ("r4", "$r{=}4$"), ("r16", "$r{=}16$"),
        ("alpha0.05", r"$\alpha{=}.05$"), ("alpha0.2", r"$\alpha{=}.2$"),
        ("eta0.01", r"$\eta{=}.01$"), ("eta0.05", r"$\eta{=}.05$"),
        ("cw_eps0.01", r"$\epsilon{=}.01$"), ("cw_eps0.5", r"$\epsilon{=}.5$")]

E = {}
for tag, _ in TAGS:
    runs = load("final_*_s*.json", cap=3) if tag == "default" else load(f"supp_sweep_{tag}_*_s*.json")
    E[tag] = eff(runs, list(range(3)))

x = np.arange(len(TAGS))
KM = np.array([E[t] for t, _ in TAGS])                      # (settings, 3)

fig, ax = plt.subplots(figsize=(COL1 * 1.5, 2.6))
ax.axhline(0, color="#333333", lw=0.8, zorder=2)
# KM3 is the emphasis series (warm, thick, filled); KM1/KM2 recede (thin, hollow)
ax.plot(x, KM[:, 2], "o-", color=WARM, lw=1.9, ms=5.5, label="KM3 (mean-field)", zorder=5)
ax.plot(x, KM[:, 0], "s--", color=COOL, lw=1.0, ms=4, mfc="white", mew=1.0,
        label="KM1 (low-rank)", zorder=4)
ax.plot(x, KM[:, 1], "^:", color=NEUTRAL, lw=1.0, ms=4, mfc="white", mew=1.0,
        label="KM2 (gate+weight)", zorder=3)
ax.set_xticks(x); ax.set_xticklabels([l for _, l in TAGS], rotation=35, fontsize=6.6, ha="right")
ax.set_ylabel("main effect on utility")
ax.set_xlabel("hyperparameter setting (one knob off default at a time)")
ax.legend(fontsize=7, loc="upper right", ncol=3, columnspacing=1.0)
ax.margins(x=0.02)
trim(ax)
save(fig, "fig_sweep")
print(f"  KM3 range [{KM[:,2].min():.1f}, {KM[:,2].max():.1f}]   "
      f"KM1 [{KM[:,0].min():.1f}, {KM[:,0].max():.1f}]   KM2 [{KM[:,1].min():.1f}, {KM[:,1].max():.1f}]")
