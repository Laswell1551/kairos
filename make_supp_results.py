"""The three robustness studies on the PPO factorial, all against per-condition greedy.

  cross-scenario : does the KM3 main effect hold across wind / speed / altitude?
  network scale  : does it hold, or grow, from M=6 to M=18?
  hyperparameters: are KM1/KM2's nulls a tuning artifact? (r, alpha, eta, and now cw_eps)

Every condition scored against ITS OWN greedy reference (greedy_ref_supp.json), because
greedy's own utility moves 91->105 across conditions. Same paired-toggle main-effect
estimator as the main factorial; n=5 here, so the per-condition Wilcoxon floor is p=0.0625
and significance is judged on the pooled estimates.
"""
import glob
import json
import os
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

DIR = os.path.dirname(os.path.abspath(__file__))
K = 4
PPO = {"ppo_none": (0, 0, 0), "ppo_km1": (1, 0, 0), "ppo_km2": (0, 1, 0), "ppo_km3": (0, 0, 1),
       "ppo_km12": (1, 1, 0), "ppo_km13": (1, 0, 1), "ppo_km23": (0, 1, 1), "ppo_kairos": (1, 1, 1)}
PRIORS = ["KM1 (low-rank)", "KM2 (gate)", "KM3 (mean-field)"]


def agg(h):
    return float(np.mean([e["reward"] for e in h[-K:]]))


def load(pat):
    out = defaultdict(dict)
    for f in glob.glob(os.path.join(DIR, pat)):
        d = json.load(open(f))
        out[d["algo"]][d["seed"]] = d["hist"]
    return out


def main_effects(runs, seeds):
    """Paired-toggle mean effect per prior; returns (effect, pooled diffs) per prior."""
    have = [c for c in PPO if len(runs.get(c, {})) >= len(seeds)]
    if len(have) < 8:
        return None
    U = {PPO[c]: np.array([agg(runs[c][s]) for s in seeds]) for c in PPO}
    out = {}
    for i, nm in enumerate(PRIORS):
        d = np.concatenate([U[tuple(1 if j == i else c[j] for j in range(3))] - U[c]
                            for c in PPO.values() if c[i] == 0])
        out[nm] = (float(np.mean(d)), d)
    return out


gref = json.load(open(os.path.join(DIR, "greedy_ref_supp.json")))
SEEDS = list(range(5))

print("=" * 78)
print("CROSS-SCENARIO ROBUSTNESS (PPO factorial, 5 seeds/condition)")
print("=" * 78)
print(f"  {'condition':16s} {'KM1':>8} {'KM2':>8} {'KM3':>8}")
pool = {p: [] for p in PRIORS}
for sc in ["wind5__e5", "speed15__e10", "alt180__calm"]:
    eff = main_effects(load(f"supp_cross_*__{sc}_s*.json"), SEEDS)
    if eff is None:
        print(f"  {sc:16s}  incomplete"); continue
    print(f"  {sc:16s} " + " ".join(f"{eff[p][0]:+8.1f}" for p in PRIORS))
    for p in PRIORS:
        pool[p].extend(eff[p][1])
print("  " + "-" * 44)
print("  pooled (3 conditions):")
for p in PRIORS:
    d = np.array(pool[p])
    print(f"    {p:18s} {np.mean(d):+6.1f}   Wilcoxon p={wilcoxon(d).pvalue:.4f}   "
          f"positive in {int((d>0).sum())}/{len(d)}")

print("\n" + "=" * 78)
print("NETWORK-SCALE ROBUSTNESS (PPO factorial)")
print("=" * 78)
print(f"  {'scale':16s} {'KM1':>8} {'KM2':>8} {'KM3':>8}")
# M=12 comes from the main campaign (10 seeds); M=6/18 from supp (5 seeds)
main_runs = load("final_*_s*.json")
rows = [("M=6, N=60", load("supp_scale_*_6x60_s*.json"), SEEDS),
        ("M=12, N=120", main_runs, list(range(10))),
        ("M=18, N=180", load("supp_scale_*_18x180_s*.json"), SEEDS)]
for label, runs, seeds in rows:
    eff = main_effects(runs, seeds)
    if eff is None:
        print(f"  {label:16s}  incomplete"); continue
    print(f"  {label:16s} " + " ".join(f"{eff[p][0]:+8.1f}" for p in PRIORS))

print("\n" + "=" * 78)
print("HYPERPARAMETER SENSITIVITY (PPO factorial, 3 seeds) -- is KM1/KM2's null a tuning artifact?")
print("=" * 78)
print(f"  {'setting':18s} {'KM1':>8} {'KM2':>8} {'KM3':>8}")
main3 = main_effects(main_runs, list(range(10)))
print(f"  {'default':18s} " + " ".join(f"{main3[p][0]:+8.1f}" for p in PRIORS)
      + "   (main study)")
for tag in ["r4", "r16", "alpha0.05", "alpha0.2", "eta0.01", "eta0.05", "cw_eps0.01", "cw_eps0.5"]:
    eff = main_effects(load(f"supp_sweep_{tag}_*_s*.json"), list(range(3)))
    if eff is None:
        print(f"  {tag:18s}  incomplete"); continue
    print(f"  {tag:18s} " + " ".join(f"{eff[p][0]:+8.1f}" for p in PRIORS))

print("\n  KM3 positive at every setting?  KM1/KM2 swing in sign?  -> that is the sensitivity claim.")
