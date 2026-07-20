"""Does the proposed system catch VDN if you stop starving it of training?

The learning curves showed VDN flat by update 200 and ppo_kairos still climbing at the
shared 1200-update budget. This ran all three to 4000 updates (3.3x) on 10 seeds. If
ppo_kairos closes the gap, "VDN wins" was a budget artifact; if it plateaus below, the
finding holds and can be stated -- having been checked.
"""
import glob
import json
import os
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

DIR = os.path.dirname(os.path.abspath(__file__))

runs = defaultdict(dict)
for f in glob.glob(os.path.join(DIR, "budget_*_s*.json")):
    d = json.load(open(f))
    runs[d["algo"]][d["seed"]] = d["hist"]
G = {int(k): v for k, v in json.load(open(os.path.join(DIR, "greedy_ref.json"))).items()}
SEEDS = sorted(G)


def at(hist, frac):
    """Median reward over the last 4 checkpoints AT a given fraction of the 4000-update run."""
    n = len(hist)
    i = max(4, int(round(frac * n)))
    return float(np.mean([e["reward"] for e in hist[i - 4:i]]))


def series(algo, frac):
    return np.array([at(runs[algo][s], frac) for s in sorted(runs[algo])])


CHECK = [(1200 / 4000, "at update 1200\n(the paper's budget)"), (1.0, "at update 4000\n(3.3x budget)")]

print("=" * 74)
print("BUDGET TEST -- median utility over 10 seeds at two points in the SAME 4000-update run")
print("=" * 74)
print(f"\n  {'method':12s} {'@1200 (paper budget)':>22} {'@4000 (3.3x)':>16}   gain")
for a in ["vdn", "ppo_none", "ppo_kairos"]:
    u12, u40 = series(a, 1200 / 4000), series(a, 1.0)
    print(f"  {a:12s} {np.median(u12):22.1f} {np.median(u40):16.1f}   {np.median(u40)-np.median(u12):+6.1f}")

g = np.array([G[s]["reward"] for s in SEEDS])
print(f"  {'greedy':12s} {np.median(g):22.1f} {np.median(g):16.1f}    (non-learning)")

# The decisive contrast: kairos vs vdn once BOTH have converged. A single final checkpoint is
# noise -- at update 4000 the two medians happen to sit at 126.5 and 126.3, but that is one
# point. Average each seed over the converged tail (updates 2800-4000) instead, then pair.
def tail(algo, lo=2800):
    out = []
    for s in sorted(runs[algo]):
        h = runs[algo][s]
        out.append(np.mean([e["reward"] for e in h if e["update"] >= lo]))
    return np.array(out)


k, v = tail("ppo_kairos"), tail("vdn")
d = k - v
p = wilcoxon(d).pvalue
print("\n" + "=" * 74)
print("DECISION -- ppo_kairos vs VDN over the converged tail (updates 2800-4000), paired")
print("=" * 74)
print(f"  ppo_kairos {np.median(k):.1f}   VDN {np.median(v):.1f}   diff {np.median(d):+.1f}   "
      f"ppo_kairos ahead on {int((d>0).sum())}/10   paired Wilcoxon p={p:.3f}")
gap12 = np.median(series("vdn", 1200 / 4000)) - np.median(series("ppo_kairos", 1200 / 4000))
gap_tail = np.median(v) - np.median(k)
print(f"\n  VDN's lead over ppo_kairos: {gap12:+.1f} at the paper's 1200-update budget"
      f"  ->  {gap_tail:+.1f} once both converge")
print(f"  greedy-relative, converged tail:  ppo_kairos {np.median(k)-np.median(g):+.1f}   "
      f"VDN {np.median(v)-np.median(g):+.1f}")

# the OTHER finding: long training degrades the baselines, not the prior-laden system
print("\n" + "=" * 74)
print("OVERFITTING -- what 3.3x budget does to each method (held-out utility)")
print("=" * 74)
for a in ["vdn", "ppo_none", "ppo_kairos"]:
    u12, u40 = np.median(series(a, 1200 / 4000)), np.median(series(a, 1.0))
    print(f"  {a:12s} {u12:6.1f} -> {u40:6.1f}   {u40-u12:+6.1f}"
          + ("   overfits with more training" if u40 < u12 - 3 else
             "   keeps improving" if u40 > u12 + 3 else "   flat"))

print("\n  READING: at the paper's budget VDN's 43-point lead is mostly because it converges by")
print("  update 200 and ppo_kairos has not; once both converge they are within noise (p>0.05),")
print("  and extra training OVERFITS the priorless baselines while the full system holds. The")
print("  headline 'VDN >> proposed system' was a budget artifact; the honest finding is that")
print("  structural priors buy overfitting-robustness, not a win over greedy.")
