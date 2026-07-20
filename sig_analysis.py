"""Significance analysis of the real-data campaign: per-method 5-seed distributions,
bootstrap CIs, and paired tests, to separate real orderings from noise."""
import glob, json
import numpy as np
from collections import defaultdict
from scipy import stats

runs = defaultdict(dict)
for f in glob.glob("full_*_s*.json"):
    d = json.load(open(f)); s = int(f.split("_s")[-1].split(".")[0])
    runs[d["algo"]][s] = float(np.mean([e["reward"] for e in d["hist"][-4:]]))
order = ["wo_km1", "wo_km3", "wo_km2", "mf_marl", "ga_marl", "kairos",
         "lyap_marl", "a2c", "ippo", "vdn"]
seeds = sorted(set().union(*[set(v) for v in runs.values()]))
V = {a: np.array([runs[a][s] for s in seeds]) for a in order}


def boot_ci(x, n=10000):
    bs = [np.mean(np.random.default_rng(i).choice(x, len(x))) for i in range(n)]
    return np.percentile(bs, [2.5, 97.5])


print(f"n seeds = {len(seeds)}\n")
print(f"{'method':10s}{'mean':>7s}{'median':>8s}{'std':>7s}{'95% CI (bootstrap mean)':>26s}")
for a in order:
    lo, hi = boot_ci(V[a])
    print(f"{a:10s}{V[a].mean():7.1f}{np.median(V[a]):8.1f}{V[a].std():7.1f}     [{lo:6.1f}, {hi:6.1f}]")

print("\n=== paired comparisons (same seeds) — is the left method > right? ===")
pairs = [("kairos","mf_marl"), ("kairos","wo_km1"), ("kairos","wo_km3"),
         ("wo_km1","mf_marl"), ("mf_marl","ga_marl"), ("wo_km1","ga_marl"),
         ("mf_marl","a2c"), ("kairos","a2c")]
for a, b in pairs:
    d = V[a] - V[b]
    tp = stats.ttest_rel(V[a], V[b]).pvalue
    try:
        wp = stats.wilcoxon(V[a], V[b]).pvalue
    except Exception:
        wp = float("nan")
    sig = "SIGNIF" if min(tp, wp) < 0.05 else "n.s."
    print(f"  {a:8s} - {b:8s}: mean diff {d.mean():+6.1f}  paired-t p={tp:.3f}  Wilcoxon p={wp:.3f}  -> {sig}")

print("\nNote: with %d seeds the minimum achievable Wilcoxon p is %.3f; "
      "establishing the 124-129 ordering needs more seeds." % (len(seeds), 2.0 / 2 ** len(seeds)))
