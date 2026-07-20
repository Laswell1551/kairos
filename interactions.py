"""Full factorial interaction statistics (all 3 pairwise + 3-way) with bootstrap CIs
and Wilcoxon p, plus per-cell latency. Complements factorial_analysis.py (main effects)."""
import glob, json, itertools
import numpy as np
from collections import defaultdict
from scipy import stats

CELLS = {"a2c": (0, 0, 0), "km1_only": (1, 0, 0), "km2_only": (0, 1, 0), "mf_marl": (0, 0, 1),
         "wo_km3": (1, 1, 0), "wo_km2": (1, 0, 1), "wo_km1": (0, 1, 1), "kairos": (1, 1, 1)}
C2 = {v: k for k, v in CELLS.items()}
R, LAT = defaultdict(dict), defaultdict(dict)
for f in glob.glob("full_*_s*.json"):
    d = json.load(open(f))
    if d["algo"] in CELLS:
        s = int(f.split("_s")[-1].split(".")[0]); h = d["hist"][-4:]
        R[d["algo"]][s] = np.mean([e["reward"] for e in h])
        LAT[d["algo"]][s] = np.mean([e["latency"] for e in h])
seeds = sorted(set.intersection(*[set(R[a]) for a in CELLS]))
V = {c: np.array([R[a][s] for s in seeds]) for c, a in [(v, k) for k, v in CELLS.items()]}
NM = ["KM1", "KM2", "KM3"]


def boot_ci(x, n=10000):
    r = np.random.default_rng(0)
    return np.percentile([np.mean(r.choice(x, len(x))) for _ in range(n)], [2.5, 97.5])


def report(name, per):
    lo, hi = boot_ci(per)
    try:
        p = stats.wilcoxon(per).pvalue
    except ValueError:
        p = 1.0
    sig = "SIGNIF" if p < 0.05 else "n.s."
    print(f"  {name:14s} {per.mean():+6.1f}  CI[{lo:+6.1f},{hi:+6.1f}]  Wilcoxon p={p:.3f}  {sig}")


def code(i, j, k, vi, vj, vk):
    c = [0, 0, 0]; c[i], c[j], c[k] = vi, vj, vk; return tuple(c)


print(f"n seeds = {len(seeds)}\n=== pairwise interactions (difference of conditional effects) ===")
for i, j in itertools.combinations(range(3), 2):
    k = ({0, 1, 2} - {i, j}).pop()
    per = np.array([
        np.mean([V[code(i, j, k, 1, 1, vk)][s] - V[code(i, j, k, 0, 1, vk)][s] for vk in (0, 1)]) -
        np.mean([V[code(i, j, k, 1, 0, vk)][s] - V[code(i, j, k, 0, 0, vk)][s] for vk in (0, 1)])
        for s in range(len(seeds))])
    report(f"{NM[i]}x{NM[j]}", per)

per3 = np.array([
    (V[(1, 1, 1)][s] - V[(0, 1, 1)][s] - (V[(1, 0, 1)][s] - V[(0, 0, 1)][s])) -
    (V[(1, 1, 0)][s] - V[(0, 1, 0)][s] - (V[(1, 0, 0)][s] - V[(0, 0, 0)][s]))
    for s in range(len(seeds))])
print("=== three-way interaction ===")
report("KM1xKM2xKM3", per3)

print("\n=== per-cell latency (median over seeds; lower is better) ===")
for c in sorted(CELLS, key=lambda c: np.median([LAT[c][s] for s in seeds])):
    print(f"  {c:10s} ({''.join(map(str,CELLS[c]))})  latency={np.median([LAT[c][s] for s in seeds]):6.1f}")
