"""Rigorous 2^3 factorial analysis of the three structural priors (KM1 low-rank
channel context, KM2 change gate, KM3 mean-field coordination) on the real-data
UAV scheduling benchmark.

Reports, with proper statistics:
  - per-cell utility (median + bootstrap 95% CI),
  - the MAIN EFFECT of each prior (averaged over the 4 matched on/off cell-pairs),
    with a paired test, Holm-Bonferroni correction, and Cliff's delta effect size,
  - pairwise INTERACTIONS (does one prior's effect depend on another? negative =
    the two priors interfere / are redundant).

This is the controlled experiment that answers "which structural prior actually
helps decentralized UAV scheduling?" — robust to the per-seed training dips
because every comparison is paired on the seed.
"""
import glob, json, itertools
import numpy as np
from collections import defaultdict
from scipy import stats

# binary code (km1, km2, km3) for each factorial cell
CELLS = {"a2c": (0, 0, 0), "km1_only": (1, 0, 0), "km2_only": (0, 1, 0),
         "mf_marl": (0, 0, 1), "wo_km3": (1, 1, 0), "wo_km2": (1, 0, 1),
         "wo_km1": (0, 1, 1), "kairos": (1, 1, 1)}
CODE2CELL = {v: k for k, v in CELLS.items()}
PRIORS = ["KM1 (low-rank)", "KM2 (gate)", "KM3 (mean-field)"]

runs = defaultdict(dict)
for f in glob.glob("full_*_s*.json"):
    d = json.load(open(f))
    if d["algo"] in CELLS:
        s = int(f.split("_s")[-1].split(".")[0])
        runs[d["algo"]][s] = float(np.mean([e["reward"] for e in d["hist"][-4:]]))

have = [a for a in CELLS if runs.get(a)]
missing = [a for a in CELLS if a not in have]
if missing:
    print(f"[partial data] missing cells: {missing}\n")
common = sorted(set.intersection(*[set(runs[a]) for a in have])) if have else []
print(f"cells with data: {len(have)}/8 | common seeds: {len(common)} -> {common}\n")
if len(have) < 8 or len(common) < 2:
    print("Need all 8 cells with >=2 common seeds for the factorial; rerun after the campaign.")
    raise SystemExit
V = {a: np.array([runs[a][s] for s in common]) for a in CELLS}


def boot_ci(x, n=10000):
    r = np.random.default_rng(0)
    return np.percentile([np.mean(r.choice(x, len(x))) for _ in range(n)], [2.5, 97.5])


def cliffs_delta(a, b):
    gt = sum(x > y for x in a for y in b); lt = sum(x < y for x in a for y in b)
    return (gt - lt) / (len(a) * len(b))


print("=== per-cell utility (sorted) ===")
print(f"{'cell':10s}{'code':>5s}{'median':>8s}{'mean':>7s}{'std':>6s}{'95% CI':>20s}")
for a in sorted(CELLS, key=lambda c: -np.median(V[c])):
    lo, hi = boot_ci(V[a]); c = "".join(map(str, CELLS[a]))
    print(f"{a:10s}{c:>5s}{np.median(V[a]):8.1f}{V[a].mean():7.1f}{V[a].std():6.1f}   [{lo:6.1f},{hi:6.1f}]")

print("\n=== MAIN EFFECT of each prior (paired over 4 matched cell-pairs x seeds) ===")
raw = {}
eff_store = {}
for pi, pname in enumerate(PRIORS):
    diffs, on_all, off_all = [], [], []
    for a in [c for c in CELLS if CELLS[c][pi] == 1]:
        code = list(CELLS[a]); code[pi] = 0; b = CODE2CELL[tuple(code)]
        diffs.append(V[a] - V[b]); on_all.append(V[a]); off_all.append(V[b])
    perpair = np.array(diffs)                     # (4 pairs, seeds)
    perseed = perpair.mean(0)                     # averaged over the 4 pairs -> n=seeds
    try:
        w = stats.wilcoxon(perseed).pvalue
    except ValueError:
        w = 1.0
    raw[pname] = w
    eff_store[pname] = (perseed.mean(), boot_ci(perseed),
                        cliffs_delta(np.concatenate(on_all), np.concatenate(off_all)))
# Holm-Bonferroni across the 3 priors
order = sorted(raw, key=lambda k: raw[k]); m = len(order)
adj = {k: min(1.0, raw[k] * (m - i)) for i, k in enumerate(order)}
for pname in PRIORS:
    eff, ci, d = eff_store[pname]
    sig = "SIGNIF" if adj[pname] < 0.05 else "n.s."
    print(f"  {pname:18s}: effect {eff:+6.1f}  CI[{ci[0]:+5.1f},{ci[1]:+5.1f}]  "
          f"Wilcoxon p={raw[pname]:.3f}  Holm={adj[pname]:.3f}  Cliff d={d:+.2f}  -> {sig}")

print("\n=== pairwise INTERACTIONS (negative => priors interfere / redundant) ===")
for (i, ni), (j, nj) in itertools.combinations(enumerate(["KM1", "KM2", "KM3"]), 2):
    def eff_i_given_j(jval):
        ds = []
        for a in CELLS:
            if CELLS[a][i] == 1 and CELLS[a][j] == jval:
                code = list(CELLS[a]); code[i] = 0
                ds.append(V[a] - V[CODE2CELL[tuple(code)]])
        return np.mean(ds, 0)
    inter = eff_i_given_j(1) - eff_i_given_j(0)
    print(f"  {ni} x {nj}: interaction {inter.mean():+6.1f}")

print("\n=== instability vs module count (mean std of utility by #priors) ===")
for k in range(4):
    cells_k = [a for a in CELLS if sum(CELLS[a]) == k]
    print(f"  {k} prior(s): mean utility {np.mean([V[a].mean() for a in cells_k]):6.1f}  "
          f"mean std {np.mean([V[a].std() for a in cells_k]):5.1f}  ({','.join(cells_k)})")
