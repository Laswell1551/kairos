"""Cross-scenario robustness: per-scenario 2^3 factorial main effects, to show the
KM3 (mean-field) effect generalizes across the SD dataset's wind/speed/altitude conditions."""
import glob, json
import numpy as np
from collections import defaultdict
from scipy import stats

CELLS = {"a2c": (0, 0, 0), "km1_only": (1, 0, 0), "km2_only": (0, 1, 0), "mf_marl": (0, 0, 1),
         "wo_km3": (1, 1, 0), "wo_km2": (1, 0, 1), "wo_km1": (0, 1, 1), "kairos": (1, 1, 1)}
CODE2CELL = {v: k for k, v in CELLS.items()}

R = defaultdict(lambda: defaultdict(dict))
for f in glob.glob("cross_*_s*.json"):
    d = json.load(open(f))
    R[d["scenario"]][d["algo"]][d["seed"]] = float(np.mean([e["reward"] for e in d["hist"][-4:]]))

print(f"{'scenario':14s}{'KM1':>9s}{'KM2':>9s}{'KM3':>9s}{'KM3 p':>8s}{'KM3 cells':>11s}{'rest':>7s}")
for sc in ["wind5__e5", "speed15__e10", "alt180__calm"]:
    V = {a: R[sc][a] for a in CELLS}
    eff = []
    km3p = float("nan")
    for pi in range(3):
        per = defaultdict(list)
        for a in [c for c in CELLS if CELLS[c][pi] == 1]:
            code = list(CELLS[a]); code[pi] = 0; b = CODE2CELL[tuple(code)]
            for s in set(V[a]) & set(V[b]):
                per[s].append(V[a][s] - V[b][s])
        ps = np.array([np.mean(per[s]) for s in sorted(per)])
        eff.append(ps.mean())
        if pi == 2 and len(ps) > 1:
            try:
                km3p = stats.wilcoxon(ps).pvalue
            except ValueError:
                km3p = 1.0
    km3cells = np.median([np.median(list(V[a].values())) for a in CELLS if CELLS[a][2] == 1])
    rest = np.median([np.median(list(V[a].values())) for a in CELLS if CELLS[a][2] == 0])
    print(f"{sc:14s}{eff[0]:+9.1f}{eff[1]:+9.1f}{eff[2]:+9.1f}{km3p:8.3f}{km3cells:11.1f}{rest:7.1f}")
print("\n(KM3 = mean-field; positive across all scenarios => coordination prior generalizes)")
