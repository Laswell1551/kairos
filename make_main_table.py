import glob, json, numpy as np
from collections import defaultdict
runs = defaultdict(list)
for f in glob.glob("full_*_s*.json"):
    d = json.load(open(f)); runs[d["algo"]].append(d["hist"])
order = ["kairos", "a2c", "ippo", "ga_marl", "lyap_marl", "vdn", "mf_marl", "wo_km1", "wo_km2", "wo_km3"]
lab = {"kairos": r"\textbf{KAIROS (ours)}", "a2c": "MAPPO", "ippo": "IPPO", "ga_marl": "GA-MARL",
       "lyap_marl": "Lyapunov-MARL", "vdn": "VDN", "mf_marl": "Mean-Field MARL",
       "wo_km1": r"\ \ w/o KM1", "wo_km2": r"\ \ w/o KM2", "wo_km3": r"\ \ w/o KM3"}


def ms(a, k):
    v = [np.mean([e[k] for e in h[-4:]]) for h in runs[a]]
    return np.mean(v), np.std(v)


methods = ["kairos", "a2c", "ippo", "ga_marl", "lyap_marl", "vdn", "mf_marl"]
best = {"reward": max(methods, key=lambda a: ms(a, "reward")[0]),
        "throughput": max(methods, key=lambda a: ms(a, "throughput")[0]),
        "energy": min(methods, key=lambda a: ms(a, "energy")[0]),
        "fairness": max(methods, key=lambda a: ms(a, "fairness")[0]),
        "switch": min(methods, key=lambda a: ms(a, "switch")[0])}


def cell(a, k, fmt):
    m, s = ms(a, k)
    v = (fmt % m) + (r"\,$\pm$" + ("%.1f" % s) if k == "reward" else "")
    return r"\textbf{" + v + "}" if a == best[k] else v


print(r"% util | thrpt | energy | fair | switch (REAL converged M=12 N=120 2000upd 3seeds)")
for a in order:
    row = " & ".join([lab[a], cell(a, "reward", "%.1f"), cell(a, "throughput", "%.2f"),
                      cell(a, "energy", "%.1f"), cell(a, "fairness", "%.3f"), cell(a, "switch", "%.2f")])
    print(row + r" \\")
