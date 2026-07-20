"""Per-metric bar charts (throughput, latency, fairness, switching) for the 8 factorial
cells, coloured by whether mean-field coordination (KM3) is on, with the greedy reference.
Visualizes Table 6 so the multi-metric coordination story is seen, not read off numbers."""
import glob, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.axisbelow": True})

CELLS = {"a2c": (0, 0, 0), "km1_only": (1, 0, 0), "km2_only": (0, 1, 0), "mf_marl": (0, 0, 1),
         "wo_km3": (1, 1, 0), "wo_km2": (1, 0, 1), "wo_km1": (0, 1, 1), "kairos": (1, 1, 1)}
M = defaultdict(lambda: defaultdict(list))
for f in glob.glob("full_*_s*.json"):
    d = json.load(open(f))
    if d["algo"] in CELLS:
        h = d["hist"][-4:]
        for k in ["throughput", "latency", "fairness", "switch"]:
            M[d["algo"]][k].append(np.mean([e[k] for e in h]))

order = ["kairos", "wo_km2", "wo_km1", "mf_marl", "km2_only", "wo_km3", "km1_only", "a2c"]
labels = ["/".join(map(str, CELLS[a])) for a in order]
colors = ["#c1121f" if CELLS[a][2] else "#3b78b0" for a in order]
greedy = {"throughput": 132.6, "latency": 42.6, "fairness": 0.716, "switch": 10.2}
metrics = [("throughput", "Throughput"), ("latency", "Latency (lower=better)"),
           ("fairness", "Jain fairness"), ("switch", "Switching (%)")]

fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.25))
for ax, (k, title) in zip(axes, metrics):
    vals = [np.median(M[a][k]) for a in order]
    ax.bar(range(len(order)), vals, color=colors, width=0.78)
    ax.axhline(greedy[k], color="k", ls=":", lw=0.9)
    ax.set_title(title, fontsize=8)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(labels, rotation=90, fontsize=5.8)
axes[0].text(7.3, greedy["throughput"] + 3, "greedy", fontsize=5.5, ha="right")
fig.tight_layout()
fig.savefig("figs/fig_metrics.pdf"); fig.savefig("figs/fig_metrics.png", dpi=160)
print("saved figs/fig_metrics.pdf  (red = with KM3, blue = without; dotted = greedy)")
