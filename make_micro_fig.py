"""Real figure from results_heuristic.csv (actual measurements, not synthetic)."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import figstyle as S
S.apply_style()

df = pd.read_csv("results_heuristic.csv")
df["scale"] = "M=" + df.M.astype(str) + "\nN=" + df.N.astype(str)
df["switch_pct"] = df.switch_rate * 100
pols = ["Greedy", "Greedy+lazy (KM2)"]
scales = sorted(df.scale.unique(), key=lambda x: int(x.split("N=")[1]))
g = df[df.policy.isin(pols)].groupby(["scale", "policy"]).agg(["mean", "std"])

fig, axes = plt.subplots(1, 2, figsize=(S.COL2, 2.5))
x = np.arange(len(scales)); w = 0.38
for ax, metric, ylab in [(axes[0], "switch_pct", "Switching rate (%)"),
                         (axes[1], "throughput", "Throughput")]:
    for j, pol in enumerate(pols):
        m = [g.loc[(sc, pol), (metric, "mean")] for sc in scales]
        sd = [g.loc[(sc, pol), (metric, "std")] for sc in scales]
        c = S.PALETTE["indigo"] if j == 0 else S.OURS
        ax.bar(x + (j - 0.5) * w, m, w, yerr=sd, capsize=2, color=c,
               label=pol, edgecolor="white", error_kw={"lw": 0.7})
    ax.set_xticks(x); ax.set_xticklabels(scales, fontsize=7)
    ax.set_ylabel(ylab); S.trim(ax)
axes[0].legend(loc="upper left"); S.panel(axes[0], "(a)"); S.panel(axes[1], "(b)")
S.save(fig, "fig_micro")
print("saved figs/fig_micro.pdf (real data)")
