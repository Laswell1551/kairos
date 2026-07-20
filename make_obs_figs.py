"""The three observation figures -- regenerated on the REAL benchmark.

Every one of these used to be computed on a bare UAVSchedulingEnv(): no trajectories, no
user layout from the dataset -- the SYNTHETIC environment. The manuscript says the
observations come from "the real UAV trajectories of the Urban Drone Traffic Dataset" and
every caption says "Measured on the benchmark". Neither was true of the figures in the PDF,
and the synthetic numbers do not even support the claims:

                              synthetic (old figure)   real benchmark (this figure)
  Obs.1 top singular value             51.0%                    95.1%      ">90%" holds
  Obs.2 change per slot                 5.86%                    1.42%      "~99%" holds

So the claims were right and the figures were wrong. Fixed by driving the env from the
dataset, exactly as the training runs do.

Obs.1 now also plots the dB-scaled channel -- the thing KM1's encoder actually reads after
the defect-3 fix. Low-rank in linear scale does not imply low-rank in dB, so this had to be
checked rather than assumed; it holds, and more strongly (99.1% in the first component).

  SD_ROOT=/path/to/urban-drone-traffic-dataset python make_obs_figs.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import figstyle
from figstyle import COL1, COL2, panel, save, trim
from kairos_train import make_env

figstyle.apply_style()

# Validated with the dataviz palette checker (all four checks pass): warm/cool pair, and a
# neutral for de-emphasis. The house indigo #2C3E76 fails the chroma floor and lightness band.
WARM, COOL, MUTED = "#c1121f", "#3b78b0", "#6f6f6f"

CFG = dict(M=12, N=120, K=16, P=4, T=80, sd=1, sw_cost=0.05)
env = make_env(CFG, 0)                                  # the real, dataset-driven benchmark


def to_db(chan):
    """Exactly env.observe(): dB, then the fixed affine map. What KM1's encoder reads."""
    return (10.0 * np.log10(np.maximum(chan, 1e-30)) + 90.0) / 15.0


def spectrum(X):
    sv = np.linalg.svd(X - X.mean(0), compute_uv=False)
    en = np.cumsum(sv ** 2) / (sv ** 2).sum()
    return sv / sv[0], en, int(np.argmax(en >= 0.90)) + 1


# ================================================== Observation 1: low-rank channel
H = np.stack([(env._channel(t)[:, :, None] * (1 + 0.1 * env._fade)).reshape(-1)
              for t in range(env.T)])
sv_lin, en_lin, r_lin = spectrum(H)
sv_db, en_db, r_db = spectrum(to_db(H))

fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL2 * 0.78, 2.5))
x = range(1, 21)
for sv, en, lab, c, mk, ls in [(sv_lin, en_lin, "linear gain", COOL, "o", "--"),
                               (sv_db, en_db, "dB (what KM1 encodes)", WARM, "s", "-")]:
    a1.semilogy(x, sv[:20], ls, marker=mk, ms=3.2, lw=1.3, color=c, label=lab, mfc="none")
    a2.plot(x, en[:20], ls, marker=mk, ms=3.2, lw=1.3, color=c, label=lab, mfc="none")
a1.set_xlabel("Singular-value index"); a1.set_ylabel("Normalized value")
a2.axhline(0.9, color=MUTED, lw=0.7)
a2.set_xlabel("Rank"); a2.set_ylabel("Cumulative energy"); a2.set_ylim(0, 1.03)
# direct labels, not a number on every point
a2.annotate(f"{100*en_db[0]:.1f}% in the first component",
            xy=(1, en_db[0]), xytext=(3.4, 0.62), fontsize=7, color=WARM,
            arrowprops=dict(arrowstyle="-", lw=0.6, color=WARM))
a2.annotate(f"{100*en_lin[0]:.1f}%", xy=(1, en_lin[0]), xytext=(3.4, 0.42),
            fontsize=7, color=COOL, arrowprops=dict(arrowstyle="-", lw=0.6, color=COOL))
for a in (a1, a2):
    trim(a); a.legend(loc="lower right" if a is a1 else "center right")
panel(a1, "(a)"); panel(a2, "(b)")
save(fig, "fig_obs1_lowrank")

# ================================ Observation 2: temporal sparsity of optimal decisions
env.reset()
prev, chmat, f3, f2 = None, [], [], []
for t in range(env.T):
    a, s, p = env.greedy_decision()
    if prev is not None:
        pa, ps, pp = prev
        chmat.append((np.stack([a != pa, p != pp]).any(0)).astype(int))   # the AGENT's action
        f3.append(np.stack([a != pa, s != ps, p != pp]).mean())           # incl. MAC-assigned RB
        f2.append(np.stack([a != pa, p != pp]).mean())                    # (assoc, power)
    prev = (a, s, p)
    env.t += 1
chmat = np.array(chmat).T                                                 # (N, T-1)

runs = []
for u in range(chmat.shape[0]):
    c = 0
    for v in chmat[u]:
        if v == 0:
            c += 1
        elif c:
            runs.append(c); c = 0
    if c:
        runs.append(c)
rl = np.sort(np.array(runs)); ccdf = 1 - np.arange(len(rl)) / len(rl)

fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(COL2, 2.2))
a1.imshow(chmat[:50], aspect="auto", cmap="Greys", interpolation="nearest", vmin=0, vmax=1)
a1.set_xlabel("Slot"); a1.set_ylabel("User"); a1.grid(False)
a2.plot(f3, lw=1.1, color=COOL, ls="--", label="incl. MAC-assigned RB")
a2.plot(f2, lw=1.3, color=WARM, ls="-", label="agent's action (assoc, power)")
a2.set_xlabel("Slot"); a2.set_ylabel("Fraction changed")
a2.set_ylim(0, max(f3) * 1.35 + 1e-3); a2.legend(loc="upper right")
a3.step(rl, ccdf, color=WARM, lw=1.3)
a3.set_xlabel("Unchanged run length"); a3.set_ylabel("CCDF")
for a in (a2, a3):
    trim(a)
panel(a1, "(a)"); panel(a2, "(b)"); panel(a3, "(c)")
save(fig, "fig_obs2_sparsity")

# ============================ Observation 3: periodic, spatially concentrated demand
env3 = make_env(dict(CFG, T=160), 0)
dem = np.stack([env3._demand(t) for t in range(env3.T)])
md = dem.mean(1); m0 = md - md.mean()
acf = np.correlate(m0, m0, "full")[len(m0) - 1:]; acf /= acf[0]
tot = dem.sum(0); srt = np.sort(tot)
cum = np.concatenate([[0], np.cumsum(srt) / srt.sum()])
top20 = srt[-int(0.2 * len(srt)):].sum() / srt.sum()

fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(COL2, 2.2))
a1.plot(md, lw=1.2, color=COOL); a1.set_xlabel("Slot"); a1.set_ylabel("Mean demand")
ins = a1.inset_axes([0.60, 0.62, 0.36, 0.30])
ins.plot(acf[:120], lw=0.8, color=WARM); ins.set_xticks([]); ins.set_yticks([]); ins.grid(False)
ins.text(0.5, 1.02, "ACF", transform=ins.transAxes, ha="center", va="bottom", fontsize=6)
a2.plot(np.linspace(0, 1, len(cum)), cum, lw=1.3, color=WARM)
a2.plot([0, 1], [0, 1], lw=0.7, color=MUTED)
a2.annotate(f"top 20% of users\ncarry {100*top20:.0f}% of the load", xy=(0.8, cum[int(0.8*len(cum))]),
            xytext=(0.06, 0.72), fontsize=7, color=WARM,
            arrowprops=dict(arrowstyle="-", lw=0.6, color=WARM))
a2.set_xlabel("User fraction"); a2.set_ylabel("Cumulative load")
sc = a3.scatter(env3.user_xy[:, 0], env3.user_xy[:, 1], c=tot, s=13, cmap="viridis")
a3.set_xlabel("x (m)"); a3.set_ylabel("y (m)"); a3.grid(False)
fig.colorbar(sc, ax=a3, fraction=0.046)
for a in (a1, a2):
    trim(a)
panel(a1, "(a)"); panel(a2, "(b)"); panel(a3, "(c)")
save(fig, "fig_obs3_demand")

print(f"\n  Obs.1  first singular component: linear {100*en_lin[0]:.1f}%  dB {100*en_db[0]:.1f}%"
      f"   (r* at 90%: {r_lin} / {r_db})")
print(f"  Obs.2  changed per slot: {100*np.mean(f3):.2f}% incl. MAC-assigned RB, "
      f"{100*np.mean(f2):.2f}% for the agent's own action")
print(f"  Obs.3  top 20% of users carry {100*top20:.0f}% of the load")
