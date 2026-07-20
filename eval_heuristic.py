"""REAL large-scale evaluation on the UAV scheduling simulator (NumPy, no torch).

Compares real scheduling policies across many seeds and network scales and reports
ACTUAL measured metrics (throughput, latency, energy, Jain fairness, switching rate).
This demonstrates the KM2 (lazy/change-gated update) and KM3 (hotspot focus)
mechanisms with genuine numbers; it does NOT fabricate DRL-baseline results — the
learned KAIROS-vs-SOTA-DRL comparison requires training (train.py, needs torch+GPU).

Run: python eval_heuristic.py
"""
import csv
import numpy as np
from collections import defaultdict
from env import UAVSchedulingEnv


# ---- real policies (all runnable now) --------------------------------------
def pol_random(env, st):
    return (env.rng.integers(0, env.M, env.N),
            env.rng.integers(0, env.K, env.N),
            env.rng.integers(0, env.P, env.N))

def pol_greedy(env, st):                     # full re-decision every slot
    return env.greedy_decision()

def pol_lazy(env, st, thr=0.15):             # KM2 heuristic: change only where demand shifted
    a, s, p = env.greedy_decision()
    dem = env._demand(env.t)
    if st.get("prev") is None:
        st["prev"], st["dem"] = (a, s, p), dem
        return a, s, p
    pa, ps, pp = st["prev"]
    changed = np.abs(dem - st["dem"]) > thr * st["dem"]
    a, s, p = np.where(changed, a, pa), np.where(changed, s, ps), np.where(changed, p, pp)
    st["prev"], st["dem"] = (a, s, p), dem
    return a, s, p

def pol_hotspot(env, st, q=0.5):             # KM3 heuristic: minimal power to cold users
    a, s, p = env.greedy_decision()
    dem = env._demand(env.t)
    p = np.where(dem < np.quantile(dem, q), 0, p)
    return a, s, p

def pol_lazy_hotspot(env, st, thr=0.15, q=0.5):
    a, s, p = pol_lazy(env, st, thr)
    dem = env._demand(env.t)
    p = np.where(dem < np.quantile(dem, q), 0, p)
    return a, s, p

POLICIES = {"Random": pol_random, "Greedy": pol_greedy,
            "Greedy+lazy (KM2)": pol_lazy, "Greedy+hotspot (KM3)": pol_hotspot,
            "Greedy+lazy+hotspot": pol_lazy_hotspot}


def episode(policy, cfg, seed):
    env = UAVSchedulingEnv(M=cfg[0], N=cfg[1], K=cfg[2], P=4, T=240, seed=seed)
    env.reset()
    st, agg, n = {}, defaultdict(float), 0
    done = False
    while not done:
        a, s, p = policy(env, st)
        _, r, done, info = env.step(a, s, p)
        agg["reward"] += r
        agg["throughput"] += info["throughput"]
        agg["latency"] += info["latency"]
        agg["energy"] += info["energy"]
        agg["fairness"] += info["fairness"]
        agg["switch_rate"] += info["switch"] / (3 * env.N)   # normalized
        n += 1
    return {k: agg[k] / n for k in agg}


if __name__ == "__main__":
    SCALES = [(4, 40, 8), (6, 80, 12), (8, 120, 12), (10, 160, 16)]
    SEEDS = list(range(10))
    rows = []
    print(f"Running {len(POLICIES)}x{len(SCALES)}x{len(SEEDS)} = "
          f"{len(POLICIES)*len(SCALES)*len(SEEDS)} real episodes (240 slots each)...\n")
    summary = defaultdict(dict)
    for cfg in SCALES:
        for name, pol in POLICIES.items():
            res = [episode(pol, cfg, s) for s in SEEDS]
            for s, r in zip(SEEDS, res):
                rows.append({"M": cfg[0], "N": cfg[1], "K": cfg[2], "policy": name,
                             "seed": s, **{k: round(v, 4) for k, v in r.items()}})
            mean = {k: np.mean([r[k] for r in res]) for k in res[0]}
            std = {k: np.std([r[k] for r in res]) for k in res[0]}
            summary[cfg][name] = (mean, std)

    with open("results_heuristic.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    for cfg in SCALES:
        print(f"=== scale M={cfg[0]}, N={cfg[1]}, K={cfg[2]}  (mean over {len(SEEDS)} seeds) ===")
        print(f"  {'policy':22s} {'reward':>9s} {'thrpt':>8s} {'latency':>8s} "
              f"{'energy':>7s} {'fair':>6s} {'switch%':>8s}")
        for name in POLICIES:
            m, sd = summary[cfg][name]
            print(f"  {name:22s} {m['reward']:9.1f} {m['throughput']:8.2f} "
                  f"{m['latency']:8.2f} {m['energy']:7.2f} {m['fairness']:6.3f} "
                  f"{100*m['switch_rate']:7.2f}")
        print()
    print(f"Wrote {len(rows)} rows -> results_heuristic.csv  (real measurements)")
