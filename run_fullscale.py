"""Full-scale 2^3 factorial campaign — serial (single-process) version.

Trains all methods x seeds at a scale (M=12, N=120) that genuinely exercises
KM1 (high-dimensional channel) and KM3 (large user population), on the real-data
env (Urban Drone Traffic Dataset) with behaviour-cloning warm-start, to a
converged budget. Everything runs on CPU (env._rates is fully vectorized).

This is the single-process equivalent of run_fullscale_parallel.py — same config,
just without the multiprocessing pool. Prefer the parallel version on a multi-core
box; use this one for debugging or single-core environments. Writes full_<algo>_s<seed>.json.

  python run_fullscale.py
then: python fill_tables.py full   ->  paste rows into tbl:main
"""
import json, os
from kairos_train import train, PRESETS

# 2^3 factorial of the three structural priors (KM1 low-rank, KM2 gate, KM3 mean-field)
# + GA-MARL for context. Cells: 000=a2c,100=km1_only,010=km2_only,001=mf_marl,
# 110=wo_km3,101=wo_km2,011=wo_km1,111=kairos.
ALGOS = ["a2c", "km1_only", "km2_only", "mf_marl",
         "wo_km3", "wo_km2", "wo_km1", "kairos", "ga_marl"]
SEEDS = list(range(10))
UPDATES = 1200
# Real-data env (Urban Drone Traffic Dataset) + behaviour-cloning warm-start.
BASE = dict(M=12, N=120, K=16, P=4, T=80, r=8, hot=0.3, alpha=0.1, eta=0.02, sw_cost=0.05,
            sd=1, warmstart=1, bc_steps=200)
DIR = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    print(f"Full-scale campaign (serial): {len(ALGOS)} methods x {len(SEEDS)} seeds, "
          f"{UPDATES} updates, M={BASE['M']} N={BASE['N']} K={BASE['K']}", flush=True)
    for algo in ALGOS:
        for seed in SEEDS:
            cfg = dict(BASE, **PRESETS[algo])
            pol, hist = train(cfg, UPDATES, seed)
            json.dump({"algo": algo, "seed": seed, "hist": hist},
                      open(os.path.join(DIR, f"full_{algo}_s{seed}.json"), "w"))
            print(f"{algo} s{seed}: reward={hist[-1]['reward']:.2f} "
                  f"switch%={hist[-1]['switch']:.2f}", flush=True)
    print("ALL DONE", flush=True)
