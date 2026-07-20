"""Converged campaign, parallelized across CPU cores (16-core box).

For tiny actor-critic nets the bottleneck is the sequential rollout, not large
matmuls, so N parallel CPU workers beat a single GPU running runs sequentially.
Runs all 10 methods x SEEDS at a scale (M=12, N=120) that genuinely exercises
KM1 (high-dim channel) and KM3 (large user population), to a converged budget.

  python run_fullscale_parallel.py
then: python fill_tables.py full   ->  paste rows into tbl:main
"""
import json, os, sys, multiprocessing as mp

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
WORKERS = 6
DIR = os.path.dirname(os.path.abspath(__file__))


def worker(job):
    algo, seed = job
    import torch
    torch.set_num_threads(2)
    sys.stdout = open(os.devnull, "w")          # silence per-update prints (parallel)
    from kairos_train import train, PRESETS
    cfg = dict(BASE, **PRESETS[algo])
    pol, hist = train(cfg, UPDATES, seed)
    json.dump({"algo": algo, "seed": seed, "hist": hist},
              open(os.path.join(DIR, f"full_{algo}_s{seed}.json"), "w"))
    e = hist[-1]
    return f'{algo} s{seed}: reward={e["reward"]:.1f} thrpt={e["throughput"]:.2f} switch={e["switch"]:.2f}'


if __name__ == "__main__":
    jobs = [(a, s) for a in ALGOS for s in SEEDS]
    print(f"Converged campaign: {len(jobs)} runs ({len(ALGOS)} methods x {len(SEEDS)} seeds), "
          f"{UPDATES} updates, M={BASE['M']} N={BASE['N']} K={BASE['K']}, {WORKERS} parallel workers",
          flush=True)
    done = 0
    with mp.Pool(WORKERS) as pool:
        for msg in pool.imap_unordered(worker, jobs):
            done += 1
            print(f"[{done}/{len(jobs)}] {msg}", flush=True)
    print("ALL DONE", flush=True)
