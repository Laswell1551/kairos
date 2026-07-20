"""Behaviour-cloning-only reference: the shared warm-start, with ZERO RL updates.

Every learned method here is warm-started by cloning the greedy scheduler, so a fair
reader will ask how much of the reported utility is the warm-start rather than the
learning. This run answers that directly: same policy, same bc_steps, same evaluation
protocol -- but no policy-gradient updates at all. It becomes a row in the main table,
between the greedy reference and the learned methods.

  SD_ROOT=/path/to/urban-drone-traffic-dataset python run_bc_only.py
"""
import os, json, time
import multiprocessing as mp
import numpy as np

SEEDS = list(range(10))
BASE = dict(M=12, N=120, K=16, P=4, T=80, r=8, alpha=0.1, eta=0.02, sw_cost=0.05,
            sd=1, warmstart=1, bc_steps=200)
WORKERS = 2                      # small pool: the main campaign owns the rest of the cores
DIR = os.path.dirname(os.path.abspath(__file__))


def worker(seed):
    import sys, torch
    torch.set_num_threads(1)
    sys.stdout = open(os.devnull, "w")
    from kairos_train import (Policy, Critic, bc_pretrain, evaluate, feats, PRESETS,
                              seed_all, make_env_pool, train_env_seeds)
    seed_all(seed)                               # same seeding as every trained method
    cfg = dict(BASE, **PRESETS["a2c"])           # all priors off: the plain shared trunk
    # The warm-start must see exactly what every trained method's warm-start sees: the
    # 32-scenario training pool. Cloning greedy on the single env make_env(cfg, seed)
    # memorises one layout (91.5 there, greedy 92.5) and collapses on held-out scenarios,
    # so a single-env BC row would understate the warm-start and inflate what "the learning"
    # appears to add on top of it.
    pool = make_env_pool(cfg, train_env_seeds(seed))
    env0 = pool[0]
    F_in = feats(env0, env0.reset()).shape[1]
    pol = Policy(env0.M, env0.K, env0.P, F_in, env0.M * env0.K, r=cfg["r"], cfg=cfg)
    bc_pretrain(pol, pool, cfg, cfg["bc_steps"])  # warm-start ONLY -- no RL
    ev = evaluate(pol, cfg, seed)                 # identical held-out evaluation protocol
    return seed, ev


if __name__ == "__main__":
    t0 = time.time()
    hist_all = []
    with mp.Pool(WORKERS) as pool:
        for seed, ev in pool.imap_unordered(worker, SEEDS):
            # one "checkpoint" at update 0, repeated 4x so the last-4 aggregation used by
            # gen_tables.py/fill_tables.py works unchanged on this row
            json.dump({"algo": "bc_only", "seed": seed,
                       "hist": [{"update": 0, **ev} for _ in range(4)]},
                      open(os.path.join(DIR, f"final_bc_only_s{seed}.json"), "w"))
            hist_all.append(ev["reward"])
            print(f"  seed {seed}: BC-only reward = {ev['reward']:8.1f}", flush=True)
    print(f"\nBC-only median over {len(hist_all)} seeds = {np.median(hist_all):.1f} "
          f"(std {np.std(hist_all):.1f})   [{(time.time()-t0)/60:.1f} min]", flush=True)
