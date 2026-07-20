"""Train on Urban Drone Traffic and test mobility transfer on GrapeSLAM.

The experiment is deliberately narrow: KAIROS, its prior-free PPO control, and
VDN are trained under the unchanged 1,200-update Urban Drone Traffic protocol.
Only the held-out UAV trajectories are swapped for disjoint, publicly released
GrapeSLAM flights.  Ground-user demand remains the public Urban Drone Traffic
field, so the result isolates external UAV-mobility transfer rather than claiming
an unmeasured end-to-end radio deployment.
"""
import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(DIR, "grapeslam_transfer_results")
UPDATES = 1200
SEEDS = range(10)
ALGOS = ("ppo_none", "ppo_kairos", "vdn")
BASE = dict(M=12, N=120, K=16, P=4, T=80, r=8, alpha=0.1, eta=0.02,
            sw_cost=0.05, sd=1, warmstart=1, bc_steps=200,
            eval_mobility="grapeslam")


def _greedy(cfg, seed):
    from greedy_ref import greedy_episode
    from kairos_train import eval_env_seeds
    vals = [greedy_episode(cfg, es) for es in eval_env_seeds(seed)]
    return {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}


def worker(job):
    algo, seed = job
    import sys
    import torch
    torch.set_num_threads(2)
    sys.stdout = open(os.devnull, "w")
    from baselines_real import PRESETS_REAL, train_real
    cfg = dict(BASE, **PRESETS_REAL[algo])
    t0 = time.time()
    _, hist = train_real(algo, cfg, UPDATES, seed)
    greedy = _greedy(cfg, seed)
    out = {"study": "urban_to_grapeslam_mobility_transfer", "algo": algo,
           "seed": seed, "updates": UPDATES, "config": BASE,
           "hist": hist, "greedy": greedy, "elapsed_s": time.time() - t0}
    path = os.path.join(OUT, f"transfer__{algo}__s{seed}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    score = float(np.mean([x["reward"] for x in hist[-4:]]))
    return algo, seed, score, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    jobs = [(a, s) for a in ALGOS for s in SEEDS
            if not os.path.exists(os.path.join(OUT, f"transfer__{a}__s{s}.json"))]
    print(f"GrapeSLAM mobility transfer: {len(jobs)}/{len(ALGOS) * len(SEEDS)} jobs pending", flush=True)
    if not jobs:
        return
    started = time.time()
    with mp.Pool(args.workers) as pool:
        for i, (a, s, r, elapsed) in enumerate(pool.imap_unordered(worker, jobs), 1):
            eta = (time.time() - started) / i * (len(jobs) - i) / 60
            print(f"[{i:02d}/{len(jobs)}] {a:10s} s{s}: reward={r:7.2f}; {elapsed / 60:.1f}m; ETA={eta:.1f}m", flush=True)


if __name__ == "__main__":
    main()
