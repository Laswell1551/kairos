"""Hyperparameter sensitivity sweep: re-run the 2^3 factorial at non-default values of
the low-rank rank r, reconstruction weight alpha, and sparsity weight eta (one at a time),
to show the main effects (esp. KM1/KM2 inertness) are not a tuning artifact.
Default (r=8, alpha=0.1, eta=0.02) is the main factorial; here we add the off-default points.
Writes sweep_<param><value>_<algo>_s<seed>.json."""
import os, json, multiprocessing as mp
import numpy as np

ALGOS = ["a2c", "km1_only", "km2_only", "mf_marl", "wo_km3", "wo_km2", "wo_km1", "kairos"]
SETTINGS = [("r", 4), ("r", 16), ("alpha", 0.05), ("alpha", 0.2), ("eta", 0.01), ("eta", 0.05)]
SEEDS = [0, 1, 2]
UPDATES = 1200
BASE = dict(M=12, N=120, K=16, P=4, T=80, r=8, hot=0.3, alpha=0.1, eta=0.02, sw_cost=0.05,
            sd=1, warmstart=1, bc_steps=200)
WORKERS = 6
DIR = os.path.dirname(os.path.abspath(__file__))


def worker(job):
    param, val, algo, seed = job
    import torch; torch.set_num_threads(2)
    import sys; sys.stdout = open(os.devnull, "w")
    from kairos_train import train, PRESETS
    cfg = dict(BASE, **PRESETS[algo]); cfg[param] = val
    pol, h = train(cfg, UPDATES, seed)
    tag = f"{param}{val}"
    json.dump(dict(algo=algo, param=param, val=val, seed=seed, hist=h),
              open(os.path.join(DIR, f"sweep_{tag}_{algo}_s{seed}.json"), "w"))
    return (param, val, algo, seed, float(np.mean([e["reward"] for e in h[-4:]])))


if __name__ == "__main__":
    jobs = [(p, v, a, s) for (p, v) in SETTINGS for a in ALGOS for s in SEEDS]
    print(f"Sensitivity sweep: {len(SETTINGS)} settings x {len(ALGOS)} cells x {len(SEEDS)} seeds "
          f"= {len(jobs)} runs", flush=True)
    done = 0
    with mp.Pool(WORKERS) as pool:
        for p, v, a, s, r in pool.imap_unordered(worker, jobs):
            done += 1
            print(f"[{done}/{len(jobs)}] {p}={v} {a} s{s}: reward={r:.1f}", flush=True)
