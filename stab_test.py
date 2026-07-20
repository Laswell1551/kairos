import os, sys, multiprocessing as mp
import numpy as np
ALGOS = ["kairos", "mf_marl", "a2c", "ga_marl", "wo_km1", "wo_km2", "wo_km3"]
SEEDS = [0, 1, 2, 3, 4]
UPDATES = 600
BASE = dict(M=12, N=120, K=16, P=4, T=80, r=8, hot=0.3, alpha=0.1, eta=0.02, sw_cost=0.05,
            sd=1, warmstart=1, bc_steps=200, clip=1.0)


def worker(job):
    algo, seed = job
    import torch; torch.set_num_threads(2)
    sys.stdout = open(os.devnull, "w")
    from kairos_train import train, PRESETS
    cfg = dict(BASE, **PRESETS[algo])
    pol, h = train(cfg, UPDATES, seed)
    return (algo, float(np.mean([e["reward"] for e in h[-4:]])))


if __name__ == "__main__":
    jobs = [(a, s) for a in ALGOS for s in SEEDS]
    res = {}
    with mp.Pool(6) as pool:
        for algo, r in pool.imap_unordered(worker, jobs):
            res.setdefault(algo, []).append(r)
            print(".", end="", flush=True)
    print()
    for a in ALGOS:
        v = res[a]
        print("%-9s util = %6.1f +- %5.1f  (n=%d)" % (a, np.mean(v), np.std(v), len(v)), flush=True)
