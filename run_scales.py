"""Multi-scale LEARNED factorial: replicate the 2^3 factorial at a smaller and a larger
network scale (the main study is M=12,N=120), to test whether the KM3 main effect holds
across problem sizes. Writes scale_<algo>_<M>x<N>_s<seed>.json."""
import os, json, multiprocessing as mp
import numpy as np

ALGOS = ["a2c", "km1_only", "km2_only", "mf_marl", "wo_km3", "wo_km2", "wo_km1", "kairos"]
SCALES = [(6, 60), (18, 180)]          # small / large (main study = 12/120)
SEEDS = list(range(5))
UPDATES = 1200
BASE = dict(K=16, P=4, T=80, r=8, hot=0.3, alpha=0.1, eta=0.02, sw_cost=0.05,
            sd=1, warmstart=1, bc_steps=200)
WORKERS = 6
DIR = os.path.dirname(os.path.abspath(__file__))


def worker(job):
    algo, (M, N), seed = job
    import torch; torch.set_num_threads(2)
    import sys; sys.stdout = open(os.devnull, "w")
    from kairos_train import train, PRESETS
    cfg = dict(BASE, M=M, N=N, **PRESETS[algo])
    pol, h = train(cfg, UPDATES, seed)
    json.dump(dict(algo=algo, M=M, N=N, seed=seed, hist=h),
              open(os.path.join(DIR, f"scale_{algo}_{M}x{N}_s{seed}.json"), "w"))
    return (algo, M, N, seed, float(np.mean([e["reward"] for e in h[-4:]])))


if __name__ == "__main__":
    jobs = [(a, sc, s) for sc in SCALES for a in ALGOS for s in SEEDS]
    print(f"Multi-scale factorial: {len(ALGOS)} cells x {len(SCALES)} scales x {len(SEEDS)} seeds "
          f"= {len(jobs)} runs", flush=True)
    done = 0
    with mp.Pool(WORKERS) as pool:
        for a, M, N, s, r in pool.imap_unordered(worker, jobs):
            done += 1
            print(f"[{done}/{len(jobs)}] {a} {M}x{N} s{s}: reward={r:.1f}", flush=True)
