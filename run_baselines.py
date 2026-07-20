"""Standard MARL baselines (no structural priors) at 10 seeds with the current trainer,
for the benchmark comparison table. Writes full_<algo>_s<seed>.json (same format)."""
import os, json, multiprocessing as mp
import numpy as np

ALGOS = ["ippo", "vdn", "lyap_marl"]
SEEDS = list(range(10))
UPDATES = 1200
BASE = dict(M=12, N=120, K=16, P=4, T=80, r=8, hot=0.3, alpha=0.1, eta=0.02, sw_cost=0.05,
            sd=1, warmstart=1, bc_steps=200)
WORKERS = 6
DIR = os.path.dirname(os.path.abspath(__file__))


def worker(job):
    algo, seed = job
    import torch; torch.set_num_threads(2)
    import sys; sys.stdout = open(os.devnull, "w")
    from kairos_train import train, PRESETS
    cfg = dict(BASE, **PRESETS[algo])
    pol, h = train(cfg, UPDATES, seed)
    json.dump(dict(algo=algo, hist=h), open(os.path.join(DIR, f"full_{algo}_s{seed}.json"), "w"))
    return (algo, seed, float(np.mean([e["reward"] for e in h[-4:]])))


if __name__ == "__main__":
    jobs = [(a, s) for a in ALGOS for s in SEEDS]
    print(f"Baselines: {len(ALGOS)} methods x {len(SEEDS)} seeds = {len(jobs)} runs", flush=True)
    done = 0
    with mp.Pool(WORKERS) as pool:
        for a, s, r in pool.imap_unordered(worker, jobs):
            done += 1
            print(f"[{done}/{len(jobs)}] {a} s{s}: reward={r:.1f}", flush=True)
