"""Campaign: the four FAITHFUL MARL baselines at 10 seeds, same budget as the factorial.

Replaces the old run_baselines.py, whose `ippo` and `vdn` presets were the identical
configuration (see baselines_real.py). Writes full_<algo>_s<seed>.json in the same
format as the factorial runs, so gen_tables.py / fill_tables.py pick them up unchanged.

  SD_ROOT=/path/to/urban-drone-traffic-dataset python run_baselines_real.py
"""
import os, json, time
import multiprocessing as mp
import numpy as np

ALGOS = ["mappo", "ippo", "vdn", "qmix"]
SEEDS = list(range(10))
UPDATES = 1200                      # identical environment-sample budget to the factorial
BASE = dict(M=12, N=120, K=16, P=4, T=80, r=8, alpha=0.1, eta=0.02, sw_cost=0.05,
            sd=1, warmstart=1, bc_steps=200)
WORKERS = 6
DIR = os.path.dirname(os.path.abspath(__file__))


def worker(job):
    algo, seed = job
    import sys, torch
    torch.set_num_threads(2)
    sys.stdout = open(os.devnull, "w")
    from baselines_real import train_real, PRESETS_REAL
    cfg = dict(BASE, **PRESETS_REAL[algo])
    t0 = time.time()
    _, hist = train_real(algo, cfg, UPDATES, seed)
    json.dump({"algo": algo, "seed": seed, "hist": hist},
              open(os.path.join(DIR, f"full_{algo}_s{seed}.json"), "w"))
    med = float(np.median([e["reward"] for e in hist[-4:]]))
    return algo, seed, med, time.time() - t0


if __name__ == "__main__":
    jobs = [(a, s) for a in ALGOS for s in SEEDS]
    print(f"REAL baselines: {len(ALGOS)} methods x {len(SEEDS)} seeds = {len(jobs)} runs, "
          f"{UPDATES} updates, {WORKERS} workers", flush=True)
    t0, done = time.time(), 0
    with mp.Pool(WORKERS) as pool:
        for a, s, r, el in pool.imap_unordered(worker, jobs):
            done += 1
            eta = (time.time() - t0) / done * (len(jobs) - done) / 60
            print(f"[{done:2d}/{len(jobs)}] {a:6s} s{s}: reward={r:8.1f}  "
                  f"({el/60:.1f} min)   ETA {eta:.0f} min", flush=True)
    print(f"ALL DONE in {(time.time()-t0)/60:.1f} min", flush=True)
