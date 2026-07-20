"""Full seeded re-run of the headline campaign: factorial + all baselines, 10 seeds.

Why re-run
----------
The original campaign never called torch.manual_seed, so `seed` controlled only the
environment sample (user layout, demand weights, fading) while network initialisation
and action sampling were left to PyTorch's unseeded default generator. Because the
utility distribution is strongly bimodal, the same nominal seed could land in either
basin from run to run, and the released code could not reproduce the published table.
kairos_train.seed_all() now seeds torch and numpy; runs are bit-reproducible and
independent of thread count (verified). This script regenerates every headline number
under the fixed seeding.

What it runs (14 methods x 10 seeds = 140 runs, ~21 min each):
  8 factorial cells   kairos a2c km1_only km2_only mf_marl wo_km1 wo_km2 wo_km3
  2 structure-aware   ga_marl lyap_marl
  4 real baselines    mappo ippo vdn qmix        (baselines_real.py)

  SD_ROOT=/path/to/urban-drone-traffic-dataset python run_all_seeded.py
"""
import os, json, time
import multiprocessing as mp
import numpy as np

FACTORIAL = ["kairos", "a2c", "km1_only", "km2_only", "mf_marl", "wo_km1", "wo_km2", "wo_km3"]
STRUCT    = ["ga_marl", "lyap_marl"]
REAL      = ["mappo", "ippo", "vdn", "qmix"]
ALGOS     = FACTORIAL + STRUCT + REAL
SEEDS     = list(range(10))
UPDATES   = 1200
BASE = dict(M=12, N=120, K=16, P=4, T=80, r=8, alpha=0.1, eta=0.02, sw_cost=0.05,
            sd=1, warmstart=1, bc_steps=200)
WORKERS = 6          # leaves ~4 cores free: the user has other jobs on this machine
DIR = os.path.dirname(os.path.abspath(__file__))


def worker(job):
    algo, seed = job
    import sys, torch
    torch.set_num_threads(2)
    sys.stdout = open(os.devnull, "w")
    t0 = time.time()
    if algo in REAL:
        from baselines_real import train_real, PRESETS_REAL
        cfg = dict(BASE, **PRESETS_REAL[algo])
        _, hist = train_real(algo, cfg, UPDATES, seed)
    else:
        from kairos_train import train, PRESETS
        cfg = dict(BASE, **PRESETS[algo])
        _, hist = train(cfg, UPDATES, seed)
    json.dump({"algo": algo, "seed": seed, "hist": hist},
              open(os.path.join(DIR, f"full_{algo}_s{seed}.json"), "w"))
    med = float(np.median([e["reward"] for e in hist[-4:]]))
    return algo, seed, med, time.time() - t0


if __name__ == "__main__":
    jobs = [(a, s) for a in ALGOS for s in SEEDS]
    print(f"SEEDED re-run: {len(ALGOS)} methods x {len(SEEDS)} seeds = {len(jobs)} runs, "
          f"{UPDATES} updates, {WORKERS} workers", flush=True)
    t0, done = time.time(), 0
    with mp.Pool(WORKERS) as pool:
        for a, s, r, el in pool.imap_unordered(worker, jobs):
            done += 1
            rate = (time.time() - t0) / done                 # wall-clock per completed run
            eta = rate * (len(jobs) - done) / 60
            print(f"[{done:3d}/{len(jobs)}] {a:10s} s{s}: reward={r:8.1f}  "
                  f"({el/60:.0f} min)   ETA {eta:.0f} min", flush=True)
    print(f"ALL DONE in {(time.time()-t0)/60:.0f} min", flush=True)
