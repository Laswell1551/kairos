"""Cross-scenario robustness: replicate the 2^3 factorial across distinct real-world
conditions of the SD dataset (wind / speed / altitude), to show the KM3 (mean-field)
main effect generalizes beyond the baseline scenario. Writes cross_<algo>__<scenario>_s<seed>.json."""
import os, json, multiprocessing as mp
import numpy as np

ALGOS = ["a2c", "km1_only", "km2_only", "mf_marl", "wo_km3", "wo_km2", "wo_km1", "kairos"]
SCENARIOS = ["wind5__e5", "speed15__e10", "alt180__calm"]   # wind / speed / altitude
SEEDS = [0, 1, 2, 3, 4]
UPDATES = 1200
BASE = dict(M=12, N=120, K=16, P=4, T=80, r=8, hot=0.3, alpha=0.1, eta=0.02, sw_cost=0.05,
            sd=1, warmstart=1, bc_steps=200)
WORKERS = 6
DIR = os.path.dirname(os.path.abspath(__file__))


def worker(job):
    algo, scenario, seed = job
    import torch; torch.set_num_threads(2)
    import sys; sys.stdout = open(os.devnull, "w")
    from kairos_train import train, PRESETS
    cfg = dict(BASE, scenario=scenario, **PRESETS[algo])
    pol, h = train(cfg, UPDATES, seed)
    json.dump(dict(algo=algo, scenario=scenario, seed=seed, hist=h),
              open(os.path.join(DIR, f"cross_{algo}__{scenario}_s{seed}.json"), "w"))
    return (algo, scenario, seed, float(np.mean([e["reward"] for e in h[-4:]])))


if __name__ == "__main__":
    jobs = [(a, sc, s) for a in ALGOS for sc in SCENARIOS for s in SEEDS]
    print(f"Cross-scenario robustness: {len(ALGOS)} cells x {len(SCENARIOS)} scenarios "
          f"x {len(SEEDS)} seeds = {len(jobs)} runs", flush=True)
    done = 0
    with mp.Pool(WORKERS) as pool:
        for a, sc, s, r in pool.imap_unordered(worker, jobs):
            done += 1
            print(f"[{done}/{len(jobs)}] {a} {sc} s{s}: reward={r:.1f}", flush=True)
