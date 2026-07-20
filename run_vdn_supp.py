"""Is VDN's dominance robust, or is it an artifact of the one benchmark scenario?

On the corrected main benchmark VDN is the only method that reliably beats the greedy
heuristic: median utility 133.3 against greedy's 93.8, ahead on 10 of 10 seeds (paired
Wilcoxon p=0.002), with the lowest across-seed variance (sigma 6.8), the highest throughput
(177.2) and the lowest switching rate (1.41%) in the table. The proposed system does not:
ppo_kairos lands at 107.1 and is statistically indistinguishable from greedy (p=0.922).

That inverts the paper, so the first question any reviewer asks is whether it holds up
outside the single scenario it was measured in. This runs VDN across the same conditions the
robustness sections use.

QMIX comes along because it separates two very different stories. On the main benchmark QMIX
COLLAPSED (18.3) while VDN excelled -- same Q-network, same replay, same warm-start, the only
difference being the mixer (additive sum vs monotonic hypernetwork). If QMIX also does well
across conditions, the finding is "value decomposition wins". If it keeps collapsing, the
finding is narrower and more specific: "the ADDITIVE decomposition wins, and the hypernetwork
mixer is unstable at this agent count". Those are different papers; 25 runs decides which.

  2 methods x (3 conditions x 5 seeds + 2 scales x 5 seeds) = 50 runs, ~1.5 h at 6 workers

Filenames match run_supplementary.py's, so one analysis globs both.

  SD_ROOT=/path/to/urban-drone-traffic-dataset python run_vdn_supp.py
"""
import json
import multiprocessing as mp
import os
import time

import numpy as np

ALGOS = ["vdn", "qmix"]
SCENARIOS = ["wind5__e5", "speed15__e10", "alt180__calm"]
SCALES = [(6, 60), (18, 180)]
SEEDS = list(range(5))

UPDATES = 1200
BASE = dict(M=12, N=120, K=16, P=4, T=80, r=8, alpha=0.1, eta=0.02, sw_cost=0.05,
            sd=1, warmstart=1, bc_steps=200)
WORKERS = 6
DIR = os.path.dirname(os.path.abspath(__file__))


def build_jobs():
    jobs = []
    for a in ALGOS:
        for sc in SCENARIOS:
            for s in SEEDS:
                jobs.append(("cross", a, s, {"scenario": sc}, f"supp_cross_{a}__{sc}_s{s}.json"))
        for (M, N) in SCALES:
            for s in SEEDS:
                jobs.append(("scale", a, s, {"M": M, "N": N}, f"supp_scale_{a}_{M}x{N}_s{s}.json"))
    return jobs


def worker(job):
    study, algo, seed, over, out = job
    import sys
    import torch
    torch.set_num_threads(2)
    sys.stdout = open(os.devnull, "w")
    t0 = time.time()
    from baselines_real import PRESETS_REAL, train_real
    cfg = dict(BASE, **PRESETS_REAL[algo])
    cfg.update(over)
    _, hist = train_real(algo, cfg, UPDATES, seed)
    json.dump({"study": study, "algo": algo, "seed": seed, "hist": hist, **over},
              open(os.path.join(DIR, out), "w"))
    return study, algo, seed, over, float(np.median([e["reward"] for e in hist[-4:]])), time.time() - t0


if __name__ == "__main__":
    jobs = [j for j in build_jobs() if not os.path.exists(os.path.join(DIR, j[4]))]
    skipped = len(build_jobs()) - len(jobs)
    print(f"VDN/QMIX ROBUSTNESS: {len(jobs)} runs, {WORKERS} workers"
          + (f"  ({skipped} already on disk, skipped)" if skipped else ""), flush=True)
    print(f"  cross-scenario : {' '.join(SCENARIOS)}  x {len(SEEDS)} seeds", flush=True)
    print(f"  network scale  : {' '.join(f'{M}x{N}' for M, N in SCALES)}  x {len(SEEDS)} seeds",
          flush=True)

    t0, done = time.time(), 0
    with mp.Pool(WORKERS) as pool:
        for study, a, s, over, r, el in pool.imap_unordered(worker, jobs):
            done += 1
            eta = (time.time() - t0) / done * (len(jobs) - done) / 60
            tag = ",".join(f"{k}={v}" for k, v in over.items())
            print(f"[{done:2d}/{len(jobs)}] {study:5s} {a:5s} {tag:22s} s{s}: "
                  f"reward={r:8.1f}  ({el/60:.0f}m)  ETA {eta:.0f}m", flush=True)
    print(f"ALL DONE in {(time.time()-t0)/60:.0f} min", flush=True)
