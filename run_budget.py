"""Is "VDN beats the proposed system" a finding, or just an insufficient training budget?

The learning curves are what raise this. Over the shared 1200-update budget:

  VDN        reaches ~133 by update 200 and is FLAT for the remaining 1000 updates.
  ppo_kairos is still climbing steeply at update 1200 -- from ~48 at update 480 to ~110 at
             the end -- with an inter-quartile band spanning 60 to 127. It has not converged.

A budget that one method has saturated and the other has not is not a shared budget, it is a
handicap. The paper's protocol says the fixed budget means "no method is advantaged by a
per-method stopping rule" -- but a fixed budget advantages whichever method converges inside
it. Every headline number rests on this, so it gets tested rather than argued.

  ppo_kairos  the proposed system -- the one that had not converged
  ppo_none    the same backbone with no priors -- controls for "PPO is just slow"
  vdn         the incumbent -- should stay flat if it really is converged

  3 methods x 10 seeds x 4000 updates (3.3x the budget) = 30 runs, ~3 h at 6 workers

If ppo_kairos closes the gap by update 4000, the headline is a budget artifact and the whole
comparison has to be re-run at the longer budget. If it plateaus below VDN, the finding holds
and the paper can state it -- having checked.

  SD_ROOT=/path/to/urban-drone-traffic-dataset python run_budget.py
"""
import json
import multiprocessing as mp
import os
import time

import numpy as np

ALGOS = ["ppo_kairos", "ppo_none", "vdn"]
SEEDS = list(range(10))
UPDATES = 4000                              # the main campaign used 1200
BASE = dict(M=12, N=120, K=16, P=4, T=80, r=8, alpha=0.1, eta=0.02, sw_cost=0.05,
            sd=1, warmstart=1, bc_steps=200)
WORKERS = 6
DIR = os.path.dirname(os.path.abspath(__file__))


def worker(job):
    algo, seed = job
    import sys
    import torch
    torch.set_num_threads(2)
    sys.stdout = open(os.devnull, "w")
    t0 = time.time()
    from baselines_real import PRESETS_REAL, train_real
    cfg = dict(BASE, **PRESETS_REAL[algo])
    _, hist = train_real(algo, cfg, UPDATES, seed)
    json.dump({"algo": algo, "seed": seed, "updates": UPDATES, "hist": hist},
              open(os.path.join(DIR, f"budget_{algo}_s{seed}.json"), "w"))
    return algo, seed, float(np.median([e["reward"] for e in hist[-4:]])), time.time() - t0


if __name__ == "__main__":
    jobs = [(a, s) for a in ALGOS for s in SEEDS
            if not os.path.exists(os.path.join(DIR, f"budget_{a}_s{s}.json"))]
    print(f"BUDGET TEST: {len(jobs)} runs at {UPDATES} updates ({UPDATES // 1200}.3x the "
          f"campaign budget), {WORKERS} workers", flush=True)
    print(f"  {' '.join(ALGOS)}  x {len(SEEDS)} seeds", flush=True)

    t0, done = time.time(), 0
    with mp.Pool(WORKERS) as pool:
        for a, s, r, el in pool.imap_unordered(worker, jobs):
            done += 1
            eta = (time.time() - t0) / done * (len(jobs) - done) / 60
            print(f"[{done:2d}/{len(jobs)}] {a:11s} s{s}: reward={r:8.1f}  "
                  f"({el/60:.0f}m)  ETA {eta:.0f}m", flush=True)
    print(f"ALL DONE in {(time.time()-t0)/60:.0f} min", flush=True)
