"""Greedy references for the cross-scenario and cross-scale conditions.

greedy_ref.py covers only the main benchmark (M=12, baseline__calm). The robustness sections
compare methods against greedy inside EACH condition, and greedy's own score moves a lot
between them -- so a single global reference would be exactly the mistake greedy_ref.py was
written to correct (the paper's 92.5 was greedy on one scenario, used to judge every method
on five others).

Policy-free NumPy, so it costs minutes, not hours.

  SD_ROOT=/path/to/urban-drone-traffic-dataset python greedy_ref_supp.py
"""
import json
import os

import numpy as np

from greedy_ref import KEYS, greedy_episode
from kairos_train import eval_env_seeds

SEEDS = list(range(5))                     # cross/scale studies use 5 seeds
BASE = dict(M=12, N=120, K=16, P=4, T=80, r=8, alpha=0.1, eta=0.02, sw_cost=0.05,
            sd=1, warmstart=1, bc_steps=200)
DIR = os.path.dirname(os.path.abspath(__file__))

CONDITIONS = (
    [(f"cross:{sc}", {"scenario": sc}) for sc in
     ["wind5__e5", "speed15__e10", "alt180__calm"]]
    + [(f"scale:{M}x{N}", {"M": M, "N": N}) for (M, N) in [(6, 60), (18, 180)]]
)


if __name__ == "__main__":
    ref = {}
    for name, over in CONDITIONS:
        cfg = dict(BASE, **over)
        per_seed = {}
        for s in SEEDS:
            eps = [greedy_episode(cfg, es) for es in eval_env_seeds(s)]   # its own held-out set
            per_seed[str(s)] = {k: float(np.mean([e[k] for e in eps])) for k in KEYS}
        ref[name] = per_seed
        u = [per_seed[str(s)]["reward"] for s in SEEDS]
        print(f"  {name:22s} greedy utility: median {np.median(u):7.2f}   "
              f"range [{min(u):7.2f}, {max(u):7.2f}]", flush=True)

    json.dump(ref, open(os.path.join(DIR, "greedy_ref_supp.json"), "w"), indent=1)
    print("\nwrote greedy_ref_supp.json")
