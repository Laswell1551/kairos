"""The greedy reference, measured where the learners are actually measured.

The constant the paper compares everything against -- "greedy = 92.5" -- is greedy on ONE
scenario: gen_tables.py builds make_env(cfg, 0) and rolls greedy out on it. But every
learned method is scored as the mean over the FIVE HELD-OUT scenarios eval_env_seeds(run_seed),
which differ per run seed and vary a lot in difficulty: greedy itself ranges from 73.3 to
113.4 across the ten seeds' held-out sets. Scoring a distribution-averaged learner against a
single-scenario heuristic is not a comparison, and the direction of the error is not benign --
greedy on the held-out distribution averages 96.6, so 92.5 flatters every learned method and
undercounts the seeds that fail to beat the heuristic.

This writes greedy_ref.json: greedy scored on exactly the scenarios each run seed is
evaluated on, so the table can compare method seed s against greedy on seed s's OWN
held-out set -- a paired test, which is also the more powerful one.

  SD_ROOT=/path/to/urban-drone-traffic-dataset python greedy_ref.py
"""
import json
import os

import numpy as np

from kairos_train import eval_env_seeds, make_env

SEEDS = list(range(10))
BASE = dict(M=12, N=120, K=16, P=4, T=80, r=8, alpha=0.1, eta=0.02, sw_cost=0.05,
            sd=1, warmstart=1, bc_steps=200)          # identical to run_corrected.BASE
DIR = os.path.dirname(os.path.abspath(__file__))
KEYS = ["reward", "throughput", "latency", "energy", "fairness", "switch"]


def greedy_episode(cfg, env_seed):
    """One greedy rollout, aggregated exactly as kairos_train.evaluate aggregates a policy."""
    env = make_env(cfg, env_seed)
    env.reset()
    acc = {k: 0.0 for k in KEYS}
    n = 0
    for _ in range(cfg["T"]):
        a, s, p = env.greedy_decision()
        _, r, done, info = env.step(a, s, p)
        acc["reward"] += r
        acc["throughput"] += info["throughput"]
        acc["latency"] += info["latency"]
        acc["energy"] += info["energy"]
        acc["fairness"] += info["fairness"]
        acc["switch"] += 100 * info["switch"] / (2 * env.N)
        n += 1
        if done:
            break
    return {k: acc[k] / n for k in KEYS}


if __name__ == "__main__":
    ref = {}
    for s in SEEDS:
        eps = [greedy_episode(BASE, es) for es in eval_env_seeds(s)]    # the same 5 held-out envs
        ref[str(s)] = {k: float(np.mean([e[k] for e in eps])) for k in KEYS}
        print(f"  seed {s}: greedy on its held-out set = {ref[str(s)]['reward']:7.2f}", flush=True)

    json.dump(ref, open(os.path.join(DIR, "greedy_ref.json"), "w"), indent=1)
    u = [ref[str(s)]["reward"] for s in SEEDS]
    print(f"\ngreedy on the held-out distribution: mean {np.mean(u):.2f}  median {np.median(u):.2f}  "
          f"range [{min(u):.1f}, {max(u):.1f}]   ({len(u)} run seeds x 5 scenarios)")
    print(f"the constant the paper compares against : 92.50   "
          f"(greedy on env seed 0 alone -- gen_tables.py:30)")
    print("\nwrote greedy_ref.json")
