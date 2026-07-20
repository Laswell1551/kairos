"""EAAI evidence-expansion campaign (resumable; never overwrites prior results).

Two targeted additions answer the ESWA novelty concern without turning the study into
an indiscriminate benchmark sweep:
  1. IQL supplies the missing decentralised, no-CTDE value-learning control for
     VDN/QMIX under the exact same action space, warm start, scenario pools, and
     held-out evaluation protocol.
  2. KM2 is decomposed into its action gate and its change-point loss weighting.
     The latter is tested alone using realised association changes as a marker,
     so it does not silently introduce a gate.

Jobs: IQL (10 main + 15 cross-condition + 10 scale) and KM2 (4 cells x 2
scales x 10 seeds) = 115 full 1,200-update runs.  Results go only to
`eaai_expansion_results/`, making interrupted execution safe to resume.

  $env:SD_ROOT = '...parent containing regen/processed...'
  python run_eaai_expansion.py --workers 4
"""
import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(DIR, "eaai_expansion_results")
UPDATES = 1200
BASE = dict(M=12, N=120, K=16, P=4, T=80, r=8, alpha=0.1, eta=0.02,
            sw_cost=0.05, sd=1, warmstart=1, bc_steps=200)
SCENARIOS = ["wind5__e5", "speed15__e10", "alt180__calm"]
SCALES = [(6, 60), (18, 180)]
KM2_CELLS = ["ppo_none", "ppo_km2_gate", "ppo_km2_weight", "ppo_km2_both"]


def build_jobs():
    jobs = []
    # The IQL coverage mirrors the existing headline/cross/scale reporting grid.
    for seed in range(10):
        jobs.append(("iql_main", "iql", seed, {}))
    for scenario in SCENARIOS:
        for seed in range(5):
            jobs.append(("iql_cross", "iql", seed, {"scenario": scenario}))
    for M, N in SCALES:
        for seed in range(5):
            jobs.append(("iql_scale", "iql", seed, {"M": M, "N": N}))

    # KM2 mechanism test: headline scale and the heavier M=18 condition.
    for M, N in [(12, 120), (18, 180)]:
        for algo in KM2_CELLS:
            for seed in range(10):
                jobs.append(("km2_components", algo, seed, {"M": M, "N": N}))
    return jobs


def filename(job):
    study, algo, seed, over = job
    suffix = "__".join(f"{k}-{v}" for k, v in sorted(over.items())) or "main"
    return f"{study}__{algo}__{suffix}__s{seed}.json"


def worker(job):
    study, algo, seed, over = job
    import sys
    import torch
    torch.set_num_threads(2)
    sys.stdout = open(os.devnull, "w")
    t0 = time.time()
    from baselines_real import PRESETS_REAL, train_real
    cfg = dict(BASE, **PRESETS_REAL[algo])
    cfg.update(over)
    _, hist = train_real(algo, cfg, UPDATES, seed)
    path = os.path.join(OUTDIR, filename(job))
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"study": study, "algo": algo, "seed": seed, "updates": UPDATES,
                   "config_overrides": over, "hist": hist}, f, indent=2)
    score = float(np.median([entry["reward"] for entry in hist[-4:]]))
    return study, algo, seed, over, score, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)
    all_jobs = build_jobs()
    jobs = [job for job in all_jobs if not os.path.exists(os.path.join(OUTDIR, filename(job)))]
    print(f"EAAI expansion: {len(jobs)} pending / {len(all_jobs)} total runs; {args.workers} workers", flush=True)
    print("  IQL: 10 main + 15 cross-condition + 10 scale", flush=True)
    print("  KM2: 4 component cells x (M=12,M=18) x 10 seeds", flush=True)
    if not jobs:
        print("ALL DONE (all result files already present)", flush=True)
        return
    t0 = time.time()
    with mp.Pool(args.workers) as pool:
        for done, result in enumerate(pool.imap_unordered(worker, jobs), 1):
            study, algo, seed, over, reward, elapsed = result
            eta = (time.time() - t0) / done * (len(jobs) - done) / 60
            details = ",".join(f"{k}={v}" for k, v in over.items())
            print(f"[{done:3d}/{len(jobs)}] {study:14s} {algo:15s} {details:22s} s{seed}: "
                  f"reward={reward:8.1f} ({elapsed / 60:.1f}m) ETA {eta:.0f}m", flush=True)
    print(f"ALL DONE in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
