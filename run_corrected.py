"""The corrected study: channel-visible, seeded, on a STRONG backbone.

What went wrong before
----------------------
Three defects, all now fixed:
  1. `ippo` and `vdn` were the SAME config, reported as two different published
     baselines. Replaced with faithful implementations (baselines_real.py).
  2. torch.manual_seed was never called; results were not reproducible.
     Fixed in kairos_train.seed_all().
  3. The channel observation was linear-scale path-loss gain (~1e-10), nine orders of
     magnitude below every other feature, so the policy was provably BLIND to it:
     deleting the whole channel block changed the evaluated reward by 0.0000, and KM1
     -- whose only job is to encode that block -- was a no-op. Fixed in env.observe()
     (dB scale + fixed affine map); the channel is now load-bearing.

Why the backbone changes
------------------------
With the channel still blind, the seeded study measured A2C 74.2 vs MAPPO 129.6. Swapping
the A2C update for a clipped PPO surrogate -- with ZERO knowledge modules -- is worth about
as much (+55) as the best structural prior was on A2C (KM3, +57). The three priors were
therefore only ever tested against a weak learner. The honest question, and the one this
campaign answers, is whether any of them still earns its place on a strong, standard
backbone once the agent can actually see the channel.

Three groups (22 methods x 10 seeds = 220 runs):
  A. PPO factorial  (8 cells)  <- THE NEW HEADLINE: do the priors pay on a strong backbone?
  B. Baselines      (6)        <- Table: real IPPO/VDN/QMIX + GA-MARL, Lyapunov, BC-only
  C. A2C factorial  (8 cells)  <- the backbone contrast: priors on a WEAK backbone
Ordered so the headline lands first.

  SD_ROOT=/path/to/urban-drone-traffic-dataset python run_corrected.py
"""
import os, json, time
import multiprocessing as mp
import numpy as np

PPO_FACT = ["ppo_none", "ppo_km1", "ppo_km2", "ppo_km3",
            "ppo_km12", "ppo_km13", "ppo_km23", "ppo_kairos"]
BASELINES = ["ippo", "vdn", "qmix", "ga_marl", "lyap_marl"]
A2C_FACT = ["a2c", "km1_only", "km2_only", "mf_marl",
            "wo_km3", "wo_km2", "wo_km1", "kairos"]
ALGOS = PPO_FACT + BASELINES + A2C_FACT

SEEDS = list(range(10))
UPDATES = 1200
BASE = dict(M=12, N=120, K=16, P=4, T=80, r=8, alpha=0.1, eta=0.02, sw_cost=0.05,
            sd=1, warmstart=1, bc_steps=200)
WORKERS = 6
DIR = os.path.dirname(os.path.abspath(__file__))
TAG = "final"                     # final_<algo>_s<seed>.json -- all five defects fixed


def worker(job):
    algo, seed = job
    import sys, torch
    torch.set_num_threads(2)
    sys.stdout = open(os.devnull, "w")
    t0 = time.time()
    from baselines_real import train_real, PRESETS_REAL
    if algo in PRESETS_REAL:
        cfg = dict(BASE, **PRESETS_REAL[algo])
        _, hist = train_real(algo, cfg, UPDATES, seed)
    else:
        from kairos_train import train, PRESETS
        cfg = dict(BASE, **PRESETS[algo])
        _, hist = train(cfg, UPDATES, seed)
    json.dump({"algo": algo, "seed": seed, "hist": hist},
              open(os.path.join(DIR, f"{TAG}_{algo}_s{seed}.json"), "w"))
    return algo, seed, float(np.median([e["reward"] for e in hist[-4:]])), time.time() - t0


if __name__ == "__main__":
    jobs = [(a, s) for a in ALGOS for s in SEEDS]
    print(f"CORRECTED campaign: {len(ALGOS)} methods x {len(SEEDS)} seeds = {len(jobs)} runs, "
          f"{WORKERS} workers", flush=True)
    print(f"  A. PPO factorial : {' '.join(PPO_FACT)}", flush=True)
    print(f"  B. baselines     : {' '.join(BASELINES)}", flush=True)
    print(f"  C. A2C factorial : {' '.join(A2C_FACT)}", flush=True)
    t0, done = time.time(), 0
    with mp.Pool(WORKERS) as pool:
        for a, s, r, el in pool.imap_unordered(worker, jobs):
            done += 1
            eta = (time.time() - t0) / done * (len(jobs) - done) / 60
            print(f"[{done:3d}/{len(jobs)}] {a:11s} s{s}: reward={r:8.1f}  "
                  f"({el/60:.0f}m)  ETA {eta:.0f}m", flush=True)
    print(f"ALL DONE in {(time.time()-t0)/60:.0f} min", flush=True)
