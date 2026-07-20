"""Re-run the eight KM2-bearing cells of the main campaign, now that KM2 is fully implemented.

What changed
------------
The manuscript describes KM2 as two mechanisms: a change-gated action update, AND
"change-aware learning" -- reweighting each update toward the slots where the gate opened,
w_i(t) \\propto ||m_i(t)||_1 + eps. Only the first was implemented. Every timestep carried
equal weight, while the Discussion explained KM2's null result by appealing to the second.
kairos_train.change_weights() now implements it, on both backbones.

The weights are normalised to mean 1, so KM2 does not silently change the gradient scale
(i.e. the effective learning rate) relative to a KM2-off cell -- otherwise the factorial's
KM2 contrast would be confounded with an optimisation change instead of isolating the prior.

Which runs this invalidates
---------------------------
Only cells with km2=1. The other 13 methods (130 of the 210 runs) go through a code path
that is bit-identical -- verified by re-running ppo_none seed 0 for the full 1200 updates
and diffing against the completed final_ppo_none_s0.json, field by field, to the last bit.

  PPO factorial : ppo_km2  ppo_km12  ppo_km23  ppo_kairos
  A2C factorial : km2_only wo_km3    wo_km1    kairos
  = 8 cells x 10 seeds = 80 runs, ~2.5 h at 6 workers

Overwrites final_<algo>_s<seed>.json for exactly those cells, so make_results_corrected.py
then sees one coherent campaign. Waits for the main campaign to finish first (8 physical
cores; it already owns them).

  SD_ROOT=/path/to/urban-drone-traffic-dataset python run_km2_rerun.py
"""
import json
import multiprocessing as mp
import os
import time

import numpy as np

PPO_KM2 = ["ppo_km2", "ppo_km12", "ppo_km23", "ppo_kairos"]
A2C_KM2 = ["km2_only", "wo_km3", "wo_km1", "kairos"]
ALGOS = PPO_KM2 + A2C_KM2

SEEDS = list(range(10))
UPDATES = 1200
BASE = dict(M=12, N=120, K=16, P=4, T=80, r=8, alpha=0.1, eta=0.02, sw_cost=0.05,
            sd=1, warmstart=1, bc_steps=200)          # identical to run_corrected.BASE
WORKERS = 6
DIR = os.path.dirname(os.path.abspath(__file__))
TAG = "final"                                          # overwrites the main campaign's files


def worker(job):
    algo, seed = job
    import sys
    import torch
    torch.set_num_threads(2)
    sys.stdout = open(os.devnull, "w")
    t0 = time.time()
    from baselines_real import PRESETS_REAL, train_real
    if algo in PRESETS_REAL:
        cfg = dict(BASE, **PRESETS_REAL[algo])
        _, hist = train_real(algo, cfg, UPDATES, seed)
    else:
        from kairos_train import PRESETS, train
        cfg = dict(BASE, **PRESETS[algo])
        _, hist = train(cfg, UPDATES, seed)
    assert cfg["km2"] == 1, f"{algo} is not a KM2 cell -- refusing to overwrite it"
    json.dump({"algo": algo, "seed": seed, "hist": hist},
              open(os.path.join(DIR, f"{TAG}_{algo}_s{seed}.json"), "w"))
    return algo, seed, float(np.median([e["reward"] for e in hist[-4:]])), time.time() - t0


def finished(log_name):
    """Has that campaign finished?

    The sentinel is a LINE BEGINNING with the completion marker -- not the substring
    appearing anywhere in the file. A waiting message that merely mentions the marker in
    passing must not count as one: the first version of this chain checked `marker in text`,
    and this script's own "waiting for ..." line contains it, so the next script in the chain
    read that line, concluded its predecessor was done, and launched 6 workers on top of a
    campaign that still had 20 runs to go.
    """
    p = os.path.join(DIR, log_name)
    if not os.path.exists(p):
        return False
    return any(l.startswith("ALL DONE") for l in open(p, errors="replace").read().splitlines())


def wait_for(log_name, label):
    print(f"waiting for {label} to finish [{log_name}] ...", flush=True)
    last, stalled = -1, 0
    while True:
        if finished(log_name):
            print(f"{label} has finished -- starting", flush=True)
            return True
        p = os.path.join(DIR, log_name)
        n = os.path.getsize(p) if os.path.exists(p) else 0
        stalled = stalled + 1 if n == last else 0
        last = n
        if stalled >= 60:
            print(f"ABORT: {label} has written nothing for 60 minutes and never finished. "
                  f"It is probably dead. Not starting.", flush=True)
            return False
        time.sleep(60)


if __name__ == "__main__":
    if not wait_for("campaign_final.log", "the main campaign"):
        raise SystemExit(2)

    jobs = [(a, s) for a in ALGOS for s in SEEDS]
    print(f"KM2 RE-RUN (change-aware learning now implemented): {len(ALGOS)} cells x "
          f"{len(SEEDS)} seeds = {len(jobs)} runs, {WORKERS} workers", flush=True)
    print(f"  PPO factorial : {' '.join(PPO_KM2)}", flush=True)
    print(f"  A2C factorial : {' '.join(A2C_KM2)}", flush=True)
    print(f"  the other 13 methods are untouched (km2=0 -> bit-identical code path)", flush=True)

    t0, done = time.time(), 0
    with mp.Pool(WORKERS) as pool:
        for a, s, r, el in pool.imap_unordered(worker, jobs):
            done += 1
            eta = (time.time() - t0) / done * (len(jobs) - done) / 60
            print(f"[{done:2d}/{len(jobs)}] {a:11s} s{s}: reward={r:8.1f}  "
                  f"({el/60:.0f}m)  ETA {eta:.0f}m", flush=True)
    print(f"ALL DONE in {(time.time()-t0)/60:.0f} min", flush=True)
