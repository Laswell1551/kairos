"""The three robustness studies, re-run on corrected code and on the PPO backbone.

Why these have to be re-run at all
----------------------------------
cross_*/scale_*/sweep_*.json were produced by code that had ALL of: a channel the policy
could not see (features ~1e-10), an unseeded torch RNG, training on a single scenario while
scoring on five different ones, and a sub-channel action head whose output env.step() threw
away while its log-probability still entered the policy gradient. They are archived under
_void_oldcode/ and must not be read. Nothing in the paper's robustness sections currently
has a data source.

Why the PPO backbone
--------------------
run_corrected.py makes the PPO factorial the headline: swapping the A2C update for a clipped
PPO surrogate -- with ZERO knowledge modules -- was worth about as much as the best structural
prior was on A2C. The priors had only ever been tested against a weak learner. A robustness
study has to replicate the HEADLINE factorial, so it runs on PPO, not on A2C.

  cross-scenario : 3 conditions x 8 cells x 5 seeds = 120
  network scale  : 2 scales     x 8 cells x 5 seeds =  80
  hyperparameters: 8 settings   x 8 cells x 3 seeds = 192
                                                    = 392 runs, ~12 h at 6 workers

The sweep now carries eps as well as r/alpha/eta. eps is KM2's change-aware weighting
constant, introduced when that half of KM2 was finally implemented (run_km2_rerun.py).
KM2's null result is a headline claim; leaving its one new hyperparameter as the only
un-swept knob in the study would hand a reviewer the obvious rebuttal -- that the null is
an eps artifact -- so it is swept like the others.

Runs AFTER run_km2_rerun.py, not after the main campaign: the KM2-bearing cells here must
use the same KM2 the headline table uses.

  SD_ROOT=/path/to/urban-drone-traffic-dataset python run_supplementary.py
"""
import json
import multiprocessing as mp
import os
import time

import numpy as np

NO_KM2 = ["ppo_none", "ppo_km1", "ppo_km3", "ppo_km13"]      # unaffected by any KM2 change
WITH_KM2 = ["ppo_km2", "ppo_km12", "ppo_km23", "ppo_kairos"]

SCENARIOS = ["wind5__e5", "speed15__e10", "alt180__calm"]     # wind / speed / altitude
SCALES = [(6, 60), (18, 180)]                                 # main study is 12/120
SETTINGS = [("r", 4), ("r", 16), ("alpha", 0.05), ("alpha", 0.2), ("eta", 0.01), ("eta", 0.05),
            ("cw_eps", 0.01), ("cw_eps", 0.5)]        # KM2's change-aware weighting constant


UPDATES = 1200
BASE = dict(M=12, N=120, K=16, P=4, T=80, r=8, alpha=0.1, eta=0.02, sw_cost=0.05,
            sd=1, warmstart=1, bc_steps=200)                  # identical to run_corrected.BASE
WORKERS = 6
DIR = os.path.dirname(os.path.abspath(__file__))


def build_jobs(cells):
    """(study, algo, seed, cfg-overrides, output filename) for one group of cells."""
    jobs = []
    for a in cells:
        for sc in SCENARIOS:
            for s in range(5):
                jobs.append(("cross", a, s, {"scenario": sc}, f"supp_cross_{a}__{sc}_s{s}.json"))
    for a in cells:
        for p, v in SETTINGS:
            for s in range(3):
                jobs.append(("sweep", a, s, {p: v}, f"supp_sweep_{p}{v}_{a}_s{s}.json"))
    for a in cells:
        for (M, N) in SCALES:
            for s in range(5):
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
    cfg.update(over)                                  # scenario / M,N / r,alpha,eta
    _, hist = train_real(algo, cfg, UPDATES, seed)
    json.dump({"study": study, "algo": algo, "seed": seed, "hist": hist, **over},
              open(os.path.join(DIR, out), "w"))
    return study, algo, seed, over, float(np.median([e["reward"] for e in hist[-4:]])), time.time() - t0


#: What this waits on has changed twice, both times because a more fundamental question
#: appeared: first VDN's robustness (it became the headline), now the training budget (the
#: learning curves show ppo_kairos still climbing at the end of the shared 1200-update budget
#: while VDN saturated by update 200 -- if that gap is a budget artifact, every number in the
#: study, including this campaign's, is measured at the wrong point). Resumable, so re-queuing
#: costs only the runs that were in flight.
LOG = "campaign_budget.log"


def finished(log_name):
    """Has that campaign finished?

    The sentinel is a LINE BEGINNING with the completion marker -- not the substring
    appearing anywhere in the file. A waiting message that merely mentions the marker in
    passing must not count as one: the first version of this chain checked `marker in text`,
    and run_km2_rerun.py's own "waiting for ..." line contains it, so THIS script read that
    line, concluded the KM2 re-run was done, and launched 6 workers on top of a main campaign
    that still had 20 runs left to go.
    """
    p = os.path.join(DIR, log_name)
    if not os.path.exists(p):
        return False
    return any(l.startswith("ALL DONE") for l in open(p, errors="replace").read().splitlines())


def wait_for_main():
    """Wait for whatever is ahead in the queue. The machine has 8 physical cores and one
    campaign at a time owns them."""
    print(f"waiting for the VDN/QMIX robustness runs to finish [{LOG}] ...", flush=True)
    last, stalled = -1, 0
    while True:
        if finished(LOG):
            print("the VDN/QMIX runs have finished -- starting", flush=True)
            return True
        p = os.path.join(DIR, LOG)
        n = os.path.getsize(p) if os.path.exists(p) else 0
        stalled = stalled + 1 if n == last else 0
        last = n
        if stalled >= 60:                             # 6 workers write a line every ~2 min
            print("ABORT: the KM2 re-run has written nothing for 60 minutes and never "
                  "finished. It is probably dead. Not starting.", flush=True)
            return False
        time.sleep(60)


if __name__ == "__main__":
    if not wait_for_main():
        raise SystemExit(2)

    # Resumable: a run whose output file is already on disk is not repeated. Killing this
    # campaign therefore costs only the runs that were mid-flight, which is what let VDN's
    # robustness jump the queue once it became the headline finding.
    all_jobs = build_jobs(NO_KM2) + build_jobs(WITH_KM2)
    jobs = [j for j in all_jobs if not os.path.exists(os.path.join(DIR, j[4]))]
    skipped = len(all_jobs) - len(jobs)

    print(f"SUPPLEMENTARY: {len(jobs)} runs on the PPO factorial, {WORKERS} workers"
          + (f"  ({skipped} of {len(all_jobs)} already on disk, skipped)" if skipped else ""),
          flush=True)
    print(f"  cross-scenario : {len(SCENARIOS)} conditions x 8 cells x 5 seeds", flush=True)
    print(f"  hyperparameters: {len(SETTINGS)} settings x 8 cells x 3 seeds", flush=True)
    print(f"  network scale  : {len(SCALES)} scales x 8 cells x 5 seeds", flush=True)

    t0, done = time.time(), 0
    with mp.Pool(WORKERS) as pool:
        for study, a, s, over, r, el in pool.imap_unordered(worker, jobs):
            done += 1
            eta = (time.time() - t0) / done * (len(jobs) - done) / 60
            tag = ",".join(f"{k}={v}" for k, v in over.items())
            print(f"[{done:3d}/{len(jobs)}] {study:5s} {a:11s} {tag:20s} s{s}: "
                  f"reward={r:8.1f}  ({el/60:.0f}m)  ETA {eta:.0f}m", flush=True)
    print(f"ALL DONE in {(time.time()-t0)/60:.0f} min", flush=True)
