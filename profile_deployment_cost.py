"""CPU inference and coordination-cost profile for deployable policy variants.

This is not a network simulation.  It measures the policy forward pass on the
paper's M=12, N=120 input and reports the explicit mean-field aggregate required
by the implementation: one 64-float (256-byte float32) vector per scheduling
step when KM3 is active.  The protocol and unit are written to the JSON output so
the manuscript does not overstate this as an end-to-end latency measurement.
"""
import json
import os
import time

import numpy as np
import torch

from baselines_real import PRESETS_REAL
from kairos_train import Policy, feats, make_env


DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(DIR, "deployment_profile.json")
BASE = dict(M=12, N=120, K=16, P=4, T=80, r=8, alpha=0.1, eta=0.02,
            sw_cost=0.05, sd=1, warmstart=1, bc_steps=200)
VARIANTS = ("ppo_none", "ppo_km3", "ppo_kairos")


def profile(algo, repeats=7, warmup=100, iters=1000):
    cfg = dict(BASE, **PRESETS_REAL[algo])
    env = make_env(cfg, 0)
    x = torch.tensor(feats(env, env.reset())).unsqueeze(0)
    torch.set_num_threads(1)
    pol = Policy(env.M, env.K, env.P, x.shape[-1], env.M * env.K, r=cfg["r"], cfg=cfg).eval()
    with torch.no_grad():
        for _ in range(warmup):
            pol(x)
        samples = []
        for _ in range(repeats):
            t0 = time.perf_counter_ns()
            for _ in range(iters):
                pol(x)
            samples.append((time.perf_counter_ns() - t0) / iters / 1e3)
    parameters = sum(p.numel() for p in pol.parameters())
    return {"parameters": int(parameters), "parameter_bytes_fp32": int(parameters * 4),
            "forward_us_per_120_users": float(np.median(samples)),
            "forward_us_p95_across_repeats": float(np.percentile(samples, 95)),
            "coordination_vector_floats": 64 if cfg["km3"] else 0,
            "coordination_bytes_float32_per_step": 256 if cfg["km3"] else 0,
            "km2_gate": bool(cfg.get("km2_gate", cfg["km2"]))}


if __name__ == "__main__":
    results = {a: profile(a) for a in VARIANTS}
    out = {"protocol": {"hardware": "local CPU; one PyTorch thread", "input": "M=12, N=120",
                        "measurement": "policy forward only; excludes environment, networking and MAC scheduling",
                        "coordination_assumption": "one float32 64-dimensional aggregate broadcast when KM3 is active"},
           "results": results}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    for a, v in results.items():
        print(a, v)
