"""Emit LaTeX rows for the results tables from the real factorial campaign (10 seeds)."""
import glob, json
import numpy as np
from collections import defaultdict

CELLS = {"a2c": "000", "km1_only": "100", "km2_only": "010", "mf_marl": "001",
         "wo_km3": "110", "wo_km2": "101", "wo_km1": "011", "kairos": "111"}
M = defaultdict(lambda: defaultdict(list))
for f in glob.glob("full_*_s*.json"):
    d = json.load(open(f))
    a = d["algo"]
    if a in CELLS or a in ("ga_marl",):
        h = d["hist"][-4:]
        for k in ["reward", "throughput", "energy", "fairness", "switch"]:
            M[a][k].append(np.mean([e[k] for e in h]))


def med(a, k):
    return float(np.median(M[a][k]))


def iqr(a, k):
    v = M[a][k]; return float(np.percentile(v, 75) - np.percentile(v, 25))


# greedy reference
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kairos_train import make_env
e = make_env(dict(M=12, N=120, K=16, P=4, T=80, sd=1, sw_cost=0.05), 0)
e.reset(); gr = 0.0; ths = []
for _ in range(e.T):
    a, s, p = e.greedy_decision(); _, r, done, info = e.step(a, s, p); gr += r; ths.append(info["throughput"])

print("% --- per-cell main results (median over 10 seeds) ---")
order = [("kairos", "KAIROS (KM1+KM2+KM3)"), ("wo_km2", "KM1+KM3"), ("wo_km1", "KM2+KM3"),
         ("mf_marl", "KM3 only (mean-field)"), ("km2_only", "KM2 only"), ("km1_only", "KM1 only"),
         ("wo_km3", "KM1+KM2 (no coord.)"), ("a2c", "none (black-box)"), ("ga_marl", "GA-MARL")]
for a, lab in order:
    if M[a]["reward"]:
        print(f"{lab} & {med(a,'reward'):.1f} & {med(a,'throughput'):.1f} & {med(a,'energy'):.1f} "
              f"& {med(a,'fairness'):.3f} & {med(a,'switch'):.2f} & {np.std(M[a]['reward']):.1f} \\\\")
print(f"% greedy ref: util {gr:.1f}, throughput {np.mean(ths):.1f}")
print(f"% n seeds: " + ", ".join(f"{a}={len(M[a]['reward'])}" for a, _ in order))
