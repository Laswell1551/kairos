"""Turnkey: training JSONs -> paper-ready LaTeX rows for the main results table.

After a full-scale run (run_fullscale.py -> full_*.json) or any campaign
(run_*.json), this prints mean+-std rows you paste directly into tbl:main. Real
measurements only; if a method is missing it is simply omitted (never invented).

Usage:  python fill_tables.py [full|run]   (default: full)
"""
import glob, json, os, sys
import numpy as np
from collections import defaultdict

LABEL = {"kairos": r"\textbf{KAIROS (ours)}", "a2c": "MAPPO", "ippo": "IPPO",
         "ga_marl": "GA-MARL", "lyap_marl": "Lyapunov-MARL", "vdn": "VDN",
         "mf_marl": "Mean-Field MARL", "kairos_lyap": r"\textbf{KAIROS+drift}",
         "wo_km1": r"\ w/o KM1", "wo_km2": r"\ w/o KM2", "wo_km3": r"\ w/o KM3"}
ORDER = ["kairos", "a2c", "ippo", "ga_marl", "lyap_marl", "vdn", "mf_marl",
         "wo_km1", "wo_km2", "wo_km3"]
K = 4  # average over the last K evaluations to reduce noise


def main():
    prefix = sys.argv[1] if len(sys.argv) > 1 else "full"
    d = os.path.dirname(os.path.abspath(__file__))
    runs = defaultdict(list)
    for f in glob.glob(os.path.join(d, f"{prefix}_*_s*.json")):
        r = json.load(open(f))
        runs[r["algo"]].append(r["hist"])
    if not runs:
        raise SystemExit(f"no {prefix}_*.json found in {d} — run run_fullscale.py first")

    def stat(hists, key):
        vals = [np.mean([e[key] for e in h[-K:]]) for h in hists]
        return np.mean(vals), np.std(vals)

    print("% ===== paste into Table tbl:main (real measurements; mean+-std over seeds) =====")
    print("% Method & Throughput & Latency & Energy & Fairness & Switch(%) \\\\")
    have = [m for k in ("throughput", "latency", "energy", "fairness", "switch")
            for m in [k] if any(k in h[0] for hist in runs.values() for h in hist)]
    for a in ORDER:
        if a not in runs:
            continue
        cells = []
        for key in ("throughput", "latency", "energy", "fairness", "switch"):
            if any(key in h[0] for h in runs[a]):
                m, s = stat(runs[a], key)
                cells.append(f"{m:.2f}$\\pm${s:.2f}" if key != "switch" else f"{m:.2f}")
            else:
                cells.append("--")
        print(f"{LABEL[a]} & " + " & ".join(cells) + r" \\")
    print(f"% (averaged over last {K} evals; {sum(len(v) for v in runs.values())} runs, "
          f"{len(runs)} methods)")


if __name__ == "__main__":
    main()
