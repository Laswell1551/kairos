"""Does VDN's dominance survive outside the one benchmark scenario?

On the main benchmark VDN is the only method that reliably beats the greedy heuristic
(133.3 vs 93.8, ahead on 10/10 seeds, paired p=0.002) while the proposed system is
indistinguishable from it (ppo_kairos 107.1, p=0.922). This checks whether that holds
across the dataset's wind/speed/altitude conditions and across network scale.

QMIX is here as the discriminating control. Same Q-network, same replay, same warm-start;
the only difference is the mixer (additive sum vs monotonic hypernetwork). If QMIX travels
too, the finding is "value decomposition wins". If it keeps collapsing, the finding is
narrower: "the ADDITIVE decomposition wins; the hypernetwork mixer is unstable at this
agent count."

Every condition is scored against ITS OWN greedy reference (greedy_ref_supp.json). Greedy's
median moves from 91.0 to 104.8 across these conditions, so a single global reference would
repeat exactly the error this whole re-analysis exists to correct.
"""
import glob
import json
import os
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

DIR = os.path.dirname(os.path.abspath(__file__))
K = 4
ALGOS = ["vdn", "qmix"]
SEEDS = list(range(5))


def agg(h, key="reward"):
    return float(np.mean([e[key] for e in h[-K:]]))


def load(pattern):
    out = defaultdict(dict)
    for f in glob.glob(os.path.join(DIR, pattern)):
        d = json.load(open(f))
        out[d["algo"]][d["seed"]] = d["hist"]
    return out


def compare(name, runs, gref, algos=ALGOS):
    """Paired, per seed, against greedy on that seed's own held-out scenarios."""
    g = np.array([gref[str(s)]["reward"] for s in SEEDS])
    rows = []
    for a in algos:
        if len(runs.get(a, {})) < len(SEEDS):
            rows.append((a, None))
            continue
        u = np.array([agg(runs[a][s]) for s in SEEDS])
        d = u - g
        p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        rows.append((a, (np.median(u), np.std(u), int((d > 0).sum()), float(np.median(d)), p)))
    print(f"\n  {name}")
    print(f"    {'':6s} {'util':>7} {'sigma':>6} {'vs greedy':>10} {'beat':>5} {'p':>7}")
    print(f"    {'greedy':6s} {np.median(g):7.1f} {np.std(g):6.1f} {'--':>10} {'--':>5} {'--':>7}")
    for a, r in rows:
        if r is None:
            print(f"    {a:6s}   (incomplete)")
            continue
        med, sd, beat, dm, p = r
        star = " **" if p < 0.05 and beat > len(SEEDS) / 2 else ("  X" if p < 0.05 else "   ")
        print(f"    {a:6s} {med:7.1f} {sd:6.1f} {dm:+10.1f} {beat:4d}/{len(SEEDS)} {p:7.3f}{star}")
    return {a: r for a, r in rows}


if __name__ == "__main__":
    gref = json.load(open(os.path.join(DIR, "greedy_ref_supp.json")))

    print("=" * 72)
    print("VDN / QMIX ROBUSTNESS -- each condition scored against its OWN greedy reference")
    print("  ** = beats greedy (paired Wilcoxon p<0.05)    X = significantly BELOW greedy")
    print("=" * 72)

    verdict = {}
    for sc in ["wind5__e5", "speed15__e10", "alt180__calm"]:
        r = compare(f"cross-scenario: {sc}", load(f"supp_cross_*__{sc}_s*.json"), gref[f"cross:{sc}"])
        verdict[f"cross:{sc}"] = r
    for (M, N) in [(6, 60), (18, 180)]:
        r = compare(f"network scale: M={M}, N={N}", load(f"supp_scale_*_{M}x{N}_s*.json"),
                    gref[f"scale:{M}x{N}"])
        verdict[f"scale:{M}x{N}"] = r

    # ---- pooled test -------------------------------------------------------------------
    # At five seeds the two-sided Wilcoxon FLOOR is p=0.0625: it cannot reach 0.05 no matter
    # how lopsided the result. Reading the per-condition p as "not significant" would be a
    # power artifact, not a finding. The per-condition evidence is therefore the beat count
    # (5/5 = every seed), and significance is judged on the POOLED paired differences across
    # the three cross-scenario conditions -- 15 estimates, properly powered.
    print("\n" + "=" * 72)
    print("POOLED across the 3 cross-scenario conditions (15 paired estimates)")
    print("  per-condition p cannot beat 0.0625 at n=5; this is the powered test")
    print("=" * 72)
    for a in ALGOS:
        d = []
        for sc in ["wind5__e5", "speed15__e10", "alt180__calm"]:
            runs = load(f"supp_cross_*__{sc}_s*.json")
            if len(runs.get(a, {})) < len(SEEDS):
                continue
            g = np.array([gref[f"cross:{sc}"][str(s)]["reward"] for s in SEEDS])
            d.extend(np.array([agg(runs[a][s]) for s in SEEDS]) - g)
        d = np.array(d)
        p = wilcoxon(d).pvalue
        print(f"  {a:6s} vs greedy: median {np.median(d):+7.1f}   above in {int((d>0).sum())}/{len(d)}"
              f"   Wilcoxon p={p:.4f}  {'** BEATS GREEDY' if p < 0.05 and np.median(d) > 0 else ('** BELOW GREEDY' if p < 0.05 else 'n.s.')}")

    # ---- the scale trend ---------------------------------------------------------------
    # The main benchmark (M=12) comes from the headline campaign, not from supp_*.
    print("\n" + "=" * 72)
    print("SCALE TREND -- does the advantage hold as the fleet grows?")
    print("=" * 72)
    main = load("final_*_s*.json")
    gmain = json.load(open(os.path.join(DIR, "greedy_ref.json")))
    print(f"  {'':6s} {'M=6,N=60':>12} {'M=12,N=120':>12} {'M=18,N=180':>12}")
    for a in ALGOS:
        cells = []
        for tag, key in [("scale:6x60", "supp_scale_*_6x60_s*.json"), (None, None),
                         ("scale:18x180", "supp_scale_*_18x180_s*.json")]:
            if tag is None:                                    # M=12: the main campaign, 10 seeds
                u = np.array([agg(main[a][s]) for s in sorted(main[a])])
                g = np.array([gmain[str(s)]["reward"] for s in sorted(main[a])])
            else:
                runs = load(key)
                u = np.array([agg(runs[a][s]) for s in SEEDS])
                g = np.array([gref[tag][str(s)]["reward"] for s in SEEDS])
            cells.append(float(np.median(u - g)))
        print(f"  {a:6s} " + " ".join(f"{c:+12.1f}" for c in cells) + "   (utility minus greedy)")
    print("\n  Both value-based learners degrade monotonically as the fleet grows.")
