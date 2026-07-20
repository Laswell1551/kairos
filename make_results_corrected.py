"""Analyse the CORRECTED campaign (channel visible, seeded, real baselines).

The decisive question: with the channel actually observable and a strong (PPO) backbone,
do any of the three structural priors still earn their place? The A2C factorial is run
alongside as the backbone contrast -- if a prior is large on A2C and ~0 on PPO, then it
was compensating for a weak learner rather than exploiting problem structure.
"""
import glob, json, os, sys, hashlib, itertools
import numpy as np
from collections import defaultdict
from scipy.stats import wilcoxon

DIR = os.path.dirname(os.path.abspath(__file__))
K = 4

PPO_CELLS = {"ppo_none": (0,0,0), "ppo_km1": (1,0,0), "ppo_km2": (0,1,0), "ppo_km3": (0,0,1),
             "ppo_km12": (1,1,0), "ppo_km13": (1,0,1), "ppo_km23": (0,1,1), "ppo_kairos": (1,1,1)}
A2C_CELLS = {"a2c": (0,0,0), "km1_only": (1,0,0), "km2_only": (0,1,0), "mf_marl": (0,0,1),
             "wo_km3": (1,1,0), "wo_km2": (1,0,1), "wo_km1": (0,1,1), "kairos": (1,1,1)}
BASELINES = ["ippo", "vdn", "qmix", "ga_marl", "lyap_marl"]


def load(tag):
    runs = defaultdict(dict)
    for f in glob.glob(os.path.join(DIR, f"{tag}_*_s*.json")):
        d = json.load(open(f))
        runs[d["algo"]][d["seed"]] = d["hist"]
    return runs


def agg(h, key="reward"):
    return float(np.mean([e[key] for e in h[-K:]]))


def ser(runs, a, key="reward"):
    return [agg(runs[a][s], key) for s in sorted(runs[a])]


def boot(d, n=10000):
    rng = np.random.default_rng(0)
    bs = [np.mean(rng.choice(d, len(d))) for _ in range(n)]
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def effects(runs, CELLS, label):
    have = [c for c in CELLS if c in runs and len(runs[c]) == 10]
    if len(have) < 8:
        print(f"  {label}: only {len(have)}/8 cells -- SKIP"); return None
    seeds = sorted(set.intersection(*[set(runs[c]) for c in CELLS]))
    U = {CELLS[c]: np.array([agg(runs[c][s]) for s in seeds]) for c in CELLS}
    out, raw = {}, {}
    for i, nm in enumerate(["KM1 (low-rank)", "KM2 (gate)", "KM3 (mean-field)"]):
        d = np.concatenate([U[tuple(1 if j == i else c[j] for j in range(3))] - U[c]
                            for c in CELLS.values() if c[i] == 0])
        lo, hi = boot(d)
        raw[nm] = (float(np.mean(d)), lo, hi, float(np.mean(np.sign(d))), wilcoxon(d).pvalue)
    ps = sorted((v[4], k) for k, v in raw.items())
    holm = {}
    for r, (p, k) in enumerate(ps):
        holm[k] = min(1.0, max(p * (3 - r), max([holm[kk] for _, kk in ps[:r]], default=0)))
    print(f"\n  --- {label} ---")
    print(f"  {'prior':18s} {'effect':>8} {'95% CI':>18} {'Cliff d':>8} {'Holm p':>8}")
    for k, (m, lo, hi, cd, p) in raw.items():
        sig = "  ** SIGNIFICANT" if holm[k] < 0.05 else "     n.s."
        print(f"  {k:18s} {m:+8.1f}  [{lo:+6.1f},{hi:+6.1f}]  {cd:+8.2f} {holm[k]:8.3f}{sig}")
        out[k] = (m, holm[k])
    return out


def greedy_ref():
    """Greedy scored on each run seed's OWN held-out scenarios (greedy_ref.py).

    The old table compared every method against the constant 92.5 -- greedy on a single
    scenario (env seed 0). The learners are scored on five held-out scenarios that differ
    per run seed and vary in difficulty from 73.3 to 113.4, so the constant was the wrong
    quantity and, averaging 96.6 on the real held-out distribution, a flattering one.
    Comparing seed s against greedy on seed s's own scenarios is both correct and paired.
    """
    p = os.path.join(DIR, "greedy_ref.json")
    if not os.path.exists(p):
        print("greedy_ref.json missing -- run `python greedy_ref.py` first")
        sys.exit(2)
    return {int(k): v for k, v in json.load(open(p)).items()}


if __name__ == "__main__":
    runs = load("final")
    expected = list(PPO_CELLS) + BASELINES + list(A2C_CELLS)
    missing = [a for a in expected if len(runs.get(a, {})) < 10]

    # BOTH logs, not just the first. run_km2_rerun.py OVERWRITES final_<algo>_s<seed>.json for
    # the eight KM2-bearing cells once change-aware learning was implemented; between the main
    # campaign's ALL DONE and the re-run's ALL DONE, half those files are the old KM2 and half
    # the new one. Analysing that window silently mixes two different definitions of KM2.
    # The sentinel is a LINE BEGINNING with the completion marker, not the substring anywhere
    # in the file: these logs open with a "waiting for ... " line that mentions the marker.
    def done(f):
        p = os.path.join(DIR, f)
        return os.path.exists(p) and any(
            l.startswith("ALL DONE") for l in open(p, errors="replace").read().splitlines())

    logs = {"the main campaign": "campaign_final.log", "the KM2 re-run": "campaign_km2.log"}
    unfinished = [k for k, f in logs.items() if not done(f)]
    if missing or unfinished:
        print("FRESHNESS GUARD: REFUSING -- results are not a single coherent campaign")
        for a in missing:
            print(f"   {a}: n={len(runs.get(a, {}))}")
        for k in unfinished:
            print(f"   {k}: has not printed ALL DONE")
        sys.exit(2)
    print(f"FRESHNESS GUARD: pass ({len(expected)} methods x 10 seeds, both campaigns ALL DONE)\n")

    # regression guard -------------------------------------------------------
    sig = {a: hashlib.md5(json.dumps([round(x, 6) for x in ser(runs, a)]).encode()).hexdigest()[:8]
           for a in runs}
    dupes = [(a, b) for a, b in itertools.combinations(sorted(runs), 2) if sig[a] == sig[b]]
    print("REGRESSION CHECK (no two methods may be identical): "
          + ("PASS" if not dupes else f"FAIL {dupes}"))

    print("\n" + "=" * 76)
    print("MAIN EFFECTS -- channel VISIBLE, 10 seeds")
    print("=" * 76)
    ppo = effects(runs, PPO_CELLS, "PPO backbone  (the strong, standard learner)")
    a2c = effects(runs, A2C_CELLS, "A2C backbone  (what the paper used)")

    if ppo and a2c:
        print("\n  --- BACKBONE CONTRAST: does the prior survive a strong backbone? ---")
        print(f"  {'prior':18s} {'on A2C':>10} {'on PPO':>10}   verdict")
        for k in ppo:
            ea, pa = a2c[k]; ep, pp = ppo[k]
            v = ("survives" if pp < 0.05 else
                 "DIES on a strong backbone" if pa < 0.05 else "null on both")
            print(f"  {k:18s} {ea:+10.1f} {ep:+10.1f}   {v}")

    # ---- the table, scored against greedy on the SAME held-out scenarios ---------------
    G = greedy_ref()
    gu = [G[s]["reward"] for s in sorted(G)]

    print("\n" + "=" * 88)
    print("TABLE -- all methods (median over 10 seeds)")
    print("  `beat` = seeds beating greedy ON THAT SEED'S OWN held-out scenarios (paired, /10)")
    print("  `p`    = paired Wilcoxon of (method - greedy) over the 10 seeds")
    print("=" * 88)
    order = (sorted(PPO_CELLS, key=lambda a: -np.median(ser(runs, a)))
             + sorted(BASELINES, key=lambda a: -np.median(ser(runs, a)))
             + sorted(A2C_CELLS, key=lambda a: -np.median(ser(runs, a))))
    grp = {**{a: "PPO fact" for a in PPO_CELLS}, **{a: "baseline" for a in BASELINES},
           **{a: "A2C fact" for a in A2C_CELLS}}
    if "bc_only" in runs and len(runs["bc_only"]) == 10:
        order.append("bc_only")                       # warm-start with zero RL: the floor
        grp["bc_only"] = "reference"

    print(f"{'method':12s} {'group':9s} {'util':>7} {'sigma':>6} {'thrpt':>7} {'sw%':>6} "
          f"{'beat':>5} {'p':>7}")
    print(f"{'greedy':12s} {'reference':9s} {np.median(gu):7.1f} {np.std(gu):6.1f} "
          f"{np.median([G[s]['throughput'] for s in sorted(G)]):7.1f} "
          f"{np.median([G[s]['switch'] for s in sorted(G)]):6.2f} {'--':>5} {'--':>7}")
    for a in order:
        seeds = sorted(runs[a])
        u = np.array(ser(runs, a))
        d = u - np.array([G[s]["reward"] for s in seeds])          # paired: same scenarios
        p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        print(f"{a:12s} {grp[a]:9s} {np.median(u):7.1f} {np.std(u):6.1f} "
              f"{np.median(ser(runs,a,'throughput')):7.1f} {np.median(ser(runs,a,'switch')):6.2f} "
              f"{int((d > 0).sum()):5d} {p:7.3f}")
