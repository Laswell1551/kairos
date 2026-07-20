"""Regenerate the headline results from the SEEDED campaign, with a regression guard.

Produces:
  (1) a REGRESSION CHECK that fails loudly if any two methods produced identical
      results -- this is the exact defect that went unnoticed before, when `ippo`
      and `vdn` were registered with the same config and reported as two different
      published baselines;
  (2) Table  tbl:main   -- per-method utility/throughput/latency/fairness/switch + sigma;
  (3) Table  tbl:maineff -- the 2^3 main effects and interactions;
  (4) a seeded-vs-unseeded comparison, so the change from the old numbers is explicit.

  SD_ROOT=... python make_results_eswa.py
"""
import glob, json, os, sys, hashlib
import itertools
import numpy as np
from collections import defaultdict

K = 4                       # aggregate over the last K evaluations, as before
DIR = os.path.dirname(os.path.abspath(__file__))
CELLS = {"a2c": (0, 0, 0), "km1_only": (1, 0, 0), "km2_only": (0, 1, 0), "mf_marl": (0, 0, 1),
         "wo_km3": (1, 1, 0), "wo_km2": (1, 0, 1), "wo_km1": (0, 1, 1), "kairos": (1, 1, 1)}
LABEL = {
    "kairos": r"\textbf{KAIROS \,(1/1/1)}", "wo_km2": "KM1+KM3 \\,(1/0/1)",
    "wo_km1": "KM2+KM3 \\,(0/1/1)", "mf_marl": "KM3 only \\,(0/0/1)",
    "km2_only": "KM2 only \\,(0/1/0)", "km1_only": "KM1 only \\,(1/0/0)",
    "wo_km3": "KM1+KM2 \\,(1/1/0)", "a2c": "A2C (black-box) \\,(0/0/0)",
    "qmix": "QMIX", "vdn": "VDN", "mappo": "MAPPO", "ippo": "IPPO",
    "ga_marl": "GA-MARL \\,(graph attn.)", "lyap_marl": "Lyapunov-MARL",
    "bc_only": r"\emph{BC warm-start only (no RL)}",
}


def load(prefix="full"):
    runs = defaultdict(dict)
    for f in glob.glob(os.path.join(DIR, f"{prefix}_*_s*.json")):
        d = json.load(open(f))
        runs[d["algo"]][d.get("seed", int(f.split("_s")[-1].split(".")[0]))] = d["hist"]
    return runs


def agg(hist, key):
    return float(np.mean([e[key] for e in hist[-K:]]))


def series(runs, a, key="reward"):
    return [agg(runs[a][s], key) for s in sorted(runs[a])]


# ---------------------------------------------------------------- 1. REGRESSION GUARD
def regression_check(runs):
    print("=" * 78)
    print("1. REGRESSION CHECK -- no two methods may produce identical results")
    print("   (the original bug: `ippo` and `vdn` were the same config, reported twice)")
    print("=" * 78)
    sig = {a: hashlib.md5(json.dumps([round(x, 6) for x in series(runs, a)]).encode()).hexdigest()[:10]
           for a in runs}
    bad = []
    for a, b in itertools.combinations(sorted(runs), 2):
        if sig[a] == sig[b]:
            bad.append((a, b))
    for a in sorted(runs):
        print(f"   {a:12s} n={len(runs[a]):2d}  fingerprint={sig[a]}")
    if bad:
        print("\n   *** FAIL: identical result vectors ***")
        for a, b in bad:
            print(f"       {a}  ==  {b}")
        return False
    print(f"\n   PASS: all {len(runs)} methods produce distinct results.")
    return True


# ------------------------------------------------------------------- 2. MAIN TABLE
def main_table(runs):
    print("\n" + "=" * 78)
    print("2. Table tbl:main  (median over seeds; sigma = across-seed std of utility)")
    print("=" * 78)
    order = ["kairos", "wo_km2", "wo_km1", "mf_marl", "qmix", "km2_only", "mappo",
             "ga_marl", "vdn", "lyap_marl", "a2c", "km1_only", "wo_km3", "ippo", "bc_only"]
    print(f"{'method':28s} {'util':>7} {'thrpt':>7} {'lat':>6} {'fair':>6} {'sw%':>5} {'sigma':>6}")
    for a in order:
        if a not in runs:
            continue
        u = series(runs, a, "reward")
        row = (f"{a:28s} {np.median(u):7.1f} {np.median(series(runs,a,'throughput')):7.1f} "
               f"{np.median(series(runs,a,'latency')):6.1f} {np.median(series(runs,a,'fairness')):6.3f} "
               f"{np.median(series(runs,a,'switch')):5.2f} {np.std(u):6.1f}")
        print(row)

    print("\n% ---- LaTeX rows for tbl:main ----")
    for a in order:
        if a not in runs:
            continue
        u = series(runs, a, "reward")
        print(f"{LABEL[a]} & {np.median(u):.1f} & {np.median(series(runs,a,'throughput')):.1f} & "
              f"{np.median(series(runs,a,'latency')):.1f} & {np.median(series(runs,a,'fairness')):.3f} & "
              f"{np.median(series(runs,a,'switch')):.2f} & {np.std(u):.1f} \\\\")


# ------------------------------------------------------------------ 3. MAIN EFFECTS
def main_effects(runs):
    from scipy.stats import wilcoxon
    print("\n" + "=" * 78)
    print("3. Table tbl:maineff  (2^3 factorial: paired main effects + interactions)")
    print("=" * 78)
    have = [c for c in CELLS if c in runs]
    if len(have) < 8:
        print(f"   only {len(have)}/8 cells present -- skipping"); return
    seeds = sorted(set.intersection(*[set(runs[c]) for c in CELLS]))
    print(f"   8/8 cells, {len(seeds)} common seeds\n")
    U = {CELLS[c]: np.array([agg(runs[c][s], "reward") for s in seeds]) for c in CELLS}

    def boot(d, n=10000):
        rng = np.random.default_rng(0)
        bs = [np.mean(rng.choice(d, len(d))) for _ in range(n)]
        return np.percentile(bs, 2.5), np.percentile(bs, 97.5)

    def cliff(x):
        return float(np.mean(np.sign(x)))

    raw = {}
    for i, name in enumerate(["KM1 (low-rank)", "KM2 (gate)", "KM3 (mean-field)"]):
        diffs = []
        for cell in CELLS.values():
            if cell[i] == 0:
                on = tuple(1 if j == i else cell[j] for j in range(3))
                diffs.append(U[on] - U[cell])
        d = np.concatenate(diffs)
        lo, hi = boot(d)
        p = wilcoxon(d).pvalue
        raw[name] = (np.mean(d), lo, hi, cliff(d), p)

    ps = sorted((v[4], k) for k, v in raw.items())
    holm = {}
    for r, (p, k) in enumerate(ps):
        holm[k] = min(1.0, max(p * (3 - r), max([holm[kk] for _, kk in ps[:r]], default=0)))
    print("   Prior              effect      95% CI          Cliff d   Holm p")
    for k, (m, lo, hi, cd, p) in raw.items():
        print(f"   {k:18s} {m:+7.1f}  [{lo:+6.1f},{hi:+6.1f}]   {cd:+.2f}   {holm[k]:.3f}"
              f"{'  SIGNIF' if holm[k] < 0.05 else ''}")

    print("\n   Interactions (Wilcoxon):")
    for (i, ni), (j, nj) in itertools.combinations(enumerate(["KM1", "KM2", "KM3"]), 2):
        d = []
        for cell in CELLS.values():
            if cell[i] == 0 and cell[j] == 0:
                oi = tuple(1 if k == i else cell[k] for k in range(3))
                oj = tuple(1 if k == j else cell[k] for k in range(3))
                ob = tuple(1 if k in (i, j) else cell[k] for k in range(3))
                d.append((U[ob] - U[oi]) - (U[oj] - U[cell]))
        d = np.concatenate(d)
        lo, hi = boot(d)
        print(f"   {ni}x{nj}: {np.mean(d):+7.1f}  [{lo:+6.1f},{hi:+6.1f}]  p={wilcoxon(d).pvalue:.2f}")


# ------------------------------------------------------- 4. SEEDED vs UNSEEDED
def compare_unseeded(runs):
    old_dir = os.path.join(DIR, "_unseeded_original")
    if not os.path.isdir(old_dir):
        return
    old = defaultdict(dict)
    for f in glob.glob(os.path.join(old_dir, "full_*_s*.json")):
        d = json.load(open(f))
        old[d["algo"]][d.get("seed", 0)] = d["hist"]
    print("\n" + "=" * 78)
    print("4. SEEDED (new) vs UNSEEDED (published) -- how much did the fix move things?")
    print("=" * 78)
    print(f"{'method':12s} {'published':>10} {'seeded':>10} {'delta':>8}")
    for a in sorted(set(runs) & set(old)):
        if not old[a]:
            continue
        o = float(np.median([agg(h, "reward") for h in old[a].values()]))
        n = float(np.median(series(runs, a)))
        print(f"{a:12s} {o:10.1f} {n:10.1f} {n-o:+8.1f}")


EXPECTED = ["kairos", "a2c", "km1_only", "km2_only", "mf_marl", "wo_km1", "wo_km2", "wo_km3",
            "ga_marl", "lyap_marl", "mappo", "ippo", "vdn", "qmix", "bc_only"]


def freshness_guard(runs):
    """Refuse to report numbers computed on a half-finished campaign.

    Mixing freshly-seeded cells with leftover unseeded ones silently produces
    plausible-looking main effects that are simply wrong -- which is exactly how the
    duplicated-baseline defect survived review. Fail closed instead.
    """
    log = os.path.join(DIR, "campaign_seeded.log")
    complete = os.path.exists(log) and "ALL DONE" in open(log, encoding="utf-8", errors="replace").read()
    missing = [a for a in EXPECTED if len(runs.get(a, {})) < 10]
    if complete and not missing:
        print("FRESHNESS GUARD: pass -- campaign reports ALL DONE and all "
              f"{len(EXPECTED)} methods have 10 seeds.\n")
        return True
    print("=" * 78)
    print("FRESHNESS GUARD: *** REFUSING TO REPORT ***")
    print("=" * 78)
    if not complete:
        n = sum(1 for _ in open(log, errors="replace") if _.startswith("[")) if os.path.exists(log) else 0
        print(f"   campaign_seeded.log has no 'ALL DONE' marker ({n}/140 runs finished).")
    if missing:
        print("   methods without 10 seeds (or still holding stale pre-seed data):")
        for a in missing:
            print(f"     {a:12s} n={len(runs.get(a, {}))}")
    print("\n   Any table produced now would mix seeded and unseeded runs. Wait for the")
    print("   campaign to finish, then re-run this script.")
    return False


if __name__ == "__main__":
    runs = load()
    if not freshness_guard(runs) and "--force" not in sys.argv:
        sys.exit(2)
    ok = regression_check(runs)
    main_table(runs)
    try:
        main_effects(runs)
    except Exception as e:
        print(f"\n(main effects skipped: {e})")
    compare_unseeded(runs)
    if not ok:
        sys.exit(1)
