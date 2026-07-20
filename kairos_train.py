"""Real trainer for KAIROS + recent-baseline reimplementations on the UAV env (PyTorch).

Parameter-shared per-user factorized policy (assoc/sub/pwr) with per-user advantage
(CTDE central critic OR IPPO per-user critic). Toggles select the method:
  kairos    : km1,km2,km3
  a2c     : black-box, central critic
  ippo      : black-box, per-user critic (independent learners)
  ga_marl   : graph-attention policy (our reimpl. of graph-attention MARL, 2024)
  lyap_marl : drift-plus-penalty reward (our reimpl. of Lyapunov-DRL, 2025)
  wo_km{1,2,3}: ablations
All baselines are OUR reimplementations in a common framework, trained under the same
budget; numbers are measured, not copied from the original papers and not fabricated.
"""
import argparse, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from env import UAVSchedulingEnv
torch.set_num_threads(4)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def feats(env, obs):
    ch = obs["chan_obs"]; dem = obs["demand"][:, None]       # ch: (N, M*K) high-dim low-rank channel
    tod = np.tile(obs["tod"], (env.N, 1)); pa, ps, pp = obs["prev"]
    oh = lambda x, k: np.eye(k)[np.clip(x, 0, k - 1)]
    prev = np.concatenate([oh(pa, env.M), oh(ps, env.K), oh(pp, env.P)], 1)
    return np.concatenate([ch, dem, tod, prev], 1).astype(np.float32)


class Policy(nn.Module):
    """Knowledge-driven policy. Structural knowledge is injected as ADDITIVE global
    coordination context on a mean-field backbone (not as subtractive constraints):
      KM1 -> low-rank global channel context; KM3 -> global demand/hotspot context;
      KM2 -> change gate (signaling economy). Each enriches the per-user features."""
    def __init__(s, M, K, P, F_in, chan_dim, hid=64, r=8, cfg=None):
        super().__init__()
        s.M, s.K, s.P, s.cfg, s.cd = M, K, P, cfg, chan_dim
        s.trunk = nn.Sequential(nn.Linear(F_in, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh())
        s.use_mf = bool(cfg["km3"])                                        # KM3: mean-field coordination (from demand concentration, Obs.3)
        if cfg["km1"]:                                                     # KM1: low-rank channel context
            s.km1_enc = nn.Linear(chan_dim, r)
            s.km1_dec = nn.Linear(r, chan_dim)
            s.km1_ctx = nn.Linear(r, hid)
        s.attn = nn.MultiheadAttention(hid, 2, batch_first=True) if cfg.get("attn") else None
        # The agent controls ASSOCIATION and POWER only. It used to emit a third,
        # sub-channel action as well -- but env.step() overwrites it immediately
        # (`sub = self._assign_sub(assoc, dem)`; the MAC layer assigns resource blocks).
        # That head's output was therefore discarded, while its log-probability still
        # entered the policy gradient as a term uncorrelated with the reward -- pure
        # variance, injected into the shared trunk -- and consumed a third of the
        # behaviour-cloning loss. Removing it also aligns the action space with the
        # value-based baselines (VDN/QMIX), which never had it, so the comparison is
        # like-for-like.
        s.h_assoc, s.h_pwr = nn.Linear(hid, M), nn.Linear(hid, P)
        # `km2` remains the legacy switch (gate + weighting together).  The two
        # explicit switches make its action and optimisation components separately
        # testable without changing any existing factorial cell.
        s.h_gate = nn.Linear(hid, 1) if cfg.get("km2_gate", cfg["km2"]) else None
        if s.h_gate is not None:
            s.h_gate.bias.data.fill_(1.0)

    def forward(s, x):
        recon = torch.tensor(0.0)
        z = s.trunk(x)                                                     # (B,N,hid)
        if s.use_mf:                                                       # KM3: mean-field coordination
            z = z + z.mean(1, keepdim=True)
        if s.cfg["km1"]:                                                   # KM1: low-rank global channel context
            ch = x[..., :s.cd]
            c = s.km1_enc(ch); recon = F.mse_loss(s.km1_dec(c), ch)
            z = z + s.km1_ctx(c.mean(1, keepdim=True))
        if s.attn is not None:
            z = z + s.attn(z, z, z)[0]
        logits = (s.h_assoc(z), s.h_pwr(z))                     # (association, power)
        gate = torch.sigmoid(s.h_gate(z)) if s.h_gate is not None else None
        return logits, gate, recon


class Critic(nn.Module):
    def __init__(s, F_in, hid, ctde):
        super().__init__()
        s.ctde = ctde
        din = F_in * 2 if ctde else F_in
        s.v = nn.Sequential(nn.Linear(din, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, 1))

    def forward(s, x):                                        # x: (1,N,F)
        if s.ctde:
            g = torch.cat([x.mean(1), x.max(1).values], -1)  # (1,2F)
            return s.v(g).squeeze(-1).expand(x.shape[1])      # (N,) broadcast central value
        return s.v(x).squeeze(-1)[0]                          # (N,) per-user value


#: KM2's change-aware learning weight, w_i(t) \propto ||m_i(t)||_1 + CW_EPS.
#:
#: Persistent slots -- gate closed, previous association reused -- are redundant; the
#: informative signal sits at the change points. The update is therefore reweighted toward
#: them. This is the second half of KM2 and it was described in the paper but never
#: implemented: every timestep carried equal weight, so the factorial was testing the gate
#: alone while the manuscript attributed the (null) result to the gate AND this.
#:
#: The weights are normalised to mean 1 over the batch. That is not cosmetic. Without it, a
#: cell with KM2 on would carry a different total gradient scale -- i.e. a different effective
#: learning rate -- from a cell with it off, and the factorial's KM2 contrast would be
#: confounded with an optimisation change instead of isolating the prior.
CW_EPS = 0.1


def change_weights(mask, cfg):
    """(T,N) gate draws -> (T,N) loss weights, mean 1."""
    w = mask + cfg.get("cw_eps", CW_EPS)
    return w / w.mean()


def act(pol, x, prev, demand, cfg, greedy=False):
    """Emit (association, power). The sub-channel is assigned by the MAC layer inside
    env.step(), so the agent never chooses it and its log-probability must not enter the
    policy gradient. Also returns the gate draw m (None when KM2 is off), which the
    change-aware weighting needs."""
    logits, gate, recon = pol(x.unsqueeze(0))
    dists = [torch.distributions.Categorical(logits=l[0]) for l in logits]      # assoc, pwr
    prop = [l[0].argmax(-1) if greedy else d.sample() for l, d in zip(logits, dists)]
    logp_prop = torch.stack([d.log_prob(p) for d, p in zip(dists, prop)], -1)   # (N,2)
    ent = sum(d.entropy().mean() for d in dists)
    prev_assoc = torch.as_tensor(prev[0]).to(DEVICE)
    sp = torch.tensor(0.0)
    m = None
    gate_on = cfg.get("km2_gate", cfg["km2"])
    weight_on = cfg.get("km2_weight", cfg["km2"])
    if gate_on:
        g = gate[0][:, 0].clamp(1e-4, 1 - 1e-4)             # (N,) change gate on association
        m = (g > 0.5).float() if greedy else torch.bernoulli(g)
        a_assoc = torch.where(m.bool(), prop[0], prev_assoc)
        logp = (m * (torch.log(g) + logp_prop[:, 0])
                + (1 - m) * torch.log(1 - g)) + logp_prop[:, 1]     # power adapts freely
        sp = g.mean()
    else:
        a_assoc = prop[0]
        logp = logp_prop.sum(-1)                              # (N,)
        # Weight-only KM2 needs an observed change-point indicator but must not
        # alter the action distribution.  Here it is the realised proposed
        # association change relative to the preceding association.
        if weight_on:
            m = (prop[0] != prev_assoc).float()
    N = x.shape[0]
    A = [a_assoc.cpu().numpy(),
         np.zeros(N, dtype=int),                              # placeholder: MAC overwrites it
         prop[1].cpu().numpy()]
    return A, logp, ent, recon, sp, m


def rollout(pol, cri, env, cfg, T):
    obs = env.reset(); prev = obs["prev"]; buf = []; prev_lat = 0.0
    for t in range(T):
        x = torch.tensor(feats(env, obs)).to(DEVICE)
        A, logp, ent, recon, sp, m = act(pol, x, prev, obs["demand"], cfg)
        v = cri(x.unsqueeze(0))
        nobs, r, done, info = env.step(A[0], A[1], A[2])
        if cfg.get("lyap"):                                  # drift-plus-penalty shaping
            r = r - 0.05 * max(0.0, info["latency"] - prev_lat); prev_lat = info["latency"]
        buf.append((x, logp, v, r, recon, sp, ent, m)); prev = A; obs = nobs
        if done: break
    return buf


def bc_pretrain(pol, envs, cfg, steps):
    """Behaviour-cloning warm-start: pre-train the policy heads to imitate the greedy
    per-slot scheduler, so RL fine-tuning starts near a competent policy instead of the
    no-transmit local optimum. Shared by ALL learned methods.

    `envs` is now a POOL of training scenarios, cycled round-robin. Cloning greedy on a
    single scenario merely memorises that layout: it reaches 91.5 there (greedy = 92.5)
    and 42.5 on unseen layouts. Cloning across a distribution forces the policy to learn
    the channel-to-association RULE rather than one layout's answer."""
    if not isinstance(envs, (list, tuple)):
        envs = [envs]
    opt = torch.optim.AdamW(pol.parameters(), lr=1e-3)
    M, K, P = envs[0].M, envs[0].K, envs[0].P
    for it in range(steps):
        env = envs[it % len(envs)]                       # round-robin over training scenarios
        obs = env.reset(); X, TA, TP = [], [], []
        for t in range(cfg["T"]):
            X.append(torch.tensor(feats(env, obs)).to(DEVICE))
            ga, gs, gp = env.greedy_decision()
            TA.append(ga); TP.append(gp)                 # no sub target: the MAC assigns it
            obs, _, done, _ = env.step(ga, gs, gp)
            if done: break
        X = torch.stack(X)                                       # (T,N,F)
        (la, lp), _, recon = pol(X)                              # logits (T,N,{M,P})
        ta = torch.as_tensor(np.array(TA)).long().clamp(0, M - 1).reshape(-1).to(DEVICE)
        tp = torch.as_tensor(np.array(TP)).long().reshape(-1).to(DEVICE)
        loss = F.cross_entropy(la.reshape(-1, M), ta) \
            + F.cross_entropy(lp.reshape(-1, P), tp) + cfg["alpha"] * recon
        opt.zero_grad(); loss.backward(); opt.step()
    return pol


#: How many distinct scheduling scenarios the agent TRAINS on. Previously this was
#: effectively 1: train() built a single env from `seed` and reused it for all 1200
#: updates, while evaluate() scored on make_env(cfg, seed+100..+104) -- five entirely
#: different user layouts, demand weights, trajectories and fading realisations (users
#: ~931 m apart in a 3 km area). Every reported number was therefore a ZERO-SHOT
#: cross-layout transfer score from a policy fitted to one layout, which no learner can
#: do. We measured the consequence directly: behaviour cloning reaches 91.5 on the env it
#: trained on (greedy = 92.5, i.e. a near-perfect clone) and collapses to 42.5 on the five
#: unseen ones -- a 49-point generalisation gap.
#:
#: This interacted catastrophically with the unnormalised channel. Because the channel
#: features were ~1e-10 the policy could not perceive the layout at all, so it COULD NOT
#: overfit to it and was forced into a generic (demand, time, previous-action) rule that
#: happened to transfer. The scaling bug was acting as a regulariser, and it is the only
#: reason the original numbers looked good. Fixing the channel alone removes the
#: regulariser without fixing the split, and everything collapses below the greedy
#: heuristic. Both must be fixed together: the agent has to SEE the channel and has to be
#: trained on a DISTRIBUTION of scenarios so that seeing it pays.
N_TRAIN_ENVS = 32


def train_env_seeds(seed, n=N_TRAIN_ENVS):
    """Training scenarios for run `seed` -- disjoint from eval_env_seeds by construction."""
    return [10_000 + seed * 1_000 + i for i in range(n)]


def eval_env_seeds(seed, n=5):
    """Held-out scenarios. Never seen during training."""
    return [900_000 + seed * 1_000 + i for i in range(n)]


def make_env_pool(cfg, seeds):
    return [make_env(cfg, s) for s in seeds]


def make_env(cfg, seed):
    """Build the scheduling env. With cfg['sd'], drive UAV mobility and ground-user
    demand from the real Urban Drone Traffic Dataset; otherwise use synthetic data."""
    if cfg.get("sd"):
        from sd_data import load_sd
        d = load_sd(scenario=cfg.get("scenario", "baseline__calm"),
                    M=cfg["M"], N=cfg["N"], T=cfg["T"], seed=seed)
        # External-source test: retain the public Urban Drone Traffic demand field
        # but replace only UAV mobility at held-out evaluation with independently
        # recorded public GrapeSLAM telemetry.  Training seeds remain Urban Drone
        # Traffic, so this is an out-of-source mobility transfer rather than a
        # second in-distribution split.
        if cfg.get("eval_mobility") == "grapeslam" and seed >= 900_000:
            from external_mobility import load_grapeslam
            ext = load_grapeslam(M=cfg["M"], T=cfg["T"], seed=seed, target_area=d["area"])
            d = dict(d, traj=ext["traj"], area=ext["area"])
        return UAVSchedulingEnv(M=cfg["M"], N=cfg["N"], K=cfg["K"], P=cfg["P"], T=cfg["T"], seed=seed,
                                sw_cost=cfg.get("sw_cost", 0.05), area=d["area"], traj=d["traj"],
                                user_xy=d["user_xy"], user_w=d["user_w"])
    return UAVSchedulingEnv(M=cfg["M"], N=cfg["N"], K=cfg["K"], P=cfg["P"], T=cfg["T"], seed=seed,
                            sw_cost=cfg.get("sw_cost", 0.05))


def seed_all(seed):
    """Seed EVERY source of randomness, not just the environment.

    Previously `seed` reached only np.random.default_rng inside UAVSchedulingEnv, so it
    controlled the user layout / demand weights / fading but NOT the PyTorch RNG: network
    initialisation and Categorical.sample() exploration were unseeded, and re-running the
    released code produced different numbers every time. Because the utility distribution
    here is strongly bimodal (a run either reaches the good basin or collapses), that made
    per-seed results irreproducible -- the same nominal seed could land in either basin.
    Seeding torch fixes this: runs are now bit-reproducible and independent of thread count.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)


def train(cfg, updates, seed=0):
    seed_all(seed)
    pool = make_env_pool(cfg, train_env_seeds(seed))      # train on a DISTRIBUTION of scenarios
    env0 = pool[0]
    F_in = feats(env0, env0.reset()).shape[1]
    pol = Policy(env0.M, env0.K, env0.P, F_in, env0.M * env0.K, r=cfg["r"], cfg=cfg).to(DEVICE)
    cri = Critic(F_in, 64, cfg["ctde"]).to(DEVICE)
    if cfg.get("warmstart"):
        bc_pretrain(pol, pool, cfg, cfg.get("bc_steps", 200))
    opt = torch.optim.AdamW(list(pol.parameters()) + list(cri.parameters()), lr=cfg.get("lr", 3e-4))
    hist = []
    for u in range(updates):
        env = pool[u % len(pool)]                         # a different scenario each episode
        buf = rollout(pol, cri, env, cfg, cfg["T"])
        R, G, ret = [b[3] for b in buf], 0.0, []
        for r in reversed(R):
            G = r + 0.99 * G; ret.insert(0, G)
        ret = torch.tensor(ret, dtype=torch.float32)             # (T,)
        vals = torch.stack([b[2] for b in buf])                   # (T,N)
        logp = torch.stack([b[1] for b in buf])                   # (T,N)
        adv = ret[:, None] - vals.detach()
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        recon = torch.stack([b[4] for b in buf]).mean()
        sp = torch.stack([b[5] for b in buf]).mean()
        ent = torch.stack([b[6] for b in buf]).mean()
        if cfg.get("km2_weight", cfg["km2"]):                      # KM2: change-aware learning
            w = change_weights(torch.stack([b[7] for b in buf]), cfg)      # (T,N), mean 1
            pol_loss = -(w * logp * adv).sum(1).mean()
            val_loss = 0.5 * (w * (vals - ret[:, None]) ** 2).mean()
        else:                                                      # untouched: bit-identical
            pol_loss = -(logp * adv).sum(1).mean()
            val_loss = 0.5 * F.mse_loss(vals, ret[:, None].expand_as(vals))
        loss = pol_loss + val_loss \
            + cfg["alpha"] * recon + cfg["eta"] * sp - cfg.get("ent_coef", 0.01) * ent
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(list(pol.parameters()) + list(cri.parameters()), cfg.get("clip", 1.0))
        opt.step()
        if (u + 1) % max(1, updates // 20) == 0:
            ev = evaluate(pol, cfg, seed); hist.append({"update": u + 1, **ev})
            print(f"  upd {u+1:4d}  reward={ev['reward']:8.1f}  switch%={ev['switch']:.2f}", flush=True)
    return pol, hist


@torch.no_grad()
def evaluate(pol, cfg, run_seed, eps=5):
    """Score on HELD-OUT scenarios: eval_env_seeds(run_seed), disjoint from the training
    pool by construction. `run_seed` is the run's seed, not an env seed -- callers used to
    pass seed+100 by hand, which silently produced a cross-layout transfer test."""
    keys = ["reward", "throughput", "latency", "energy", "fairness", "switch"]
    agg = {k: [] for k in keys}
    for es in eval_env_seeds(run_seed, eps):
        env = make_env(cfg, es)
        obs = env.reset(); prev = obs["prev"]; acc = {k: 0.0 for k in keys}; n = 0
        for t in range(cfg["T"]):
            x = torch.tensor(feats(env, obs)).to(DEVICE)
            A, *_ = act(pol, x, prev, obs["demand"], cfg, greedy=True)
            obs, r, done, info = env.step(A[0], A[1], A[2])
            acc["reward"] += r; acc["throughput"] += info["throughput"]; acc["latency"] += info["latency"]
            acc["energy"] += info["energy"]; acc["fairness"] += info["fairness"]
            acc["switch"] += 100 * info["switch"] / (2 * env.N); n += 1; prev = A
            if done: break
        for k in keys:
            agg[k].append(acc[k] / n)
    return {k: float(np.mean(agg[k])) for k in keys}


_BB = dict(km1=0, km2=0, km3=0, ctde=1, attn=0, lyap=0)

# NOTE: 'ippo' and 'vdn' used to live here, both registered as dict(_BB, ctde=0) --
# i.e. the SAME configuration, reported as two different published baselines, and
# neither implementing the method it was named after (no clipped PPO surrogate, no
# value decomposition). They have been removed. Faithful implementations of MAPPO,
# IPPO, VDN and QMIX now live in baselines_real.py and are trained by train_real().
PRESETS = {
    "kairos":    dict(km1=1, km2=1, km3=1, ctde=1, attn=0, lyap=0),
    "a2c":       dict(_BB),                       # the 2^3 factorial's all-priors-off cell
    "ga_marl":   dict(_BB, attn=1),
    "lyap_marl": dict(_BB, lyap=1),
    "mf_marl":   dict(_BB, km3=1),
    "km1_only":  dict(km1=1, km2=0, km3=0, ctde=1, attn=0, lyap=0),
    "km2_only":  dict(km1=0, km2=1, km3=0, ctde=1, attn=0, lyap=0),
    "wo_km1":    dict(km1=0, km2=1, km3=1, ctde=1, attn=0, lyap=0),
    "wo_km2":    dict(km1=1, km2=0, km3=1, ctde=1, attn=0, lyap=0),
    "wo_km3":    dict(km1=1, km2=1, km3=0, ctde=1, attn=0, lyap=0),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="kairos", choices=list(PRESETS))
    ap.add_argument("--updates", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg = dict(M=2, N=12, K=4, P=3, T=80, r=2, hot=0.5, alpha=0.1, eta=0.005, **PRESETS[a.algo])
    print(f"Training {a.algo} ({a.updates} updates) ...")
    pol, hist = train(cfg, a.updates, a.seed)
    json.dump({"algo": a.algo, "seed": a.seed, "hist": hist},
              open(f"run_{a.algo}_s{a.seed}.json", "w"), indent=1)
    print(f"  final reward={hist[-1]['reward']:.1f}, switch%={hist[-1]['switch']:.2f}")
