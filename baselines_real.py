"""Faithful reimplementations of standard MARL baselines on the UAV scheduling env.

Why this file exists
--------------------
The earlier baseline table conflated methods: `ippo` and `vdn` were registered with
the *identical* config (the shared actor-critic backbone with the central critic
switched off), so they were the same algorithm reported twice, and neither matched
the method it was named after -- there was no clipped PPO surrogate and no value
decomposition anywhere in the codebase. This module implements them for real:

  mappo : PPO with a clipped surrogate + CENTRALISED critic      (Yu et al., 2022)
  ippo  : PPO with a clipped surrogate + INDEPENDENT per-agent critic (de Witt et al., 2020)
  vdn   : value decomposition, Q_tot = sum_i Q_i                 (Sunehag et al., 2018)
  qmix  : monotonic hypernetwork mixer, dQ_tot/dQ_i >= 0         (Rashid et al., 2018)
  iql   : independent Q-learning with the shared team reward     (Tan, 1993)

MAPPO/IPPO reuse the shared Policy/Critic trunk so the comparison isolates the
learning rule. VDN/QMIX are genuinely value-based (Q-networks, replay, target
network, epsilon-greedy) -- they are the first architecturally distinct baselines
in this benchmark.

Budget parity with the on-policy methods (kairos_train.train):
  * identical environment-sample budget: `updates` episodes of T steps;
  * identical behaviour-cloning warm-start (same bc_steps), so no method starts cold;
  * identical evaluation protocol (20 checkpoints, greedy/argmax rollouts).
Value-based methods take Q_GRAD_STEPS gradient steps per episode rather than one,
because a single step per episode would starve an off-policy learner; this is
stated in the paper and is deliberately generous to the baselines.

The per-user action the agent controls is (association, power); the sub-channel is
assigned by the MAC layer inside env.step, exactly as for every other method here.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from kairos_train import (DEVICE, Policy, Critic, feats, make_env, evaluate,
                          bc_pretrain, seed_all, make_env_pool, train_env_seeds,
                          eval_env_seeds, change_weights, CW_EPS)

GAMMA = 0.99
PPO_CLIP = 0.2
PPO_EPOCHS = 4
Q_GRAD_STEPS = 4          # gradient steps per collected episode (off-policy)
Q_BATCH = 32              # transitions per gradient step
Q_BUFFER_EPS = 20         # replay capacity in episodes (~177 MB at M=12,N=120,T=80)
Q_TARGET_EVERY = 100      # hard target-network sync, in gradient steps
EPS_START, EPS_END, EPS_FRAC = 1.0, 0.05, 0.3


# ============================================================ PPO (MAPPO / IPPO)

def _value_batch(cri, X):
    """Batched critic. X:(T,N,F) -> (T,N). Mirrors Critic.forward's semantics."""
    if cri.ctde:                                        # centralised: one value per timestep
        g = torch.cat([X.mean(1), X.max(1).values], -1)         # (T,2F)
        return cri.v(g).squeeze(-1)[:, None].expand(-1, X.shape[1])
    return cri.v(X).squeeze(-1)                                  # (T,N) independent


def _logp_ent(pol, X, ACT):
    """Recompute log-probs of stored (association, power) actions. -> (T,N), scalar.
    ACT is (T,N,2). The sub-channel is MAC-assigned and is not an agent decision."""
    logits, _, _ = pol(X)                                        # 2 x (T,N,*)
    dists = [torch.distributions.Categorical(logits=l) for l in logits]
    lp = sum(d.log_prob(ACT[..., i]) for i, d in enumerate(dists))   # (T,N)
    ent = sum(d.entropy().mean() for d in dists)
    return lp, ent


def train_ppo(cfg, updates, seed=0):
    """MAPPO (ctde=1) / IPPO (ctde=0): true clipped-surrogate PPO."""
    seed_all(seed)
    pool = make_env_pool(cfg, train_env_seeds(seed))      # train on a DISTRIBUTION of scenarios
    env0 = pool[0]
    F_in = feats(env0, env0.reset()).shape[1]
    pol = Policy(env0.M, env0.K, env0.P, F_in, env0.M * env0.K, r=cfg["r"], cfg=cfg).to(DEVICE)
    cri = Critic(F_in, 64, cfg["ctde"]).to(DEVICE)
    if cfg.get("warmstart"):
        bc_pretrain(pol, pool, cfg, cfg.get("bc_steps", 200))
    params = list(pol.parameters()) + list(cri.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.get("lr", 3e-4))

    hist = []
    for u in range(updates):
        # ---- collect one on-policy episode from a scenario in the training pool ----
        env = pool[u % len(pool)]
        obs = env.reset()
        X, ACT, R = [], [], []
        for t in range(cfg["T"]):
            x = torch.tensor(feats(env, obs)).to(DEVICE)
            with torch.no_grad():
                logits, _, _ = pol(x.unsqueeze(0))
                dists = [torch.distributions.Categorical(logits=l[0]) for l in logits]
                a = [d.sample() for d in dists]                   # assoc, pwr
            X.append(x); ACT.append(torch.stack(a, -1))           # (N,2)
            obs, r, done, _ = env.step(a[0].cpu().numpy(),
                                       np.zeros(env.N, dtype=int),   # MAC assigns the sub-channel
                                       a[1].cpu().numpy())
            R.append(r)
            if done:
                break
        X = torch.stack(X)                                       # (T,N,F)
        ACT = torch.stack(ACT)                                   # (T,N,3)

        G, ret = 0.0, []
        for r in reversed(R):
            G = r + GAMMA * G
            ret.insert(0, G)
        ret = torch.tensor(ret, dtype=torch.float32).to(DEVICE)  # (T,)

        with torch.no_grad():
            old_logp, _ = _logp_ent(pol, X, ACT)
            adv = ret[:, None] - _value_batch(cri, X)
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)

        # ---- PPO epochs on the collected batch ----
        for _ in range(PPO_EPOCHS):
            logp, ent = _logp_ent(pol, X, ACT)
            ratio = torch.exp(logp - old_logp)
            s1 = ratio * adv
            s2 = torch.clamp(ratio, 1 - PPO_CLIP, 1 + PPO_CLIP) * adv
            pol_loss = -torch.min(s1, s2).sum(1).mean()          # sum over agents, mean over t
            v = _value_batch(cri, X)
            val_loss = F.mse_loss(v, ret[:, None].expand_as(v))
            loss = pol_loss + 0.5 * val_loss - cfg.get("ent_coef", 0.01) * ent
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(params, cfg.get("clip", 1.0))
            opt.step()

        if (u + 1) % max(1, updates // 20) == 0:
            ev = evaluate(pol, cfg, seed)                  # same greedy protocol
            hist.append({"update": u + 1, **ev})
            print(f"  upd {u+1:4d}  reward={ev['reward']:8.1f}", flush=True)
    return pol, hist


# ===================================================== value-based (IQL / VDN / QMIX)

class QNet(nn.Module):
    """Per-agent Q over the joint (association, power) action the agent controls."""
    def __init__(s, F_in, hid, M, P):
        super().__init__()
        s.M, s.P = M, P
        s.trunk = nn.Sequential(nn.Linear(F_in, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh())
        s.head = nn.Linear(hid, M * P)

    def forward(s, x):                                           # (B,N,F) -> (B,N,M*P)
        return s.head(s.trunk(x))


class VDNMixer(nn.Module):
    """Sunehag et al. (2018): Q_tot = sum_i Q_i. Monotonic by construction."""
    def forward(s, q, state):                                    # q:(B,N) -> (B,)
        return q.sum(1)


class QMixer(nn.Module):
    """Rashid et al. (2018): monotonic mixing via a hypernetwork on the global state.
    Non-negative mixing weights (|.|) enforce dQ_tot/dQ_i >= 0, so the per-agent argmax
    is consistent with the joint argmax (the IGM condition)."""
    def __init__(s, sdim, hid=32):
        super().__init__()
        s.hid = hid
        s.hw1 = nn.Linear(sdim, hid)          # applied per-agent -> (B,N,hid)
        s.hb1 = nn.Linear(sdim, hid)
        s.hw2 = nn.Linear(sdim, hid)
        s.hb2 = nn.Sequential(nn.Linear(sdim, hid), nn.ReLU(), nn.Linear(hid, 1))

    def forward(s, q, state):                                    # q:(B,N), state:(B,sdim)
        B, N = q.shape
        w1 = torch.abs(s.hw1(state)).view(B, 1, s.hid)           # (B,1,hid) >= 0
        b1 = s.hb1(state).view(B, 1, s.hid)
        h = F.elu(q.unsqueeze(-1) * w1 + b1).sum(1)              # (B,hid) permutation-invariant
        w2 = torch.abs(s.hw2(state))                             # (B,hid) >= 0
        b2 = s.hb2(state).squeeze(-1)                            # (B,)
        return (h * w2).sum(-1) + b2                             # (B,)


def _state(X):
    """Global state for the mixer: mean+max pooled agent features. X:(B,N,F) -> (B,2F)."""
    return torch.cat([X.mean(1), X.max(1).values], -1)


def _decode(a_idx, P):
    """Flat action index -> (association, power)."""
    return a_idx // P, a_idx % P


@torch.no_grad()
def evaluate_q(qnet, cfg, run_seed, eps=5):
    """Same evaluation protocol as kairos_train.evaluate, but argmax over Q.

    The scenarios must be eval_env_seeds(run_seed): the same held-out set every other
    method is scored on. This used to be make_env(cfg, run_seed + e), which scored VDN and
    QMIX on a DIFFERENT scenario distribution from the other 19 methods -- greedy itself
    differs by up to 22 utility points between the two sets on a given run seed -- and made
    the ten run seeds share scenarios (1.78 of 5 in common between any two seeds, vs 0 for
    every other method), so their reported spread was not a spread over independent runs.
    The table was not comparing like with like.
    """
    keys = ["reward", "throughput", "latency", "energy", "fairness", "switch"]
    agg = {k: [] for k in keys}
    for es in eval_env_seeds(run_seed, eps):
        env = make_env(cfg, es)
        obs = env.reset(); acc = {k: 0.0 for k in keys}; n = 0
        for t in range(cfg["T"]):
            x = torch.tensor(feats(env, obs)).to(DEVICE)
            a_idx = qnet(x.unsqueeze(0))[0].argmax(-1)           # (N,)
            assoc, pwr = _decode(a_idx.cpu().numpy(), env.P)
            sub = np.zeros(env.N, dtype=int)                     # MAC reassigns inside step()
            obs, r, done, info = env.step(assoc, sub, pwr)
            acc["reward"] += r; acc["throughput"] += info["throughput"]
            acc["latency"] += info["latency"]; acc["energy"] += info["energy"]
            acc["fairness"] += info["fairness"]
            acc["switch"] += 100 * info["switch"] / (2 * env.N); n += 1
            if done:
                break
        for k in keys:
            agg[k].append(acc[k] / n)
    return {k: float(np.mean(agg[k])) for k in keys}


def bc_pretrain_q(qnet, envs, cfg, steps):
    """Warm-start parity: clone the greedy scheduler by treating Q as logits.
    Cycles round-robin over the TRAINING SCENARIO POOL, exactly like bc_pretrain()."""
    if not isinstance(envs, (list, tuple)):
        envs = [envs]
    opt = torch.optim.AdamW(qnet.parameters(), lr=1e-3)
    P = envs[0].P
    for _it in range(steps):
        env = envs[_it % len(envs)]
        obs = env.reset(); X, TGT = [], []
        for t in range(cfg["T"]):
            X.append(torch.tensor(feats(env, obs)).to(DEVICE))
            ga, gs, gp = env.greedy_decision()
            TGT.append(np.clip(ga, 0, env.M - 1) * P + gp)       # flat action index
            obs, _, done, _ = env.step(ga, gs, gp)
            if done:
                break
        X = torch.stack(X)                                       # (T,N,F)
        tgt = torch.as_tensor(np.array(TGT)).long().reshape(-1).to(DEVICE)
        q = qnet(X).reshape(-1, env.M * P)
        loss = F.cross_entropy(q, tgt)
        opt.zero_grad(); loss.backward(); opt.step()
    return qnet


def train_qlearn(cfg, updates, seed=0):
    """IQL, VDN, or QMIX under an identical replay and evaluation protocol.

    IQL has no centralized mixer: each decentralized Q-function receives only the
    agent's local features and regresses directly to the common team-reward TD
    target.  VDN and QMIX retain their centralized value mixers during training.
    This makes IQL the required no-CTDE value-learning control for the two
    factorization baselines, without changing action space, warm start, samples,
    or evaluation scenarios.
    """
    seed_all(seed)
    pool = make_env_pool(cfg, train_env_seeds(seed))      # train on a DISTRIBUTION of scenarios
    env = pool[0]
    F_in = feats(env, env.reset()).shape[1]
    M, P, N, T = env.M, env.P, env.N, cfg["T"]
    nA = M * P

    qnet = QNet(F_in, 64, M, P).to(DEVICE)
    mixer_name = cfg["mixer"]
    mixer = None if mixer_name == "iql" else \
        (QMixer(2 * F_in) if mixer_name == "qmix" else VDNMixer()).to(DEVICE)
    if cfg.get("warmstart"):
        bc_pretrain_q(qnet, pool, cfg, cfg.get("bc_steps", 200))
    import copy
    qtgt = copy.deepcopy(qnet)
    mtgt = copy.deepcopy(mixer) if mixer is not None else None

    params = list(qnet.parameters()) + ([] if mixer is None else list(mixer.parameters()))
    opt = torch.optim.AdamW(params, lr=cfg.get("lr", 3e-4))
    rng = np.random.default_rng(seed)

    buf = []                                                     # list of (Xs, A, R)
    gstep = 0
    hist = []
    for u in range(updates):
        # ---- collect one episode with epsilon-greedy ----
        frac = min(1.0, u / max(1.0, EPS_FRAC * updates))
        eps_now = EPS_START + frac * (EPS_END - EPS_START)
        env = pool[u % len(pool)]                       # a different scenario each episode
        obs = env.reset()
        Xs, A, R = [], [], []
        for t in range(T):
            x = feats(env, obs)                                  # (N,F) numpy
            Xs.append(x)
            with torch.no_grad():
                q = qnet(torch.tensor(x).to(DEVICE).unsqueeze(0))[0]   # (N,nA)
            a_idx = q.argmax(-1).cpu().numpy()
            explore = rng.random(N) < eps_now
            a_idx = np.where(explore, rng.integers(0, nA, N), a_idx)
            assoc, pwr = _decode(a_idx, P)
            obs, r, done, _ = env.step(assoc, np.zeros(N, dtype=int), pwr)
            A.append(a_idx); R.append(r)
            if done:
                break
        Xs.append(feats(env, obs))                               # terminal obs -> (T+1,N,F)
        buf.append((np.asarray(Xs, np.float32), np.asarray(A, np.int64), np.asarray(R, np.float32)))
        if len(buf) > Q_BUFFER_EPS:
            buf.pop(0)

        # ---- off-policy gradient steps ----
        for _ in range(Q_GRAD_STEPS):
            ei = rng.integers(0, len(buf), Q_BATCH)
            ti = rng.integers(0, T, Q_BATCH)
            xb = torch.tensor(np.stack([buf[e][0][t] for e, t in zip(ei, ti)])).to(DEVICE)      # (B,N,F)
            xn = torch.tensor(np.stack([buf[e][0][t + 1] for e, t in zip(ei, ti)])).to(DEVICE)  # (B,N,F)
            ab = torch.tensor(np.stack([buf[e][1][t] for e, t in zip(ei, ti)])).to(DEVICE)      # (B,N)
            rb = torch.tensor(np.stack([buf[e][2][t] for e, t in zip(ei, ti)])).to(DEVICE)      # (B,)
            dn = torch.tensor((ti == T - 1).astype(np.float32)).to(DEVICE)                      # (B,)

            q_all = qnet(xb)                                                     # (B,N,nA)
            q_a = q_all.gather(-1, ab.unsqueeze(-1)).squeeze(-1)                 # (B,N)
            with torch.no_grad():
                q_next = qtgt(xn).max(-1).values                                 # (B,N)
                if mixer is None:
                    tgt = rb[:, None] + GAMMA * (1 - dn)[:, None] * q_next
                else:
                    tgt = rb + GAMMA * (1 - dn) * mtgt(q_next, _state(xn))
            if mixer is None:
                loss = F.mse_loss(q_a, tgt)
            else:
                q_tot = mixer(q_a, _state(xb))                                   # (B,)
                loss = F.mse_loss(q_tot, tgt)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(params, cfg.get("clip", 1.0))
            opt.step()
            gstep += 1
            if gstep % Q_TARGET_EVERY == 0:
                qtgt.load_state_dict(qnet.state_dict())
                if mixer is not None:
                    mtgt.load_state_dict(mixer.state_dict())

        if (u + 1) % max(1, updates // 20) == 0:
            ev = evaluate_q(qnet, cfg, seed)
            hist.append({"update": u + 1, **ev})
            print(f"  upd {u+1:4d}  reward={ev['reward']:8.1f}  eps={eps_now:.2f}", flush=True)
    return qnet, hist


# =========================================== the 2^3 factorial on a PPO backbone
#
# Why this exists. On the A2C backbone, KM3 (mean-field) is worth +57 utility. But
# swapping A2C for a clipped PPO surrogate -- with NO knowledge modules at all -- is
# worth about the same (+55: A2C 74.2 -> MAPPO 129.6). The three priors were therefore
# only ever tested against a weak learner, and the honest question is whether any of
# them still pays for itself once the backbone is strong. train_ppo_km() re-runs the
# full factorial on the PPO backbone, carrying all three modules:
#   KM1 low-rank channel context   -> reconstruction regulariser, weight alpha
#   KM2 change-gated action update -> Bernoulli gate on (assoc, sub) + sparsity, weight eta
#   KM3 mean-field coordination    -> mean-pooled agent embedding (inside Policy)
# The PPO ratio must be recomputed over BOTH sampled variables (the categorical
# proposal and the Bernoulli gate), which is why this cannot reuse train_ppo().


def _logp_km(pol, X, PROP, MASK, cfg):
    """Log-prob of the stored (proposal, gate) draws under the CURRENT policy.

    Mirrors kairos_train.act(): with KM2 the agent samples a proposal from three
    categoricals AND a Bernoulli change-gate on (assoc, sub); the executed action reuses
    the previous decision wherever the gate is closed. The importance ratio must cover
    both draws. Returns (logp:(T,N), entropy, recon, gate_sparsity).
    """
    logits, gate, recon = pol(X)                                   # 2 x (T,N,*)
    dists = [torch.distributions.Categorical(logits=l) for l in logits]
    logp_prop = torch.stack([d.log_prob(PROP[..., i]) for i, d in enumerate(dists)], -1)  # (T,N,2)
    ent = sum(d.entropy().mean() for d in dists)
    sp = torch.tensor(0.0, device=X.device)
    if cfg.get("km2_gate", cfg["km2"]):
        g = gate[..., 0].clamp(1e-4, 1 - 1e-4)                     # (T,N) gate on association
        logp = (MASK[..., 0] * (torch.log(g) + logp_prop[..., 0])
                + (1 - MASK[..., 0]) * torch.log(1 - g)) + logp_prop[..., 1]
        sp = g.mean()
    else:
        logp = logp_prop.sum(-1)
    return logp, ent, recon, sp


def train_ppo_km(cfg, updates, seed=0):
    """The 2^3 factorial cell `cfg` trained with a clipped PPO surrogate."""
    seed_all(seed)
    pool = make_env_pool(cfg, train_env_seeds(seed))      # train on a DISTRIBUTION of scenarios
    env0 = pool[0]
    F_in = feats(env0, env0.reset()).shape[1]
    pol = Policy(env0.M, env0.K, env0.P, F_in, env0.M * env0.K, r=cfg["r"], cfg=cfg).to(DEVICE)
    cri = Critic(F_in, 64, cfg["ctde"]).to(DEVICE)
    if cfg.get("warmstart"):
        bc_pretrain(pol, pool, cfg, cfg.get("bc_steps", 200))
    params = list(pol.parameters()) + list(cri.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.get("lr", 3e-4))

    hist = []
    for u in range(updates):
        env = pool[u % len(pool)]
        obs = env.reset()
        prev = obs["prev"]
        X, PROP, MASK, R = [], [], [], []
        for t in range(cfg["T"]):
            x = torch.tensor(feats(env, obs)).to(DEVICE)
            with torch.no_grad():
                logits, gate, _ = pol(x.unsqueeze(0))
                dists = [torch.distributions.Categorical(logits=l[0]) for l in logits]
                prop = [d.sample() for d in dists]                 # assoc, pwr
                gate_on = cfg.get("km2_gate", cfg["km2"])
                weight_on = cfg.get("km2_weight", cfg["km2"])
                if gate_on:
                    g = gate[0][:, 0:1].clamp(1e-4, 1 - 1e-4)      # (N,1) gate on association
                    m = torch.bernoulli(g)                         # (N,1)
                    prev_assoc = torch.as_tensor(prev[0]).to(DEVICE)
                    a_assoc = torch.where(m[:, 0].bool(), prop[0], prev_assoc)
                else:
                    a_assoc = prop[0]
                    # This is deliberately only a learning-weight marker: the
                    # weight-only cell executes the same ungated policy as the
                    # no-KM2 cell, then identifies realised association changes.
                    m = ((prop[0] != torch.as_tensor(prev[0]).to(DEVICE)).float()
                         if weight_on else torch.zeros(env.N, device=DEVICE)).unsqueeze(-1)
            X.append(x); PROP.append(torch.stack(prop, -1)); MASK.append(m)   # (N,2), (N,1)
            A = [a_assoc.cpu().numpy(),
                 np.zeros(env.N, dtype=int),                       # MAC assigns the sub-channel
                 prop[1].cpu().numpy()]
            obs, r, done, info = env.step(A[0], A[1], A[2])
            if cfg.get("lyap"):
                r = r - 0.05 * max(0.0, info["latency"])
            R.append(r); prev = A
            if done:
                break
        X = torch.stack(X); PROP = torch.stack(PROP); MASK = torch.stack(MASK)

        G, ret = 0.0, []
        for r in reversed(R):
            G = r + GAMMA * G
            ret.insert(0, G)
        ret = torch.tensor(ret, dtype=torch.float32).to(DEVICE)

        with torch.no_grad():
            old_logp, _, _, _ = _logp_km(pol, X, PROP, MASK, cfg)
            adv = ret[:, None] - _value_batch(cri, X)
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)
            # KM2, change-aware learning: reweight the update toward the slots where the gate
            # actually opened. Constant across the PPO epochs, so it is computed once.
            w = (change_weights(MASK[..., 0], cfg) if cfg.get("km2_weight", cfg["km2"])
                 else None)                                                       # (T,N), mean 1

        for _ in range(PPO_EPOCHS):
            logp, ent, recon, sp = _logp_km(pol, X, PROP, MASK, cfg)
            ratio = torch.exp(logp - old_logp)
            s1 = ratio * adv
            s2 = torch.clamp(ratio, 1 - PPO_CLIP, 1 + PPO_CLIP) * adv
            v = _value_batch(cri, X)
            if cfg.get("km2_weight", cfg["km2"]):
                pol_loss = -(w * torch.min(s1, s2)).sum(1).mean()
                val_loss = 0.5 * (w * (v - ret[:, None]) ** 2).mean()
            else:                                             # untouched: bit-identical
                pol_loss = -torch.min(s1, s2).sum(1).mean()
                val_loss = 0.5 * F.mse_loss(v, ret[:, None].expand_as(v))
            loss = (pol_loss + val_loss
                    + cfg["alpha"] * recon                    # KM1 low-rank reconstruction
                    + cfg["eta"] * sp                         # KM2 gate sparsity
                    - cfg.get("ent_coef", 0.01) * ent)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(params, cfg.get("clip", 1.0))
            opt.step()

        if (u + 1) % max(1, updates // 20) == 0:
            ev = evaluate(pol, cfg, seed)               # identical greedy protocol
            hist.append({"update": u + 1, **ev})
            print(f"  upd {u+1:4d}  reward={ev['reward']:8.1f}", flush=True)
    return pol, hist


# ================================================================== registry

_OFF = dict(km1=0, km2=0, km3=0, attn=0, lyap=0)
PRESETS_REAL = {
    "mappo": dict(_OFF, ctde=1, kind="ppo"),      # clipped PPO + centralised critic
    "ippo":  dict(_OFF, ctde=0, kind="ppo"),      # clipped PPO + independent critics
    "iql":   dict(_OFF, ctde=0, kind="q", mixer="iql"),
    "vdn":   dict(_OFF, ctde=1, kind="q", mixer="vdn"),
    "qmix":  dict(_OFF, ctde=1, kind="q", mixer="qmix"),
}

# The 2^3 factorial on the PPO backbone. All EIGHT cells go through train_ppo_km(), including
# the all-off cell -- routing 0/0/0 through train_ppo() instead would put one cell of the
# factorial on a different code path and confound the contrast with an implementation
# difference. `ppo_none` is therefore a distinct entry from the `mappo` baseline above even
# though the two are algorithmically the same method.
_P = dict(ctde=1, attn=0, lyap=0, kind="ppokm")
PRESETS_PPO_FACT = {
    "ppo_none":   dict(_P, km1=0, km2=0, km3=0),      # 0/0/0 -- the factorial's PPO baseline
    "ppo_km1":    dict(_P, km1=1, km2=0, km3=0),
    "ppo_km2":    dict(_P, km1=0, km2=1, km3=0),
    "ppo_km3":    dict(_P, km1=0, km2=0, km3=1),
    "ppo_km12":   dict(_P, km1=1, km2=1, km3=0),
    "ppo_km13":   dict(_P, km1=1, km2=0, km3=1),
    "ppo_km23":   dict(_P, km1=0, km2=1, km3=1),
    "ppo_kairos": dict(_P, km1=1, km2=1, km3=1),
}
# KM2 component ablation.  `ppo_km2` is retained as the legacy, coupled cell;
# the new entries make the action gate and the change-point loss weighting
# independently switchable.  The weight-only cell uses realised association
# changes as its marker (see train_ppo_km), while keeping its policy ungated.
PRESETS_PPO_FACT.update({
    "ppo_km2_gate":   dict(_P, km1=0, km2=0, km3=0, km2_gate=1, km2_weight=0),
    "ppo_km2_weight": dict(_P, km1=0, km2=0, km3=0, km2_gate=0, km2_weight=1),
    "ppo_km2_both":   dict(_P, km1=0, km2=0, km3=0, km2_gate=1, km2_weight=1),
})
PRESETS_REAL.update(PRESETS_PPO_FACT)


def train_real(algo, cfg, updates, seed=0):
    """Dispatch to the right learner."""
    kind = PRESETS_REAL[algo]["kind"]
    return {"ppo": train_ppo, "q": train_qlearn, "ppokm": train_ppo_km}[kind](cfg, updates, seed)
