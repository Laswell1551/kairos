"""UAV communication-resource scheduling environment (NumPy, dependency-light).

A multi-agent Dec-POMDP: M UAV aerial base stations serve N ground users over
K sub-channels with P discrete power levels; each UAV may also run an MEC server
(offloading). UAV trajectories are exogenous (pass `traj`, e.g. real flight logs,
or use the built-in mobility). The team reward couples throughput, latency,
energy, fairness, and a switching cost (the L2/L3 scheduling objective in the paper).

Runnable now (no torch): `python env.py` rolls out random vs. greedy
policies, reports mean reward, and verifies that the env's near-optimal decisions
are temporally sparse (the basis for KM2). The same env is the training target for
KAIROS/baselines in train.py.
"""
import numpy as np


class UAVSchedulingEnv:
    def __init__(self, M=4, N=40, K=8, P=4, area=1000.0, alt=100.0, T=240,
                 noise_dbm=-104.0, ptx_dbm=23.0, sw_cost=0.05, seed=0, traj=None,
                 user_xy=None, user_w=None):
        self.M, self.N, self.K, self.P = M, N, K, P
        self.area, self.alt, self.T = area, alt, T
        self.noise = 10 ** ((noise_dbm - 30) / 10)
        self.ptx = 10 ** ((ptx_dbm - 30) / 10)
        self.sw_cost = sw_cost
        self.traj = traj                       # optional (T, M, 2) UAV xy (real SD trajectories)
        self.rng = np.random.default_rng(seed)
        # ground users: positions + demand weights (real SD data if given, else synthetic hotspots)
        self.user_xy = np.asarray(user_xy, float) if user_xy is not None \
            else self.rng.uniform(0, area, size=(N, 2))
        if user_w is not None:
            self.user_w = np.asarray(user_w, float)
        else:
            self.user_w = self.rng.lognormal(0.0, 1.0, size=N); self.user_w /= self.user_w.mean()
        self._fade = self.rng.standard_normal((M, N, K))     # per-(UAV,user,sub-channel) fading
        self._init_uavs()
        self.reset()

    # ---- geometry / mobility -------------------------------------------------
    def _init_uavs(self):
        ang = np.linspace(0, 2 * np.pi, self.M, endpoint=False)
        r = self.area * 0.3
        self._uav0 = np.c_[self.area / 2 + r * np.cos(ang), self.area / 2 + r * np.sin(ang)]
        self._uav_phase = self.rng.uniform(0, 2 * np.pi, size=self.M)

    def _uav_pos(self, t):
        if self.traj is not None:
            return self.traj[min(t, len(self.traj) - 1)]
        # smooth circular drift (placeholder mobility; replace with real trajectories)
        w = 2 * np.pi / self.T
        d = self.area * 0.05
        return self._uav0 + d * np.c_[np.cos(w * t + self._uav_phase),
                                      np.sin(w * t + self._uav_phase)]

    def _channel(self, t):
        """Air-to-ground channel gain matrix (M, N), log-distance path loss + LoS."""
        uav = self._uav_pos(t)
        dx = uav[:, None, 0] - self.user_xy[None, :, 0]
        dy = uav[:, None, 1] - self.user_xy[None, :, 1]
        d3 = np.sqrt(dx ** 2 + dy ** 2 + self.alt ** 2)          # (M, N)
        pl_db = 30.0 + 22.0 * np.log10(np.maximum(d3, 1.0))      # path loss (dB)
        gain = 10 ** (-pl_db / 10)
        return gain

    def _demand(self, t):
        """Periodic (diurnal) demand modulation x spatial hotspot weights -> (N,)."""
        phase = 1.0 + 0.7 * np.sin(2 * np.pi * (2 * t / self.T) - np.pi / 2)
        return np.clip(self.user_w * phase, 1e-3, None)

    # ---- MDP -----------------------------------------------------------------
    def reset(self):
        self.t = 0
        self.prev_assoc = -np.ones(self.N, dtype=int)
        self.prev_sub = np.zeros(self.N, dtype=int)
        self.prev_pwr = np.zeros(self.N, dtype=int)
        self._served = np.zeros(self.N)
        return self.observe()

    def observe(self):
        g = self._channel(self.t)                                       # (M,N) large-scale gain
        chan = g[:, :, None] * (1.0 + 0.1 * self._fade)                 # (M,N,K) per-sub-channel

        # --- channel observation: dB scale, then a FIXED affine map to O(1) ---------
        # The linear-scale path-loss gain spans ~1e-11 to ~4e-8. Fed to the network raw
        # (as it was originally) it sits nine orders of magnitude below every other
        # feature -- demand ~0.3, time-of-day ~0.5, previous-action one-hot ~0.09 -- and
        # is annihilated by the first Linear layer. We verified this directly: deleting
        # the entire channel block from the policy input changed the evaluated reward by
        # 0.0000. The agent was blind to the channel, and KM1 (which encodes exactly this
        # block) had nothing to encode. Converting to dB and applying a fixed affine map
        # puts the channel on the same scale as the other features. The map is a constant,
        # not a batch statistic, so it leaks nothing across time steps or scenarios and the
        # absolute channel level is preserved. Physics is untouched: env.step() recomputes
        # the gain itself; this changes only what the agent OBSERVES.
        chan_db = 10.0 * np.log10(np.maximum(chan, 1e-30))              # ~ -105 .. -74 dB
        chan = (chan_db + 90.0) / 15.0                                  # ~ -1 .. +1

        chan_obs = chan.transpose(1, 0, 2).reshape(self.N, self.M * self.K)  # (N, M*K): high-dim, low-rank
        dem = self._demand(self.t)
        tod = np.array([np.sin(2 * np.pi * self.t / self.T), np.cos(2 * np.pi * self.t / self.T)])
        return {"gain": g, "chan_obs": chan_obs.astype(np.float32), "demand": dem, "tod": tod,
                "prev": (self.prev_assoc.copy(), self.prev_sub.copy(), self.prev_pwr.copy())}

    def _rates(self, assoc, sub, pwr_idx, g):
        """Shannon rate per user under SINR with co-channel interference (vectorized).

        Equivalent to the per-(sub-channel,user,interferer) loop but O(N^2) batched,
        which makes large N (full-scale) feasible. Signal at u = pwr[u]*g[assoc[u],u];
        interference = sum over co-channel v != u of pwr[v]*g[assoc[v],u]."""
        a = np.clip(assoc, 0, self.M - 1)
        pwr = self.ptx * (pwr_idx + 1) / self.P                 # (N,)
        pwr = np.where(assoc >= 0, pwr, 0.0)
        Pc = (pwr[:, None] * g[a]).T                            # (N_u, N_v): rx power at u from v's tx
        # OFDMA: inter-cell co-channel users (different UAV, same sub-channel) interfere;
        # intra-cell users sharing one (UAV, sub-channel) resource block split it orthogonally.
        inter = (sub[:, None] == sub[None, :]) & (a[:, None] != a[None, :])
        total = np.einsum('uv,uv->u', Pc, inter)                # inter-cell interference at u
        sig = np.diagonal(Pc).copy()                            # u's own signal
        sinr = sig / (self.noise + total)
        same_rb = (sub[:, None] == sub[None, :]) & (a[:, None] == a[None, :])  # same UAV+sub-channel
        share = same_rb.sum(1)                                   # users sharing u's resource block (>=1)
        rate = np.log2(1.0 + np.maximum(sinr, 0.0)) / np.maximum(share, 1)
        return np.where(assoc >= 0, rate, 0.0)

    def _assign_sub(self, assoc, dem):
        """MAC-level load-balanced sub-channel (RB) assignment given the association.
        The policy decides association and power (RRC-level); RB scheduling is done here,
        as in a real cross-layer split. Applied identically to every policy."""
        sub = np.zeros(self.N, dtype=int)
        load = np.zeros((self.M, self.K), dtype=int)
        for u in np.argsort(-dem):
            m = int(np.clip(assoc[u], 0, self.M - 1))
            k = int(np.argmin(load[m])); sub[u] = k; load[m, k] += 1
        return sub

    def step(self, assoc, sub, pwr):
        g = self._channel(self.t)
        dem = self._demand(self.t)
        sub = self._assign_sub(assoc, dem)                   # MAC-level RB scheduling (cross-layer)
        rate = self._rates(assoc, sub, pwr, g)
        # reward terms
        thr = rate.sum()
        served = np.minimum(rate, dem)
        latency = (dem - served).sum()                       # unmet demand ~ delay proxy
        energy = ((pwr + 1) / self.P)[assoc >= 0].sum()
        fair = (served.sum() ** 2) / (self.N * (served ** 2).sum() + 1e-9)   # Jain
        switch = (assoc != self.prev_assoc).sum() + (sub != self.prev_sub).sum()  # control-plane signaling
        reward = (1.0 * thr - 0.5 * latency - 0.3 * energy + 2.0 * fair
                  - self.sw_cost * switch)
        self.prev_assoc, self.prev_sub, self.prev_pwr = assoc.copy(), sub.copy(), pwr.copy()
        self.t += 1
        done = self.t >= self.T
        info = {"throughput": thr, "latency": latency, "energy": energy,
                "fairness": fair, "switch": switch}
        return self.observe(), reward, done, info

    # ---- a per-slot greedy near-optimal scheduler (for baselines & analysis) --
    def greedy_decision(self):
        g = self._channel(self.t)
        dem = self._demand(self.t)
        assoc = np.argmax(g, axis=0)                          # best UAV per user
        # assign sub-channels by demand priority, power by need
        order = np.argsort(-dem)
        sub = np.zeros(self.N, dtype=int)
        load = np.zeros((self.M, self.K), dtype=int)
        for u in order:
            m = assoc[u]
            k = int(np.argmin(load[m]))
            sub[u] = k
            load[m, k] += 1
        pwr = np.clip((dem / dem.max() * (self.P - 1)).round().astype(int), 0, self.P - 1)
        return assoc, sub, pwr


def _rollout(env, policy, episodes=3):
    R = []
    for _ in range(episodes):
        env.reset()
        done, tot = False, 0.0
        while not done:
            a, s, p = policy(env)
            _, r, done, _ = env.step(a, s, p)
            tot += r
        R.append(tot)
    return np.mean(R), np.std(R)


def _random_policy(env):
    return (env.rng.integers(0, env.M, env.N),
            env.rng.integers(0, env.K, env.N),
            env.rng.integers(0, env.P, env.N))


def _decision_sparsity(env):
    """Fraction of the greedy-optimal decision vector that changes between slots."""
    env.reset()
    prev = None
    changed = []
    for _ in range(env.T):
        a, s, p = env.greedy_decision()
        vec = np.concatenate([a, s, p])
        if prev is not None:
            changed.append((vec != prev).mean())
        prev = vec
        env.t += 1
    return np.array(changed)


if __name__ == "__main__":
    env = UAVSchedulingEnv(seed=0)
    print(f"Env: M={env.M} UAVs, N={env.N} users, K={env.K} sub-channels, "
          f"P={env.P} power levels, T={env.T} slots")
    rr, rs = _rollout(env, _random_policy)
    gr, gs = _rollout(env, lambda e: e.greedy_decision())
    print(f"  mean episode reward  random={rr:8.1f} ± {rs:4.1f}   "
          f"greedy={gr:8.1f} ± {gs:4.1f}   (greedy should win)")
    ch = _decision_sparsity(env)
    print(f"  greedy-optimal decision change rate: mean={100*ch.mean():.1f}%  "
          f"=> {100*(1-ch.mean()):.1f}% of decisions persist slot-to-slot (motivates KM2)")
    # low-rank check on the channel matrix over the horizon
    H = np.stack([env._channel(t).ravel() for t in range(env.T)])   # (T, M*N)
    sv = np.linalg.svd(H - H.mean(0), compute_uv=False)
    energy = np.cumsum(sv ** 2) / (sv ** 2).sum()
    r90 = int(np.argmax(energy >= 0.90)) + 1
    print(f"  channel matrix low-rank: r*={r90} components capture 90% energy "
          f"(of {len(sv)})  => motivates KM1")
