"""Load the Urban Drone Traffic Dataset (SD; Zenodo 20730170) as inputs to the
UAV scheduling environment:
  - real per-second drone trajectories  -> UAV-BS mobility (env `traj`)
  - real hub/OD spatial structure        -> ground-user positions + demand weights

Set SD_ROOT to the dataset root (the folder containing regen/processed/...), or
pass sd_root=. Download from https://zenodo.org/records/20730170 .
"""
import os
import numpy as np
import pandas as pd

SD_ROOT = os.environ.get("SD_ROOT", "./urban-drone-traffic-dataset")


def _to_local(lat, lon, lat0, lon0):
    """Equirectangular lat/lon -> local ENU metres about (lat0, lon0)."""
    dx = (lon - lon0) * np.cos(np.radians(lat0)) * 111320.0
    dy = (lat - lat0) * 110540.0
    return dx, dy


_CACHE = {}


def load_sd(scenario="baseline__calm", M=12, N=120, T=80, seed=0, sd_root=None, target_area=3000.0):
    key = (scenario, M, N, T, seed, sd_root or SD_ROOT, target_area)
    if key in _CACHE:
        return _CACHE[key]
    sd_root = sd_root or SD_ROOT
    proc = os.path.join(sd_root, "regen", "processed")
    rng = np.random.default_rng(seed)
    flights = pd.read_csv(os.path.join(proc, "flights.csv"))
    hubs = pd.read_csv(os.path.join(proc, "hubs.csv"))
    lat0, lon0 = float(hubs.lat.mean()), float(hubs.lon.mean())

    # --- UAV-BS trajectories: M drones in this scenario whose flight spans >= T s ---
    fl = flights[(flights.scenario == scenario) & (flights.duration_s >= T)]
    ids = rng.choice(fl.drone_id.values, size=min(M, len(fl)), replace=False)
    states = pd.read_parquet(os.path.join(proc, "states", scenario + ".parquet"),
                             columns=["drone_id", "sim_time_s", "lat_deg", "lon_deg"])
    traj = np.zeros((T, M, 2))
    for j, did in enumerate(ids[:M]):
        d = states[states.drone_id == did].sort_values("sim_time_s")
        dx, dy = _to_local(d.lat_deg.values, d.lon_deg.values, lat0, lon0)
        n = len(dx)
        for t in range(T):
            k = min(t, n - 1)
            traj[t, j] = (dx[k], dy[k])

    # --- ground users: sample N around hubs, weighted by hub popularity (real concentration) ---
    hx, hy = _to_local(hubs.lat.values, hubs.lon.values, lat0, lon0)
    p = hubs.n_drones.values.astype(float); p = p / p.sum()
    pick = rng.choice(len(hubs), size=N, p=p)
    user_xy = np.c_[hx[pick], hy[pick]] + rng.normal(0, 150.0, size=(N, 2))   # ~150 m jitter
    user_w = hubs.n_drones.values[pick].astype(float)
    user_w = user_w / user_w.mean()

    # recenter, then normalize the spatial extent to a realistic UAV-BS service area
    # (preserves the dataset's relative geometry, mobility, and hub clustering)
    ox = min(traj[..., 0].min(), user_xy[:, 0].min())
    oy = min(traj[..., 1].min(), user_xy[:, 1].min())
    traj[..., 0] -= ox; traj[..., 1] -= oy
    user_xy[:, 0] -= ox; user_xy[:, 1] -= oy
    ext = max(np.r_[traj[..., 0].ravel(), user_xy[:, 0]].ptp(),
              np.r_[traj[..., 1].ravel(), user_xy[:, 1]].ptp(), 1.0)
    scale = target_area / ext
    traj *= scale; user_xy *= scale
    area = float(target_area)
    out = dict(traj=traj, user_xy=user_xy, user_w=user_w, area=area, scenario=scenario)
    _CACHE[key] = out
    return out


if __name__ == "__main__":
    d = load_sd(M=12, N=120, T=80, seed=0)
    print("scenario:", d["scenario"])
    print("traj:", d["traj"].shape, "| user_xy:", d["user_xy"].shape, "| area: %.0f m" % d["area"])
    print("UAV displacement over T (mean m):", np.linalg.norm(d["traj"][-1] - d["traj"][0], axis=1).mean().round(1))
    print("user_w: min %.2f max %.2f (real spatial concentration)" % (d["user_w"].min(), d["user_w"].max()))
