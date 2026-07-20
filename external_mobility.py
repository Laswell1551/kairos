"""Independent public UAV-mobility input for the external-transfer study.

GrapeSLAM provides telemetry from 24 separately recorded DJI UAV flights under
CC BY 4.0 (Zenodo record 14979685).  We use only its small XLSX telemetry files,
not the accompanying video.  Twelve flights are reserved for the external test
set; they are never used when training the Urban Drone Traffic benchmark models.

The scheduling environment needs a simultaneous (T, M, 2) UAV trace.  Because
GrapeSLAM records one aircraft per flight, this loader synchronises independently
recorded real trajectories on normalised flight progress.  It therefore tests
transfer to a *real-flight-driven mobility source*, not a measured multi-UAV
communication trace.  The manuscript states this boundary explicitly.
"""
from __future__ import annotations

import glob
import os
from functools import lru_cache

import numpy as np
import pandas as pd


HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "external_data", "grapeslam")
RECORD = "https://doi.org/10.5281/zenodo.14979685"


def _local_xy(lat, lon, lat0, lon0):
    """Equirectangular latitude/longitude conversion to local metres."""
    x = (lon - lon0) * np.cos(np.radians(lat0)) * 111_320.0
    y = (lat - lat0) * 110_540.0
    return x, y


@lru_cache(maxsize=None)
def _read_track(path):
    d = pd.read_excel(path, usecols=["latitude", "longitude"])
    d = d.dropna().drop_duplicates().reset_index(drop=True)
    if len(d) < 8:
        raise ValueError(f"Too few valid GPS samples in {os.path.basename(path)}")
    return d.latitude.to_numpy(float), d.longitude.to_numpy(float)


_CACHE = {}


def load_grapeslam(M=12, T=80, seed=0, target_area=3000.0):
    """Return a real-flight-driven external trajectory tensor.

    The first half of files is reserved for optional external-source training;
    evaluation seeds (>=900000) use only the disjoint second half.  The current
    paper uses Urban Drone Traffic for training and GrapeSLAM only at evaluation.
    """
    key = (M, T, seed, target_area)
    if key in _CACHE:
        return _CACHE[key]
    paths = sorted(glob.glob(os.path.join(DATA_DIR, "*.xlsx")))
    if len(paths) < 2 * M:
        raise FileNotFoundError(
            f"Need at least {2 * M} GrapeSLAM XLSX telemetry files in {DATA_DIR}; found {len(paths)}"
        )
    pool = paths[len(paths) // 2:] if seed >= 900_000 else paths[:len(paths) // 2]
    rng = np.random.default_rng(seed)
    chosen = list(rng.choice(pool, size=M, replace=False))
    raw = [_read_track(p) for p in chosen]
    lat0 = float(np.mean([np.mean(x[0]) for x in raw]))
    lon0 = float(np.mean([np.mean(x[1]) for x in raw]))
    grid = np.linspace(0.0, 1.0, T)
    traj = np.empty((T, M, 2), dtype=float)
    for j, (lat, lon) in enumerate(raw):
        progress = np.linspace(0.0, 1.0, len(lat))
        x, y = _local_xy(lon=lon, lat=lat, lat0=lat0, lon0=lon0)
        traj[:, j, 0] = np.interp(grid, progress, x)
        traj[:, j, 1] = np.interp(grid, progress, y)
    # Retain trajectory geometry, then map its geographic extent to the same
    # service area used by the primary benchmark.
    traj -= traj.min(axis=(0, 1), keepdims=True)
    extent = max(float(traj[..., 0].ptp()), float(traj[..., 1].ptp()), 1.0)
    traj *= target_area / extent
    out = {"traj": traj, "area": float(target_area),
           "source": "GrapeSLAM (Zenodo 14979685)",
           "files": [os.path.basename(p) for p in chosen]}
    _CACHE[key] = out
    return out


if __name__ == "__main__":
    for s in (0, 900_000):
        d = load_grapeslam(seed=s)
        displacement = np.linalg.norm(d["traj"][-1] - d["traj"][0], axis=1)
        print(s, d["traj"].shape, "mean displacement", round(float(displacement.mean()), 1), "m")
