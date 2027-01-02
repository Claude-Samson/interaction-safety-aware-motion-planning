"""Corrected parameter uncertainty sampling with explicit RNG injection.

Directly fixes G1-03:
- Uses ``rng.integers(0, n)`` so index ``n - 1`` is never omitted (unlike
  ``np.random.randint(0, len(K_set) - 1)`` in original ``IAIMM_KF.py``).
- Enforces paired length validation between ``k_lon_set`` and ``k_lat_set``.
- Computes full 2x2 unbiased position covariance ``(x, y)`` with ``ddof=1``
  rather than diagonal-only biased MLE variance.
- Requires explicit ``np.random.Generator`` (no hidden global RNG state).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class ParameterSampleSet:
    k_lon_set: np.ndarray            # shape (M, 2)
    k_lat_set: Optional[np.ndarray]  # shape (M, 3) or None for lane-keeping modes
    std_y_const: Optional[float] = None

    def validate(self) -> None:
        lon = np.asarray(self.k_lon_set, dtype=np.float64)
        if lon.ndim != 2 or lon.shape[0] < 1 or lon.shape[1] != 2 or not np.all(np.isfinite(lon)):
            raise ValueError(f"k_lon_set must have finite shape (M>=1, 2), got {lon.shape}")
        if self.k_lat_set is not None:
            lat = np.asarray(self.k_lat_set, dtype=np.float64)
            if lat.ndim != 2 or lat.shape[1] != 3 or not np.all(np.isfinite(lat)):
                raise ValueError(f"k_lat_set must have finite shape (M, 3), got {lat.shape}")
            if lat.shape[0] != lon.shape[0]:
                raise ValueError(
                    f"Paired sampling requires len(k_lon_set)==len(k_lat_set), "
                    f"got {lon.shape[0]} vs {lat.shape[0]}"
                )
        if self.std_y_const is not None and (not np.isfinite(self.std_y_const) or self.std_y_const < 0.0):
            raise ValueError(f"std_y_const must be finite and >= 0, got {self.std_y_const}")


def sample_parameter_indices(
    n_candidates: int,
    k_sampling: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample indices uniformly over the FULL inclusive range [0, n_candidates - 1]."""
    if n_candidates < 1:
        raise ValueError(f"n_candidates must be >= 1, got {n_candidates}")
    if k_sampling < 1:
        raise ValueError(f"k_sampling must be >= 1, got {k_sampling}")
    return rng.integers(0, n_candidates, size=k_sampling, endpoint=False)


def _rollout_lon(x_ini: np.ndarray, vx_ref: float, k_lon: np.ndarray, dt: float, n_steps: int) -> np.ndarray:
    k1, k2 = float(k_lon[0]), float(k_lon[1])
    a_mat = np.array(
        [
            [1.0, dt, 0.5 * dt * dt],
            [0.0, 1.0 - 0.5 * k1 * dt * dt, dt - 0.5 * k2 * dt * dt],
            [0.0, -k1 * dt, 1.0 - k2 * dt],
        ],
        dtype=np.float64,
    )
    b_vec = np.array([0.0, 0.5 * k1 * dt * dt * vx_ref, k1 * dt * vx_ref], dtype=np.float64)
    xs = np.empty(n_steps + 1, dtype=np.float64)
    cur = np.asarray(x_ini, dtype=np.float64).copy()
    xs[0] = cur[0]
    for t in range(1, n_steps + 1):
        cur = a_mat @ cur + b_vec
        xs[t] = cur[0]
    return xs


def _rollout_lat(y_ini: np.ndarray, y_ref: float, k_lat: np.ndarray, dt: float, n_steps: int) -> np.ndarray:
    k1, k2, k3 = float(k_lat[0]), float(k_lat[1]), float(k_lat[2])
    dt2 = dt * dt
    dt3 = dt2 * dt
    a_mat = np.array(
        [
            [1.0 - k1 * dt3 / 6.0, dt - k2 * dt3 / 6.0, 0.5 * dt2 - k3 * dt3 / 6.0],
            [-0.5 * k1 * dt2, 1.0 - 0.5 * k2 * dt2, dt - 0.5 * k3 * dt2],
            [-k1 * dt, -k2 * dt, 1.0 - k3 * dt],
        ],
        dtype=np.float64,
    )
    b_vec = np.array([k1 * dt3 / 6.0, 0.5 * k1 * dt2, k1 * dt], dtype=np.float64) * y_ref
    ys = np.empty(n_steps + 1, dtype=np.float64)
    cur = np.asarray(y_ini, dtype=np.float64).copy()
    ys[0] = cur[0]
    for t in range(1, n_steps + 1):
        cur = a_mat @ cur + b_vec
        ys[t] = cur[0]
    return ys


def estimate_trajectory_covariance_2d(
    x_ini_6d: np.ndarray,
    vx_ref: float,
    y_ref: float,
    sample_set: ParameterSampleSet,
    dt: float,
    horizon_steps: int,
    k_sampling: int,
    rng: np.random.Generator,
    cov_reg_eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate (T, 2) mean and full (T, 2, 2) unbiased covariance via paired sampling.

    Returns ``(mean_xy, cov_xy)`` where ``T = horizon_steps + 1``.
    """
    sample_set.validate()
    if k_sampling < 2:
        raise ValueError("k_sampling must be >= 2 for unbiased covariance estimation (ddof=1)")

    n_cand = sample_set.k_lon_set.shape[0]
    indices = sample_parameter_indices(n_cand, k_sampling, rng)
    t_len = horizon_steps + 1
    x_samples = np.empty((k_sampling, t_len), dtype=np.float64)
    y_samples = np.empty((k_sampling, t_len), dtype=np.float64)

    x_ini = np.asarray(x_ini_6d[:3], dtype=np.float64)
    y_ini = np.asarray(x_ini_6d[3:6], dtype=np.float64)

    for s_idx, r in enumerate(indices):
        x_samples[s_idx] = _rollout_lon(x_ini, vx_ref, sample_set.k_lon_set[r], dt, horizon_steps)
        if sample_set.k_lat_set is not None:
            y_samples[s_idx] = _rollout_lat(y_ini, y_ref, sample_set.k_lat_set[r], dt, horizon_steps)
        else:
            y_samples[s_idx] = y_ini[0]

    mean_xy = np.stack([np.mean(x_samples, axis=0), np.mean(y_samples, axis=0)], axis=-1)
    cov_xy = np.zeros((t_len, 2, 2), dtype=np.float64)
    for t in range(t_len):
        pts = np.stack([x_samples[:, t], y_samples[:, t]], axis=0)  # (2, K)
        c = np.cov(pts, ddof=1)
        if sample_set.k_lat_set is None and sample_set.std_y_const is not None and t > 0:
            # Grow lateral variance gently with horizon rather than flat constant
            c[1, 1] = max(c[1, 1], (sample_set.std_y_const ** 2) * (1.0 + 0.05 * t))
        c = 0.5 * (c + c.T) + cov_reg_eps * np.eye(2)
        cov_xy[t] = c
    return mean_xy, cov_xy
