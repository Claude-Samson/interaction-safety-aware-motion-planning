"""6D behavior sub-models and ergodic mode transition matrices for Bayesian IMM.

Canonical 6D state ordering matches the original repository for clean comparison:
    x = [px, vx, ax, py, vy, ay]^T
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from isa_mpc.interfaces.config import IMMConfig
from isa_mpc.interfaces.contracts import BehaviorMode


@dataclass(frozen=True)
class ModeDynamics:
    mode: BehaviorMode
    f_mat: np.ndarray        # (6, 6) discrete state transition
    e_vec: np.ndarray        # (6,) discrete affine input term
    q_filter: np.ndarray     # (6, 6) SPD filter process noise
    q_predict: np.ndarray    # (6, 6) SPD multi-step prediction process noise
    target_lane_idx: int
    target_speed_mps: float


def resolve_lane_index(y: float, lane_bounds: tuple[float, ...]) -> int:
    """Resolve 0-based lane index with safe clamping at outer road boundaries.

    Fixes the original boundary bug where ``y < L_Bound[0]`` returned a raw float
    in ``Priority_Sort.Define_lane_location`` and differed from ``LookLane``.
    """
    n_lanes = len(lane_bounds) - 1
    if n_lanes <= 1:
        return 0
    for idx in range(n_lanes):
        upper = lane_bounds[idx + 1]
        if idx == n_lanes - 1 or y <= upper:
            return idx
    return n_lanes - 1


def _tracking_matrices(
    dt: float,
    k_lon: tuple[float, float],
    k_lat: tuple[float, float, float],
    vx_ref: float,
    y_ref: float,
) -> tuple[np.ndarray, np.ndarray]:
    kl1, kl2 = float(k_lon[0]), float(k_lon[1])
    ka1, ka2, ka3 = float(k_lat[0]), float(k_lat[1]), float(k_lat[2])
    dt2 = dt * dt
    dt3 = dt2 * dt
    f_mat = np.array(
        [
            [1.0, dt, 0.5 * dt2, 0.0, 0.0, 0.0],
            [0.0, 1.0 - 0.5 * kl1 * dt2, dt - 0.5 * kl2 * dt2, 0.0, 0.0, 0.0],
            [0.0, -kl1 * dt, 1.0 - kl2 * dt, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0 - ka1 * dt3 / 6.0, dt - ka2 * dt3 / 6.0, 0.5 * dt2 - ka3 * dt3 / 6.0],
            [0.0, 0.0, 0.0, -0.5 * ka1 * dt2, 1.0 - 0.5 * ka2 * dt2, dt - 0.5 * ka3 * dt2],
            [0.0, 0.0, 0.0, -ka1 * dt, -ka2 * dt, 1.0 - ka3 * dt],
        ],
        dtype=np.float64,
    )
    e_vec = np.array(
        [
            0.0,
            0.5 * kl1 * dt2 * vx_ref,
            kl1 * dt * vx_ref,
            (dt3 / 6.0) * ka1 * y_ref,
            0.5 * dt2 * ka1 * y_ref,
            dt * ka1 * y_ref,
        ],
        dtype=np.float64,
    )
    return f_mat, e_vec


def _constant_accel_tracking_matrices(
    dt: float,
    k_lat: tuple[float, float, float],
    a_target: float,
    y_ref: float,
    accel_relax_gain: float = 0.8,
) -> tuple[np.ndarray, np.ndarray]:
    """Longitudinal acceleration-tracking + lateral lane-keeping linear model."""
    ka1, ka2, ka3 = float(k_lat[0]), float(k_lat[1]), float(k_lat[2])
    dt2 = dt * dt
    dt3 = dt2 * dt
    alpha = min(max(accel_relax_gain * dt, 0.05), 0.95)
    f_mat = np.array(
        [
            [1.0, dt, 0.5 * dt2, 0.0, 0.0, 0.0],
            [0.0, 1.0, dt, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0 - alpha, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0 - ka1 * dt3 / 6.0, dt - ka2 * dt3 / 6.0, 0.5 * dt2 - ka3 * dt3 / 6.0],
            [0.0, 0.0, 0.0, -0.5 * ka1 * dt2, 1.0 - 0.5 * ka2 * dt2, dt - 0.5 * ka3 * dt2],
            [0.0, 0.0, 0.0, -ka1 * dt, -ka2 * dt, 1.0 - ka3 * dt],
        ],
        dtype=np.float64,
    )
    e_vec = np.array(
        [
            0.0,
            0.0,
            alpha * a_target,
            (dt3 / 6.0) * ka1 * y_ref,
            0.5 * dt2 * ka1 * y_ref,
            dt * ka1 * y_ref,
        ],
        dtype=np.float64,
    )
    return f_mat, e_vec


def _ood_random_walk_matrices(dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Weak-prior nearly-constant-acceleration random walk for UNKNOWN_OOD mode."""
    dt2 = dt * dt
    block = np.array(
        [
            [1.0, dt, 0.5 * dt2],
            [0.0, 1.0, dt],
            [0.0, 0.0, 0.85],  # gentle damping on acceleration drift
        ],
        dtype=np.float64,
    )
    f_mat = np.zeros((6, 6), dtype=np.float64)
    f_mat[:3, :3] = block
    f_mat[3:, 3:] = block
    e_vec = np.zeros(6, dtype=np.float64)
    return f_mat, e_vec


def build_mode_dynamics(
    mode: BehaviorMode,
    current_lane_idx: int,
    current_vx: float,
    config: IMMConfig,
    ego_plan: Optional[np.ndarray] = None,
) -> ModeDynamics:
    """Construct discrete 6D dynamics and SPD process noise for a given behavior mode.

    Includes an optional ``ego_plan`` hook (Phase 2 L2 conditional response):
    when provided and the ego trajectory approaches closely, ``YIELDING`` lowers
    its target reference speed further.
    """
    n_lanes = len(config.lane_centers)
    cur_lane = int(np.clip(current_lane_idx, 0, n_lanes - 1))

    def _lane_cruise_speed(lane_idx: int) -> float:
        lim = config.speed_limits[lane_idx]
        if lim is None:
            return max(0.0, float(current_vx))
        lim_f = float(lim)
        return max(0.0, min(max(float(current_vx), 0.5 * lim_f), lim_f * 1.15))

    v_cruise = _lane_cruise_speed(cur_lane)

    q_nom = np.diag(np.asarray(config.q_diag_nominal, dtype=np.float64))
    q_lc = np.diag(np.asarray(config.q_diag_lane_change, dtype=np.float64))
    q_ood = np.diag(np.asarray(config.q_diag_ood, dtype=np.float64))

    if mode == BehaviorMode.LANE_KEEPING:
        y_ref = float(config.lane_centers[cur_lane])
        f_mat, e_vec = _tracking_matrices(
            config.dt, config.k_lon_nominal, config.k_lat_nominal, v_cruise, y_ref
        )
        return ModeDynamics(mode, f_mat, e_vec, q_nom, q_nom, cur_lane, v_cruise)

    if mode == BehaviorMode.LANE_CHANGE_LEFT:
        # Higher lane index == left lane in standard positive-y left convention
        tgt_lane = min(cur_lane + 1, n_lanes - 1)
        y_ref = float(config.lane_centers[tgt_lane])
        v_ref = _lane_cruise_speed(tgt_lane)
        f_mat, e_vec = _tracking_matrices(
            config.dt, config.k_lon_nominal, config.k_lat_nominal, v_ref, y_ref
        )
        # Add mild x-y process covariance coupling during lane change
        q_lc_coupled = q_lc.copy()
        q_lc_coupled[0, 3] = q_lc_coupled[3, 0] = 0.04
        return ModeDynamics(mode, f_mat, e_vec, q_lc_coupled, q_lc_coupled, tgt_lane, v_ref)

    if mode == BehaviorMode.LANE_CHANGE_RIGHT:
        tgt_lane = max(cur_lane - 1, 0)
        y_ref = float(config.lane_centers[tgt_lane])
        v_ref = _lane_cruise_speed(tgt_lane)
        f_mat, e_vec = _tracking_matrices(
            config.dt, config.k_lon_nominal, config.k_lat_nominal, v_ref, y_ref
        )
        q_lc_coupled = q_lc.copy()
        q_lc_coupled[0, 3] = q_lc_coupled[3, 0] = -0.04
        return ModeDynamics(mode, f_mat, e_vec, q_lc_coupled, q_lc_coupled, tgt_lane, v_ref)

    if mode == BehaviorMode.ACCELERATION:
        y_ref = float(config.lane_centers[cur_lane])
        f_mat, e_vec = _constant_accel_tracking_matrices(
            config.dt, config.k_lat_nominal, config.accel_target_mps2, y_ref
        )
        v_lim_cur = config.speed_limits[cur_lane]
        v_acc_tgt = max(float(current_vx) + 5.0, float(v_lim_cur) * 1.2 if v_lim_cur is not None else float(current_vx) + 5.0)
        return ModeDynamics(mode, f_mat, e_vec, q_nom * 1.25, q_nom * 1.25, cur_lane, v_acc_tgt)

    if mode == BehaviorMode.DECELERATION:
        y_ref = float(config.lane_centers[cur_lane])
        f_mat, e_vec = _constant_accel_tracking_matrices(
            config.dt, config.k_lat_nominal, config.decel_target_mps2, y_ref
        )
        return ModeDynamics(mode, f_mat, e_vec, q_nom * 1.5, q_nom * 1.5, cur_lane, 0.0)

    if mode == BehaviorMode.YIELDING:
        y_ref = float(config.lane_centers[cur_lane])
        ratio = config.yield_speed_ratio
        if ego_plan is not None and ego_plan.size >= 2:
            # Phase 2 L2 hook: yield slightly more when ego_plan is provided
            ratio = max(0.35, ratio - 0.15)
        v_yield = max(0.0, current_vx * ratio)
        f_mat, e_vec = _tracking_matrices(
            config.dt, (0.45, 0.90), config.k_lat_nominal, v_yield, y_ref
        )
        return ModeDynamics(mode, f_mat, e_vec, q_nom * 1.3, q_nom * 1.3, cur_lane, v_yield)

    if mode == BehaviorMode.UNKNOWN_OOD:
        f_mat, e_vec = _ood_random_walk_matrices(config.dt)
        return ModeDynamics(mode, f_mat, e_vec, q_ood, q_ood, cur_lane, current_vx)

    raise ValueError(f"Unsupported behavior mode: {mode}")


def build_ergodic_transition_matrix(
    modes: tuple[BehaviorMode, ...],
    current_lane_idx: int,
    n_lanes: int,
    config: IMMConfig,
) -> np.ndarray:
    """Build strictly positive, row-stochastic transition matrix Pi[j, i] = P(m_k=i | m_{k-1}=j).

    Always ergodic (min entry >= min_transition_prob > 0) so sudden lane jumps
    or perception glitches can never produce an all-zero transition matrix (fixing G1-07).
    Infeasible outward lane changes at road edges receive reduced (but positive) mass.
    """
    n_m = len(modes)
    pi = np.full((n_m, n_m), config.min_transition_prob, dtype=np.float64)

    for j, m_from in enumerate(modes):
        for i, m_to in enumerate(modes):
            if i == j:
                pi[j, i] = config.self_transition_prob
            elif m_to == BehaviorMode.UNKNOWN_OOD:
                pi[j, i] = config.ood_transition_prob
            elif m_from == BehaviorMode.UNKNOWN_OOD:
                # Allow recovery from OOD back to normal modes
                pi[j, i] = (1.0 - config.self_transition_prob) / max(n_m - 1, 1)
            else:
                # Mildly down-weight outward lane change when already on boundary lane
                if m_to == BehaviorMode.LANE_CHANGE_LEFT and current_lane_idx >= n_lanes - 1:
                    pi[j, i] = config.min_transition_prob
                elif m_to == BehaviorMode.LANE_CHANGE_RIGHT and current_lane_idx <= 0:
                    pi[j, i] = config.min_transition_prob
                else:
                    pi[j, i] = max(config.min_transition_prob, 0.03)
        # Normalize each row to exact 1.0
        pi[j, :] /= np.sum(pi[j, :])
    return pi
