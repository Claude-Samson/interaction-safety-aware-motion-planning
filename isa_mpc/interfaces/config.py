"""Explicit configuration dataclasses for Bayesian Interaction Prediction Core v0.1."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from isa_mpc.interfaces.contracts import BehaviorMode, CoordinateFrame


DEFAULT_BEHAVIOR_MODES: tuple[BehaviorMode, ...] = (
    BehaviorMode.LANE_KEEPING,
    BehaviorMode.LANE_CHANGE_LEFT,
    BehaviorMode.LANE_CHANGE_RIGHT,
    BehaviorMode.ACCELERATION,
    BehaviorMode.DECELERATION,
    BehaviorMode.YIELDING,
    BehaviorMode.UNKNOWN_OOD,
)


@dataclass(frozen=True)
class IMMConfig:
    dt: float = 0.32
    horizon_steps: int = 25
    lane_centers: tuple[float, ...] = (1.875, 5.625, 9.375)
    lane_bounds: tuple[float, ...] = (0.0, 3.75, 7.5, 11.25)
    speed_limits: tuple[Optional[float], ...] = (65.0 / 3.6, 90.0 / 3.6, 90.0 / 3.6)
    modes: tuple[BehaviorMode, ...] = DEFAULT_BEHAVIOR_MODES
    coordinate_frame: CoordinateFrame = CoordinateFrame.MAP_ENU
    validity_duration_s: float = 0.64

    # Nominal controller gains (longitudinal [k1, k2], lateral [k1, k2, k3])
    k_lon_nominal: tuple[float, float] = (0.25, 0.70)
    k_lat_nominal: tuple[float, float, float] = (0.18, 0.85, 1.35)
    accel_target_mps2: float = 1.5
    decel_target_mps2: float = -2.5
    yield_speed_ratio: float = 0.65

    # Process & observation noise (strictly SPD, fixing G1-07 Q[5,5]=0)
    q_diag_nominal: tuple[float, float, float, float, float, float] = (
        0.15, 0.25, 0.20, 0.05, 0.08, 0.05
    )
    q_diag_lane_change: tuple[float, float, float, float, float, float] = (
        0.20, 0.30, 0.25, 0.18, 0.25, 0.15
    )
    q_diag_ood: tuple[float, float, float, float, float, float] = (
        1.50, 2.50, 2.00, 1.00, 1.50, 1.00
    )
    r_obs_diag: tuple[float, float, float] = (0.04, 0.09, 0.04)  # [x, vx, y]
    init_cov_diag: tuple[float, float, float, float, float, float] = (
        0.25, 0.50, 0.50, 0.15, 0.25, 0.25
    )

    # Mode transition & likelihood numerical stability (fixing G1-07, G1-10)
    self_transition_prob: float = 0.82
    min_transition_prob: float = 0.005
    ood_transition_prob: float = 0.02
    likelihood_temperature: float = 1.0
    prior_cost_weight: float = 0.0  # default 0.0 -> pure Bayesian observation posterior
    cov_reg_eps: float = 1e-6
    is_calibrated: bool = False
    max_observation_age_s: float = 1.0

    # Optional parameter uncertainty sampling augmentation
    use_parameter_sampling: bool = False
    k_sampling: int = 30
    rng_seed: Optional[int] = 42

    def validate(self) -> None:
        if self.dt <= 0.0 or self.horizon_steps < 1:
            raise ValueError("dt must be > 0 and horizon_steps >= 1")
        if len(self.lane_centers) < 1 or len(self.lane_bounds) != len(self.lane_centers) + 1:
            raise ValueError("lane_bounds must have len(lane_centers) + 1 entries")
        if len(self.speed_limits) != len(self.lane_centers):
            raise ValueError("speed_limits must match lane_centers length")
        if self.likelihood_temperature <= 0.0:
            raise ValueError("likelihood_temperature must be > 0")
        if self.prior_cost_weight < 0.0:
            raise ValueError("prior_cost_weight must be >= 0")
        if not (0.0 < self.self_transition_prob < 1.0):
            raise ValueError("self_transition_prob must be in (0, 1)")
        if self.min_transition_prob <= 0.0:
            raise ValueError("min_transition_prob must be > 0 for ergodicity")
        if self.validity_duration_s <= 0.0:
            raise ValueError("validity_duration_s must be > 0")


@dataclass(frozen=True)
class DisagreementConfig:
    js_divergence_threshold: float = 0.30     # [0, ln(2) ≈ 0.693]
    traj_l2_threshold_m: float = 3.5          # max horizon L2 mismatch [m]
    mahalanobis_threshold: float = 3.5        # peak 2D Mahalanobis distance
    eval_horizon_indices: Optional[tuple[int, ...]] = None  # None -> all steps >= 1
    ood_fallback_threshold: float = 0.60      # IMM p(UNKNOWN_OOD) threshold for reachable fallback
    max_nn_latency_s: float = 0.50


@dataclass(frozen=True)
class ReachableConfig:
    dt: float = 0.32
    horizon_steps: int = 25
    max_accel_mps2: float = 3.0
    max_decel_mps2: float = -6.0
    max_lat_accel_mps2: float = 3.5
    max_speed_mps: float = 40.0
    min_speed_mps: float = 0.0
    validity_duration_s: float = 0.64
    coordinate_frame: CoordinateFrame = CoordinateFrame.MAP_ENU


@dataclass(frozen=True)
class CalibrationConfig:
    num_ece_bins: int = 10
    coverage_confidence_level: float = 0.95  # 2D chi-square quantile (chi2_2(0.95) ≈ 5.9915)
    min_temperature: float = 0.25
    max_temperature: float = 10.0
    grid_points: int = 80
