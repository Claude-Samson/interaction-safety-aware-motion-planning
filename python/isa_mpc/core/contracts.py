"""Frozen data contracts for Bayesian Interaction Prediction Core v0.1.

All boundary validation lives here so internal algorithm modules remain pure,
explicit about coordinate frames/units/timestamps, and free of hidden globals.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Literal, Optional

import numpy as np


class CoordinateFrame(str, Enum):
    MAP_ENU = "map_enu"
    FRENET_ROAD = "frenet_road"
    EGO_BODY = "ego_body"


class BehaviorMode(str, Enum):
    LANE_KEEPING = "lane_keeping"
    LANE_CHANGE_LEFT = "lane_change_left"
    LANE_CHANGE_RIGHT = "lane_change_right"
    ACCELERATION = "acceleration"
    DECELERATION = "deceleration"
    YIELDING = "yielding"
    UNKNOWN_OOD = "unknown_ood"


class PredictionSource(str, Enum):
    NEURAL = "neural"
    BAYESIAN_IMM = "bayesian_imm"
    REACHABLE_FALLBACK = "reachable_fallback"


class PredictionStatus(str, Enum):
    OK = "ok"
    DEGRADED_FALLBACK = "degraded_fallback"
    DISAGREEMENT_DETECTED = "disagreement_detected"
    REACHABLE_ONLY = "reachable_only"
    INVALID = "invalid"


class CovarianceSemantics(str, Enum):
    POS_2D = "pos_2d"
    KINEMATIC_4D = "kinematic_4d"
    FULL_STATE_6D = "full_state_6d"


class ConfidenceSemantics(str, Enum):
    UNCALIBRATED_SCORE = "uncalibrated_score"
    PROBABILISTIC_CALIBRATED = "probabilistic_calibrated"
    ROBUST_BOUND = "robust_bound"
    REACHABLE_UNION = "reachable_union"


def covariance_dim(semantics: CovarianceSemantics) -> int:
    if semantics == CovarianceSemantics.POS_2D:
        return 2
    if semantics == CovarianceSemantics.KINEMATIC_4D:
        return 4
    if semantics == CovarianceSemantics.FULL_STATE_6D:
        return 6
    raise ValueError(f"Unsupported covariance semantics: {semantics}")


def _is_finite_scalar(val: float) -> bool:
    return isinstance(val, (int, float, np.floating, np.integer)) and math.isfinite(float(val))


def _check_psd_matrix(mat: np.ndarray, name: str, tol: float = 1e-7) -> None:
    if not np.all(np.isfinite(mat)):
        raise ValueError(f"{name} contains non-finite values")
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"{name} must be a square 2D matrix, got shape {mat.shape}")
    if not np.allclose(mat, mat.T, atol=1e-6, rtol=1e-5):
        raise ValueError(f"{name} must be symmetric")
    eigvals = np.linalg.eigvalsh(0.5 * (mat + mat.T))
    if float(np.min(eigvals)) < -tol:
        raise ValueError(f"{name} is not positive semi-definite (min eig={float(np.min(eigvals)):.3e})")


@dataclass(frozen=True)
class AgentState:
    agent_id: str
    agent_class: Literal["car", "truck", "bus", "vru", "unknown"]
    timestamp: float
    frame_id: int
    coordinate_frame: CoordinateFrame
    x: float
    y: float
    yaw: float
    vx: float
    vy: float
    ax: float
    ay: float
    yaw_rate: float
    length: float
    width: float
    lane_id: Optional[int] = None
    corridor_id: Optional[str] = None
    state_covariance: Optional[np.ndarray] = None
    covariance_semantics: CovarianceSemantics = CovarianceSemantics.FULL_STATE_6D

    def as_6d_vector(self) -> np.ndarray:
        """Return canonical 6D state [x, vx, ax, y, vy, ay]."""
        return np.array(
            [self.x, self.vx, self.ax, self.y, self.vy, self.ay],
            dtype=np.float64,
        )

    def as_obs_3d(self) -> np.ndarray:
        """Return canonical 3D observation [x, vx, y] matching original H."""
        return np.array([self.x, self.vx, self.y], dtype=np.float64)

    def validate(self) -> None:
        validate_agent_state(self)


@dataclass(frozen=True)
class ModePrediction:
    mode_id: BehaviorMode
    probability: float
    trajectory: np.ndarray  # shape (T, 6): [x, vx, ax, y, vy, ay]
    covariance: np.ndarray  # shape (T, D, D)
    covariance_semantics: CovarianceSemantics
    validity: bool = True
    is_calibrated: bool = False

    def pos_2d_mean(self) -> np.ndarray:
        """Return (T, 2) [x, y] trajectory."""
        return self.trajectory[:, [0, 3]]

    def pos_2d_cov(self) -> np.ndarray:
        """Extract (T, 2, 2) position covariance matching [x, y]."""
        if self.covariance_semantics == CovarianceSemantics.POS_2D:
            return self.covariance
        if self.covariance_semantics == CovarianceSemantics.KINEMATIC_4D:
            return self.covariance[:, :2, :2]
        if self.covariance_semantics == CovarianceSemantics.FULL_STATE_6D:
            idx = np.array([0, 3])
            return self.covariance[:, idx[:, None], idx[None, :]]
        raise ValueError(f"Unsupported semantics: {self.covariance_semantics}")

    def validate(self, expected_steps: Optional[int] = None) -> None:
        validate_mode_prediction(self, expected_steps=expected_steps)


@dataclass(frozen=True)
class DisagreementMetrics:
    mode_js_divergence: float
    min_traj_l2_m: float
    mahalanobis_distance: float
    triggered: bool
    reason: str = ""


@dataclass(frozen=True)
class AgentPrediction:
    agent_id: str
    prediction_timestamp: float
    valid_until_timestamp: float
    time_grid: np.ndarray
    coordinate_frame: CoordinateFrame
    prediction_source: PredictionSource
    prediction_status: PredictionStatus
    confidence_semantics: ConfidenceSemantics
    modes: tuple[ModePrediction, ...]
    disagreement: Optional[DisagreementMetrics] = None
    auxiliary_imm_modes: tuple[ModePrediction, ...] = ()
    failure_reason: str = ""

    def is_expired(self, now: float) -> bool:
        return (not _is_finite_scalar(now)) or (float(now) > float(self.valid_until_timestamp))

    def validate(self) -> None:
        validate_agent_prediction(self)


@dataclass(frozen=True)
class SafetyOccupancy:
    agent_id: str
    timestamp: float
    valid_until_timestamp: float
    time_grid: np.ndarray
    coordinate_frame: CoordinateFrame
    mode_id: BehaviorMode
    mode_probability: float
    prediction_source: PredictionSource
    occupancy_polygons: tuple[np.ndarray, ...]
    uncertainty_margin_m: dict[str, float]
    confidence_semantics: ConfidenceSemantics
    validity: bool = True

    def validate(self) -> None:
        validate_safety_occupancy(self)


def validate_agent_state(state: AgentState) -> None:
    if not state.agent_id or not isinstance(state.agent_id, str):
        raise ValueError("agent_id must be a non-empty string")
    if not isinstance(state.coordinate_frame, CoordinateFrame):
        raise ValueError(f"Invalid coordinate_frame: {state.coordinate_frame}")
    if not isinstance(state.covariance_semantics, CovarianceSemantics):
        raise ValueError(f"Invalid covariance_semantics: {state.covariance_semantics}")
    for fname in (
        "timestamp",
        "x",
        "y",
        "yaw",
        "vx",
        "vy",
        "ax",
        "ay",
        "yaw_rate",
        "length",
        "width",
    ):
        val = getattr(state, fname)
        if not _is_finite_scalar(val):
            raise ValueError(f"AgentState.{fname} must be finite, got {val}")
    if state.length <= 0.0 or state.width <= 0.0:
        raise ValueError(f"Vehicle dimensions must be positive, got ({state.length}, {state.width})")
    if state.frame_id < 0:
        raise ValueError(f"frame_id must be non-negative, got {state.frame_id}")
    if state.state_covariance is not None:
        dim = covariance_dim(state.covariance_semantics)
        cov = np.asarray(state.state_covariance, dtype=np.float64)
        if cov.shape != (dim, dim):
            raise ValueError(
                f"state_covariance shape {cov.shape} does not match "
                f"{state.covariance_semantics.value} ({dim}, {dim})"
            )
        _check_psd_matrix(cov, "state_covariance")


def validate_mode_prediction(mode: ModePrediction, expected_steps: Optional[int] = None) -> None:
    if not isinstance(mode.mode_id, BehaviorMode):
        raise ValueError(f"Invalid mode_id: {mode.mode_id}")
    if not isinstance(mode.covariance_semantics, CovarianceSemantics):
        raise ValueError(f"Invalid covariance_semantics: {mode.covariance_semantics}")
    if not _is_finite_scalar(mode.probability) or not (0.0 <= float(mode.probability) <= 1.0 + 1e-9):
        raise ValueError(f"Mode probability must be in [0, 1], got {mode.probability}")
    traj = np.asarray(mode.trajectory, dtype=np.float64)
    cov = np.asarray(mode.covariance, dtype=np.float64)
    if traj.ndim != 2 or traj.shape[1] != 6:
        raise ValueError(f"trajectory must have shape (T, 6), got {traj.shape}")
    if not np.all(np.isfinite(traj)):
        raise ValueError("trajectory contains non-finite values")
    t_steps = traj.shape[0]
    if expected_steps is not None and t_steps != expected_steps:
        raise ValueError(f"trajectory length {t_steps} != expected time_grid length {expected_steps}")
    dim = covariance_dim(mode.covariance_semantics)
    if cov.shape != (t_steps, dim, dim):
        raise ValueError(
            f"covariance shape {cov.shape} does not match ({t_steps}, {dim}, {dim}) "
            f"for {mode.covariance_semantics.value}"
        )
    for step_idx in range(t_steps):
        _check_psd_matrix(cov[step_idx], f"covariance[{step_idx}]")


def validate_agent_prediction(pred: AgentPrediction) -> None:
    if not pred.agent_id or not isinstance(pred.agent_id, str):
        raise ValueError("agent_id must be a non-empty string")
    if not _is_finite_scalar(pred.prediction_timestamp) or not _is_finite_scalar(pred.valid_until_timestamp):
        raise ValueError("prediction timestamps must be finite")
    if pred.valid_until_timestamp <= pred.prediction_timestamp:
        raise ValueError(
            f"valid_until_timestamp ({pred.valid_until_timestamp}) must exceed "
            f"prediction_timestamp ({pred.prediction_timestamp})"
        )
    tgrid = np.asarray(pred.time_grid, dtype=np.float64)
    if tgrid.ndim != 1 or tgrid.size < 2 or not np.all(np.isfinite(tgrid)):
        raise ValueError("time_grid must be a finite 1D array of length >= 2")
    if not np.all(np.diff(tgrid) > 0.0):
        raise ValueError("time_grid must be strictly increasing")
    if not isinstance(pred.coordinate_frame, CoordinateFrame):
        raise ValueError(f"Invalid coordinate_frame: {pred.coordinate_frame}")
    if not isinstance(pred.prediction_source, PredictionSource):
        raise ValueError(f"Invalid prediction_source: {pred.prediction_source}")
    if not isinstance(pred.prediction_status, PredictionStatus):
        raise ValueError(f"Invalid prediction_status: {pred.prediction_status}")
    if not isinstance(pred.confidence_semantics, ConfidenceSemantics):
        raise ValueError(f"Invalid confidence_semantics: {pred.confidence_semantics}")

    if pred.prediction_status != PredictionStatus.INVALID:
        if len(pred.modes) == 0:
            raise ValueError("Non-INVALID AgentPrediction must contain at least one mode")
        prob_sum = 0.0
        for m in pred.modes:
            validate_mode_prediction(m, expected_steps=int(tgrid.size))
            prob_sum += float(m.probability)
            if pred.confidence_semantics == ConfidenceSemantics.PROBABILISTIC_CALIBRATED and not m.is_calibrated:
                raise ValueError(
                    "confidence_semantics is PROBABILISTIC_CALIBRATED but mode.is_calibrated is False"
                )
        if abs(prob_sum - 1.0) > 1e-6:
            raise ValueError(f"Mode probabilities must sum to 1.0, got {prob_sum:.8f}")

    if len(pred.auxiliary_imm_modes) > 0:
        aux_sum = 0.0
        for m in pred.auxiliary_imm_modes:
            validate_mode_prediction(m, expected_steps=int(tgrid.size))
            aux_sum += float(m.probability)
        if abs(aux_sum - 1.0) > 1e-6:
            raise ValueError(f"auxiliary_imm_modes probabilities must sum to 1.0, got {aux_sum:.8f}")


def validate_safety_occupancy(occ: SafetyOccupancy) -> None:
    if not occ.agent_id:
        raise ValueError("agent_id must be non-empty")
    if not _is_finite_scalar(occ.timestamp) or not _is_finite_scalar(occ.valid_until_timestamp):
        raise ValueError("SafetyOccupancy timestamps must be finite")
    if occ.valid_until_timestamp <= occ.timestamp:
        raise ValueError("valid_until_timestamp must exceed timestamp")
    tgrid = np.asarray(occ.time_grid, dtype=np.float64)
    if tgrid.ndim != 1 or tgrid.size < 2 or not np.all(np.diff(tgrid) > 0.0):
        raise ValueError("time_grid must be strictly increasing with length >= 2")
    if not _is_finite_scalar(occ.mode_probability) or not (0.0 <= occ.mode_probability <= 1.0 + 1e-9):
        raise ValueError(f"Invalid mode_probability: {occ.mode_probability}")
    if len(occ.occupancy_polygons) != tgrid.size:
        raise ValueError(
            f"occupancy_polygons length {len(occ.occupancy_polygons)} != time_grid length {tgrid.size}"
        )
    for idx, poly in enumerate(occ.occupancy_polygons):
        arr = np.asarray(poly, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] != 2 or not np.all(np.isfinite(arr)):
            raise ValueError(f"occupancy_polygons[{idx}] must have finite shape (V>=3, 2), got {arr.shape}")
    for key, val in occ.uncertainty_margin_m.items():
        if not _is_finite_scalar(val) or float(val) < 0.0:
            raise ValueError(f"uncertainty_margin_m[{key!r}] must be finite and >= 0, got {val}")
