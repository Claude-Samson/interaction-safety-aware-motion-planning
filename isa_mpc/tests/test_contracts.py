"""Unit tests for frozen Layer 1 <-> Layer 2 data contracts."""

from __future__ import annotations

import numpy as np
import pytest

from isa_mpc.interfaces.contracts import (
    AgentPrediction,
    AgentState,
    BehaviorMode,
    ConfidenceSemantics,
    CoordinateFrame,
    CovarianceSemantics,
    ModePrediction,
    PredictionSource,
    PredictionStatus,
    SafetyOccupancy,
)


def _sample_state(**overrides) -> AgentState:
    base = dict(
        agent_id="SV_1",
        agent_class="car",
        timestamp=1.0,
        frame_id=3,
        coordinate_frame=CoordinateFrame.MAP_ENU,
        x=50.0,
        y=5.625,
        yaw=0.0,
        vx=20.0,
        vy=0.0,
        ax=0.0,
        ay=0.0,
        yaw_rate=0.0,
        length=4.5,
        width=1.9,
    )
    base.update(overrides)
    return AgentState(**base)


def _sample_mode(t_len: int = 5, prob: float = 1.0, is_calibrated: bool = False) -> ModePrediction:
    traj = np.zeros((t_len, 6), dtype=np.float64)
    cov = np.repeat(np.eye(2, dtype=np.float64)[None, :, :], t_len, axis=0)
    return ModePrediction(
        mode_id=BehaviorMode.LANE_KEEPING,
        probability=prob,
        trajectory=traj,
        covariance=cov,
        covariance_semantics=CovarianceSemantics.POS_2D,
        validity=True,
        is_calibrated=is_calibrated,
    )


def test_agent_state_valid_and_invalid_boundaries() -> None:
    st = _sample_state()
    st.validate()
    assert st.as_6d_vector().shape == (6,)
    assert st.as_obs_3d().shape == (3,)

    with pytest.raises(ValueError, match="finite"):
        _sample_state(vx=float("nan")).validate()

    with pytest.raises(ValueError, match="positive"):
        _sample_state(length=0.0).validate()

    with pytest.raises(ValueError, match="does not match"):
        _sample_state(
            state_covariance=np.eye(2),
            covariance_semantics=CovarianceSemantics.FULL_STATE_6D,
        ).validate()

    bad_cov = np.array([[1.0, 2.0], [2.0, 1.0]])  # indefinite (eigvals -1, 3)
    with pytest.raises(ValueError, match="positive semi-definite"):
        _sample_state(
            state_covariance=bad_cov,
            covariance_semantics=CovarianceSemantics.POS_2D,
        ).validate()


def test_agent_prediction_invariants() -> None:
    tgrid = np.arange(5, dtype=np.float64) * 0.32
    pred = AgentPrediction(
        agent_id="SV_1",
        prediction_timestamp=1.0,
        valid_until_timestamp=1.64,
        time_grid=tgrid,
        coordinate_frame=CoordinateFrame.MAP_ENU,
        prediction_source=PredictionSource.BAYESIAN_IMM,
        prediction_status=PredictionStatus.OK,
        confidence_semantics=ConfidenceSemantics.UNCALIBRATED_SCORE,
        modes=(_sample_mode(5, 0.6), _sample_mode(5, 0.4)),
    )
    pred.validate()
    assert not pred.is_expired(1.5)
    assert pred.is_expired(1.7)

    # Unnormalized probabilities must fail
    with pytest.raises(ValueError, match="sum to 1.0"):
        AgentPrediction(
            agent_id="SV_1",
            prediction_timestamp=1.0,
            valid_until_timestamp=1.64,
            time_grid=tgrid,
            coordinate_frame=CoordinateFrame.MAP_ENU,
            prediction_source=PredictionSource.BAYESIAN_IMM,
            prediction_status=PredictionStatus.OK,
            confidence_semantics=ConfidenceSemantics.UNCALIBRATED_SCORE,
            modes=(_sample_mode(5, 0.5),),
        ).validate()

    # Claiming PROBABILISTIC_CALIBRATED when mode.is_calibrated=False must fail
    with pytest.raises(ValueError, match="is_calibrated is False"):
        AgentPrediction(
            agent_id="SV_1",
            prediction_timestamp=1.0,
            valid_until_timestamp=1.64,
            time_grid=tgrid,
            coordinate_frame=CoordinateFrame.MAP_ENU,
            prediction_source=PredictionSource.BAYESIAN_IMM,
            prediction_status=PredictionStatus.OK,
            confidence_semantics=ConfidenceSemantics.PROBABILISTIC_CALIBRATED,
            modes=(_sample_mode(5, 1.0, is_calibrated=False),),
        ).validate()


def test_safety_occupancy_contract() -> None:
    tgrid = np.array([0.0, 0.32, 0.64], dtype=np.float64)
    box = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 2.0], [0.0, 2.0]], dtype=np.float64)
    occ = SafetyOccupancy(
        agent_id="SV_1",
        timestamp=1.0,
        valid_until_timestamp=1.64,
        time_grid=tgrid,
        coordinate_frame=CoordinateFrame.MAP_ENU,
        mode_id=BehaviorMode.LANE_KEEPING,
        mode_probability=0.8,
        prediction_source=PredictionSource.BAYESIAN_IMM,
        occupancy_polygons=(box, box + 1.0, box + 2.0),
        uncertainty_margin_m={"prediction": 0.4, "localization": 0.15, "model": 0.1},
        confidence_semantics=ConfidenceSemantics.ROBUST_BOUND,
    )
    occ.validate()

    with pytest.raises(ValueError, match="occupancy_polygons length"):
        SafetyOccupancy(
            agent_id="SV_1",
            timestamp=1.0,
            valid_until_timestamp=1.64,
            time_grid=tgrid,
            coordinate_frame=CoordinateFrame.MAP_ENU,
            mode_id=BehaviorMode.LANE_KEEPING,
            mode_probability=0.8,
            prediction_source=PredictionSource.BAYESIAN_IMM,
            occupancy_polygons=(box,),
            uncertainty_margin_m={"prediction": 0.4},
            confidence_semantics=ConfidenceSemantics.ROBUST_BOUND,
        ).validate()
