"""Unit tests for Layer 2-A Multi-modal Temporal Occupancy Tube & SAT polygon geometry."""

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
    DisagreementMetrics,
    ModePrediction,
    PredictionSource,
    PredictionStatus,
)
from isa_mpc.occupancy.multimodal_occupancy import (
    MultiModalOccupancyBuilder,
    OccupancyBuilderConfig,
    compare_multimodal_vs_single_aabb_area,
)
from isa_mpc.occupancy.polygon_occupancy import (
    oriented_box_polygon,
    polygon_min_distance,
    polygons_intersect,
)


def _sv_state(y: float = 5.625, ts: float = 1.0) -> AgentState:
    return AgentState(
        agent_id="SV_BI",
        agent_class="car",
        timestamp=ts,
        frame_id=3,
        coordinate_frame=CoordinateFrame.MAP_ENU,
        x=50.0,
        y=y,
        yaw=0.0,
        vx=20.0,
        vy=0.0,
        ax=0.0,
        ay=0.0,
        yaw_rate=0.0,
        length=4.5,
        width=1.9,
    )


def _mode(mode_id: BehaviorMode, y_end: float, prob: float, t_len: int = 10) -> ModePrediction:
    traj = np.zeros((t_len, 6), dtype=np.float64)
    cov = np.zeros((t_len, 2, 2), dtype=np.float64)
    for k in range(t_len):
        t = k * 0.32
        traj[k] = [50.0 + 20.0 * t, 20.0, 0.0, y_end, 0.0, 0.0]
        cov[k] = np.array([[0.15 + 0.05 * k, 0.02 * k], [0.02 * k, 0.06 + 0.01 * k]], dtype=np.float64)
    return ModePrediction(
        mode_id=mode_id,
        probability=prob,
        trajectory=traj,
        covariance=cov,
        covariance_semantics=CovarianceSemantics.POS_2D,
        validity=True,
        is_calibrated=False,
    )


def test_sat_collision_and_exact_distance() -> None:
    box_a = oriented_box_polygon(0.0, 0.0, 0.0, length=4.0, width=2.0)
    box_b = oriented_box_polygon(5.0, 0.0, 0.0, length=4.0, width=2.0)  # gap = 1.0 m
    box_c = oriented_box_polygon(3.5, 0.0, 0.0, length=4.0, width=2.0)  # overlaps by 0.5 m

    assert not polygons_intersect(box_a, box_b)
    assert abs(polygon_min_distance(box_a, box_b) - 1.0) < 1e-9
    assert polygons_intersect(box_a, box_c)
    assert polygon_min_distance(box_a, box_c) == 0.0


def test_multimodal_preserves_disconnected_topology_vs_aabb_collapse() -> None:
    """Two separated modes (Lane 1 y=1.875 and Lane 3 y=9.375) MUST leave Lane 2 (y=5.625) open."""
    t_len = 10
    tgrid = np.arange(t_len, dtype=np.float64) * 0.32
    pred = AgentPrediction(
        agent_id="SV_BI",
        prediction_timestamp=1.0,
        valid_until_timestamp=1.64,
        time_grid=tgrid,
        coordinate_frame=CoordinateFrame.MAP_ENU,
        prediction_source=PredictionSource.BAYESIAN_IMM,
        prediction_status=PredictionStatus.OK,
        confidence_semantics=ConfidenceSemantics.UNCALIBRATED_SCORE,
        modes=(
            _mode(BehaviorMode.LANE_CHANGE_RIGHT, y_end=1.875, prob=0.5, t_len=t_len),
            _mode(BehaviorMode.LANE_CHANGE_LEFT, y_end=9.375, prob=0.5, t_len=t_len),
        ),
    )
    builder = MultiModalOccupancyBuilder(OccupancyBuilderConfig(use_temporal_swept_hull=False))
    tubes = builder.build(pred, _sv_state())
    assert len(tubes) == 2

    # Middle corridor box at Lane 2 (y = 5.625) MUST NOT collide with either independent mode tube
    middle_corridor = oriented_box_polygon(50.0 + 20.0 * 5 * 0.32, 5.625, 0.0, length=4.0, width=1.8)
    for tube in tubes:
        assert not polygons_intersect(tube.occupancy_polygons[5], middle_corridor)
        assert polygon_min_distance(tube.occupancy_polygons[5], middle_corridor) > 0.5

    # Compare against legacy single-AABB collapse: AABB fills the empty middle lane (>1.4x inflation)
    cmp = compare_multimodal_vs_single_aabb_area(tubes, step_idx=5)
    assert cmp["aabb_inflation_ratio"] > 1.4


def test_disagreement_auxiliary_modes_and_fail_closed_expiry() -> None:
    t_len = 6
    tgrid = np.arange(t_len, dtype=np.float64) * 0.32
    pred = AgentPrediction(
        agent_id="SV_BI",
        prediction_timestamp=1.0,
        valid_until_timestamp=1.64,
        time_grid=tgrid,
        coordinate_frame=CoordinateFrame.MAP_ENU,
        prediction_source=PredictionSource.NEURAL,
        prediction_status=PredictionStatus.DISAGREEMENT_DETECTED,
        confidence_semantics=ConfidenceSemantics.REACHABLE_UNION,
        modes=(_mode(BehaviorMode.LANE_KEEPING, y_end=5.625, prob=1.0, t_len=t_len),),
        disagreement=DisagreementMetrics(0.5, 4.0, 4.2, True, "test_disagreement"),
        auxiliary_imm_modes=(
            _mode(BehaviorMode.LANE_CHANGE_RIGHT, y_end=1.875, prob=0.7, t_len=t_len),
            _mode(BehaviorMode.LANE_KEEPING, y_end=5.625, prob=0.3, t_len=t_len),
        ),
    )
    builder = MultiModalOccupancyBuilder()
    tubes = builder.build(pred, _sv_state(), now=1.2)
    # 1 NN primary tube + 2 independent IMM auxiliary tubes = 3 tubes (risk union!)
    assert len(tubes) == 3
    sources = [t.prediction_source for t in tubes]
    assert sources.count(PredictionSource.NEURAL) == 1
    assert sources.count(PredictionSource.BAYESIAN_IMM) == 2

    # Fail-closed on expired prediction
    with pytest.raises(ValueError, match="expired prediction"):
        builder.build(pred, _sv_state(), now=2.0)

    # Fail-closed on INVALID prediction
    invalid_pred = AgentPrediction(
        agent_id="SV_BI",
        prediction_timestamp=1.0,
        valid_until_timestamp=1.64,
        time_grid=tgrid,
        coordinate_frame=CoordinateFrame.MAP_ENU,
        prediction_source=PredictionSource.NEURAL,
        prediction_status=PredictionStatus.INVALID,
        confidence_semantics=ConfidenceSemantics.UNCALIBRATED_SCORE,
        modes=(),
        failure_reason="stale_input",
    )
    with pytest.raises(ValueError, match="INVALID prediction"):
        builder.build(invalid_pred, _sv_state(), now=1.2)
