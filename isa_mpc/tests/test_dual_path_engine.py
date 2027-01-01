"""Unit tests for the 5-state DualPathPredictionEngine (NO trajectory averaging invariant)."""

from __future__ import annotations

import numpy as np

from isa_mpc.eval.synthetic_scenarios import _make_nn_prediction
from isa_mpc.interfaces.config import DisagreementConfig, IMMConfig, ReachableConfig
from isa_mpc.interfaces.contracts import (
    AgentState,
    BehaviorMode,
    ConfidenceSemantics,
    CoordinateFrame,
    PredictionSource,
    PredictionStatus,
)
from isa_mpc.prediction.disagreement import DisagreementMonitor
from isa_mpc.prediction.dual_path_engine import DualPathPredictionEngine
from isa_mpc.prediction.imm_filter import BayesianIMMFilter
from isa_mpc.prediction.neural_adapter import ReplayNeuralAdapter
from isa_mpc.prediction.reachable_fallback import KinematicReachableFallback


def _state(k: int, x: float, vx: float, y: float, vy: float = 0.0, dt: float = 0.32) -> AgentState:
    return AgentState(
        agent_id="SV_DUAL",
        agent_class="car",
        timestamp=round(k * dt, 6),
        frame_id=k,
        coordinate_frame=CoordinateFrame.MAP_ENU,
        x=x,
        y=y,
        yaw=0.0,
        vx=vx,
        vy=vy,
        ax=0.0,
        ay=0.0,
        yaw_rate=0.0,
        length=4.5,
        width=1.9,
    )


def test_dual_path_all_five_states_and_no_trajectory_averaging() -> None:
    imm_cfg = IMMConfig(rng_seed=42)
    dis_cfg = DisagreementConfig(js_divergence_threshold=0.80, traj_l2_threshold_m=2.0, mahalanobis_threshold=3.0)
    reach_cfg = ReachableConfig()

    # 1. OK state: consistent NN + IMM on steady lane keeping
    nn_ok = ReplayNeuralAdapter(
        lambda st, _h: _make_nn_prediction(st, 0.32, 25, BehaviorMode.LANE_KEEPING, 0.0, 5.625, sigma_pos_base=0.5)
    )
    eng = DualPathPredictionEngine(
        imm_filter=BayesianIMMFilter(imm_cfg),
        nn_adapter=nn_ok,
        monitor=DisagreementMonitor(dis_cfg),
        reachable=KinematicReachableFallback(reach_cfg),
    )
    hist = []
    last_pred = None
    for k in range(5):
        st = _state(k, x=20.0 * k * 0.32, vx=20.0, y=5.625)
        last_pred = eng.step(st, hist, now=st.timestamp)
        hist.append(st)
    assert last_pred is not None
    assert last_pred.prediction_status == PredictionStatus.OK
    assert last_pred.prediction_source == PredictionSource.NEURAL
    assert len(last_pred.auxiliary_imm_modes) == 0

    # 2. INVALID state: stale clock (now >> timestamp) must NOT return stale prediction
    stale_pred = eng.step(hist[-1], hist, now=hist[-1].timestamp + 5.0)
    assert stale_pred.prediction_status == PredictionStatus.INVALID
    assert "stale_agent_state" in stale_pred.failure_reason

    # 3. DEGRADED_FALLBACK state: NN returns None -> Bayesian IMM takes over cleanly
    eng_drop = DualPathPredictionEngine(
        imm_filter=BayesianIMMFilter(imm_cfg),
        nn_adapter=ReplayNeuralAdapter(lambda _st, _h: None),
        monitor=DisagreementMonitor(dis_cfg),
        reachable=KinematicReachableFallback(reach_cfg),
    )
    fb_pred = eng_drop.step(_state(0, 10.0, 20.0, 5.625), [], now=0.0)
    assert fb_pred.prediction_status == PredictionStatus.DEGRADED_FALLBACK
    assert fb_pred.prediction_source == PredictionSource.BAYESIAN_IMM

    # 4. DISAGREEMENT_DETECTED state: NN predicts wrong lane (y=9.375) while vehicle is steady in Lane 1 (y=1.875)
    nn_wrong_lane = ReplayNeuralAdapter(
        lambda st, _h: _make_nn_prediction(st, 0.32, 25, BehaviorMode.LANE_CHANGE_LEFT, 0.0, 9.375, sigma_pos_base=0.2)
    )
    eng_dis = DualPathPredictionEngine(
        imm_filter=BayesianIMMFilter(imm_cfg),
        nn_adapter=nn_wrong_lane,
        monitor=DisagreementMonitor(dis_cfg),
        reachable=KinematicReachableFallback(reach_cfg),
    )
    dis_pred = None
    for k in range(5):
        st = _state(k, x=20.0 * k * 0.32, vx=20.0, y=1.875)
        dis_pred = eng_dis.step(st, [], now=st.timestamp)
    assert dis_pred is not None
    assert dis_pred.prediction_status == PredictionStatus.DISAGREEMENT_DETECTED
    assert dis_pred.confidence_semantics == ConfidenceSemantics.REACHABLE_UNION
    assert dis_pred.disagreement is not None and dis_pred.disagreement.triggered
    # Critical invariant: NN trajectory NOT averaged with IMM; IMM preserved independently in auxiliary_imm_modes
    assert len(dis_pred.auxiliary_imm_modes) == len(imm_cfg.modes)
    nn_final_y = float(dis_pred.modes[0].trajectory[-1, 3])
    imm_lk = [m for m in dis_pred.auxiliary_imm_modes if m.mode_id == BehaviorMode.LANE_KEEPING][0]
    imm_final_y = float(imm_lk.trajectory[-1, 3])
    assert abs(nn_final_y - 9.375) < 0.3  # Untouched NN prediction
    assert abs(imm_final_y - 1.875) < 0.3  # Untouched independent IMM prediction

    # 5. REACHABLE_ONLY state: NN drops out AND extreme outlier pushes IMM OOD probability > threshold
    eng_ood = DualPathPredictionEngine(
        imm_filter=BayesianIMMFilter(imm_cfg),
        nn_adapter=ReplayNeuralAdapter(lambda _st, _h: None),
        monitor=DisagreementMonitor(DisagreementConfig(ood_fallback_threshold=0.5)),
        reachable=KinematicReachableFallback(reach_cfg),
    )
    for k in range(4):
        eng_ood.step(_state(k, 20.0 * k * 0.32, 20.0, 5.625), [], now=round(k * 0.32, 6))
    # Huge surprise jump triggers IMM UNKNOWN_OOD dominance -> REACHABLE_ONLY
    reach_pred = eng_ood.step(_state(4, 250.0, 35.0, 9.375), [], now=round(4 * 0.32, 6))
    assert reach_pred.prediction_status == PredictionStatus.REACHABLE_ONLY
    assert reach_pred.prediction_source == PredictionSource.REACHABLE_FALLBACK
    assert reach_pred.confidence_semantics == ConfidenceSemantics.REACHABLE_UNION
