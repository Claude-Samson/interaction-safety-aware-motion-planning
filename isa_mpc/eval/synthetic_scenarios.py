"""Deterministic synthetic scenarios for NN-only vs Bayesian IMM fallback/union ablations.

Scenarios explicitly test the safety value of Layer 1 dual-path arbitration:
- S1 (cut_in_nn_miss): Vehicle cuts in from Lane 2 -> Lane 1 while a faulty NN
  confidently predicts Lane Keeping -> tests DisagreementMonitor & risk union.
- S2 (sudden_brake_nn_drop): Lead vehicle executes hard braking (-4.2 m/s^2) while
  NN drops out / returns expired or NaN outputs -> tests IMM fallback.
- S3 (extreme_ood_swerve): Vehicle executes an extreme off-model swerve + braking
  while NN drops out -> tests IMM OOD detection & KinematicReachableFallback.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Optional, Sequence

import numpy as np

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
)


@dataclass(frozen=True)
class SyntheticScenario:
    name: str
    description: str
    states: tuple[AgentState, ...]
    gt_xy: np.ndarray  # (N_frames, 2)
    nn_predictor_fn: Callable[[AgentState, Sequence[AgentState]], Optional[AgentPrediction]]
    expected_fault_frames: tuple[int, ...]


def _make_nn_prediction(
    state: AgentState,
    dt: float,
    horizon_steps: int,
    mode_id: BehaviorMode,
    ax_const: float,
    y_target: float,
    sigma_pos_base: float = 0.25,
    expired: bool = False,
) -> AgentPrediction:
    t_len = horizon_steps + 1
    tgrid = np.arange(t_len, dtype=np.float64) * dt
    traj = np.zeros((t_len, 6), dtype=np.float64)
    cov = np.zeros((t_len, 2, 2), dtype=np.float64)

    x, vx, y, vy = state.x, state.vx, state.y, state.vy
    for idx, t in enumerate(tgrid):
        vx_t = max(0.0, vx + ax_const * t)
        x_t = x + vx * t + 0.5 * ax_const * (t ** 2)
        # Smooth relaxation toward y_target
        blend = 1.0 - math.exp(-0.5 * t)
        y_t = y + (y_target - y) * blend
        traj[idx] = np.array([x_t, vx_t, ax_const, y_t, vy * (1.0 - blend), 0.0], dtype=np.float64)
        s = sigma_pos_base + 0.12 * t
        cov[idx] = np.array([[s * s, 0.0], [0.0, (0.6 * s) ** 2]], dtype=np.float64)

    mp = ModePrediction(
        mode_id=mode_id,
        probability=1.0,
        trajectory=traj,
        covariance=cov,
        covariance_semantics=CovarianceSemantics.POS_2D,
        validity=True,
        is_calibrated=False,
    )
    valid_until = state.timestamp - 0.1 if expired else state.timestamp + 0.64
    return AgentPrediction(
        agent_id=state.agent_id,
        prediction_timestamp=state.timestamp,
        valid_until_timestamp=max(valid_until, state.timestamp + 1e-3) if not expired else state.timestamp + 1e-3,
        time_grid=tgrid,
        coordinate_frame=state.coordinate_frame,
        prediction_source=PredictionSource.NEURAL,
        prediction_status=PredictionStatus.OK,
        confidence_semantics=ConfidenceSemantics.UNCALIBRATED_SCORE,
        modes=(mp,),
    )


def _simulate_cut_in_scenario(dt: float = 0.32, n_frames: int = 35, horizon_steps: int = 25) -> SyntheticScenario:
    """S1: SV starts in Lane 2 (y=5.625) at 22 m/s, executes cut-in to Lane 1 (y=1.875) from k=6..18."""
    states: list[AgentState] = []
    xs, ys = [], []
    x, vx, y = 20.0, 22.0, 5.625
    for k in range(n_frames):
        t = k * dt
        if k < 6:
            y_cur, vy_cur, ay_cur = 5.625, 0.0, 0.0
        elif k <= 18:
            u = (k - 6) / 12.0
            # Smooth cosine lane change from 5.625 -> 1.875
            y_cur = 5.625 - 3.75 * 0.5 * (1.0 - math.cos(math.pi * u))
            vy_cur = -3.75 * 0.5 * (math.pi / (12.0 * dt)) * math.sin(math.pi * u)
            ay_cur = -3.75 * 0.5 * ((math.pi / (12.0 * dt)) ** 2) * math.cos(math.pi * u)
        else:
            y_cur, vy_cur, ay_cur = 1.875, 0.0, 0.0
        st = AgentState(
            agent_id="SYN_CUTIN",
            agent_class="car",
            timestamp=round(t, 6),
            frame_id=k,
            coordinate_frame=CoordinateFrame.MAP_ENU,
            x=x,
            y=y_cur,
            yaw=math.atan2(vy_cur, vx),
            vx=vx,
            vy=vy_cur,
            ax=0.0,
            ay=ay_cur,
            yaw_rate=0.0,
            length=4.5,
            width=1.9,
        )
        states.append(st)
        xs.append(x)
        ys.append(y_cur)
        x += vx * dt

    def faulty_nn(state: AgentState, _hist: Sequence[AgentState]) -> Optional[AgentPrediction]:
        # Faulty NN insists on staying in Lane 2 (y=5.625) during the entire cut-in (k=6..15)!
        if 6 <= state.frame_id <= 15:
            return _make_nn_prediction(
                state, dt, horizon_steps, BehaviorMode.LANE_KEEPING, ax_const=0.0, y_target=5.625, sigma_pos_base=0.20
            )
        tgt_y = 5.625 if state.frame_id < 6 else 1.875
        return _make_nn_prediction(
            state, dt, horizon_steps, BehaviorMode.LANE_KEEPING, ax_const=0.0, y_target=tgt_y, sigma_pos_base=0.35
        )

    return SyntheticScenario(
        name="S1_cut_in_nn_miss",
        description="Cut-in maneuver where faulty NN confidently predicts lane keeping (tests disagreement union)",
        states=tuple(states),
        gt_xy=np.stack([xs, ys], axis=-1),
        nn_predictor_fn=faulty_nn,
        expected_fault_frames=tuple(range(6, 16)),
    )


def _simulate_sudden_brake_scenario(dt: float = 0.32, n_frames: int = 35, horizon_steps: int = 25) -> SyntheticScenario:
    """S2: Lead vehicle brakes hard at -4.2 m/s^2 from k=5..18 while NN drops out (returns None)."""
    states: list[AgentState] = []
    xs, ys = [], []
    x, vx, y = 40.0, 24.0, 5.625
    for k in range(n_frames):
        t = k * dt
        ax = -4.2 if (5 <= k <= 18 and vx > 2.0) else 0.0
        st = AgentState(
            agent_id="SYN_BRAKE",
            agent_class="car",
            timestamp=round(t, 6),
            frame_id=k,
            coordinate_frame=CoordinateFrame.MAP_ENU,
            x=x,
            y=y,
            yaw=0.0,
            vx=vx,
            vy=0.0,
            ax=ax,
            ay=0.0,
            yaw_rate=0.0,
            length=4.5,
            width=1.9,
        )
        states.append(st)
        xs.append(x)
        ys.append(y)
        x += vx * dt + 0.5 * ax * (dt ** 2)
        vx = max(0.0, vx + ax * dt)

    def dropout_nn(state: AgentState, _hist: Sequence[AgentState]) -> Optional[AgentPrediction]:
        # NN drops out completely during the hard braking window k=6..18
        if 6 <= state.frame_id <= 18:
            return None
        return _make_nn_prediction(
            state, dt, horizon_steps, BehaviorMode.LANE_KEEPING, ax_const=state.ax, y_target=5.625, sigma_pos_base=0.35
        )

    return SyntheticScenario(
        name="S2_sudden_brake_nn_drop",
        description="Sudden hard braking with NN dropout (tests Bayesian IMM fallback)",
        states=tuple(states),
        gt_xy=np.stack([xs, ys], axis=-1),
        nn_predictor_fn=dropout_nn,
        expected_fault_frames=tuple(range(6, 19)),
    )


def _simulate_extreme_ood_scenario(dt: float = 0.32, n_frames: int = 35, horizon_steps: int = 25) -> SyntheticScenario:
    """S3: Extreme off-model evasive swerve across two lanes + hard brake + NN dropout."""
    states: list[AgentState] = []
    xs, ys = [], []
    x, vx, y = 10.0, 25.0, 1.875
    for k in range(n_frames):
        t = k * dt
        if 5 <= k <= 14:
            ax = -5.5 if vx > 3.0 else 0.0
            vy = 3.2 * math.sin(math.pi * (k - 5) / 5.0)
            ay = 2.0 * math.cos(math.pi * (k - 5) / 5.0)
        else:
            ax, vy, ay = 0.0, 0.0, 0.0
        st = AgentState(
            agent_id="SYN_OOD",
            agent_class="car",
            timestamp=round(t, 6),
            frame_id=k,
            coordinate_frame=CoordinateFrame.MAP_ENU,
            x=x,
            y=y,
            yaw=math.atan2(vy, max(vx, 0.5)),
            vx=vx,
            vy=vy,
            ax=ax,
            ay=ay,
            yaw_rate=0.0,
            length=4.5,
            width=1.9,
        )
        states.append(st)
        xs.append(x)
        ys.append(y)
        x += vx * dt + 0.5 * ax * (dt ** 2)
        vx = max(0.0, vx + ax * dt)
        y = max(0.5, min(10.8, y + vy * dt))

    def ood_fault_nn(state: AgentState, _hist: Sequence[AgentState]) -> Optional[AgentPrediction]:
        if 5 <= state.frame_id <= 16:
            return None
        return _make_nn_prediction(
            state, dt, horizon_steps, BehaviorMode.LANE_KEEPING, ax_const=0.0, y_target=state.y, sigma_pos_base=0.35
        )

    return SyntheticScenario(
        name="S3_extreme_ood_swerve",
        description="Off-model evasive swerve + hard braking with NN dropout (tests OOD reachable fallback)",
        states=tuple(states),
        gt_xy=np.stack([xs, ys], axis=-1),
        nn_predictor_fn=ood_fault_nn,
        expected_fault_frames=tuple(range(5, 17)),
    )


def build_synthetic_benchmark_scenarios(
    dt: float = 0.32,
    horizon_steps: int = 25,
) -> list[SyntheticScenario]:
    return [
        _simulate_cut_in_scenario(dt=dt, horizon_steps=horizon_steps),
        _simulate_sudden_brake_scenario(dt=dt, horizon_steps=horizon_steps),
        _simulate_extreme_ood_scenario(dt=dt, horizon_steps=horizon_steps),
    ]
