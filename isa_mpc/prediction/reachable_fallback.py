"""Conservative kinematic reachable-set fallback when both NN and IMM fail or are OOD."""

from __future__ import annotations

import numpy as np

from isa_mpc.interfaces.config import ReachableConfig
from isa_mpc.interfaces.contracts import (
    AgentPrediction,
    AgentState,
    BehaviorMode,
    ConfidenceSemantics,
    CovarianceSemantics,
    ModePrediction,
    PredictionSource,
    PredictionStatus,
)


class KinematicReachableFallback:
    """Produces a bounded conservative kinematic envelope with explicit REACHABLE_UNION semantics."""

    def __init__(self, config: ReachableConfig) -> None:
        self.config = config

    def predict(self, state: AgentState, reason: str = "dual_predictor_unavailable") -> AgentPrediction:
        state.validate()
        t_len = self.config.horizon_steps + 1
        time_grid = np.arange(t_len, dtype=np.float64) * self.config.dt

        traj = np.zeros((t_len, 6), dtype=np.float64)
        cov = np.zeros((t_len, 2, 2), dtype=np.float64)

        x0, vx0, y0, vy0 = float(state.x), float(state.vx), float(state.y), float(state.vy)

        for idx, t in enumerate(time_grid):
            # Nominal constant-velocity center, clamped to legal speed bounds
            vx_nom = float(np.clip(vx0, self.config.min_speed_mps, self.config.max_speed_mps))
            # Longitudinal reachable span under [max_decel, max_accel]
            x_max = x0 + vx_nom * t + 0.5 * self.config.max_accel_mps2 * (t ** 2)
            # Braking distance stops at v=0
            if self.config.max_decel_mps2 < 0.0:
                t_stop = -vx_nom / self.config.max_decel_mps2
                t_eff = min(t, t_stop)
                x_min = x0 + vx_nom * t_eff + 0.5 * self.config.max_decel_mps2 * (t_eff ** 2)
            else:
                x_min = x0 + vx_nom * t
            x_mid = 0.5 * (x_min + x_max)
            half_x = max(0.5 * (x_max - x_min), 0.25)

            # Lateral reachable half-span under bounded lateral acceleration
            y_mid = y0 + vy0 * t
            half_y = max(0.5 * self.config.max_lat_accel_mps2 * (t ** 2), 0.25)

            traj[idx] = np.array([x_mid, vx_nom, 0.0, y_mid, vy0, 0.0], dtype=np.float64)
            # Set 2-sigma equivalent variance so 95% ellipse covers reachable half-span
            var_x = (half_x / 2.0) ** 2 + 1e-4
            var_y = (half_y / 2.0) ** 2 + 1e-4
            cov[idx] = np.array([[var_x, 0.0], [0.0, var_y]], dtype=np.float64)

        mode = ModePrediction(
            mode_id=BehaviorMode.UNKNOWN_OOD,
            probability=1.0,
            trajectory=traj,
            covariance=cov,
            covariance_semantics=CovarianceSemantics.POS_2D,
            validity=True,
            is_calibrated=False,
        )
        pred = AgentPrediction(
            agent_id=state.agent_id,
            prediction_timestamp=float(state.timestamp),
            valid_until_timestamp=float(state.timestamp) + self.config.validity_duration_s,
            time_grid=time_grid,
            coordinate_frame=state.coordinate_frame,
            prediction_source=PredictionSource.REACHABLE_FALLBACK,
            prediction_status=PredictionStatus.REACHABLE_ONLY,
            confidence_semantics=ConfidenceSemantics.REACHABLE_UNION,
            modes=(mode,),
            failure_reason=reason,
        )
        pred.validate()
        return pred
