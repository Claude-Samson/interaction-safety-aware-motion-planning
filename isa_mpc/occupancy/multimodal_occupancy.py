"""Multi-modal temporal occupancy tube builder (Layer 2-A).

Upgrades original GMM single-AABB occupancy (G1-11) to mode-conditioned convex
polygon occupancy tubes that:
- Preserve disconnected multi-modal topology (never fill empty gaps between modes);
- Retain full 2x2 x-y covariance orientation during lane changes;
- Trace every inflation source explicitly (prediction / localization / model);
- Fail closed on INVALID or expired predictions;
- Support controlled mode pruning (min_mode_probability, max_modes_per_agent) to
  prevent multi-agent Cartesian explosion.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np

from isa_mpc.interfaces.contracts import (
    AgentPrediction,
    AgentState,
    ConfidenceSemantics,
    ModePrediction,
    PredictionSource,
    PredictionStatus,
    SafetyOccupancy,
)
from isa_mpc.occupancy.polygon_occupancy import (
    inflate_vehicle_with_covariance,
    polygon_area,
    swept_convex_hull,
)


@dataclass(frozen=True)
class OccupancyBuilderConfig:
    confidence_level: float = 0.95
    min_mode_probability: float = 0.03
    max_modes_per_agent: int = 5
    localization_margin_m: float = 0.15
    model_margin_m: float = 0.10
    prediction_extra_margin_m: float = 0.05
    # Optional pre-maneuver lateral safety buffer for single-mode OK NN predictions
    # (addresses the v0.1 S1 pre-cut-in coverage finding)
    single_mode_lateral_intent_buffer_m: float = 0.25
    ellipse_vertices: int = 8
    use_temporal_swept_hull: bool = True

    def validate(self) -> None:
        if not (0.0 < self.confidence_level < 1.0):
            raise ValueError("confidence_level must be in (0, 1)")
        if self.min_mode_probability < 0.0 or self.max_modes_per_agent < 1:
            raise ValueError("Invalid mode screening parameters")
        for val in (
            self.localization_margin_m,
            self.model_margin_m,
            self.prediction_extra_margin_m,
            self.single_mode_lateral_intent_buffer_m,
        ):
            if val < 0.0 or not math.isfinite(val):
                raise ValueError("Margins must be finite and >= 0")


class MultiModalOccupancyBuilder:
    """Converts Layer 1 ``AgentPrediction`` into mode-conditioned ``SafetyOccupancy`` tubes."""

    def __init__(self, config: OccupancyBuilderConfig = OccupancyBuilderConfig()) -> None:
        config.validate()
        self.config = config

    @staticmethod
    def _heading_from_traj(traj: np.ndarray, fallback_yaw: float) -> np.ndarray:
        t_len = traj.shape[0]
        yaws = np.empty(t_len, dtype=np.float64)
        for idx in range(t_len):
            vx = float(traj[idx, 1])
            vy = float(traj[idx, 4])
            speed = math.hypot(vx, vy)
            if speed > 0.25:
                yaws[idx] = math.atan2(vy, vx)
            elif idx > 0:
                yaws[idx] = yaws[idx - 1]
            else:
                yaws[idx] = float(fallback_yaw)
        return yaws

    def _build_mode_tube(
        self,
        pred: AgentPrediction,
        mode: ModePrediction,
        source: PredictionSource,
        length: float,
        width: float,
        fallback_yaw: float,
        extra_lat_margin: float,
    ) -> SafetyOccupancy:
        traj = mode.trajectory
        cov_2d = mode.pos_2d_cov()
        yaws = self._heading_from_traj(traj, fallback_yaw)
        t_len = traj.shape[0]

        base_margin = (
            self.config.localization_margin_m
            + self.config.model_margin_m
            + self.config.prediction_extra_margin_m
        )
        instant_polys: list[np.ndarray] = []
        for idx in range(t_len):
            cx = float(traj[idx, 0])
            cy = float(traj[idx, 3])
            cov_t = cov_2d[idx].copy()
            # Apply pre-maneuver lateral intent buffer along world/road lateral variance
            if extra_lat_margin > 0.0 and idx > 0:
                frac = min(idx / max(t_len - 1, 1), 1.0)
                cov_t[1, 1] += (extra_lat_margin * frac) ** 2
            poly = inflate_vehicle_with_covariance(
                cx=cx,
                cy=cy,
                yaw=float(yaws[idx]),
                length=length,
                width=width,
                cov_2d=cov_t,
                confidence=self.config.confidence_level,
                extra_margin_m=base_margin,
                ellipse_vertices=self.config.ellipse_vertices,
            )
            instant_polys.append(poly)

        if self.config.use_temporal_swept_hull and t_len >= 2:
            tube_polys: list[np.ndarray] = []
            for idx in range(t_len):
                if idx + 1 < t_len:
                    tube_polys.append(swept_convex_hull(instant_polys[idx], instant_polys[idx + 1]))
                else:
                    tube_polys.append(instant_polys[idx])
        else:
            tube_polys = instant_polys

        # Preserve honest confidence semantics: never claim calibrated probability unless verified
        if pred.confidence_semantics == ConfidenceSemantics.PROBABILISTIC_CALIBRATED and mode.is_calibrated:
            sem = ConfidenceSemantics.PROBABILISTIC_CALIBRATED
        elif pred.confidence_semantics == ConfidenceSemantics.REACHABLE_UNION:
            sem = ConfidenceSemantics.REACHABLE_UNION
        else:
            sem = ConfidenceSemantics.ROBUST_BOUND

        margins = {
            "prediction": float(self.config.prediction_extra_margin_m),
            "localization": float(self.config.localization_margin_m),
            "model": float(self.config.model_margin_m),
            "lateral_intent": float(extra_lat_margin),
        }
        occ = SafetyOccupancy(
            agent_id=pred.agent_id,
            timestamp=pred.prediction_timestamp,
            valid_until_timestamp=pred.valid_until_timestamp,
            time_grid=pred.time_grid.copy(),
            coordinate_frame=pred.coordinate_frame,
            mode_id=mode.mode_id,
            mode_probability=float(mode.probability),
            prediction_source=source,
            occupancy_polygons=tuple(tube_polys),
            uncertainty_margin_m=margins,
            confidence_semantics=sem,
            validity=True,
        )
        occ.validate()
        return occ

    def _select_modes(self, modes: tuple[ModePrediction, ...]) -> list[ModePrediction]:
        valid = [m for m in modes if m.validity and m.probability >= self.config.min_mode_probability]
        if not valid:
            # Always keep top-1 mode so an agent never vanishes
            valid = [max(modes, key=lambda m: m.probability)]
        valid.sort(key=lambda m: m.probability, reverse=True)
        return valid[: self.config.max_modes_per_agent]

    def build(
        self,
        prediction: AgentPrediction,
        agent_state: AgentState,
        now: Optional[float] = None,
    ) -> list[SafetyOccupancy]:
        """Build independent mode-conditioned occupancy tubes for one surrounding agent.

        Raises ``ValueError`` (fail-closed) if ``prediction`` is ``INVALID`` or expired
        at clock ``now`` so downstream planners can never consume stale occupancy.
        """
        agent_state.validate()
        prediction.validate()

        if prediction.prediction_status == PredictionStatus.INVALID:
            raise ValueError(
                f"Refusing to build occupancy from INVALID prediction for {prediction.agent_id}: "
                f"{prediction.failure_reason}"
            )
        check_time = float(agent_state.timestamp) if now is None else float(now)
        if prediction.is_expired(check_time):
            raise ValueError(
                f"Refusing to consume expired prediction for {prediction.agent_id}: "
                f"now={check_time:.3f} > valid_until={prediction.valid_until_timestamp:.3f}"
            )

        tubes: list[SafetyOccupancy] = []
        primary_selected = self._select_modes(prediction.modes)

        # Apply pre-maneuver lateral intent buffer if prediction is a single-mode OK NN output
        use_lat_buf = (
            prediction.prediction_status == PredictionStatus.OK
            and prediction.prediction_source == PredictionSource.NEURAL
            and len(prediction.modes) == 1
        )
        lat_buf = self.config.single_mode_lateral_intent_buffer_m if use_lat_buf else 0.0

        for m in primary_selected:
            tubes.append(
                self._build_mode_tube(
                    pred=prediction,
                    mode=m,
                    source=prediction.prediction_source,
                    length=agent_state.length,
                    width=agent_state.width,
                    fallback_yaw=agent_state.yaw,
                    extra_lat_margin=lat_buf,
                )
            )

        # On disagreement, ALSO emit independent IMM mode tubes (risk union without trajectory averaging!)
        if prediction.auxiliary_imm_modes:
            aux_selected = self._select_modes(prediction.auxiliary_imm_modes)
            for m in aux_selected:
                tubes.append(
                    self._build_mode_tube(
                        pred=prediction,
                        mode=m,
                        source=PredictionSource.BAYESIAN_IMM,
                        length=agent_state.length,
                        width=agent_state.width,
                        fallback_yaw=agent_state.yaw,
                        extra_lat_margin=0.0,
                    )
                )
        return tubes


def compare_multimodal_vs_single_aabb_area(
    tubes: list[SafetyOccupancy],
    step_idx: int,
) -> dict[str, float]:
    """Compare total multi-modal polygon area against legacy single-AABB collapse at ``step_idx``."""
    polys = [t.occupancy_polygons[step_idx] for t in tubes]
    sum_poly_area = float(sum(polygon_area(p) for p in polys))
    all_pts = np.vstack(polys)
    aabb_area = float(
        (np.max(all_pts[:, 0]) - np.min(all_pts[:, 0]))
        * (np.max(all_pts[:, 1]) - np.min(all_pts[:, 1]))
    )
    return {
        "n_tubes": float(len(polys)),
        "multimodal_area_m2": round(sum_poly_area, 4),
        "single_aabb_area_m2": round(aabb_area, 4),
        "aabb_inflation_ratio": round(aabb_area / max(sum_poly_area, 1e-6), 4),
    }
