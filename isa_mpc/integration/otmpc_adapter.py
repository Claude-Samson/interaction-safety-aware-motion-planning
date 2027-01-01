"""OT-MPC safety trajectory refinement adapter (Layer 3 safety optimization path).

Validates a candidate nominal trajectory from Dynamic MINCO against the 49 t
articulated swept envelope and multi-modal occupancies; when conflicts or dynamic
violations occur, computes a friction-bounded decelerated trajectory via the
49 t ``DynamicArticulatedModel`` and re-verifies every safety constraint.
Never bypasses or replaces ``GaeaRTSafetyManager``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from isa_mpc.interfaces.contracts import SafetyOccupancy
from isa_mpc.truck.articulated_model import (
    DynamicArticulatedModel,
    DynamicTruckState,
)
from isa_mpc.truck.geometry import ArticulatedPose, TruckGeometryConfig
from isa_mpc.truck.swept_envelope import (
    InteractionSafetyEvaluator,
    InteractionSafetyReport,
    SweptEnvelopeBuilder,
)


@dataclass(frozen=True)
class OTMPCCorrectionResult:
    was_corrected: bool
    correction_succeeded: bool
    applied_decel_mps2: float
    trajectory: tuple[ArticulatedPose, ...]
    safety_report: InteractionSafetyReport
    reason: str = ""


class OTMPCAdapter:
    """Deterministic 49 t safety-optimization trajectory refiner for Layer 3."""

    def __init__(
        self,
        geom: TruckGeometryConfig = TruckGeometryConfig(),
        dyn_model: Optional[DynamicArticulatedModel] = None,
        evaluator: Optional[InteractionSafetyEvaluator] = None,
        decel_fractions: tuple[float, ...] = (0.25, 0.45, 0.65, 0.85, 1.0),
    ) -> None:
        geom.validate()
        self.geom = geom
        self.dyn_model = dyn_model or DynamicArticulatedModel(geom=geom)
        self.env_builder = SweptEnvelopeBuilder(geom=geom)
        self.evaluator = evaluator or InteractionSafetyEvaluator(geom=geom, dyn_model=self.dyn_model)
        self.decel_fractions = decel_fractions

    def optimize_or_refine(
        self,
        initial_state: DynamicTruckState,
        nominal_poses: Sequence[ArticulatedPose],
        nominal_steers_rad: Sequence[float],
        occupancies: Sequence[SafetyOccupancy],
        now: float,
        mu_friction: float = 0.85,
        y_min_curb: Optional[float] = None,
        y_max_curb: Optional[float] = None,
        forbidden_polygons: Sequence[np.ndarray] = (),
    ) -> OTMPCCorrectionResult:
        """Check nominal trajectory; if unsafe, search friction-bounded braking refinements."""
        if len(nominal_poses) < 2:
            raise ValueError("nominal_poses must contain at least 2 poses")
        dt = float(nominal_poses[1].timestamp - nominal_poses[0].timestamp)
        n_steps = len(nominal_poses) - 1
        if len(nominal_steers_rad) != n_steps:
            raise ValueError("nominal_steers_rad length must equal len(nominal_poses) - 1")

        # 1. Evaluate nominal trajectory first
        nom_env = self.env_builder.build(nominal_poses, include_margins=True)
        nom_report = self.evaluator.evaluate(
            envelope=nom_env,
            surrounding_occupancies=occupancies,
            now=now,
            mu_friction=mu_friction,
            y_min_curb=y_min_curb,
            y_max_curb=y_max_curb,
            forbidden_polygons=forbidden_polygons,
        )
        if nom_report.is_safe:
            return OTMPCCorrectionResult(
                was_corrected=False,
                correction_succeeded=True,
                applied_decel_mps2=0.0,
                trajectory=tuple(nominal_poses),
                safety_report=nom_report,
                reason="nominal_trajectory_safe",
            )

        # 2. Search gentle-to-strong friction-bounded braking profiles via 49 t dynamic model
        a_brake_max, _ = self.dyn_model.min_stopping_distance(initial_state.vx, mu_friction=mu_friction)
        best_candidate: Optional[tuple[float, tuple[ArticulatedPose, ...], InteractionSafetyReport]] = None

        for frac in self.decel_fractions:
            decel = -frac * a_brake_max
            # Also taper steering mildly on low-friction lateral violations
            steer_scale = 0.7 if (not nom_report.dynamic_report.feasible and mu_friction < 0.5) else 1.0
            steers = [float(s) * steer_scale for s in nominal_steers_rad]
            ax_cmds = [decel] * n_steps

            cand_states = self.dyn_model.rollout(
                initial_state, ax_cmds, steers, dt=dt, mu_friction=mu_friction
            )
            cand_poses = tuple(st.to_articulated_pose() for st in cand_states)
            cand_env = self.env_builder.build(cand_poses, include_margins=True)
            cand_report = self.evaluator.evaluate(
                envelope=cand_env,
                surrounding_occupancies=occupancies,
                now=now,
                mu_friction=mu_friction,
                y_min_curb=y_min_curb,
                y_max_curb=y_max_curb,
                forbidden_polygons=forbidden_polygons,
            )
            if cand_report.is_safe:
                return OTMPCCorrectionResult(
                    was_corrected=True,
                    correction_succeeded=True,
                    applied_decel_mps2=round(decel, 4),
                    trajectory=cand_poses,
                    safety_report=cand_report,
                    reason=f"otmpc_braking_refinement_safe(decel={decel:.2f}m/s^2)",
                )
            best_candidate = (decel, cand_poses, cand_report)

        assert best_candidate is not None
        decel, cand_poses, cand_report = best_candidate
        return OTMPCCorrectionResult(
            was_corrected=True,
            correction_succeeded=False,
            applied_decel_mps2=round(decel, 4),
            trajectory=cand_poses,
            safety_report=cand_report,
            reason="otmpc_exhausted_defer_to_safety_manager_mrm",
        )
