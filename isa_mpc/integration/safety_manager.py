"""GaeaRT Safety Manager, Runtime Monitor, and deterministic MRM arbitration (Layer 3 gate).

Final non-bypassable safety gate:
- Monitors prediction freshness, probability validity, NN/IMM disagreement, and
  hard end-to-end deadline (default 100 ms for 10 Hz planning cycle);
- Arbitrates between ``EXECUTE_NOMINAL``, ``EXECUTE_OTMPC_CORRECTED``,
  ``TRIGGER_MRM_DECEL_IN_LANE``, and ``TRIGGER_MRM_EMERGENCY_STOP``;
- Always produces a deterministic, friction-bounded 49 t MRM trajectory on any
  safety violation, timeout, or stale input.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Optional, Sequence

from isa_mpc.integration.otmpc_adapter import OTMPCCorrectionResult
from isa_mpc.interfaces.contracts import (
    AgentPrediction,
    PredictionStatus,
    SafetyOccupancy,
)
from isa_mpc.truck.articulated_model import (
    DynamicArticulatedModel,
    DynamicTruckState,
)
from isa_mpc.truck.geometry import ArticulatedPose, TruckGeometryConfig


class SafetyAction(str, Enum):
    EXECUTE_NOMINAL = "execute_nominal"
    EXECUTE_OTMPC_CORRECTED = "execute_otmpc_corrected"
    TRIGGER_MRM_DECEL_IN_LANE = "trigger_mrm_decel_in_lane"
    TRIGGER_MRM_EMERGENCY_STOP = "trigger_mrm_emergency_stop"


@dataclass(frozen=True)
class RuntimeMonitorConfig:
    deadline_ms: float = 100.0                 # 10 Hz hard cycle budget
    emergency_conflict_horizon_s: float = 1.2  # < 1.2 s conflict -> emergency MRM
    mrm_gentle_decel_ratio: float = 0.65       # controlled in-lane MRM decel fraction
    require_aux_modes_on_disagreement: bool = True


@dataclass(frozen=True)
class RuntimeHealthReport:
    healthy: bool
    deadline_exceeded: bool
    expired_inputs: bool
    invalid_predictions: bool
    disagreement_count: int
    fallback_count: int
    elapsed_ms: float
    issues: tuple[str, ...]


@dataclass(frozen=True)
class SafetyArbitrationResult:
    action: SafetyAction
    mrm_triggered: bool
    executed_trajectory: tuple[ArticulatedPose, ...]
    health_report: RuntimeHealthReport
    reasons: tuple[str, ...]


class RuntimeMonitor:
    """Independent runtime watchdog checking deadline, expiry, and prediction health."""

    def __init__(self, config: RuntimeMonitorConfig = RuntimeMonitorConfig()) -> None:
        self.config = config

    def check(
        self,
        predictions: Sequence[AgentPrediction],
        occupancies: Sequence[SafetyOccupancy],
        now: float,
        elapsed_ms: float,
    ) -> RuntimeHealthReport:
        issues: list[str] = []
        deadline_exceeded = (not math.isfinite(elapsed_ms)) or (elapsed_ms > self.config.deadline_ms)
        if deadline_exceeded:
            issues.append(f"deadline_exceeded:{elapsed_ms:.2f}ms>{self.config.deadline_ms:.1f}ms")

        expired = False
        invalid = False
        disagreement_count = 0
        fallback_count = 0

        for pred in predictions:
            if pred.prediction_status == PredictionStatus.INVALID:
                invalid = True
                issues.append(f"invalid_prediction:{pred.agent_id}:{pred.failure_reason}")
            if pred.is_expired(now):
                expired = True
                issues.append(f"expired_prediction:{pred.agent_id}")
            if pred.prediction_status == PredictionStatus.DISAGREEMENT_DETECTED:
                disagreement_count += 1
                if self.config.require_aux_modes_on_disagreement and len(pred.auxiliary_imm_modes) == 0:
                    invalid = True
                    issues.append(f"unprotected_disagreement:{pred.agent_id}")
            if pred.prediction_status in (
                PredictionStatus.DEGRADED_FALLBACK,
                PredictionStatus.REACHABLE_ONLY,
            ):
                fallback_count += 1

        for occ in occupancies:
            if (not occ.validity) or float(now) > float(occ.valid_until_timestamp):
                expired = True
                issues.append(f"expired_or_invalid_occupancy:{occ.agent_id}:{occ.mode_id.value}")

        healthy = not (deadline_exceeded or expired or invalid)
        return RuntimeHealthReport(
            healthy=healthy,
            deadline_exceeded=deadline_exceeded,
            expired_inputs=expired,
            invalid_predictions=invalid,
            disagreement_count=disagreement_count,
            fallback_count=fallback_count,
            elapsed_ms=round(float(elapsed_ms), 3),
            issues=tuple(issues),
        )


class GaeaRTSafetyManager:
    """Final safety arbitration gate & deterministic 49 t MRM generator."""

    def __init__(
        self,
        geom: TruckGeometryConfig = TruckGeometryConfig(),
        dyn_model: Optional[DynamicArticulatedModel] = None,
        monitor_config: RuntimeMonitorConfig = RuntimeMonitorConfig(),
    ) -> None:
        self.geom = geom
        self.dyn_model = dyn_model or DynamicArticulatedModel(geom=geom)
        self.monitor = RuntimeMonitor(monitor_config)

    def _generate_mrm_trajectory(
        self,
        initial_state: DynamicTruckState,
        n_steps: int,
        dt: float,
        mu_friction: float,
        emergency: bool,
    ) -> tuple[ArticulatedPose, ...]:
        a_max, _ = self.dyn_model.min_stopping_distance(initial_state.vx, mu_friction=mu_friction)
        decel = -a_max if emergency else -self.monitor.config.mrm_gentle_decel_ratio * a_max
        # Deterministic in-lane straight/damped steering (delta_cmd = 0.0) to prevent jackknife under braking
        states = self.dyn_model.rollout(
            initial_state,
            ax_cmds=[decel] * n_steps,
            delta_cmds=[0.0] * n_steps,
            dt=dt,
            mu_friction=mu_friction,
        )
        return tuple(st.to_articulated_pose() for st in states)

    def arbitrate(
        self,
        initial_state: DynamicTruckState,
        otmpc_result: Optional[OTMPCCorrectionResult],
        predictions: Sequence[AgentPrediction],
        occupancies: Sequence[SafetyOccupancy],
        now: float,
        elapsed_ms: float,
        dt: float = 0.32,
        horizon_steps: int = 20,
        mu_friction: float = 0.85,
    ) -> SafetyArbitrationResult:
        """Execute final non-bypassable arbitration between nominal, OT-MPC, and MRM."""
        health = self.monitor.check(predictions, occupancies, now=now, elapsed_ms=elapsed_ms)
        reasons: list[str] = list(health.issues)

        # Gate 1: Runtime monitor fail-closed (timeout / expired / invalid input -> MRM)
        if not health.healthy or otmpc_result is None:
            if otmpc_result is None:
                reasons.append("missing_otmpc_result")
            mrm_traj = self._generate_mrm_trajectory(
                initial_state, n_steps=horizon_steps, dt=dt, mu_friction=mu_friction, emergency=False
            )
            return SafetyArbitrationResult(
                action=SafetyAction.TRIGGER_MRM_DECEL_IN_LANE,
                mrm_triggered=True,
                executed_trajectory=mrm_traj,
                health_report=health,
                reasons=tuple(reasons),
            )

        # Gate 2: Candidate trajectory passed all Layer 2 + dynamic + curb checks
        if otmpc_result.correction_succeeded and otmpc_result.safety_report.is_safe:
            action = (
                SafetyAction.EXECUTE_OTMPC_CORRECTED
                if otmpc_result.was_corrected
                else SafetyAction.EXECUTE_NOMINAL
            )
            reasons.append(otmpc_result.reason)
            return SafetyArbitrationResult(
                action=action,
                mrm_triggered=False,
                executed_trajectory=otmpc_result.trajectory,
                health_report=health,
                reasons=tuple(reasons),
            )

        # Gate 3: Unsafe even after OT-MPC refinement -> deterministic MRM
        reasons.extend(otmpc_result.safety_report.failure_reasons)
        earliest = otmpc_result.safety_report.earliest_conflict_time_s
        is_emergency = (
            otmpc_result.safety_report.any_collision
            and earliest is not None
            and earliest <= self.monitor.config.emergency_conflict_horizon_s
        )
        mrm_traj = self._generate_mrm_trajectory(
            initial_state,
            n_steps=max(len(otmpc_result.trajectory) - 1, 1),
            dt=dt,
            mu_friction=mu_friction,
            emergency=is_emergency,
        )
        return SafetyArbitrationResult(
            action=(
                SafetyAction.TRIGGER_MRM_EMERGENCY_STOP
                if is_emergency
                else SafetyAction.TRIGGER_MRM_DECEL_IN_LANE
            ),
            mrm_triggered=True,
            executed_trajectory=mrm_traj,
            health_report=health,
            reasons=tuple(reasons),
        )
