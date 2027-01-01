"""Dual-path prediction arbitration engine: NN Primary + Bayesian IMM Fallback + Monitor.

Strictly enforces the architectural invariant:
    NEVER average NN and IMM trajectories into a synthetic middle trajectory.
When disagreement is detected, NN modes remain primary while independent IMM
modes are preserved in ``auxiliary_imm_modes`` with ``REACHABLE_UNION`` semantics
so Layer 2 constructs the union of risk occupancies.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from isa_mpc.interfaces.config import DisagreementConfig
from isa_mpc.interfaces.contracts import (
    AgentPrediction,
    AgentState,
    BehaviorMode,
    ConfidenceSemantics,
    PredictionSource,
    PredictionStatus,
)
from isa_mpc.prediction.disagreement import DisagreementMonitor
from isa_mpc.prediction.imm_filter import BayesianIMMFilter
from isa_mpc.prediction.neural_adapter import InputQualityChecker, NeuralPredictorProtocol
from isa_mpc.prediction.reachable_fallback import KinematicReachableFallback


class DualPathPredictionEngine:
    """Orchestrates NN primary prediction, Bayesian IMM fallback, and disagreement monitoring."""

    def __init__(
        self,
        imm_filter: BayesianIMMFilter,
        nn_adapter: Optional[NeuralPredictorProtocol],
        monitor: DisagreementMonitor,
        reachable: KinematicReachableFallback,
        quality_checker: Optional[InputQualityChecker] = None,
        enable_reachable_fallback: bool = True,
        enable_disagreement_union: bool = True,
    ) -> None:
        self.imm_filter = imm_filter
        self.nn_adapter = nn_adapter
        self.monitor = monitor
        self.reachable = reachable
        self.quality_checker = quality_checker or InputQualityChecker(
            max_age_s=monitor.config.max_nn_latency_s
        )
        self.enable_reachable_fallback = enable_reachable_fallback
        self.enable_disagreement_union = enable_disagreement_union

    def _make_invalid_prediction(self, state: AgentState, now: float, reason: str) -> AgentPrediction:
        dt = self.imm_filter.config.dt
        tgrid = np.arange(self.imm_filter.config.horizon_steps + 1, dtype=np.float64) * dt
        ts = float(now) if np.isfinite(now) else 0.0
        pred = AgentPrediction(
            agent_id=state.agent_id if state.agent_id else "unknown",
            prediction_timestamp=ts,
            valid_until_timestamp=ts + dt,
            time_grid=tgrid,
            coordinate_frame=state.coordinate_frame,
            prediction_source=PredictionSource.REACHABLE_FALLBACK,
            prediction_status=PredictionStatus.INVALID,
            confidence_semantics=ConfidenceSemantics.UNCALIBRATED_SCORE,
            modes=(),
            failure_reason=reason,
        )
        pred.validate()
        return pred

    @staticmethod
    def _ood_probability(imm_pred: AgentPrediction) -> float:
        for m in imm_pred.modes:
            if m.mode_id == BehaviorMode.UNKNOWN_OOD:
                return float(m.probability)
        return 0.0

    def step(
        self,
        state: AgentState,
        history: Sequence[AgentState],
        now: float,
        ego_plan: Optional[np.ndarray] = None,
    ) -> AgentPrediction:
        """Execute one arbitration step following the frozen v0.1 5-state machine."""
        # 1. Input boundary gate (never consume stale or malformed state)
        try:
            state.validate()
        except ValueError as exc:
            return self._make_invalid_prediction(state, now, f"invalid_agent_state:{exc}")

        if not np.isfinite(now):
            return self._make_invalid_prediction(state, 0.0, "non_finite_clock")
        obs_age = float(now) - float(state.timestamp)
        if obs_age < -1e-6 or obs_age > self.imm_filter.config.max_observation_age_s:
            return self._make_invalid_prediction(
                state, now, f"stale_agent_state:age={obs_age:.3f}s"
            )

        # 2. Run Bayesian IMM (always active as independent fallback & monitor)
        imm_pred: Optional[AgentPrediction] = None
        imm_err = ""
        try:
            imm_pred = self.imm_filter.update_and_predict(state, ego_plan=ego_plan)
        except Exception as exc:  # pragma: no cover - defensive boundary
            imm_err = f"imm_exception:{type(exc).__name__}:{exc}"

        # 3. Run NN Adapter if configured
        nn_pred: Optional[AgentPrediction] = None
        nn_reason = "nn_not_configured"
        if self.nn_adapter is not None:
            try:
                raw_nn = self.nn_adapter.predict(state, history)
                nn_ok, nn_reason = self.quality_checker.check(raw_nn, state.agent_id, now)
                if nn_ok:
                    nn_pred = raw_nn
            except Exception as exc:
                nn_reason = f"nn_exception:{type(exc).__name__}:{exc}"

        # 4. Arbitration state transitions
        if nn_pred is None:
            # Fallback path: NN missing / invalid / expired / OOD
            if imm_pred is not None:
                ood_prob = self._ood_probability(imm_pred)
                if self.enable_reachable_fallback and ood_prob > self.monitor.config.ood_fallback_threshold:
                    return self.reachable.predict(
                        state,
                        reason=f"nn_failed({nn_reason})+imm_ood({ood_prob:.2f})",
                    )
                degraded = AgentPrediction(
                    agent_id=imm_pred.agent_id,
                    prediction_timestamp=imm_pred.prediction_timestamp,
                    valid_until_timestamp=imm_pred.valid_until_timestamp,
                    time_grid=imm_pred.time_grid,
                    coordinate_frame=imm_pred.coordinate_frame,
                    prediction_source=PredictionSource.BAYESIAN_IMM,
                    prediction_status=PredictionStatus.DEGRADED_FALLBACK,
                    confidence_semantics=imm_pred.confidence_semantics,
                    modes=imm_pred.modes,
                    failure_reason=nn_reason,
                )
                degraded.validate()
                return degraded

            if self.enable_reachable_fallback:
                return self.reachable.predict(
                    state, reason=f"nn_failed({nn_reason})+imm_failed({imm_err})"
                )
            return self._make_invalid_prediction(
                state, now, f"both_predictors_failed:{nn_reason};{imm_err}"
            )

        # NN valid; if IMM unavailable, return NN with degraded note or OK
        if imm_pred is None:
            return nn_pred

        # 5. Disagreement monitoring between valid NN and valid IMM
        disagreement = self.monitor.evaluate(nn_pred, imm_pred)
        if disagreement.triggered:
            # NEVER average trajectories! Preserve NN modes + independent IMM modes for risk union.
            aux_modes = imm_pred.modes if self.enable_disagreement_union else ()
            conf_sem = (
                ConfidenceSemantics.REACHABLE_UNION
                if self.enable_disagreement_union
                else nn_pred.confidence_semantics
            )
            flagged = AgentPrediction(
                agent_id=nn_pred.agent_id,
                prediction_timestamp=nn_pred.prediction_timestamp,
                valid_until_timestamp=min(nn_pred.valid_until_timestamp, imm_pred.valid_until_timestamp),
                time_grid=nn_pred.time_grid,
                coordinate_frame=nn_pred.coordinate_frame,
                prediction_source=PredictionSource.NEURAL,
                prediction_status=PredictionStatus.DISAGREEMENT_DETECTED,
                confidence_semantics=conf_sem,
                modes=nn_pred.modes,
                disagreement=disagreement,
                auxiliary_imm_modes=aux_modes,
                failure_reason=disagreement.reason,
            )
            flagged.validate()
            return flagged

        # Both valid and consistent
        ok_pred = AgentPrediction(
            agent_id=nn_pred.agent_id,
            prediction_timestamp=nn_pred.prediction_timestamp,
            valid_until_timestamp=nn_pred.valid_until_timestamp,
            time_grid=nn_pred.time_grid,
            coordinate_frame=nn_pred.coordinate_frame,
            prediction_source=PredictionSource.NEURAL,
            prediction_status=PredictionStatus.OK,
            confidence_semantics=nn_pred.confidence_semantics,
            modes=nn_pred.modes,
            disagreement=disagreement,
            auxiliary_imm_modes=(),
        )
        ok_pred.validate()
        return ok_pred
