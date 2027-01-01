"""Neural predictor adapter protocol, input quality checker, and offline replay adapter."""

from __future__ import annotations

from typing import Callable, Optional, Protocol, Sequence

from isa_mpc.interfaces.contracts import (
    AgentPrediction,
    AgentState,
    PredictionSource,
    PredictionStatus,
)


class NeuralPredictorProtocol(Protocol):
    """Protocol implemented by any existing NN prediction wrapper."""

    def predict(
        self,
        state: AgentState,
        history: Sequence[AgentState],
    ) -> Optional[AgentPrediction]:
        ...


class InputQualityChecker:
    """Boundary validation gate for external NN prediction outputs."""

    def __init__(self, max_age_s: float = 0.50) -> None:
        if max_age_s <= 0.0:
            raise ValueError("max_age_s must be > 0")
        self.max_age_s = max_age_s

    def check(
        self,
        nn_pred: Optional[AgentPrediction],
        expected_agent_id: str,
        now: float,
    ) -> tuple[bool, str]:
        if nn_pred is None:
            return False, "nn_output_missing"
        if nn_pred.agent_id != expected_agent_id:
            return False, f"agent_id_mismatch:{nn_pred.agent_id}!={expected_agent_id}"
        if nn_pred.prediction_source != PredictionSource.NEURAL:
            return False, f"unexpected_source:{nn_pred.prediction_source.value}"
        if nn_pred.prediction_status == PredictionStatus.INVALID:
            return False, f"nn_reported_invalid:{nn_pred.failure_reason}"
        if nn_pred.is_expired(now):
            return False, f"nn_prediction_expired:now={now:.3f}>valid_until={nn_pred.valid_until_timestamp:.3f}"
        age = float(now) - float(nn_pred.prediction_timestamp)
        if age < -1e-6 or age > self.max_age_s:
            return False, f"nn_prediction_age_out_of_bounds:{age:.3f}s"
        try:
            nn_pred.validate()
        except ValueError as exc:
            return False, f"nn_contract_violation:{exc}"
        return True, ""


class ReplayNeuralAdapter:
    """Adapter serving pre-recorded or callable-generated NN predictions for offline ablations."""

    def __init__(
        self,
        predictor_fn: Callable[[AgentState, Sequence[AgentState]], Optional[AgentPrediction]],
    ) -> None:
        self._predictor_fn = predictor_fn

    def predict(
        self,
        state: AgentState,
        history: Sequence[AgentState],
    ) -> Optional[AgentPrediction]:
        return self._predictor_fn(state, history)
