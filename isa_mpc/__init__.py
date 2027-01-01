"""Bayesian Interaction Prediction Core v0.1 (Layer 1).

Independent multi-agent Bayesian prediction library decoupled from the original
Moving-Target MPC optimizer. Original notebooks under ``Implementation/`` remain
untouched as the immutable scientific reference baseline.
"""

from isa_mpc.interfaces.config import (
    CalibrationConfig,
    DisagreementConfig,
    IMMConfig,
    ReachableConfig,
)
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
    SafetyOccupancy,
)

__all__ = [
    "AgentPrediction",
    "AgentState",
    "BehaviorMode",
    "CalibrationConfig",
    "ConfidenceSemantics",
    "CoordinateFrame",
    "CovarianceSemantics",
    "DisagreementConfig",
    "DisagreementMetrics",
    "IMMConfig",
    "ModePrediction",
    "PredictionSource",
    "PredictionStatus",
    "ReachableConfig",
    "SafetyOccupancy",
]
