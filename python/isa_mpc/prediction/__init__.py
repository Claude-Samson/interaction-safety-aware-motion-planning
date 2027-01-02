"""Layer 1: Bayesian IMM, dual-path prediction, disagreement monitor, calibration & counterfactual interaction."""

from isa_mpc.prediction.calibration import (
    SampleEvalMetrics,
    TemperatureScaler,
    chi2_2d_threshold,
    compute_ece,
    evaluate_prediction_against_gt,
)
from isa_mpc.prediction.counterfactual_interaction import (
    CounterfactualInteractionConfig,
    CounterfactualInteractionDetail,
    CounterfactualInteractionPredictor,
)
from isa_mpc.prediction.disagreement import DisagreementMonitor
from isa_mpc.prediction.dual_path_engine import DualPathPredictionEngine
from isa_mpc.prediction.imm_filter import BayesianIMMFilter
from isa_mpc.prediction.neural_adapter import InputQualityChecker, ReplayNeuralAdapter
from isa_mpc.prediction.parameter_sampling import (
    ParameterSampleSet,
    estimate_trajectory_covariance_2d,
    sample_parameter_indices,
)
from isa_mpc.prediction.reachable_fallback import KinematicReachableFallback

__all__ = [
    "BayesianIMMFilter",
    "CounterfactualInteractionConfig",
    "CounterfactualInteractionDetail",
    "CounterfactualInteractionPredictor",
    "DisagreementMonitor",
    "DualPathPredictionEngine",
    "InputQualityChecker",
    "KinematicReachableFallback",
    "ParameterSampleSet",
    "ReplayNeuralAdapter",
    "SampleEvalMetrics",
    "TemperatureScaler",
    "chi2_2d_threshold",
    "compute_ece",
    "estimate_trajectory_covariance_2d",
    "evaluate_prediction_against_gt",
    "sample_parameter_indices",
]
