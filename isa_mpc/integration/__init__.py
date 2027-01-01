"""Layer 3: Truck-aware planning integration adapters (Dynamic MINCO, OT-MPC, GaeaRT Safety Manager)."""

from isa_mpc.integration.minco_adapter import (
    DynamicMINCOAdapter,
    HalfplaneExclusion,
    MINCOConstraintBundle,
)
from isa_mpc.integration.otmpc_adapter import (
    OTMPCAdapter,
    OTMPCCorrectionResult,
)
from isa_mpc.integration.safety_manager import (
    GaeaRTSafetyManager,
    RuntimeHealthReport,
    RuntimeMonitor,
    RuntimeMonitorConfig,
    SafetyAction,
    SafetyArbitrationResult,
)

__all__ = [
    "DynamicMINCOAdapter",
    "GaeaRTSafetyManager",
    "HalfplaneExclusion",
    "MINCOConstraintBundle",
    "OTMPCAdapter",
    "OTMPCCorrectionResult",
    "RuntimeHealthReport",
    "RuntimeMonitor",
    "RuntimeMonitorConfig",
    "SafetyAction",
    "SafetyArbitrationResult",
]
