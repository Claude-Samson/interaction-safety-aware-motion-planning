"""Layer 2-B: 49 t single-articulated semi-truck geometry, dynamics, and swept safety envelope."""

from isa_mpc.truck.articulated_model import (
    DynamicArticulatedModel,
    DynamicFeasibilityReport,
    DynamicTruckState,
    KinematicArticulatedModel,
    TruckDynamicsConfig,
)
from isa_mpc.truck.geometry import (
    ArticulatedPose,
    TruckGeometryConfig,
    compute_hitch_and_trailer_ref,
    compute_truck_polygons,
    wrap_angle,
)
from isa_mpc.truck.swept_envelope import (
    ConflictDetail,
    CurbIntrusionReport,
    InteractionSafetyEvaluator,
    InteractionSafetyReport,
    SweptEnvelopeBuilder,
    TruckSweptEnvelope,
    compute_offtracking_and_swingout,
)

__all__ = [
    "ArticulatedPose",
    "ConflictDetail",
    "CurbIntrusionReport",
    "DynamicArticulatedModel",
    "DynamicFeasibilityReport",
    "DynamicTruckState",
    "InteractionSafetyEvaluator",
    "InteractionSafetyReport",
    "KinematicArticulatedModel",
    "SweptEnvelopeBuilder",
    "TruckDynamicsConfig",
    "TruckGeometryConfig",
    "TruckSweptEnvelope",
    "compute_hitch_and_trailer_ref",
    "compute_offtracking_and_swingout",
    "compute_truck_polygons",
    "wrap_angle",
]
