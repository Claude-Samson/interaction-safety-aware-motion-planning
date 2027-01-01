"""Tests for 0–120 km/h passenger car dynamic bicycle model and end-to-end Layer 1 -> Layer 2 safety."""

from __future__ import annotations

from isa_mpc.ego.geometry import EgoGeometryConfig
from isa_mpc.ego.swept_envelope import InteractionSafetyEvaluator, SweptEnvelopeBuilder
from isa_mpc.ego.vehicle_model import DynamicBicycleModel, DynamicEgoState
from isa_mpc.interfaces.config import IMMConfig
from isa_mpc.interfaces.contracts import AgentState, CoordinateFrame
from isa_mpc.occupancy.multimodal_occupancy import MultiModalOccupancyBuilder
from isa_mpc.prediction.imm_filter import BayesianIMMFilter


def test_highway_100kmh_dynamic_model_dry_vs_low_friction() -> None:
    geom = EgoGeometryConfig()
    dyn = DynamicBicycleModel(geom=geom)
    s0 = DynamicEgoState(0.0, 0.0, 1.875, 0.0, 27.78, 0.0, 0.0, 0.0)

    dry_states = dyn.rollout(s0, [0.0] * 15, [0.014] * 15, dt=0.2, mu_friction=0.85)
    wet_states = dyn.rollout(s0, [0.0] * 15, [0.014] * 15, dt=0.2, mu_friction=0.30)

    dry_rep = dyn.check_dynamic_feasibility([s.to_ego_pose() for s in dry_states], mu_friction=0.85)
    wet_rep = dyn.check_dynamic_feasibility([s.to_ego_pose() for s in wet_states], mu_friction=0.30)

    assert dry_rep.feasible
    assert not wet_rep.feasible
    assert wet_rep.stability_risk
    assert wet_rep.min_stopping_distance_m > dry_rep.min_stopping_distance_m * 1.8


def test_end_to_end_layer1_to_layer2_passenger_car_highway_cutin_safety() -> None:
    geom = EgoGeometryConfig()
    dyn = DynamicBicycleModel(geom=geom)
    imm = BayesianIMMFilter(IMMConfig(dt=0.32, horizon_steps=15, rng_seed=42))

    sv_pred = None
    last_sv = None
    for k in range(5):
        last_sv = AgentState(
            "SV_CUTIN", "car", round((k - 4) * 0.32, 6), k, CoordinateFrame.MAP_ENU,
            26.0 + (k - 4) * 20.0 * 0.32, 5.625 - 0.65 * k, -0.10, 20.0, -2.0, -0.3, -0.2, 0.0, 4.5, 1.9,
        )
        sv_pred = imm.update_and_predict(last_sv)
    assert sv_pred is not None and last_sv is not None

    occ_tubes = MultiModalOccupancyBuilder().build(sv_pred, last_sv, now=0.0)
    s0 = DynamicEgoState(0.0, 0.0, 1.875, 0.0, 27.78, 0.0, 0.0, 0.0)
    ego_poses = [s.to_ego_pose() for s in dyn.rollout(s0, [0.0] * 15, [0.0] * 15, dt=0.32, mu_friction=0.85)]
    ego_env = SweptEnvelopeBuilder(geom=geom).build(ego_poses, include_margins=True)

    rep = InteractionSafetyEvaluator(geom=geom, dyn_model=dyn).evaluate(
        ego_env, occ_tubes, now=0.0, mu_friction=0.85, y_min_curb=0.0, y_max_curb=11.25
    )
    assert not rep.is_safe
    assert rep.any_collision
    assert rep.earliest_conflict_time_s is not None and rep.earliest_conflict_time_s < 3.0
    assert rep.recommended_max_speed_mps < 27.78
