"""Unit & integration tests for 49 t 60-80 km/h dynamics, low-friction braking, and Layer 1->2 safety."""

from __future__ import annotations

import numpy as np

from isa_mpc.interfaces.config import DisagreementConfig, IMMConfig, ReachableConfig
from isa_mpc.interfaces.contracts import AgentState, CoordinateFrame
from isa_mpc.occupancy.multimodal_occupancy import MultiModalOccupancyBuilder
from isa_mpc.prediction.disagreement import DisagreementMonitor
from isa_mpc.prediction.dual_path_engine import DualPathPredictionEngine
from isa_mpc.prediction.imm_filter import BayesianIMMFilter
from isa_mpc.prediction.reachable_fallback import KinematicReachableFallback
from isa_mpc.truck.articulated_model import (
    DynamicArticulatedModel,
    DynamicTruckState,
    TruckDynamicsConfig,
)
from isa_mpc.truck.geometry import TruckGeometryConfig
from isa_mpc.truck.swept_envelope import InteractionSafetyEvaluator, SweptEnvelopeBuilder


def test_highway_72kmh_dynamic_model_dry_vs_low_friction() -> None:
    """At 72 km/h (20 m/s), a curve feasible on dry asphalt (mu=0.85) violates limits on ice/wet (mu=0.30)."""
    geom = TruckGeometryConfig()
    dyn_cfg = TruckDynamicsConfig()
    assert abs(dyn_cfg.total_mass_kg - 49_000.0) < 1e-6

    model = DynamicArticulatedModel(geom=geom, dyn=dyn_cfg)
    s0 = DynamicTruckState(
        timestamp=0.0,
        x_tractor=0.0,
        y_tractor=1.875,
        psi_tractor=0.0,
        psi_trailer=0.0,
        vx=20.0,  # 72 km/h
        vy_tractor=0.0,
        r_tractor=0.0,
        r_trailer=0.0,
        delta=0.0,
    )
    dt = 0.2
    # Highway curve steer command: delta = 0.012 rad (~0.69 deg wheel angle, R ≈ 180 m) -> ~2.2 m/s^2 at 72 km/h
    n_steps = 20
    ax_cmds = [0.0] * n_steps
    delta_cmds = [0.012] * n_steps

    dry_states = model.rollout(s0, ax_cmds, delta_cmds, dt=dt, mu_friction=0.85)
    wet_states = model.rollout(s0, ax_cmds, delta_cmds, dt=dt, mu_friction=0.30)

    dry_poses = [st.to_articulated_pose() for st in dry_states]
    wet_poses = [st.to_articulated_pose() for st in wet_states]

    dry_rep = model.check_dynamic_feasibility(dry_poses, mu_friction=0.85)
    wet_rep = model.check_dynamic_feasibility(wet_poses, mu_friction=0.30)

    assert dry_rep.feasible, f"Expected dry highway curve feasible, got {dry_rep}"
    assert not wet_rep.feasible, f"Expected low-friction mu=0.30 curve infeasible, got {wet_rep}"
    assert wet_rep.min_stopping_distance_m > 2.0 * dry_rep.min_stopping_distance_m


def test_end_to_end_layer1_to_layer2_truck_highway_cutin_safety() -> None:
    """Full Layer 1 (IMM) -> Layer 2 (Multi-modal Tube + 49 t Truck Swept Envelope) cut-in conflict test."""
    geom = TruckGeometryConfig()
    dyn_model = DynamicArticulatedModel(geom=geom)
    dt = 0.32
    horizon = 20

    # Truck cruising straight in Lane 1 (y = 1.875) at 19.44 m/s (70 km/h)
    s0 = DynamicTruckState(
        timestamp=0.0,
        x_tractor=0.0,
        y_tractor=1.875,
        psi_tractor=0.0,
        psi_trailer=0.0,
        vx=19.44,
        vy_tractor=0.0,
        r_tractor=0.0,
        r_trailer=0.0,
        delta=0.0,
    )
    truck_states = dyn_model.rollout(s0, [0.0] * horizon, [0.0] * horizon, dt=dt, mu_friction=0.85)
    truck_poses = [st.to_articulated_pose() for st in truck_states]
    truck_env = SweptEnvelopeBuilder(geom).build(truck_poses, include_margins=True)

    # Surrounding car 22 m ahead in Lane 2 (y = 5.625) moving slower (14 m/s) and cutting into Lane 1!
    imm = BayesianIMMFilter(IMMConfig(dt=dt, horizon_steps=horizon, rng_seed=42))
    engine = DualPathPredictionEngine(
        imm_filter=imm,
        nn_adapter=None,  # Pure IMM fallback path
        monitor=DisagreementMonitor(DisagreementConfig()),
        reachable=KinematicReachableFallback(ReachableConfig(dt=dt, horizon_steps=horizon)),
    )
    # Warm up IMM over 4 frames showing active rightward lane change toward Lane 1
    sv_pred = None
    sv_last = None
    for k in range(5):
        sv_st = AgentState(
            agent_id="SV_CUTIN",
            agent_class="car",
            timestamp=round((k - 4) * dt, 6),  # ends at t=0.0 aligned with truck_poses[0]
            frame_id=k,
            coordinate_frame=CoordinateFrame.MAP_ENU,
            x=22.0 + (k - 4) * 14.0 * dt,
            y=5.625 - 0.55 * k,
            yaw=-0.12,
            vx=14.0,
            vy=-1.7,
            ax=-0.5,
            ay=-0.2,
            yaw_rate=0.0,
            length=4.5,
            width=1.9,
        )
        sv_pred = engine.step(sv_st, [], now=sv_st.timestamp)
        sv_last = sv_st

    assert sv_pred is not None and sv_last is not None
    occ_tubes = MultiModalOccupancyBuilder().build(sv_pred, sv_last, now=0.0)
    assert len(occ_tubes) >= 2  # Multi-modal tubes preserved!

    evaluator = InteractionSafetyEvaluator(geom=geom, dyn_model=dyn_model)
    report = evaluator.evaluate(
        envelope=truck_env,
        surrounding_occupancies=occ_tubes,
        now=0.0,
        mu_friction=0.85,
        y_min_curb=0.0,
        y_max_curb=11.25,
    )
    assert not report.is_safe
    assert report.any_collision
    assert report.earliest_conflict_time_s is not None and report.earliest_conflict_time_s < 5.0
    assert report.recommended_max_speed_mps < 19.44
    assert report.curb_report is not None and not report.curb_report.intruded
