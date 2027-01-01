"""Deterministic Golden Test Vector generator for Python <-> C++17 numerical parity.

Produces fixed-input, fixed-seed reference outputs across:
1. Layer 1 Bayesian IMM filter posterior probabilities & MAP trajectory;
2. Layer 2 SAT polygon distance & multi-modal occupancy vertices;
3. Layer 2 Passenger car kinematic (urban turn) & dynamic (100 km/h) rollouts;
4. Layer 3 Safety Manager arbitration.
"""

from __future__ import annotations

import json

from isa_mpc.ego.geometry import EgoGeometryConfig, EgoPose
from isa_mpc.ego.vehicle_model import (
    DynamicBicycleModel,
    DynamicEgoState,
    KinematicBicycleModel,
)
from isa_mpc.integration.otmpc_adapter import OTMPCAdapter
from isa_mpc.integration.safety_manager import GaeaRTSafetyManager
from isa_mpc.interfaces.config import IMMConfig
from isa_mpc.interfaces.contracts import AgentState, CoordinateFrame
from isa_mpc.occupancy.multimodal_occupancy import MultiModalOccupancyBuilder
from isa_mpc.occupancy.polygon_occupancy import oriented_box_polygon, polygon_min_distance
from isa_mpc.prediction.imm_filter import BayesianIMMFilter


def generate_golden_vectors() -> dict[str, object]:
    """Generate deterministic cross-language Golden Test Vectors (Python reference)."""
    # 1. Layer 1: Bayesian IMM filter fixed 5-step input
    imm = BayesianIMMFilter(IMMConfig(dt=0.32, horizon_steps=10, rng_seed=42))
    states = [
        AgentState(
            "GV_SV", "car", round(k * 0.32, 6), k, CoordinateFrame.MAP_ENU,
            30.0 + k * 18.0 * 0.32, 5.625 - 0.35 * k, -0.06, 18.0, -1.1, 0.0, 0.0, 0.0, 4.5, 1.9,
        )
        for k in range(5)
    ]
    pred = None
    for st in states:
        pred = imm.update_and_predict(st)
    assert pred is not None
    map_mode = max(pred.modes, key=lambda m: m.probability)

    # 2. Layer 2: SAT distance & Occupancy vertices
    poly_a = oriented_box_polygon(0.0, 0.0, 0.25, 4.8, 1.9)
    poly_b = oriented_box_polygon(9.0, 1.5, -0.15, 4.5, 1.9)
    sat_dist = polygon_min_distance(poly_a, poly_b)
    tubes = MultiModalOccupancyBuilder().build(pred, states[-1], now=states[-1].timestamp)

    # 3. Layer 2: Passenger car Kinematic & Dynamic (100 km/h) rollouts
    geom = EgoGeometryConfig()
    kin = KinematicBicycleModel(geom=geom)
    kin_poses = kin.rollout(EgoPose(0.0, 0.0, 0.0, 0.0, 6.0), [6.0] * 5, [0.25] * 5, dt=0.2)

    dyn = DynamicBicycleModel(geom=geom)
    s0_dyn = DynamicEgoState(0.0, 0.0, 1.875, 0.0, 27.78, 0.0, 0.0, 0.0)
    dyn_states = dyn.rollout(s0_dyn, [0.0] * 5, [0.010] * 5, dt=0.2, mu_friction=0.85)

    # 4. Layer 3: Safety arbitration on clear road
    otmpc = OTMPCAdapter(geom=geom, dyn_model=dyn)
    sm = GaeaRTSafetyManager(geom=geom, dyn_model=dyn)
    dyn_poses = [st.to_ego_pose() for st in dyn_states]
    ot_res = otmpc.optimize_or_refine(s0_dyn, dyn_poses, [0.010] * 5, [], now=0.0, mu_friction=0.85)
    arb = sm.arbitrate(s0_dyn, ot_res, [], [], now=0.0, elapsed_ms=10.0, dt=0.2, horizon_steps=5)

    return {
        "schema_version": "v1.0-passenger-car",
        "vehicle_profile": {
            "calibration_source": geom.calibration_source,
            "length_m": geom.length_m,
            "width_m": geom.width_m,
            "wheelbase_m": geom.wheelbase_m,
            "mass_kg": dyn.dyn.mass_kg,
        },
        "tolerance_recommendation": {"atol": 1e-6, "rtol": 1e-5},
        "layer1_imm": {
            "inputs": [{"k": k, "x": s.x, "y": s.y, "vx": s.vx, "vy": s.vy} for k, s in enumerate(states)],
            "mode_probabilities": {m.mode_id.value: round(m.probability, 8) for m in pred.modes},
            "map_final_xy": [round(float(map_mode.trajectory[-1, 0]), 6), round(float(map_mode.trajectory[-1, 3]), 6)],
        },
        "layer2_sat_and_occupancy": {
            "sat_distance_m": round(sat_dist, 8),
            "n_occ_tubes": len(tubes),
            "first_tube_t0_vertices": [[round(float(x), 6), round(float(y), 6)] for x, y in tubes[0].occupancy_polygons[0]],
        },
        "layer2_ego_kinematic_final": {
            "x": round(kin_poses[-1].x, 6),
            "y": round(kin_poses[-1].y, 6),
            "psi": round(kin_poses[-1].psi, 6),
        },
        "layer2_ego_dynamic_100kmh_final": {
            "x": round(dyn_states[-1].x, 6),
            "y": round(dyn_states[-1].y, 6),
            "psi": round(dyn_states[-1].psi, 6),
            "vx": round(dyn_states[-1].vx, 6),
            "ay": round(dyn_states[-1].ay, 6),
        },
        "layer3_safety_arbitration": {
            "action": arb.action.value,
            "mrm_triggered": arb.mrm_triggered,
            "healthy": arb.health_report.healthy,
        },
    }


def main() -> None:
    print(json.dumps(generate_golden_vectors(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
