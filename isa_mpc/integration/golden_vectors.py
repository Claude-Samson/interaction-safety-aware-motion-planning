"""Deterministic Golden Test Vector exporter for future Python <-> C++17 numerical parity.

Generates fixed-seed, fixed-input reference outputs across all three architectural layers:
- Layer 1: Bayesian IMM update & mode belief probabilities
- Layer 2-A: Multi-modal occupancy polygon vertices & SAT exact distance
- Layer 2-B: 49 t kinematic & 72 km/h dynamic single-articulated rollouts
- Layer 3: GaeaRT Safety Manager arbitration verdict
"""

from __future__ import annotations

import json

import numpy as np

from isa_mpc.integration.otmpc_adapter import OTMPCAdapter
from isa_mpc.integration.safety_manager import GaeaRTSafetyManager
from isa_mpc.interfaces.config import IMMConfig
from isa_mpc.interfaces.contracts import AgentState, CoordinateFrame
from isa_mpc.occupancy.multimodal_occupancy import MultiModalOccupancyBuilder
from isa_mpc.occupancy.polygon_occupancy import oriented_box_polygon, polygon_min_distance
from isa_mpc.prediction.imm_filter import BayesianIMMFilter
from isa_mpc.truck.articulated_model import (
    DynamicArticulatedModel,
    DynamicTruckState,
    KinematicArticulatedModel,
)
from isa_mpc.truck.geometry import ArticulatedPose, TruckGeometryConfig


def generate_golden_vectors() -> dict[str, object]:
    # 1. Layer 1: Deterministic 5-step Bayesian IMM vector
    imm_cfg = IMMConfig(dt=0.32, horizon_steps=10, rng_seed=42)
    imm = BayesianIMMFilter(imm_cfg, rng=np.random.default_rng(42))
    imm_pred = None
    imm_inputs = []
    for k in range(5):
        st = AgentState(
            agent_id="GOLD_SV",
            agent_class="car",
            timestamp=round(k * 0.32, 6),
            frame_id=k,
            coordinate_frame=CoordinateFrame.MAP_ENU,
            x=round(30.0 + 18.0 * k * 0.32, 6),
            y=round(5.625 - 0.35 * k, 6),
            yaw=-0.06,
            vx=18.0,
            vy=-1.1,
            ax=-0.4,
            ay=-0.1,
            yaw_rate=0.0,
            length=4.5,
            width=1.9,
        )
        imm_inputs.append({"k": k, "x": st.x, "y": st.y, "vx": st.vx, "vy": st.vy})
        imm_pred = imm.update_and_predict(st)
    assert imm_pred is not None

    # 2. Layer 2-A: SAT distance + occupancy polygon vertex snapshot
    poly_a = oriented_box_polygon(0.0, 0.0, 0.2, 7.5, 2.55)
    poly_b = oriented_box_polygon(12.0, 1.5, -0.1, 4.5, 1.9)
    sat_dist = polygon_min_distance(poly_a, poly_b)
    occ_tubes = MultiModalOccupancyBuilder().build(imm_pred, st, now=st.timestamp)

    # 3. Layer 2-B: 49 t Kinematic & Dynamic 5-step rollout vectors
    geom = TruckGeometryConfig()
    kin = KinematicArticulatedModel(geom)
    kin_poses = kin.rollout(ArticulatedPose(0.0, 0.0, 0.0, 0.0, 0.0, 5.0), [5.0] * 5, [0.30] * 5, dt=0.2)

    dyn = DynamicArticulatedModel(geom=geom)
    dyn_states = dyn.rollout(
        DynamicTruckState(0.0, 0.0, 1.875, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 0.0),
        ax_cmds=[0.0] * 5,
        delta_cmds=[0.012] * 5,
        dt=0.2,
        mu_friction=0.85,
    )

    # 4. Layer 3: Safety Manager arbitration vector (dry curve nominal execute)
    dyn_poses = [s.to_articulated_pose() for s in dyn_states]
    otmpc = OTMPCAdapter(geom=geom, dyn_model=dyn)
    ot_res = otmpc.optimize_or_refine(
        dyn_states[0], dyn_poses, [0.012] * 5, occupancies=[], now=0.0, mu_friction=0.85
    )
    sm = GaeaRTSafetyManager(geom=geom, dyn_model=dyn)
    arb = sm.arbitrate(
        dyn_states[0], ot_res, predictions=[], occupancies=[], now=0.0, elapsed_ms=12.5, dt=0.2, horizon_steps=5
    )

    return {
        "schema_version": "v1.0",
        "tolerance_recommendation": {"atol": 1e-6, "rtol": 1e-5},
        "layer1_imm": {
            "inputs": imm_inputs,
            "mode_probabilities": {
                m.mode_id.value: round(float(m.probability), 8) for m in imm_pred.modes
            },
            "map_final_xy": [
                round(float(max(imm_pred.modes, key=lambda m: m.probability).trajectory[-1, 0]), 6),
                round(float(max(imm_pred.modes, key=lambda m: m.probability).trajectory[-1, 3]), 6),
            ],
        },
        "layer2_sat_and_occupancy": {
            "sat_distance_m": round(sat_dist, 8),
            "n_occ_tubes": len(occ_tubes),
            "first_tube_t0_vertices": np.round(occ_tubes[0].occupancy_polygons[0], 6).tolist(),
        },
        "layer2_truck_kinematic_final": {
            "x_tractor": round(kin_poses[-1].x_tractor, 6),
            "y_tractor": round(kin_poses[-1].y_tractor, 6),
            "psi_tractor": round(kin_poses[-1].psi_tractor, 6),
            "psi_trailer": round(kin_poses[-1].psi_trailer, 6),
            "gamma_rad": round(kin_poses[-1].articulation_angle_rad, 6),
        },
        "layer2_truck_dynamic_72kmh_final": {
            "x_tractor": round(dyn_states[-1].x_tractor, 6),
            "y_tractor": round(dyn_states[-1].y_tractor, 6),
            "psi_tractor": round(dyn_states[-1].psi_tractor, 6),
            "psi_trailer": round(dyn_states[-1].psi_trailer, 6),
            "vx": round(dyn_states[-1].vx, 6),
            "ay_tractor": round(dyn_states[-1].ay_tractor, 6),
            "ay_trailer": round(dyn_states[-1].ay_trailer, 6),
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
