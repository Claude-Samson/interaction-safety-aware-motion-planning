"""Benchmark suite for v0.2 — Interaction Safety Layer (L4 Passenger Car).

Evaluates:
1. Multi-modal occupancy topology preservation vs single-AABB inflation;
2. Urban 90-degree turn swept-path overhang swing & curb intrusion detection;
3. Highway 100 km/h dynamic feasibility on dry (mu=0.85) vs low-friction (mu=0.30) curves;
4. End-to-end Layer 1 -> Layer 2 highway cut-in safety check (100 km/h);
5. Multi-agent runtime scaling for N = 1, 5, 10, 20 agents (broad-phase AABB + vectorized SAT).
"""

from __future__ import annotations

import json
import time

import numpy as np

from isa_mpc.ego.geometry import EgoGeometryConfig, EgoPose
from isa_mpc.ego.swept_envelope import (
    InteractionSafetyEvaluator,
    SweptEnvelopeBuilder,
    check_corridor_curb_intrusion,
    compute_turn_sweep_metrics,
)
from isa_mpc.ego.vehicle_model import (
    DynamicBicycleModel,
    DynamicEgoState,
    KinematicBicycleModel,
)
from isa_mpc.interfaces.config import IMMConfig
from isa_mpc.interfaces.contracts import (
    AgentPrediction,
    AgentState,
    BehaviorMode,
    ConfidenceSemantics,
    CoordinateFrame,
    CovarianceSemantics,
    ModePrediction,
    PredictionSource,
    PredictionStatus,
)
from isa_mpc.occupancy.multimodal_occupancy import (
    MultiModalOccupancyBuilder,
    compare_multimodal_vs_single_aabb_area,
)
from isa_mpc.occupancy.polygon_occupancy import oriented_box_polygon
from isa_mpc.prediction.imm_filter import BayesianIMMFilter


def _make_bimodal_prediction(t_len: int = 16, dt: float = 0.32) -> tuple[AgentPrediction, AgentState]:
    tgrid = np.arange(t_len, dtype=np.float64) * dt
    tr_lk = np.zeros((t_len, 6), dtype=np.float64)
    tr_lc = np.zeros((t_len, 6), dtype=np.float64)
    cov = np.zeros((t_len, 6, 6), dtype=np.float64)
    for k, t in enumerate(tgrid):
        tr_lk[k] = [30.0 + 22.0 * t, 22.0, 0.0, 5.625, 0.0, 0.0]
        frac = min(t / 3.2, 1.0)
        y_lc = 5.625 - 3.75 * (3 * frac**2 - 2 * frac**3)
        vy_lc = -3.75 * (6 * frac - 6 * frac**2) / 3.2 if t < 3.2 else 0.0
        tr_lc[k] = [30.0 + 22.0 * t, 22.0, 0.0, y_lc, vy_lc, 0.0]
        cov[k] = np.diag([0.10 + 0.04 * k, 0.1, 0.1, 0.03 + 0.008 * k, 0.1, 0.1])

    modes = (
        ModePrediction(BehaviorMode.LANE_KEEPING, 0.55, tr_lk, cov, CovarianceSemantics.FULL_STATE_6D),
        ModePrediction(BehaviorMode.LANE_CHANGE_RIGHT, 0.45, tr_lc, cov, CovarianceSemantics.FULL_STATE_6D),
    )
    pred = AgentPrediction(
        agent_id="SV_BIMODAL",
        prediction_timestamp=0.0,
        valid_until_timestamp=0.64,
        time_grid=tgrid,
        coordinate_frame=CoordinateFrame.MAP_ENU,
        prediction_source=PredictionSource.BAYESIAN_IMM,
        prediction_status=PredictionStatus.OK,
        confidence_semantics=ConfidenceSemantics.UNCALIBRATED_SCORE,
        modes=modes,
    )
    state = AgentState("SV_BIMODAL", "car", 0.0, 0, CoordinateFrame.MAP_ENU, 30.0, 5.625, 0.0, 22.0, 0.0, 0.0, 0.0, 0.0, 4.5, 1.9)
    return pred, state


def run_v0_2_benchmark() -> dict[str, object]:
    geom = EgoGeometryConfig()
    kin_model = KinematicBicycleModel(geom=geom)
    dyn_model = DynamicBicycleModel(geom=geom)
    occ_builder = MultiModalOccupancyBuilder()
    env_builder = SweptEnvelopeBuilder(geom=geom)
    evaluator = InteractionSafetyEvaluator(geom=geom, dyn_model=dyn_model)

    # 1. Multi-modal topology vs single AABB collapse
    bi_pred, bi_state = _make_bimodal_prediction()
    bi_tubes = occ_builder.build(bi_pred, bi_state, now=0.0)
    aabb_cmp = compare_multimodal_vs_single_aabb_area(bi_tubes, step_idx=12)

    # 2. Urban 90-degree turn swept-path & curb intrusion
    steers = [0.0] * 4 + [0.35] * 14 + [0.0] * 6
    turn_poses = kin_model.rollout(EgoPose(0.0, 0.0, 0.0, 0.0, 6.0), [6.0] * len(steers), steers, dt=0.2)
    sweep_metrics = compute_turn_sweep_metrics(turn_poses, geom)
    turn_env = env_builder.build(turn_poses, include_margins=False)
    apex_pose = turn_poses[12]
    curb_island = oriented_box_polygon(apex_pose.x + 0.3, apex_pose.y - 0.6, apex_pose.psi, 0.6, 0.6)
    curb_rep = check_corridor_curb_intrusion(turn_env, forbidden_polygons=[curb_island])

    # 3. Highway 100 km/h (27.78 m/s) curve dynamics: dry (mu=0.85) vs low-friction (mu=0.30)
    s0 = DynamicEgoState(0.0, 0.0, 1.875, 0.0, 27.78, 0.0, 0.0, 0.0)
    dry_states = dyn_model.rollout(s0, [0.0] * 15, [0.014] * 15, dt=0.2, mu_friction=0.85)
    wet_states = dyn_model.rollout(s0, [0.0] * 15, [0.014] * 15, dt=0.2, mu_friction=0.30)
    dry_feas = dyn_model.check_dynamic_feasibility([s.to_ego_pose() for s in dry_states], mu_friction=0.85)
    wet_feas = dyn_model.check_dynamic_feasibility([s.to_ego_pose() for s in wet_states], mu_friction=0.30)

    # 4. End-to-end Layer 1 -> Layer 2 highway 100 km/h cut-in safety check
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
    cut_tubes = occ_builder.build(sv_pred, last_sv, now=0.0)
    ego_straight = [
        s.to_ego_pose()
        for s in dyn_model.rollout(s0, [0.0] * 15, [0.0] * 15, dt=0.32, mu_friction=0.85)
    ]
    cut_env = env_builder.build(ego_straight, include_margins=True)
    cut_safety = evaluator.evaluate(cut_env, cut_tubes, now=0.0, mu_friction=0.85, y_min_curb=0.0, y_max_curb=11.25)

    # 5. Multi-agent scaling benchmark (N = 1, 5, 10, 20)
    scaling: dict[str, dict[str, float]] = {}
    for n_agents in (1, 5, 10, 20):
        agent_preds = []
        agent_states = []
        for a_idx in range(n_agents):
            st = AgentState(
                f"SV_{a_idx}", "car", 0.0, 0, CoordinateFrame.MAP_ENU,
                35.0 + 18.0 * a_idx, 5.625 if a_idx % 2 == 0 else 9.375,
                0.0, 22.0, 0.0, 0.0, 0.0, 0.0, 4.5, 1.9,
            )
            p_copy = AgentPrediction(
                st.agent_id, 0.0, 0.64, bi_pred.time_grid, CoordinateFrame.MAP_ENU,
                PredictionSource.BAYESIAN_IMM, PredictionStatus.OK,
                ConfidenceSemantics.UNCALIBRATED_SCORE, bi_pred.modes,
            )
            agent_preds.append(p_copy)
            agent_states.append(st)

        t0 = time.perf_counter()
        all_tubes = []
        for p_i, s_i in zip(agent_preds, agent_states):
            all_tubes.extend(occ_builder.build(p_i, s_i, now=0.0))
        t_occ_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        _ = evaluator.evaluate(cut_env, all_tubes, now=0.0, mu_friction=0.85, y_min_curb=0.0, y_max_curb=11.25)
        t_eval_ms = (time.perf_counter() - t1) * 1000.0
        scaling[f"N={n_agents}"] = {
            "n_tubes": len(all_tubes),
            "occ_build_ms": round(t_occ_ms, 3),
            "safety_eval_ms": round(t_eval_ms, 3),
            "total_layer2_ms": round(t_occ_ms + t_eval_ms, 3),
        }

    return {
        "ego_config_summary": {
            "calibration_source": geom.calibration_source,
            "mass_kg": dyn_model.dyn.mass_kg,
            "length_m": geom.length_m,
            "width_m": geom.width_m,
            "wheelbase_m": geom.wheelbase_m,
            "max_speed_mps": dyn_model.dyn.max_speed_mps,
        },
        "bimodal_topology_vs_aabb": aabb_cmp,
        "urban_90deg_turn": {
            **sweep_metrics,
            "curb_intruded": curb_rep.intruded,
            "max_intrusion_depth_m": curb_rep.max_intrusion_depth_m,
        },
        "highway_100kmh_curve_dynamics": {
            "dry_mu_0_85": {
                "feasible": dry_feas.feasible,
                "max_ay_mps2": dry_feas.max_abs_ay_mps2,
                "ay_limit_mps2": dry_feas.ay_limit_mps2,
                "min_stopping_distance_m": dry_feas.min_stopping_distance_m,
            },
            "low_friction_mu_0_30": {
                "feasible": wet_feas.feasible,
                "max_ay_mps2": wet_feas.max_abs_ay_mps2,
                "ay_limit_mps2": wet_feas.ay_limit_mps2,
                "min_stopping_distance_m": wet_feas.min_stopping_distance_m,
                "violations": list(wet_feas.violations),
            },
        },
        "highway_100kmh_cutin_safety": {
            "is_safe": cut_safety.is_safe,
            "any_collision": cut_safety.any_collision,
            "earliest_conflict_time_s": cut_safety.earliest_conflict_time_s,
            "min_clearance_m": cut_safety.min_clearance_m,
            "recommended_max_speed_mps": cut_safety.recommended_max_speed_mps,
            "n_mode_tubes": len(cut_tubes),
            "failure_reasons": list(cut_safety.failure_reasons),
        },
        "multi_agent_scaling_ms": scaling,
    }


def main() -> None:
    print(json.dumps(run_v0_2_benchmark(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
