"""Quantitative benchmark for v0.2 Interaction Safety Layer (Layer 2-A + Layer 2-B).

Covers:
1. Multimodal Occupancy Tube vs legacy single-AABB collapse (area & gap preservation);
2. 49 t truck 90-degree urban intersection turn (off-tracking, tail swing-out, curb intrusion);
3. 49 t truck 72 km/h continuous curve on dry (mu=0.85) vs low-friction (mu=0.30) road;
4. 49 t truck 70 km/h highway cut-in full Layer 1 -> Layer 2 safety evaluation;
5. Multi-agent scaling latency report (N_agents = 1, 5, 10, 20).
"""

from __future__ import annotations

import json
import time

import numpy as np

from isa_mpc.interfaces.config import DisagreementConfig, IMMConfig, ReachableConfig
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
    OccupancyBuilderConfig,
    compare_multimodal_vs_single_aabb_area,
)
from isa_mpc.occupancy.polygon_occupancy import oriented_box_polygon
from isa_mpc.prediction.disagreement import DisagreementMonitor
from isa_mpc.prediction.dual_path_engine import DualPathPredictionEngine
from isa_mpc.prediction.imm_filter import BayesianIMMFilter
from isa_mpc.prediction.reachable_fallback import KinematicReachableFallback
from isa_mpc.truck.articulated_model import (
    DynamicArticulatedModel,
    DynamicTruckState,
    KinematicArticulatedModel,
)
from isa_mpc.truck.geometry import (
    ArticulatedPose,
    TruckGeometryConfig,
    compute_hitch_and_trailer_ref,
)
from isa_mpc.truck.swept_envelope import (
    InteractionSafetyEvaluator,
    SweptEnvelopeBuilder,
    check_corridor_curb_intrusion,
    compute_offtracking_and_swingout,
)


def run_v0_2_benchmark() -> dict[str, object]:
    geom = TruckGeometryConfig()
    dyn_model = DynamicArticulatedModel(geom=geom)
    kin_model = KinematicArticulatedModel(geom=geom)
    env_builder = SweptEnvelopeBuilder(geom=geom)
    occ_builder = MultiModalOccupancyBuilder(OccupancyBuilderConfig())
    evaluator = InteractionSafetyEvaluator(geom=geom, dyn_model=dyn_model)

    # 1. Bimodal occupancy tube vs single AABB
    t_len = 15
    tgrid = np.arange(t_len, dtype=np.float64) * 0.32
    modes = []
    for m_id, y_val in ((BehaviorMode.LANE_CHANGE_RIGHT, 1.875), (BehaviorMode.LANE_CHANGE_LEFT, 9.375)):
        traj = np.zeros((t_len, 6), dtype=np.float64)
        cov = np.zeros((t_len, 2, 2), dtype=np.float64)
        for k in range(t_len):
            traj[k] = [50.0 + 20.0 * k * 0.32, 20.0, 0.0, y_val, 0.0, 0.0]
            cov[k] = np.array([[0.2 + 0.04 * k, 0.01 * k], [0.01 * k, 0.08 + 0.01 * k]], dtype=np.float64)
        modes.append(
            ModePrediction(m_id, 0.5, traj, cov, CovarianceSemantics.POS_2D, True, False)
        )
    bi_pred = AgentPrediction(
        "SV_BI", 0.0, 0.64, tgrid, CoordinateFrame.MAP_ENU,
        PredictionSource.BAYESIAN_IMM, PredictionStatus.OK,
        ConfidenceSemantics.UNCALIBRATED_SCORE, tuple(modes),
    )
    sv_bi = AgentState("SV_BI", "car", 0.0, 0, CoordinateFrame.MAP_ENU, 50.0, 5.625, 0.0, 20.0, 0.0, 0.0, 0.0, 0.0, 4.5, 1.9)
    bi_tubes = occ_builder.build(bi_pred, sv_bi, now=0.0)
    aabb_cmp = compare_multimodal_vs_single_aabb_area(bi_tubes, step_idx=8)

    # 2. 90-degree urban intersection turn (off-tracking, swing-out, curb intrusion)
    p0_turn = ArticulatedPose(0.0, 0.0, 0.0, 0.0, 0.0, 5.0)
    steers = [0.0] * 5 + [0.36] * 18 + [0.0] * 15
    turn_poses = kin_model.rollout(p0_turn, [5.0] * len(steers), steers, dt=0.2)
    offtrack = compute_offtracking_and_swingout(turn_poses, geom)
    tractor_pts = np.array([[p.x_tractor, p.y_tractor] for p in turn_poses], dtype=np.float64)
    cum_s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(tractor_pts, axis=0), axis=-1))])
    best_pt, best_d = None, -1.0
    for idx, p in enumerate(turn_poses):
        if cum_s[idx] < geom.trailer_wheelbase_m + geom.trailer_rear_overhang_m:
            continue
        _, p_tl = compute_hitch_and_trailer_ref(p, geom)
        d_tr = float(np.min(np.linalg.norm(tractor_pts - p_tl[None, :], axis=-1)))
        if d_tr > best_d:
            best_d, best_pt = d_tr, p_tl
    assert best_pt is not None
    curb_island = oriented_box_polygon(float(best_pt[0]), float(best_pt[1]), 0.0, 0.6, 0.6)
    turn_env = env_builder.build(turn_poses, include_margins=True)
    curb_rep = check_corridor_curb_intrusion(turn_env, forbidden_polygons=[curb_island])

    # 3. 72 km/h continuous curve (delta = 0.012 rad, R ≈ 180 m): dry (mu=0.85) vs low-friction (mu=0.30)
    s0_curve = DynamicTruckState(0.0, 0.0, 1.875, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 0.0)
    dry_poses = [st.to_articulated_pose() for st in dyn_model.rollout(s0_curve, [0.0] * 20, [0.012] * 20, 0.2, 0.85)]
    wet_poses = [st.to_articulated_pose() for st in dyn_model.rollout(s0_curve, [0.0] * 20, [0.012] * 20, 0.2, 0.30)]
    dry_feas = dyn_model.check_dynamic_feasibility(dry_poses, mu_friction=0.85)
    wet_feas = dyn_model.check_dynamic_feasibility(wet_poses, mu_friction=0.30)

    # 4. 70 km/h highway cut-in Layer 1 -> Layer 2
    dt = 0.32
    horizon = 20
    s0_cut = DynamicTruckState(0.0, 0.0, 1.875, 0.0, 0.0, 19.44, 0.0, 0.0, 0.0, 0.0)
    cut_poses = [st.to_articulated_pose() for st in dyn_model.rollout(s0_cut, [0.0] * horizon, [0.0] * horizon, dt, 0.85)]
    cut_env = env_builder.build(cut_poses, include_margins=True)

    imm = BayesianIMMFilter(IMMConfig(dt=dt, horizon_steps=horizon, rng_seed=42))
    engine = DualPathPredictionEngine(
        imm, None, DisagreementMonitor(DisagreementConfig()), KinematicReachableFallback(ReachableConfig(dt=dt, horizon_steps=horizon))
    )
    sv_pred, sv_last = None, None
    for k in range(5):
        sv_st = AgentState(
            "SV_CUTIN", "car", round((k - 4) * dt, 6), k, CoordinateFrame.MAP_ENU,
            22.0 + (k - 4) * 14.0 * dt, 5.625 - 0.55 * k, -0.12, 14.0, -1.7, -0.5, -0.2, 0.0, 4.5, 1.9,
        )
        sv_pred = engine.step(sv_st, [], now=sv_st.timestamp)
        sv_last = sv_st
    assert sv_pred is not None and sv_last is not None
    cut_tubes = occ_builder.build(sv_pred, sv_last, now=0.0)
    cut_safety = evaluator.evaluate(cut_env, cut_tubes, now=0.0, mu_friction=0.85, y_min_curb=0.0, y_max_curb=11.25)

    # 5. Multi-agent scaling complexity (N_agents = 1, 5, 10, 20)
    scaling = {}
    for n_agents in (1, 5, 10, 20):
        # Build n_agents multi-modal occupancy tubes (3 modes each) and time build + evaluate
        agent_preds = []
        agent_states = []
        for a_idx in range(n_agents):
            st = AgentState(
                f"SV_{a_idx}", "car", 0.0, 0, CoordinateFrame.MAP_ENU,
                35.0 + 18.0 * a_idx, 5.625 if a_idx % 2 == 0 else 9.375,
                0.0, 18.0, 0.0, 0.0, 0.0, 0.0, 4.5, 1.9,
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
        "truck_config_summary": {
            "calibration_source": geom.calibration_source,
            "gross_mass_kg": dyn_model.dyn.total_mass_kg,
            "tractor_length_m": geom.tractor_length_m,
            "trailer_length_m": geom.trailer_length_m,
            "overall_straight_length_m": geom.overall_straight_length_m,
            "width_m": geom.tractor_width_m,
        },
        "bimodal_topology_vs_aabb": aabb_cmp,
        "urban_90deg_turn": {
            **offtrack,
            "curb_intruded": curb_rep.intruded,
            "tractor_intruded": curb_rep.tractor_intruded,
            "trailer_intruded": curb_rep.trailer_intruded,
        },
        "highway_72kmh_curve_dynamics": {
            "dry_mu_0_85": {
                "feasible": dry_feas.feasible,
                "max_ay_tractor_mps2": dry_feas.max_abs_ay_tractor_mps2,
                "max_ay_trailer_mps2": dry_feas.max_abs_ay_trailer_mps2,
                "ay_limit_mps2": dry_feas.ay_limit_mps2,
                "min_stopping_distance_m": dry_feas.min_stopping_distance_m,
            },
            "low_friction_mu_0_30": {
                "feasible": wet_feas.feasible,
                "max_ay_tractor_mps2": wet_feas.max_abs_ay_tractor_mps2,
                "max_ay_trailer_mps2": wet_feas.max_abs_ay_trailer_mps2,
                "ay_limit_mps2": wet_feas.ay_limit_mps2,
                "min_stopping_distance_m": wet_feas.min_stopping_distance_m,
                "violations": list(wet_feas.violations),
            },
        },
        "highway_70kmh_cutin_safety": {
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
