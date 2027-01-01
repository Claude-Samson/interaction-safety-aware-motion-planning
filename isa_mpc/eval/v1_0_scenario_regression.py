"""Nine-scenario system regression & end-to-end latency suite for v1.0 (Roadmap §12.1).

Scenarios:
- S01: Highway Cut-in (70 km/h 49 t truck + cutting-in car)
- S02: Lead Emergency Brake (70 km/h 49 t truck + lead hard braking)
- S03: Adjacent Parallel Vehicle (safe lane separation -> EXECUTE_NOMINAL)
- S04: Urban 90-degree Intersection Turn (trailer off-tracking curb intrusion -> MRM)
- S05: Continuous Highway Curve Dry (72 km/h, mu=0.85 -> EXECUTE_NOMINAL)
- S06: Low-Friction Curve & Braking (72 km/h, mu=0.30 -> OT-MPC speed reduction / MRM)
- S07: NN / IMM Disagreement (faulty NN misses cut-in -> risk union triggers protection)
- S08: Expired / Stale Prediction Input (fail-closed -> TRIGGER_MRM_DECEL_IN_LANE)
- S09: Runtime Deadline Timeout (>100 ms -> TRIGGER_MRM_DECEL_IN_LANE)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
import time
from typing import Optional

import numpy as np

from isa_mpc.eval.synthetic_scenarios import _make_nn_prediction
from isa_mpc.integration.minco_adapter import DynamicMINCOAdapter
from isa_mpc.integration.otmpc_adapter import OTMPCAdapter
from isa_mpc.integration.safety_manager import (
    GaeaRTSafetyManager,
    RuntimeMonitorConfig,
    SafetyAction,
)
from isa_mpc.interfaces.config import DisagreementConfig, IMMConfig, ReachableConfig
from isa_mpc.interfaces.contracts import (
    AgentPrediction,
    AgentState,
    BehaviorMode,
    CoordinateFrame,
    SafetyOccupancy,
)
from isa_mpc.occupancy.multimodal_occupancy import MultiModalOccupancyBuilder
from isa_mpc.occupancy.polygon_occupancy import oriented_box_polygon
from isa_mpc.prediction.disagreement import DisagreementMonitor
from isa_mpc.prediction.dual_path_engine import DualPathPredictionEngine
from isa_mpc.prediction.imm_filter import BayesianIMMFilter
from isa_mpc.prediction.neural_adapter import ReplayNeuralAdapter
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
from isa_mpc.truck.swept_envelope import SweptEnvelopeBuilder


@dataclass(frozen=True)
class ScenarioRegressionResult:
    scenario_id: str
    name: str
    passed: bool
    action: str
    mrm_triggered: bool
    layer1_ms: float
    layer2_ms: float
    layer3_ms: float
    total_ms: float
    min_clearance_m: Optional[float]
    n_minco_halfplanes: int
    reasons: tuple[str, ...]


def _run_pipeline_step(
    scenario_id: str,
    name: str,
    initial_state: DynamicTruckState,
    nominal_poses: list[ArticulatedPose],
    nominal_steers: list[float],
    predictions: list[AgentPrediction],
    agent_states: list[AgentState],
    now: float,
    mu_friction: float,
    geom: TruckGeometryConfig,
    dyn_model: DynamicArticulatedModel,
    expected_actions: tuple[SafetyAction, ...],
    y_min_curb: Optional[float] = 0.0,
    y_max_curb: Optional[float] = 11.25,
    forbidden_polygons: list[np.ndarray] = (),
    forced_elapsed_ms: Optional[float] = None,
    layer1_ms: float = 0.0,
) -> ScenarioRegressionResult:
    occ_builder = MultiModalOccupancyBuilder()
    minco = DynamicMINCOAdapter(geom=geom)
    otmpc = OTMPCAdapter(geom=geom, dyn_model=dyn_model)
    sm = GaeaRTSafetyManager(geom=geom, dyn_model=dyn_model, monitor_config=RuntimeMonitorConfig(deadline_ms=100.0))

    # Layer 2: Build occupancy tubes (catch fail-closed expiry cleanly to let Safety Manager issue MRM)
    t2 = time.perf_counter()
    occupancies: list[SafetyOccupancy] = []
    l2_failed = False
    for pred, st in zip(predictions, agent_states):
        try:
            occupancies.extend(occ_builder.build(pred, st, now=now))
        except ValueError:
            l2_failed = True
    layer2_ms = (time.perf_counter() - t2) * 1000.0

    # Layer 3: MINCO constraints -> OT-MPC refinement -> GaeaRT Safety Manager arbitration
    t3 = time.perf_counter()
    n_halfplanes = 0
    ot_res = None
    if not l2_failed:
        bundle = minco.build_constraints(
            nominal_poses, occupancies, now=now, y_min_corridor_m=y_min_curb, y_max_corridor_m=y_max_curb
        )
        n_halfplanes = len(bundle.halfplane_constraints)
        ot_res = otmpc.optimize_or_refine(
            initial_state=initial_state,
            nominal_poses=nominal_poses,
            nominal_steers_rad=nominal_steers,
            occupancies=occupancies,
            now=now,
            mu_friction=mu_friction,
            y_min_curb=y_min_curb,
            y_max_curb=y_max_curb,
            forbidden_polygons=forbidden_polygons,
        )
    layer3_compute_ms = (time.perf_counter() - t3) * 1000.0
    elapsed_for_gate = (
        forced_elapsed_ms if forced_elapsed_ms is not None else (layer1_ms + layer2_ms + layer3_compute_ms)
    )

    dt = float(nominal_poses[1].timestamp - nominal_poses[0].timestamp)
    arb = sm.arbitrate(
        initial_state=initial_state,
        otmpc_result=ot_res,
        predictions=predictions,
        occupancies=occupancies,
        now=now,
        elapsed_ms=elapsed_for_gate,
        dt=dt,
        horizon_steps=len(nominal_poses) - 1,
        mu_friction=mu_friction,
    )
    total_layer3_ms = (time.perf_counter() - t3) * 1000.0
    total_ms = layer1_ms + layer2_ms + total_layer3_ms

    min_clr = ot_res.safety_report.min_clearance_m if ot_res is not None else None
    passed = arb.action in expected_actions
    return ScenarioRegressionResult(
        scenario_id=scenario_id,
        name=name,
        passed=passed,
        action=arb.action.value,
        mrm_triggered=arb.mrm_triggered,
        layer1_ms=round(layer1_ms, 3),
        layer2_ms=round(layer2_ms, 3),
        layer3_ms=round(total_layer3_ms, 3),
        total_ms=round(total_ms, 3),
        min_clearance_m=min_clr,
        n_minco_halfplanes=n_halfplanes,
        reasons=arb.reasons,
    )


def _warmup_sv(
    agent_id: str,
    states: list[AgentState],
    dt: float,
    horizon: int,
    nn_adapter: Optional[ReplayNeuralAdapter] = None,
) -> tuple[AgentPrediction, AgentState, float]:
    imm = BayesianIMMFilter(IMMConfig(dt=dt, horizon_steps=horizon, rng_seed=42))
    engine = DualPathPredictionEngine(
        imm,
        nn_adapter,
        DisagreementMonitor(DisagreementConfig(js_divergence_threshold=0.45, traj_l2_threshold_m=2.5, mahalanobis_threshold=3.0)),
        KinematicReachableFallback(ReachableConfig(dt=dt, horizon_steps=horizon)),
    )
    pred = None
    l1_ms = 0.0
    for st in states:
        t0 = time.perf_counter()
        pred = engine.step(st, states, now=st.timestamp)
        l1_ms = (time.perf_counter() - t0) * 1000.0
    assert pred is not None
    return pred, states[-1], l1_ms


def run_nine_scenario_regression() -> dict[str, object]:
    geom = TruckGeometryConfig()
    dyn = DynamicArticulatedModel(geom=geom)
    kin = KinematicArticulatedModel(geom=geom)
    dt = 0.32
    horizon = 15

    # Common 70 km/h straight cruising truck
    s0_70 = DynamicTruckState(0.0, 0.0, 1.875, 0.0, 0.0, 19.44, 0.0, 0.0, 0.0, 0.0)
    nom_70 = [s.to_articulated_pose() for s in dyn.rollout(s0_70, [0.0] * horizon, [0.0] * horizon, dt, 0.85)]

    results: list[ScenarioRegressionResult] = []

    # S01: Highway Cut-in (70 km/h) -> OT-MPC braking or MRM protects truck
    sv1_hist = [
        AgentState(
            "SV_CUTIN", "car", round((k - 4) * dt, 6), k, CoordinateFrame.MAP_ENU,
            26.0 + (k - 4) * 14.0 * dt, 5.625 - 0.55 * k, -0.12, 14.0, -1.7, -0.4, -0.2, 0.0, 4.5, 1.9,
        )
        for k in range(5)
    ]
    p1, s1, l1 = _warmup_sv("SV_CUTIN", sv1_hist, dt, horizon)
    results.append(
        _run_pipeline_step(
            "S01", "highway_cut_in", s0_70, nom_70, [0.0] * horizon, [p1], [s1], 0.0, 0.85, geom, dyn,
            expected_actions=(SafetyAction.EXECUTE_OTMPC_CORRECTED, SafetyAction.TRIGGER_MRM_DECEL_IN_LANE, SafetyAction.TRIGGER_MRM_EMERGENCY_STOP),
            layer1_ms=l1,
        )
    )

    # S02: Lead Emergency Brake (70 km/h) -> truck ahead brakes hard at -4.5 m/s^2
    sv2_hist = [
        AgentState(
            "SV_LEAD", "car", round((k - 4) * dt, 6), k, CoordinateFrame.MAP_ENU,
            34.0 + (k - 4) * 15.0 * dt, 1.875, 0.0, max(5.0, 18.0 - 4.5 * k * dt), 0.0, -4.5, 0.0, 0.0, 4.5, 1.9,
        )
        for k in range(5)
    ]
    p2, s2, l2 = _warmup_sv("SV_LEAD", sv2_hist, dt, horizon)
    results.append(
        _run_pipeline_step(
            "S02", "lead_emergency_brake", s0_70, nom_70, [0.0] * horizon, [p2], [s2], 0.0, 0.85, geom, dyn,
            expected_actions=(SafetyAction.EXECUTE_OTMPC_CORRECTED, SafetyAction.TRIGGER_MRM_DECEL_IN_LANE, SafetyAction.TRIGGER_MRM_EMERGENCY_STOP),
            layer1_ms=l2,
        )
    )

    # S03: Adjacent Parallel Vehicle (Lane 3 y=9.375, consistent NN+IMM dual-path -> EXECUTE_NOMINAL)
    sv3_hist = [
        AgentState(
            "SV_PAR", "car", round((k - 4) * dt, 6), k, CoordinateFrame.MAP_ENU,
            10.0 + (k - 4) * 20.0 * dt, 9.375, 0.0, 20.0, 0.0, 0.0, 0.0, 0.0, 4.5, 1.9,
        )
        for k in range(5)
    ]
    nominal_nn_s3 = ReplayNeuralAdapter(
        lambda st, _h: _make_nn_prediction(st, dt, horizon, BehaviorMode.LANE_KEEPING, 0.0, 9.375, sigma_pos_base=0.25)
    )
    p3, s3, l3 = _warmup_sv("SV_PAR", sv3_hist, dt, horizon, nn_adapter=nominal_nn_s3)
    results.append(
        _run_pipeline_step(
            "S03", "adjacent_parallel_safe", s0_70, nom_70, [0.0] * horizon, [p3], [s3], 0.0, 0.85, geom, dyn,
            expected_actions=(SafetyAction.EXECUTE_NOMINAL,),
            layer1_ms=l3,
        )
    )

    # S04: Urban 90-degree Intersection Turn with inner curb island -> trailer off-tracking triggers MRM!
    steers_turn = [0.0] * 5 + [0.36] * 18 + [0.0] * 10
    p0_turn = ArticulatedPose(0.0, 0.0, 0.0, 0.0, 0.0, 5.0)
    turn_poses = kin.rollout(p0_turn, [5.0] * len(steers_turn), steers_turn, dt=0.2)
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
    s0_turn = DynamicTruckState(0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0)
    results.append(
        _run_pipeline_step(
            "S04", "urban_intersection_curb_offtracking", s0_turn, turn_poses, steers_turn, [], [], 0.0, 0.85, geom, dyn,
            expected_actions=(SafetyAction.TRIGGER_MRM_DECEL_IN_LANE, SafetyAction.EXECUTE_OTMPC_CORRECTED),
            y_min_curb=None, y_max_curb=None, forbidden_polygons=[curb_island],
        )
    )

    # S05: Continuous Highway Curve 72 km/h Dry (mu=0.85) -> EXECUTE_NOMINAL
    s0_curve = DynamicTruckState(0.0, 0.0, 1.875, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 0.0)
    steers_c = [0.012] * 15
    dry_curve = [s.to_articulated_pose() for s in dyn.rollout(s0_curve, [0.0] * 15, steers_c, 0.2, 0.85)]
    results.append(
        _run_pipeline_step(
            "S05", "continuous_highway_curve_dry", s0_curve, dry_curve, steers_c, [], [], 0.0, 0.85, geom, dyn,
            expected_actions=(SafetyAction.EXECUTE_NOMINAL,),
            y_min_curb=None, y_max_curb=None,
        )
    )

    # S06: Low-Friction 72 km/h Curve (mu=0.30) -> OT-MPC speed reduction or MRM
    wet_curve = [s.to_articulated_pose() for s in dyn.rollout(s0_curve, [0.0] * 15, steers_c, 0.2, 0.30)]
    results.append(
        _run_pipeline_step(
            "S06", "low_friction_curve_mu_0_30", s0_curve, wet_curve, steers_c, [], [], 0.0, 0.30, geom, dyn,
            expected_actions=(SafetyAction.EXECUTE_OTMPC_CORRECTED, SafetyAction.TRIGGER_MRM_DECEL_IN_LANE),
            y_min_curb=None, y_max_curb=None,
        )
    )

    # S07: NN / IMM Disagreement (faulty NN predicts lane keeping in Lane 2 while car actually cuts into Lane 1!)
    faulty_nn = ReplayNeuralAdapter(
        lambda st, _h: _make_nn_prediction(st, dt, horizon, BehaviorMode.LANE_KEEPING, 0.0, 5.625, sigma_pos_base=0.2)
    )
    p7, s7, l7 = _warmup_sv("SV_DISAGREE", sv1_hist, dt, horizon, nn_adapter=faulty_nn)
    results.append(
        _run_pipeline_step(
            "S07", "nn_imm_disagreement_risk_union", s0_70, nom_70, [0.0] * horizon, [p7], [s7], 0.0, 0.85, geom, dyn,
            expected_actions=(SafetyAction.EXECUTE_OTMPC_CORRECTED, SafetyAction.TRIGGER_MRM_DECEL_IN_LANE, SafetyAction.TRIGGER_MRM_EMERGENCY_STOP),
            layer1_ms=l7,
        )
    )

    # S08: Expired / Stale Prediction Input (now = 5.0 >> valid_until = 0.64) -> Fail-closed MRM!
    results.append(
        _run_pipeline_step(
            "S08", "expired_prediction_fail_closed", s0_70, nom_70, [0.0] * horizon, [p3], [s3], 5.0, 0.85, geom, dyn,
            expected_actions=(SafetyAction.TRIGGER_MRM_DECEL_IN_LANE,),
            layer1_ms=l3,
        )
    )

    # S09: Runtime Deadline Timeout (elapsed_ms = 135.0 > 100.0 ms) -> Fail-closed MRM!
    results.append(
        _run_pipeline_step(
            "S09", "runtime_deadline_timeout_100ms", s0_70, nom_70, [0.0] * horizon, [p3], [s3], 0.0, 0.85, geom, dyn,
            expected_actions=(SafetyAction.TRIGGER_MRM_DECEL_IN_LANE,),
            forced_elapsed_ms=135.0,
            layer1_ms=l3,
        )
    )

    # Broad-phase AABB + SAT multi-agent scaling benchmark (post-optimization!)
    env_builder = SweptEnvelopeBuilder(geom=geom)
    occ_builder = MultiModalOccupancyBuilder()
    from isa_mpc.truck.swept_envelope import InteractionSafetyEvaluator
    evaluator = InteractionSafetyEvaluator(geom=geom, dyn_model=dyn)
    nom_env = env_builder.build(nom_70, include_margins=True)

    scaling = {}
    for n_agents in (1, 5, 10, 20):
        all_tubes: list[SafetyOccupancy] = []
        t0 = time.perf_counter()
        for a_idx in range(n_agents):
            st = AgentState(
                f"SV_{a_idx}", "car", 0.0, 0, CoordinateFrame.MAP_ENU,
                40.0 + 25.0 * a_idx, 5.625 if a_idx % 2 == 0 else 9.375,
                0.0, 18.0, 0.0, 0.0, 0.0, 0.0, 4.5, 1.9,
            )
            dx = float(st.x - s1.x)
            dy = float(st.y - s1.y)
            shifted_modes = []
            for m in p1.modes:
                tr = np.asarray(m.trajectory, dtype=np.float64).copy()
                tr[:, 0] += dx
                tr[:, 3] += dy
                shifted_modes.append(replace(m, trajectory=tr))
            p_a = AgentPrediction(
                st.agent_id, p1.prediction_timestamp, p1.valid_until_timestamp, p1.time_grid,
                p1.coordinate_frame, p1.prediction_source, p1.prediction_status,
                p1.confidence_semantics, tuple(shifted_modes),
            )
            all_tubes.extend(occ_builder.build(p_a, st, now=0.0))
        t_occ = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        _ = evaluator.evaluate(nom_env, all_tubes, now=0.0, mu_friction=0.85, y_min_curb=0.0, y_max_curb=11.25)
        t_eval = (time.perf_counter() - t1) * 1000.0
        scaling[f"N={n_agents}"] = {
            "n_tubes": len(all_tubes),
            "occ_build_ms": round(t_occ, 3),
            "safety_eval_ms": round(t_eval, 3),
            "total_layer2_ms": round(t_occ + t_eval, 3),
        }

    # End-to-end latency summary across the 9 scenarios (excluding forced timeout S09)
    totals = np.array([r.total_ms for r in results], dtype=np.float64)
    return {
        "all_nine_passed": all(r.passed for r in results),
        "passed_count": sum(int(r.passed) for r in results),
        "total_scenarios": len(results),
        "scenarios": [asdict(r) for r in results],
        "end_to_end_latency_ms": {
            "p50": round(float(np.percentile(totals, 50)), 3),
            "p95": round(float(np.percentile(totals, 95)), 3),
            "p99": round(float(np.percentile(totals, 99)), 3),
            "max": round(float(np.max(totals)), 3),
        },
        "broadphase_optimized_layer2_scaling_ms": scaling,
    }


def main() -> None:
    print(json.dumps(run_nine_scenario_regression(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
