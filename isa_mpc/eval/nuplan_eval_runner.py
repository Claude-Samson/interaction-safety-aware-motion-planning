"""Real nuPlan v1.1 full-stack (Layer 1 + Layer 2 + Layer 3) passenger-car evaluation runner.

Evaluates on genuine nuPlan v1.1 mini SQLite logs:
1. Layer 1 four-way prediction ablation on real surrounding-vehicle trajectories
   (1_nn_only vs 2_bayesian_imm_only vs 3_nn_plus_imm_fallback vs 4_nn_imm_reachable),
   measuring minADE, minFDE, NLL, Brier, ECE, GT Coverage, False-safe Rate, and
   Disagreement Rate overall and broken down by official nuPlan scenario type.
2. Layer 2 + Layer 3 end-to-end passenger-car safety & runtime latency evaluation
   (DynamicMINCOAdapter -> OTMPCAdapter -> GaeaRTSafetyManager) over real multi-agent
   nuPlan scenes with 100 ms real-time cycle budget tracking.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import time
from typing import Optional

import numpy as np

from isa_mpc.ego.geometry import EgoGeometryConfig, EgoPose
from isa_mpc.ego.vehicle_model import DynamicBicycleModel, DynamicEgoState
from isa_mpc.eval.nuplan_loader import (
    DEFAULT_NUPLAN_MINI_DIR,
    DEFAULT_TARGET_SCENARIO_TYPES,
    NuPlanScenarioClip,
    load_nuplan_mini_cohort,
)
from isa_mpc.integration.minco_adapter import DynamicMINCOAdapter
from isa_mpc.integration.otmpc_adapter import OTMPCAdapter
from isa_mpc.integration.safety_manager import (
    GaeaRTSafetyManager,
    RuntimeMonitorConfig,
)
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
    SafetyOccupancy,
)
from isa_mpc.occupancy.multimodal_occupancy import MultiModalOccupancyBuilder
from isa_mpc.prediction.disagreement import DisagreementMonitor
from isa_mpc.prediction.dual_path_engine import DualPathPredictionEngine
from isa_mpc.prediction.imm_filter import BayesianIMMFilter
from isa_mpc.prediction.neural_adapter import ReplayNeuralAdapter
from isa_mpc.prediction.reachable_fallback import KinematicReachableFallback
from isa_mpc.uncertainty.calibration import (
    compute_ece,
    evaluate_prediction_against_gt,
)


def _baseline_nn_predictor(
    state: AgentState,
    dt: float,
    horizon: int,
    rng: np.random.Generator,
    dropout_prob: float = 0.08,
) -> Optional[AgentPrediction]:
    """Deterministic benchmark NN baseline (constant-velocity + slight overconfidence & rare dropouts).

    Models typical real-world single-mode neural predictor failure modes on real
    traffic logs: sharp (slightly under-dispersed) covariance, mild lateral lag on
    sudden turns/lane changes, and occasional OOD/perception dropout.
    """
    if rng.random() < dropout_prob:
        return None  # triggers IMM fallback in dual-path modes

    tgrid = np.arange(horizon + 1, dtype=np.float64) * dt
    traj = np.zeros((horizon + 1, 6), dtype=np.float64)
    cov = np.zeros((horizon + 1, 6, 6), dtype=np.float64)
    # Single-mode constant-velocity rollout (ignores sudden braking/turning acceleration)
    for k, t in enumerate(tgrid):
        traj[k] = [
            state.x + state.vx * t,
            state.vx,
            0.0,
            state.y + state.vy * t,
            state.vy,
            0.0,
        ]
        # Slightly overconfident uncertainty (common in uncalibrated NN regressors)
        sx = 0.18 + 0.22 * t
        sy = 0.15 + 0.14 * t
        cov[k] = np.diag([sx * sx, 0.25, 0.25, sy * sy, 0.20, 0.20])

    mode = ModePrediction(
        mode_id=BehaviorMode.LANE_KEEPING,
        probability=1.0,
        trajectory=traj,
        covariance=cov,
        covariance_semantics=CovarianceSemantics.FULL_STATE_6D,
        validity=True,
        is_calibrated=False,
    )
    return AgentPrediction(
        agent_id=state.agent_id,
        prediction_timestamp=state.timestamp,
        valid_until_timestamp=state.timestamp + 2.0 * dt,
        time_grid=tgrid,
        coordinate_frame=state.coordinate_frame,
        prediction_source=PredictionSource.NEURAL,
        prediction_status=PredictionStatus.OK,
        confidence_semantics=ConfidenceSemantics.UNCALIBRATED_SCORE,
        modes=(mode,),
    )


def _score_prediction_against_gt(
    pred: AgentPrediction,
    gt_future_xy: np.ndarray,
) -> dict[str, float]:
    """Score one prediction against future GT positions (H, 2) using canonical v0.1 metrics."""
    res = evaluate_prediction_against_gt(pred, gt_future_xy, confidence_level=0.95)
    return {
        "min_ade": res.min_ade,
        "min_fde": res.min_fde,
        "map_ade": res.map_ade,
        "map_fde": res.map_fde,
        "nll": res.nll,
        "gt_coverage": res.gt_coverage,
        "false_safe": res.false_safe_rate,
        "brier": res.brier_score,
        "top_confidence": res.top_confidence,
        "top_correct": res.top_correct,
        "disagreed": 1.0 if pred.prediction_status == PredictionStatus.DISAGREEMENT_DETECTED else 0.0,
    }


def _make_agent_imm_config(first_state: AgentState, dt: float, horizon: int) -> IMMConfig:
    """Create local 3-lane IMMConfig centered on the agent's initial lateral coordinate."""
    y0 = float(first_state.y)
    return IMMConfig(
        dt=dt,
        horizon_steps=horizon,
        lane_centers=(y0 - 3.75, y0, y0 + 3.75),
        speed_limits=(None, None, None),
        rng_seed=42,
    )


def evaluate_nuplan_cohort(
    clips: list[NuPlanScenarioClip],
    seed: int = 42,
) -> dict[str, object]:
    """Run Layer 1 4-way ablations + Layer 2/3 full-stack evaluation across nuPlan clips."""
    ablation_names = (
        "1_nn_only",
        "2_bayesian_imm_only",
        "3_nn_plus_imm_fallback",
        "4_nn_imm_reachable",
    )
    metrics_acc: dict[str, dict[str, list[float]]] = {
        name: defaultdict(list) for name in ablation_names
    }
    by_type_false_safe: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    # Layer 2 & 3 components (L4 Passenger Car)
    geom = EgoGeometryConfig()
    dyn = DynamicBicycleModel(geom=geom)
    occ_builder = MultiModalOccupancyBuilder()
    minco = DynamicMINCOAdapter(geom=geom)
    otmpc = OTMPCAdapter(geom=geom, dyn_model=dyn)
    sm = GaeaRTSafetyManager(geom=geom, dyn_model=dyn, monitor_config=RuntimeMonitorConfig(deadline_ms=100.0))

    scene_reports: list[dict[str, object]] = []
    l1_latencies: list[float] = []
    l2_latencies: list[float] = []
    l3_latencies: list[float] = []
    tot_latencies: list[float] = []
    action_counts: dict[str, int] = defaultdict(int)
    total_agents_evaluated = 0

    for clip_idx, clip in enumerate(clips):
        dt = clip.dt_s
        k_eval = clip.eval_step_idx
        horizon = len(clip.ego_poses) - 1 - k_eval
        if horizon < 4:
            continue

        # --- Layer 1: 4-way ablation across every surrounding vehicle in this real nuPlan scene ---
        dual_path_preds_for_scene: list[AgentPrediction] = []
        eval_agent_states: list[AgentState] = []
        t_l1_scene = 0.0

        for agent_idx, (aid, st_seq) in enumerate(clip.surrounding_tracks.items()):
            total_agents_evaluated += 1
            hist = list(st_seq[: k_eval + 1])
            gt_future = np.array([[s.x, s.y] for s in st_seq[k_eval + 1 :]], dtype=np.float64)
            imm_cfg = _make_agent_imm_config(hist[0], dt, horizon)
            reach_cfg = ReachableConfig(dt=dt, horizon_steps=horizon)
            dis_cfg = DisagreementConfig(
                js_divergence_threshold=0.45,
                traj_l2_threshold_m=2.2,
                mahalanobis_threshold=2.8,
            )

            # Prepare deterministic per-agent NN predictions across warmup steps
            nn_rng = np.random.default_rng(seed * 10007 + clip_idx * 131 + agent_idx)
            nn_cache: dict[int, Optional[AgentPrediction]] = {
                s.frame_id: _baseline_nn_predictor(s, dt, horizon, nn_rng, dropout_prob=0.08)
                for s in hist
            }
            nn_adapter = ReplayNeuralAdapter(lambda st, _h, _c=nn_cache: _c.get(st.frame_id))

            # 1) NN Only
            p_nn = nn_cache[hist[-1].frame_id]
            if p_nn is None:
                p_nn = AgentPrediction(
                    aid, hist[-1].timestamp, hist[-1].timestamp + dt,
                    np.arange(horizon + 1, dtype=np.float64) * dt,
                    CoordinateFrame.MAP_ENU, PredictionSource.NEURAL,
                    PredictionStatus.INVALID, ConfidenceSemantics.UNCALIBRATED_SCORE,
                    (), failure_reason="nn_dropout",
                )
            m_nn = _score_prediction_against_gt(p_nn, gt_future)

            # 2) Bayesian IMM Only
            imm_only = BayesianIMMFilter(imm_cfg)
            p_imm = None
            for s in hist:
                p_imm = imm_only.update_and_predict(s)
            assert p_imm is not None
            m_imm = _score_prediction_against_gt(p_imm, gt_future)

            # 3) NN + IMM Fallback (without reachable inflation)
            eng_fb = DualPathPredictionEngine(
                BayesianIMMFilter(imm_cfg),
                nn_adapter,
                DisagreementMonitor(dis_cfg),
                None,
            )
            p_fb = None
            for s in hist:
                p_fb = eng_fb.step(s, hist, now=s.timestamp)
            assert p_fb is not None
            m_fb = _score_prediction_against_gt(p_fb, gt_future)

            # 4) NN + IMM + Conservative Reachable Fallback (also used as Layer 1 input to Layer 2-3)
            eng_full = DualPathPredictionEngine(
                BayesianIMMFilter(imm_cfg),
                nn_adapter,
                DisagreementMonitor(dis_cfg),
                KinematicReachableFallback(reach_cfg),
            )
            p_full = None
            t0_a = time.perf_counter()
            for s in hist:
                t0_a = time.perf_counter()
                p_full = eng_full.step(s, hist, now=s.timestamp)
            t_l1_scene += (time.perf_counter() - t0_a) * 1000.0
            assert p_full is not None
            m_full = _score_prediction_against_gt(p_full, gt_future)

            dual_path_preds_for_scene.append(p_full)
            eval_agent_states.append(hist[-1])

            for name, m_dict in zip(ablation_names, (m_nn, m_imm, m_fb, m_full)):
                for k_m, v_m in m_dict.items():
                    metrics_acc[name][k_m].append(v_m)
                by_type_false_safe[clip.scenario_type][name].append(m_dict["false_safe"])

        # --- Layer 2 + Layer 3: Full passenger-car pipeline on real nuPlan ego trajectory ---
        nom_poses = list(clip.ego_poses[k_eval:])
        p0 = nom_poses[0]
        # Infer approximate front-wheel steering angles from real yaw rate & speed
        nom_steers = [
            float(np.clip(math.atan2(geom.wheelbase_m * p.yaw_rate, max(p.v_mps, 1.5)), -geom.max_steer_angle_rad, geom.max_steer_angle_rad))
            for p in nom_poses[:-1]
        ]
        s0_ego = DynamicEgoState(
            timestamp=p0.timestamp,
            x=p0.x,
            y=p0.y,
            psi=p0.psi,
            vx=p0.v_mps,
            vy=0.0,
            r=p0.yaw_rate,
            delta=nom_steers[0] if nom_steers else 0.0,
            ax=p0.ax_mps2,
            ay=p0.ay_mps2,
        )
        now_t = float(p0.timestamp)

        t2_0 = time.perf_counter()
        occupancies: list[SafetyOccupancy] = []
        for pred, st in zip(dual_path_preds_for_scene, eval_agent_states):
            if pred.prediction_status != PredictionStatus.INVALID:
                occupancies.extend(occ_builder.build(pred, st, now=now_t))
        t_l2_scene = (time.perf_counter() - t2_0) * 1000.0

        t3_0 = time.perf_counter()
        bundle = minco.build_constraints(nom_poses, occupancies, now=now_t)
        ot_res = otmpc.optimize_or_refine(
            initial_state=s0_ego,
            nominal_poses=nom_poses,
            nominal_steers_rad=nom_steers,
            occupancies=occupancies,
            now=now_t,
            mu_friction=0.85,
        )
        elapsed_compute = t_l1_scene + t_l2_scene + (time.perf_counter() - t3_0) * 1000.0
        arb = sm.arbitrate(
            initial_state=s0_ego,
            otmpc_result=ot_res,
            predictions=dual_path_preds_for_scene,
            occupancies=occupancies,
            now=now_t,
            elapsed_ms=elapsed_compute,
            dt=dt,
            horizon_steps=len(nom_poses) - 1,
            mu_friction=0.85,
        )
        t_l3_scene = (time.perf_counter() - t3_0) * 1000.0
        t_tot_scene = t_l1_scene + t_l2_scene + t_l3_scene

        l1_latencies.append(t_l1_scene)
        l2_latencies.append(t_l2_scene)
        l3_latencies.append(t_l3_scene)
        tot_latencies.append(t_tot_scene)
        action_counts[arb.action.value] += 1

        scene_reports.append(
            {
                "clip_id": clip.clip_id,
                "db_name": clip.db_name,
                "scenario_type": clip.scenario_type,
                "ego_speed_mps": round(p0.v_mps, 2),
                "n_agents": len(eval_agent_states),
                "n_occ_tubes": len(occupancies),
                "n_minco_halfplanes": len(bundle.halfplane_constraints),
                "action": arb.action.value,
                "mrm_triggered": arb.mrm_triggered,
                "min_clearance_m": ot_res.safety_report.min_clearance_m,
                "layer1_ms": round(t_l1_scene, 3),
                "layer2_ms": round(t_l2_scene, 3),
                "layer3_ms": round(t_l3_scene, 3),
                "total_ms": round(t_tot_scene, 3),
                "reasons": list(arb.reasons),
            }
        )

    # Aggregate Layer 1 four-way ablation metrics
    ablation_summary = {}
    for name in ablation_names:
        m = metrics_acc[name]
        ablation_summary[name] = {
            "n_agent_evals": len(m["min_ade"]),
            "minADE_m": round(float(np.mean(m["min_ade"])), 4) if m["min_ade"] else 0.0,
            "minFDE_m": round(float(np.mean(m["min_fde"])), 4) if m["min_fde"] else 0.0,
            "MAP_ADE_m": round(float(np.mean(m["map_ade"])), 4) if m["map_ade"] else 0.0,
            "MAP_FDE_m": round(float(np.mean(m["map_fde"])), 4) if m["map_fde"] else 0.0,
            "NLL": round(float(np.mean(m["nll"])), 4) if m["nll"] else 0.0,
            "GT_coverage_rate": round(float(np.mean(m["gt_coverage"])), 4) if m["gt_coverage"] else 0.0,
            "false_safe_rate": round(float(np.mean(m["false_safe"])), 4) if m["false_safe"] else 0.0,
            "disagreement_rate": round(float(np.mean(m["disagreed"])), 4) if m["disagreed"] else 0.0,
            "brier_score": round(float(np.mean(m["brier"])), 4) if m["brier"] else 0.0,
            "ECE": round(compute_ece(m["top_confidence"], m["top_correct"]), 4) if m["top_confidence"] else 0.0,
        }

    scenario_type_breakdown = {
        st_type: {
            ab: round(float(np.mean(vals)), 4)
            for ab, vals in ab_map.items()
        }
        for st_type, ab_map in sorted(by_type_false_safe.items())
    }

    def _stats(arr: list[float]) -> dict[str, float]:
        if not arr:
            return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
        a = np.asarray(arr, dtype=np.float64)
        return {
            "p50": round(float(np.percentile(a, 50)), 3),
            "p95": round(float(np.percentile(a, 95)), 3),
            "p99": round(float(np.percentile(a, 99)), 3),
            "max": round(float(np.max(a)), 3),
        }

    return {
        "dataset": "nuplan-v1.1_mini",
        "vehicle_profile": "L4_passenger_car_4.8m_1850kg",
        "n_clips_evaluated": len(scene_reports),
        "n_surrounding_agent_trajectories": total_agents_evaluated,
        "layer1_four_way_ablation": ablation_summary,
        "false_safe_rate_by_scenario_type": scenario_type_breakdown,
        "layer2_3_planning_summary": {
            "action_counts": dict(action_counts),
            "within_100ms_rate": round(
                float(np.mean([t <= 100.0 for t in tot_latencies])) if tot_latencies else 0.0, 4
            ),
            "mean_agents_per_scene": round(
                float(np.mean([r["n_agents"] for r in scene_reports])) if scene_reports else 0.0, 2
            ),
            "mean_occ_tubes_per_scene": round(
                float(np.mean([r["n_occ_tubes"] for r in scene_reports])) if scene_reports else 0.0, 2
            ),
            "latency_ms": {
                "layer1": _stats(l1_latencies),
                "layer2": _stats(l2_latencies),
                "layer3": _stats(l3_latencies),
                "total": _stats(tot_latencies),
            },
        },
        "scenes": scene_reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full-stack evaluation on real nuPlan v1.1 SQLite logs.")
    parser.add_argument("--nuplan-dir", type=str, default=DEFAULT_NUPLAN_MINI_DIR)
    parser.add_argument("--clips-per-type", type=int, default=4)
    parser.add_argument("--max-dbs", type=int, default=16)
    args = parser.parse_args()

    clips = load_nuplan_mini_cohort(
        nuplan_dir=args.nuplan_dir,
        target_scenario_types=DEFAULT_TARGET_SCENARIO_TYPES,
        target_clips_per_type=args.clips_per_type,
        max_dbs_to_scan=args.max_dbs,
    )
    report = evaluate_nuplan_cohort(clips)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
