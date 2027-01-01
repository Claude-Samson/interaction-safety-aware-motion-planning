"""Real nuPlan v1.1 evaluation of Counterfactual Interactive Prediction (Wave 11).

Strictly compares on the same 24 real nuPlan v1.1 mini scenes (215 trajectories):
1. ``1_baseline_imm_uncalibrated`` (Wave 8 ego-axis IMM);
2. ``2_map_prior_imm_calibrated`` (Wave 10 vector map prior + 2-fold calibrated IMM);
3. ``3_counterfactual_interactive_imm`` (Wave 11 map prior + calibration + ego-plan-conditioned
   counterfactual interaction with near-field/hard-constraint safety preservation).

Also runs a multi-candidate ego-plan counterfactual sensitivity study
(``ego_keep_speed`` vs ``ego_yield_brake`` vs ``ego_accelerate``).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from isa_mpc.ego.geometry import EgoGeometryConfig, EgoPose
from isa_mpc.ego.swept_envelope import InteractionSafetyEvaluator, SweptEnvelopeBuilder
from isa_mpc.ego.vehicle_model import DynamicBicycleModel, DynamicEgoState
from isa_mpc.eval.nuplan_loader import (
    DEFAULT_NUPLAN_MINI_DIR,
    DEFAULT_TARGET_SCENARIO_TYPES,
    NuPlanScenarioClip,
    load_nuplan_mini_cohort,
)
from isa_mpc.eval.nuplan_map_calibrated_eval import (
    _apply_calibrated_probabilities,
    _gt_scene_is_collision_free,
    _run_map_guided_imm,
)
from isa_mpc.eval.nuplan_map_prior import (
    DEFAULT_NUPLAN_MAPS_DIR,
    NuPlanVectorMap,
    resolve_nuplan_gpkg_path,
)
from isa_mpc.interfaces.config import CalibrationConfig, IMMConfig
from isa_mpc.interfaces.contracts import AgentPrediction
from isa_mpc.occupancy.multimodal_occupancy import (
    MultiModalOccupancyBuilder,
    OccupancyBuilderConfig,
)
from isa_mpc.prediction.counterfactual_interaction import (
    CounterfactualInteractionConfig,
    CounterfactualInteractionPredictor,
)
from isa_mpc.prediction.imm_filter import BayesianIMMFilter
from isa_mpc.uncertainty.calibration import (
    TemperatureScaler,
    compute_ece,
    evaluate_prediction_against_gt,
)


def evaluate_nuplan_counterfactual(
    clips: list[NuPlanScenarioClip],
    maps_root: str | Path = DEFAULT_NUPLAN_MAPS_DIR,
) -> dict[str, object]:
    """Run three-way comparison + counterfactual sensitivity benchmark on real nuPlan scenes."""
    map_cache: dict[tuple[str, int], NuPlanVectorMap] = {}
    for clip in clips:
        key = (clip.map_version, clip.epsg)
        if key not in map_cache:
            gpkg_path = resolve_nuplan_gpkg_path(clip.map_version, maps_root=maps_root)
            map_cache[key] = NuPlanVectorMap(gpkg_path, target_epsg=clip.epsg)

    geom = EgoGeometryConfig()
    dyn = DynamicBicycleModel(geom=geom)
    cf_predictor = CounterfactualInteractionPredictor(CounterfactualInteractionConfig(), ego_geom=geom)
    env_builder = SweptEnvelopeBuilder(geom=geom)
    evaluator = InteractionSafetyEvaluator(geom=geom, dyn_model=dyn)
    occ_union = MultiModalOccupancyBuilder()
    occ_dominant = MultiModalOccupancyBuilder(
        OccupancyBuilderConfig(min_mode_probability=0.15, max_modes_per_agent=2)
    )

    records: list[dict[str, object]] = []
    for clip_idx, clip in enumerate(clips):
        vmap = map_cache[(clip.map_version, clip.epsg)]
        dt = clip.dt_s
        k_eval = clip.eval_step_idx
        horizon = len(clip.ego_poses) - 1 - k_eval
        if horizon < 4:
            continue
        ego_plan = list(clip.ego_poses[k_eval:])

        for aid, st_seq in clip.surrounding_tracks.items():
            hist = list(st_seq[: k_eval + 1])
            gt_future = np.array([[s.x, s.y] for s in st_seq[k_eval + 1 :]], dtype=np.float64)

            # 1) Baseline IMM
            y0 = float(hist[0].y)
            base_imm = BayesianIMMFilter(
                IMMConfig(dt=dt, horizon_steps=horizon, lane_centers=(y0 - 3.75, y0, y0 + 3.75),
                          speed_limits=(None, None, None), rng_seed=42)
            )
            p_base = None
            for s in hist:
                p_base = base_imm.update_and_predict(s)
            assert p_base is not None

            # 2) Map-prior IMM
            anchor_st = hist[-1]
            prior = vmap.query_agent_lane_prior(
                anchor_st.x, anchor_st.y, anchor_st.yaw,
                clip.anchor_x_utm, clip.anchor_y_utm, clip.anchor_psi,
            )
            p_map = _run_map_guided_imm(hist, dt, horizon, prior)

            h_avail = min(gt_future.shape[0], int(p_map.time_grid.size) - 1)
            mode_ades = [
                float(np.mean(np.linalg.norm(m.pos_2d_mean()[1 : h_avail + 1] - gt_future[:h_avail], axis=-1)))
                for m in p_map.modes
            ]
            records.append(
                {
                    "clip_idx": clip_idx,
                    "scenario_type": clip.scenario_type,
                    "agent_state": anchor_st,
                    "ego_plan": ego_plan,
                    "gt_future": gt_future,
                    "p_base": p_base,
                    "p_map": p_map,
                    "probs_map": np.array([m.probability for m in p_map.modes], dtype=np.float64),
                    "best_mode_idx": int(np.argmin(mode_ades)),
                }
            )

    # 2-fold out-of-fold temperature calibration on map-prior IMM
    p_cal_list: list[AgentPrediction] = [None] * len(records)  # type: ignore[list-item]
    for fold in (0, 1):
        tr_idx = [i for i, r in enumerate(records) if int(r["clip_idx"]) % 2 != fold]
        va_idx = [i for i, r in enumerate(records) if int(r["clip_idx"]) % 2 == fold]
        if not tr_idx or not va_idx:
            tr_idx = va_idx = list(range(len(records)))
        log_p_tr = np.log(np.clip(np.stack([records[i]["probs_map"] for i in tr_idx], axis=0), 1e-12, 1.0))
        y_tr = np.array([records[i]["best_mode_idx"] for i in tr_idx], dtype=np.int64)
        scaler = TemperatureScaler(CalibrationConfig(min_temperature=0.25, max_temperature=30.0, grid_points=150))
        scaler.fit(log_p_tr, y_tr)
        for i in va_idx:
            p_cal_list[i] = _apply_calibrated_probabilities(records[i]["p_map"], scaler.calibrate_probs(records[i]["probs_map"]))

    # 3) Counterfactual Interactive IMM conditioned on ego_plan
    p_cf_list: list[AgentPrediction] = []
    relation_counts: dict[str, int] = defaultdict(int)
    for rec, p_cal in zip(records, p_cal_list):
        p_cf, det = cf_predictor.predict_conditional(p_cal, rec["agent_state"], rec["ego_plan"])
        p_cf_list.append(p_cf)
        relation_counts[det.relation] += 1

    methods = {
        "1_baseline_imm_uncalibrated": [r["p_base"] for r in records],
        "2_map_prior_imm_calibrated": p_cal_list,
        "3_counterfactual_interactive_imm": p_cf_list,
    }

    # Layer 1 metrics
    l1_summary = {}
    for m_name, preds in methods.items():
        ades, fdes, map_ades, nlls, covs, fs, briers, confs, corrs = ([] for _ in range(9))
        for rec, pred in zip(records, preds):
            ev = evaluate_prediction_against_gt(pred, rec["gt_future"], confidence_level=0.95)
            ades.append(ev.min_ade)
            fdes.append(ev.min_fde)
            map_ades.append(ev.map_ade)
            nlls.append(ev.nll)
            covs.append(ev.gt_coverage)
            fs.append(ev.false_safe_rate)
            briers.append(ev.brier_score)
            confs.append(ev.top_confidence)
            corrs.append(ev.top_correct)
        l1_summary[m_name] = {
            "n_agent_evals": len(records),
            "minADE_m": round(float(np.mean(ades)), 4),
            "minFDE_m": round(float(np.mean(fdes)), 4),
            "MAP_ADE_m": round(float(np.mean(map_ades)), 4),
            "NLL": round(float(np.mean(nlls)), 4),
            "GT_coverage_rate": round(float(np.mean(covs)), 4),
            "false_safe_rate": round(float(np.mean(fs)), 4),
            "brier_score": round(float(np.mean(briers)), 4),
            "ECE": round(compute_ece(confs, corrs), 4),
        }

    # Layer 2 false-alarm evaluation (full 3.6 s horizon & near-field 1.8 s hard-constraint horizon)
    by_clip: dict[int, list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        by_clip[int(r["clip_idx"])].append(i)

    l2_false_alarm = {}
    for m_name, preds in methods.items():
        n_safe_scenes = 0
        n_safe_agents = 0
        n_safe_inter_agents = 0
        fa_dom_agents = 0
        fa_dom_inter_agents = 0
        fa_near_dom_agents = 0
        fa_near_dom_inter_agents = 0
        fa_union_agents = 0

        for clip_idx, clip in enumerate(clips):
            idxs = by_clip.get(clip_idx, [])
            if not idxs or not _gt_scene_is_collision_free(clip, geom):
                continue
            n_safe_scenes += 1
            is_inter = "intersection" in clip.scenario_type
            k_eval = clip.eval_step_idx
            nom_poses = list(clip.ego_poses[k_eval:])
            now_t = float(nom_poses[0].timestamp)
            ego_env_full = env_builder.build(nom_poses, include_margins=True)
            # Near-field hard safety horizon: first 6 steps (1.8 s @ dt=0.30 s)
            n_near = min(len(nom_poses), 7)
            ego_env_near = env_builder.build(nom_poses[:n_near], include_margins=True)

            tubes_u = []
            tubes_d = []
            for ri in idxs:
                tubes_u.extend(occ_union.build(preds[ri], records[ri]["agent_state"], now=now_t))
                tubes_d.extend(occ_dominant.build(preds[ri], records[ri]["agent_state"], now=now_t))

            rep_u = evaluator.evaluate(ego_env_full, tubes_u, now=now_t, mu_friction=0.85)
            rep_d = evaluator.evaluate(ego_env_full, tubes_d, now=now_t, mu_friction=0.85)
            rep_near = evaluator.evaluate(ego_env_near, tubes_d, now=now_t, mu_friction=0.85)

            col_u = {c.agent_id for c in rep_u.conflicts if c.collides}
            col_d = {c.agent_id for c in rep_d.conflicts if c.collides}
            col_near = {c.agent_id for c in rep_near.conflicts if c.collides}

            n_safe_agents += len(idxs)
            fa_union_agents += len(col_u)
            fa_dom_agents += len(col_d)
            fa_near_dom_agents += len(col_near)
            if is_inter:
                n_safe_inter_agents += len(idxs)
                fa_dom_inter_agents += len(col_d)
                fa_near_dom_inter_agents += len(col_near)

        l2_false_alarm[m_name] = {
            "gt_collision_free_scenes": n_safe_scenes,
            "gt_collision_free_agents": n_safe_agents,
            "risk_union_agent_false_alarm_rate": round(fa_union_agents / max(n_safe_agents, 1), 4),
            "dominant_full_horizon_agent_false_alarm_rate": round(fa_dom_agents / max(n_safe_agents, 1), 4),
            "dominant_near_1_8s_agent_false_alarm_rate": round(fa_near_dom_agents / max(n_safe_agents, 1), 4),
            "dominant_near_1_8s_intersection_agent_false_alarm_rate": round(
                fa_near_dom_inter_agents / max(n_safe_inter_agents, 1), 4
            ),
            "dominant_full_horizon_intersection_agent_false_alarm_rate": round(
                fa_dom_inter_agents / max(n_safe_inter_agents, 1), 4
            ),
        }

    # Counterfactual multi-candidate ego-plan sensitivity probe on a following vehicle
    s0 = DynamicEgoState(0.0, 0.0, 0.0, 0.0, 15.0, 0.0, 0.0, 0.0)
    ego_keep = [s.to_ego_pose() for s in dyn.rollout(s0, [0.0] * 12, [0.0] * 12, 0.30, 0.85)]
    ego_brake = [s.to_ego_pose() for s in dyn.rollout(s0, [-3.0] * 12, [0.0] * 12, 0.30, 0.85)]
    ego_accel = [s.to_ego_pose() for s in dyn.rollout(s0, [2.0] * 12, [0.0] * 12, 0.30, 0.85)]

    sensitivity = {}
    if records:
        # Pick first follower-like or interacting agent
        sample_rec = records[0]
        sample_p = p_cal_list[0]
        for label, plan in (("ego_keep_speed", ego_keep), ("ego_yield_brake", ego_brake), ("ego_accelerate", ego_accel)):
            p_out, det = cf_predictor.predict_conditional(sample_p, sample_rec["agent_state"], plan)
            sensitivity[label] = {
                "relation": det.relation,
                "applied_yielding": det.applied_yielding,
                "yielding_prob_delta": det.yielding_prob_delta,
            }

    return {
        "dataset": "nuplan-v1.1_mini + map.gpkg",
        "n_clips_evaluated": len(clips),
        "n_agent_trajectories": len(records),
        "interaction_relation_counts": dict(sorted(relation_counts.items())),
        "layer1_comparison": l1_summary,
        "layer2_false_alarm_comparison": l2_false_alarm,
        "counterfactual_ego_query_probe": sensitivity,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Counterfactual Interactive Prediction on real nuPlan.")
    parser.add_argument("--nuplan-dir", type=str, default=DEFAULT_NUPLAN_MINI_DIR)
    parser.add_argument("--maps-dir", type=str, default=DEFAULT_NUPLAN_MAPS_DIR)
    parser.add_argument("--clips-per-type", type=int, default=4)
    parser.add_argument("--max-dbs", type=int, default=16)
    args = parser.parse_args()

    clips = load_nuplan_mini_cohort(
        nuplan_dir=args.nuplan_dir,
        target_scenario_types=DEFAULT_TARGET_SCENARIO_TYPES,
        target_clips_per_type=args.clips_per_type,
        max_dbs_to_scan=args.max_dbs,
    )
    report = evaluate_nuplan_counterfactual(clips, maps_root=args.maps_dir)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
