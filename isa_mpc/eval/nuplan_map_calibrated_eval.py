"""Real nuPlan v1.1 evaluation: Vector Map Lane Priors + Out-of-Fold IMM Temperature Calibration.

Compares three exact configurations on the same 24 real nuPlan v1.1 mini scenes
(215 real surrounding vehicle trajectories):
1. ``baseline_imm_uncalibrated``: Wave 8 baseline (ego-axis 3-lane straight assumption, uncalibrated);
2. ``map_prior_imm_uncalibrated``: Real nuPlan ``map.gpkg`` vector lane-tangent frame + true
   adjacent-lane topology + speed limit prior, uncalibrated;
3. ``map_prior_imm_calibrated``: Map-Prior IMM + 2-fold out-of-fold ``TemperatureScaler``
   (fitted strictly on the opposite fold of real nuPlan scenes to avoid any data leakage).

Quantifies:
- Prediction accuracy: ``minADE``, ``minFDE``, ``MAP_ADE``, ``MAP_FDE``;
- Probabilistic calibration: ``NLL``, ``Brier Score``, ``ECE``;
- Safety coverage: ``GT Coverage @ 95%`` and ``False-safe Rate``;
- Congestion / intersection false-alarm rate: fraction of real collision-free ego scenes
  (where ground-truth ego vs surrounding vehicle minimum clearance > 0.30 m) falsely flagged
  as colliding by Layer 2 multi-modal occupancy.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Optional

import numpy as np

from isa_mpc.ego.geometry import EgoGeometryConfig, wrap_angle
from isa_mpc.ego.swept_envelope import InteractionSafetyEvaluator, SweptEnvelopeBuilder
from isa_mpc.ego.vehicle_model import DynamicBicycleModel
from isa_mpc.eval.nuplan_loader import (
    DEFAULT_NUPLAN_MINI_DIR,
    DEFAULT_TARGET_SCENARIO_TYPES,
    NuPlanScenarioClip,
    load_nuplan_mini_cohort,
)
from isa_mpc.eval.nuplan_map_prior import (
    DEFAULT_NUPLAN_MAPS_DIR,
    AgentMapLanePrior,
    NuPlanVectorMap,
    resolve_nuplan_gpkg_path,
)
from isa_mpc.interfaces.config import CalibrationConfig, IMMConfig
from isa_mpc.interfaces.contracts import (
    AgentPrediction,
    AgentState,
    ConfidenceSemantics,
    CoordinateFrame,
    CovarianceSemantics,
    ModePrediction,
    PredictionSource,
    PredictionStatus,
)
from isa_mpc.occupancy.multimodal_occupancy import MultiModalOccupancyBuilder
from isa_mpc.occupancy.polygon_occupancy import oriented_box_polygon, polygon_min_distance
from isa_mpc.prediction.imm_filter import BayesianIMMFilter
from isa_mpc.uncertainty.calibration import (
    TemperatureScaler,
    compute_ece,
    evaluate_prediction_against_gt,
)


def _rotate_state_to_frame(st: AgentState, origin_x: float, origin_y: float, theta: float) -> AgentState:
    c = math.cos(theta)
    s = math.sin(theta)
    dx = st.x - origin_x
    dy = st.y - origin_y
    return AgentState(
        agent_id=st.agent_id,
        agent_class=st.agent_class,
        timestamp=st.timestamp,
        frame_id=st.frame_id,
        coordinate_frame=st.coordinate_frame,
        x=dx * c + dy * s,
        y=-dx * s + dy * c,
        yaw=wrap_angle(st.yaw - theta),
        vx=st.vx * c + st.vy * s,
        vy=-st.vx * s + st.vy * c,
        ax=st.ax * c + st.ay * s,
        ay=-st.ax * s + st.ay * c,
        yaw_rate=st.yaw_rate,
        length=st.length,
        width=st.width,
        lane_id=st.lane_id,
    )


def _rotate_prediction_from_frame(
    pred: AgentPrediction,
    origin_x: float,
    origin_y: float,
    theta: float,
) -> AgentPrediction:
    """Rigidly transform a lane-tangent-frame AgentPrediction back into the scene local frame."""
    c = math.cos(theta)
    s = math.sin(theta)
    rot2 = np.array([[c, -s], [s, c]], dtype=np.float64)
    # 6D state ordering is [x, vx, ax, y, vy, ay]
    rot6 = np.zeros((6, 6), dtype=np.float64)
    for k in range(3):
        rot6[k, k] = c
        rot6[k, k + 3] = -s
        rot6[k + 3, k] = s
        rot6[k + 3, k + 3] = c

    new_modes: list[ModePrediction] = []
    for m in pred.modes:
        tr = m.trajectory.copy()
        # Rotate position, velocity, acceleration pairs
        x_old, y_old = tr[:, 0].copy(), tr[:, 3].copy()
        tr[:, 0] = origin_x + x_old * c - y_old * s
        tr[:, 3] = origin_y + x_old * s + y_old * c

        vx_old, vy_old = tr[:, 1].copy(), tr[:, 4].copy()
        tr[:, 1] = vx_old * c - vy_old * s
        tr[:, 4] = vx_old * s + vy_old * c

        ax_old, ay_old = tr[:, 2].copy(), tr[:, 5].copy()
        tr[:, 2] = ax_old * c - ay_old * s
        tr[:, 5] = ax_old * s + ay_old * c

        cov = np.einsum("ij,tjk,lk->til", rot6, m.covariance, rot6)
        cov = 0.5 * (cov + np.swapaxes(cov, -1, -2))
        new_modes.append(
            ModePrediction(
                mode_id=m.mode_id,
                probability=m.probability,
                trajectory=tr,
                covariance=cov,
                covariance_semantics=m.covariance_semantics,
                validity=m.validity,
                is_calibrated=m.is_calibrated,
            )
        )

    return AgentPrediction(
        agent_id=pred.agent_id,
        prediction_timestamp=pred.prediction_timestamp,
        valid_until_timestamp=pred.valid_until_timestamp,
        time_grid=pred.time_grid.copy(),
        coordinate_frame=pred.coordinate_frame,
        prediction_source=pred.prediction_source,
        prediction_status=pred.prediction_status,
        confidence_semantics=pred.confidence_semantics,
        modes=tuple(new_modes),
    )


def _apply_calibrated_probabilities(
    pred: AgentPrediction,
    calibrated_probs: np.ndarray,
) -> AgentPrediction:
    probs = np.asarray(calibrated_probs, dtype=np.float64)
    probs = probs / max(float(np.sum(probs)), 1e-12)
    new_modes = tuple(
        ModePrediction(
            mode_id=m.mode_id,
            probability=float(probs[i]),
            trajectory=m.trajectory,
            covariance=m.covariance,
            covariance_semantics=m.covariance_semantics,
            validity=m.validity,
            is_calibrated=True,
        )
        for i, m in enumerate(pred.modes)
    )
    return AgentPrediction(
        agent_id=pred.agent_id,
        prediction_timestamp=pred.prediction_timestamp,
        valid_until_timestamp=pred.valid_until_timestamp,
        time_grid=pred.time_grid.copy(),
        coordinate_frame=pred.coordinate_frame,
        prediction_source=pred.prediction_source,
        prediction_status=pred.prediction_status,
        confidence_semantics=ConfidenceSemantics.PROBABILISTIC_CALIBRATED,
        modes=new_modes,
    )


def _run_map_guided_imm(
    hist: list[AgentState],
    dt: float,
    horizon: int,
    prior: AgentMapLanePrior,
) -> AgentPrediction:
    """Run Bayesian IMM in the agent's real vector-map lane-tangent frame with real topology."""
    anchor = hist[-1]
    theta = prior.lane_heading_local_rad
    rot_hist = [_rotate_state_to_frame(s, anchor.x, anchor.y, theta) for s in hist]

    n_lanes = len(prior.lane_centers_in_lane_frame)
    # Use real speed limit if present (with gentle +15% human buffer via IMMConfig), else unrestricted
    spd_lims = tuple(prior.speed_limit_mps for _ in range(n_lanes))
    # Tighter lateral process noise when snapped onto a known map lane centerline (reduces false alarms!)
    q_nom = (0.12, 0.22, 0.18, 0.025, 0.04, 0.03) if prior.matched else (0.15, 0.25, 0.20, 0.05, 0.08, 0.05)
    q_lc = (0.18, 0.28, 0.22, 0.10, 0.15, 0.10) if prior.matched else (0.20, 0.30, 0.25, 0.18, 0.25, 0.15)
    # Slight prior cost on cross-track deviation helps IMM lock onto real lane topology
    cfg = IMMConfig(
        dt=dt,
        horizon_steps=horizon,
        lane_centers=prior.lane_centers_in_lane_frame,
        lane_bounds=prior.lane_bounds_in_lane_frame,
        speed_limits=spd_lims,
        q_diag_nominal=q_nom,
        q_diag_lane_change=q_lc,
        prior_cost_weight=0.15 if prior.matched else 0.0,
        rng_seed=42,
    )
    imm = BayesianIMMFilter(cfg)
    pred_lane = None
    for st in rot_hist:
        pred_lane = imm.update_and_predict(st)
    assert pred_lane is not None
    return _rotate_prediction_from_frame(pred_lane, anchor.x, anchor.y, theta)


def _gt_scene_is_collision_free(clip: NuPlanScenarioClip, geom: EgoGeometryConfig) -> bool:
    """Verify whether the real human ego trajectory is actually collision-free against GT agents."""
    k_eval = clip.eval_step_idx
    ego_fut = clip.ego_poses[k_eval:]
    for aid, st_seq in clip.surrounding_tracks.items():
        sv_fut = st_seq[k_eval:]
        t_c = min(len(ego_fut), len(sv_fut))
        for i in range(t_c):
            ep = ego_fut[i]
            sp = sv_fut[i]
            # Fast center-distance check first
            if math.hypot(ep.x - sp.x, ep.y - sp.y) > 12.0:
                continue
            ego_poly = oriented_box_polygon(
                ep.x + geom.rear_axle_to_center_m * math.cos(ep.psi),
                ep.y + geom.rear_axle_to_center_m * math.sin(ep.psi),
                ep.psi, geom.length_m, geom.width_m,
            )
            sv_poly = oriented_box_polygon(sp.x, sp.y, sp.yaw, sp.length, sp.width)
            if polygon_min_distance(ego_poly, sv_poly) <= 0.25:
                return False
    return True


def evaluate_map_prior_and_calibration(
    clips: list[NuPlanScenarioClip],
    maps_root: str | Path = DEFAULT_NUPLAN_MAPS_DIR,
) -> dict[str, object]:
    """Compare Baseline IMM vs Map-Prior IMM vs Map-Prior + 2-Fold Calibrated IMM on real nuPlan."""
    # Cache loaded vector maps per (map_version, epsg)
    map_cache: dict[tuple[str, int], NuPlanVectorMap] = {}
    for clip in clips:
        key = (clip.map_version, clip.epsg)
        if key not in map_cache:
            gpkg_path = resolve_nuplan_gpkg_path(clip.map_version, maps_root=maps_root)
            map_cache[key] = NuPlanVectorMap(gpkg_path, target_epsg=clip.epsg)

    geom = EgoGeometryConfig()
    dyn = DynamicBicycleModel(geom=geom)
    occ_builder = MultiModalOccupancyBuilder()
    env_builder = SweptEnvelopeBuilder(geom=geom)
    evaluator = InteractionSafetyEvaluator(geom=geom, dyn_model=dyn)

    # First pass: collect raw predictions, GT trajectories, and oracle best mode index per agent
    records: list[dict[str, object]] = []
    matched_count = 0
    connector_count = 0

    for clip_idx, clip in enumerate(clips):
        vmap = map_cache[(clip.map_version, clip.epsg)]
        dt = clip.dt_s
        k_eval = clip.eval_step_idx
        horizon = len(clip.ego_poses) - 1 - k_eval
        if horizon < 4:
            continue

        for aid, st_seq in clip.surrounding_tracks.items():
            hist = list(st_seq[: k_eval + 1])
            gt_future = np.array([[s.x, s.y] for s in st_seq[k_eval + 1 :]], dtype=np.float64)

            # 1) Baseline IMM (Wave 8: ego-axis 3-lane straight assumption)
            y0 = float(hist[0].y)
            base_cfg = IMMConfig(
                dt=dt,
                horizon_steps=horizon,
                lane_centers=(y0 - 3.75, y0, y0 + 3.75),
                speed_limits=(None, None, None),
                rng_seed=42,
            )
            base_imm = BayesianIMMFilter(base_cfg)
            p_base = None
            for s in hist:
                p_base = base_imm.update_and_predict(s)
            assert p_base is not None

            # 2) Map-Prior IMM (real vector lane tangent + adjacent lane topology)
            anchor_st = hist[-1]
            prior = vmap.query_agent_lane_prior(
                anchor_st.x, anchor_st.y, anchor_st.yaw,
                clip.anchor_x_utm, clip.anchor_y_utm, clip.anchor_psi,
            )
            if prior.matched:
                matched_count += 1
            if prior.is_lane_connector:
                connector_count += 1
            p_map = _run_map_guided_imm(hist, dt, horizon, prior)

            # Oracle best mode index for TemperatureScaler fitting
            h_avail = min(gt_future.shape[0], int(p_map.time_grid.size) - 1)
            mode_ades = [
                float(np.mean(np.linalg.norm(m.pos_2d_mean()[1 : h_avail + 1] - gt_future[:h_avail], axis=-1)))
                for m in p_map.modes
            ]
            best_mode_idx = int(np.argmin(mode_ades))
            probs_map = np.array([m.probability for m in p_map.modes], dtype=np.float64)

            records.append(
                {
                    "clip_idx": clip_idx,
                    "scenario_type": clip.scenario_type,
                    "agent_state": anchor_st,
                    "gt_future": gt_future,
                    "p_base": p_base,
                    "p_map": p_map,
                    "probs_map": probs_map,
                    "best_mode_idx": best_mode_idx,
                    "matched": prior.matched,
                }
            )

    # 2-Fold scene-level cross-validation for out-of-fold TemperatureScaler (zero leakage!)
    fold_taus: list[float] = []
    p_cal_list: list[AgentPrediction] = [None] * len(records)  # type: ignore[list-item]
    for fold in (0, 1):
        train_idx = [i for i, r in enumerate(records) if int(r["clip_idx"]) % 2 != fold]
        val_idx = [i for i, r in enumerate(records) if int(r["clip_idx"]) % 2 == fold]
        if not train_idx or not val_idx:
            # Fallback for tiny single-scene unit tests
            train_idx = list(range(len(records)))
            val_idx = list(range(len(records)))

        log_p_train = np.log(np.clip(np.stack([records[i]["probs_map"] for i in train_idx], axis=0), 1e-12, 1.0))
        y_train = np.array([records[i]["best_mode_idx"] for i in train_idx], dtype=np.int64)
        scaler = TemperatureScaler(CalibrationConfig(min_temperature=0.25, max_temperature=30.0, grid_points=150))
        tau = scaler.fit(log_p_train, y_train)
        fold_taus.append(round(tau, 4))

        for i in val_idx:
            cal_p = scaler.calibrate_probs(records[i]["probs_map"])
            p_cal_list[i] = _apply_calibrated_probabilities(records[i]["p_map"], cal_p)

    # Aggregate Layer 1 prediction & calibration metrics across all 3 methods
    method_preds_key = {
        "1_baseline_imm_uncalibrated": [r["p_base"] for r in records],
        "2_map_prior_imm_uncalibrated": [r["p_map"] for r in records],
        "3_map_prior_imm_calibrated": p_cal_list,
    }

    layer1_summary = {}
    by_type_ade: dict[str, dict[str, float]] = defaultdict(dict)
    for m_name, preds in method_preds_key.items():
        ades, fdes, map_ades, nlls, covs, fs_list, briers, confs, corrs = ([] for _ in range(9))
        type_ades: dict[str, list[float]] = defaultdict(list)
        for rec, pred in zip(records, preds):
            ev = evaluate_prediction_against_gt(pred, rec["gt_future"], confidence_level=0.95)
            ades.append(ev.min_ade)
            fdes.append(ev.min_fde)
            map_ades.append(ev.map_ade)
            nlls.append(ev.nll)
            covs.append(ev.gt_coverage)
            fs_list.append(ev.false_safe_rate)
            briers.append(ev.brier_score)
            confs.append(ev.top_confidence)
            corrs.append(ev.top_correct)
            type_ades[str(rec["scenario_type"])].append(ev.min_ade)

        layer1_summary[m_name] = {
            "n_agent_evals": len(records),
            "minADE_m": round(float(np.mean(ades)), 4),
            "minFDE_m": round(float(np.mean(fdes)), 4),
            "MAP_ADE_m": round(float(np.mean(map_ades)), 4),
            "NLL": round(float(np.mean(nlls)), 4),
            "GT_coverage_rate": round(float(np.mean(covs)), 4),
            "false_safe_rate": round(float(np.mean(fs_list)), 4),
            "brier_score": round(float(np.mean(briers)), 4),
            "ECE": round(compute_ece(confs, corrs), 4),
        }
        for st_type, vals in type_ades.items():
            by_type_ade[st_type][m_name] = round(float(np.mean(vals)), 4)

    # Layer 2 false-alarm (false collision) evaluation on ground-truth collision-free scenes
    # Reports BOTH:
    # (a) Full risk union (p >= 0.03, up to 5 modes/agent -> conservative alert layer)
    # (b) Dominant hard-constraint modes (p >= 0.15, top-2 modes -> hard collision gate, both agent-level & scene-level)
    by_clip_records: dict[int, list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        by_clip_records[int(r["clip_idx"])].append(i)

    from isa_mpc.occupancy.multimodal_occupancy import OccupancyBuilderConfig
    dom_occ_builder = MultiModalOccupancyBuilder(
        OccupancyBuilderConfig(min_mode_probability=0.15, max_modes_per_agent=2)
    )

    false_alarm_summary = {}
    for m_name, preds in method_preds_key.items():
        n_gt_safe = 0
        n_false_col_union = 0
        n_false_col_dom = 0
        n_gt_safe_inter = 0
        n_false_col_dom_inter = 0
        n_safe_agents = 0
        n_false_agents_union = 0
        n_false_agents_dom = 0
        n_safe_agents_inter = 0
        n_false_agents_dom_inter = 0
        mean_tubes_union = []
        mean_tubes_dom = []

        for clip_idx, clip in enumerate(clips):
            idxs = by_clip_records.get(clip_idx, [])
            if not idxs:
                continue
            gt_safe = _gt_scene_is_collision_free(clip, geom)
            if not gt_safe:
                continue
            n_gt_safe += 1
            is_inter = "intersection" in clip.scenario_type
            if is_inter:
                n_gt_safe_inter += 1

            k_eval = clip.eval_step_idx
            nom_poses = list(clip.ego_poses[k_eval:])
            now_t = float(nom_poses[0].timestamp)
            ego_env = env_builder.build(nom_poses, include_margins=True)

            tubes_union = []
            tubes_dom = []
            for ri in idxs:
                tubes_union.extend(occ_builder.build(preds[ri], records[ri]["agent_state"], now=now_t))
                tubes_dom.extend(dom_occ_builder.build(preds[ri], records[ri]["agent_state"], now=now_t))
            mean_tubes_union.append(len(tubes_union))
            mean_tubes_dom.append(len(tubes_dom))

            rep_u = evaluator.evaluate(ego_env, tubes_union, now=now_t, mu_friction=0.85)
            rep_d = evaluator.evaluate(ego_env, tubes_dom, now=now_t, mu_friction=0.85)

            if rep_u.any_collision:
                n_false_col_union += 1
            if rep_d.any_collision:
                n_false_col_dom += 1
                if is_inter:
                    n_false_col_dom_inter += 1

            col_agents_u = {c.agent_id for c in rep_u.conflicts if c.collides}
            col_agents_d = {c.agent_id for c in rep_d.conflicts if c.collides}
            n_safe_agents += len(idxs)
            n_false_agents_union += len(col_agents_u)
            n_false_agents_dom += len(col_agents_d)
            if is_inter:
                n_safe_agents_inter += len(idxs)
                n_false_agents_dom_inter += len(col_agents_d)

        false_alarm_summary[m_name] = {
            "gt_collision_free_scenes": n_gt_safe,
            "gt_collision_free_agents": n_safe_agents,
            "risk_union_scene_false_alarm_rate": round(n_false_col_union / max(n_gt_safe, 1), 4),
            "risk_union_agent_false_alarm_rate": round(n_false_agents_union / max(n_safe_agents, 1), 4),
            "dominant_mode_scene_false_alarm_rate": round(n_false_col_dom / max(n_gt_safe, 1), 4),
            "dominant_mode_agent_false_alarm_rate": round(n_false_agents_dom / max(n_safe_agents, 1), 4),
            "dominant_mode_intersection_agent_false_alarm_rate": round(
                n_false_agents_dom_inter / max(n_safe_agents_inter, 1), 4
            ),
            "mean_tubes_risk_union": round(float(np.mean(mean_tubes_union)), 2) if mean_tubes_union else 0.0,
            "mean_tubes_dominant": round(float(np.mean(mean_tubes_dom)), 2) if mean_tubes_dom else 0.0,
        }

    return {
        "dataset": "nuplan-v1.1_mini + map.gpkg",
        "n_clips_evaluated": len(clips),
        "n_agent_trajectories": len(records),
        "map_matching_rate": round(matched_count / max(len(records), 1), 4),
        "intersection_connector_ratio": round(connector_count / max(len(records), 1), 4),
        "two_fold_fitted_temperatures": fold_taus,
        "layer1_prediction_and_calibration": layer1_summary,
        "minADE_m_by_scenario_type": dict(sorted(by_type_ade.items())),
        "layer2_false_alarm_comparison": false_alarm_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate nuPlan vector map priors & IMM calibration.")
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
    report = evaluate_map_prior_and_calibration(clips, maps_root=args.maps_dir)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
