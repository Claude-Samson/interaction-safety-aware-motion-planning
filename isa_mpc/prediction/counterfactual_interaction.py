"""Counterfactual Interactive Prediction: P(X_other | X_history, X_ego_plan).

Upgrades open-loop multi-modal IMM prediction to ego-plan-conditioned interactive
prediction without ever touching ground-truth future trajectories:
1. Evaluates spatio-temporal right-of-way between a candidate ego plan
   ``ego_poses`` and each surrounding agent's open-loop multi-modal prediction;
2. Safety-first guard (ZERO false-safe degradation): when a surrounding vehicle
   is ahead of ego (e.g., lead emergency brake or forward cut-in), NEVER assumes
   it will yield to ego — keeps full conservative open-loop threat prediction;
3. When a surrounding vehicle is clearly behind ego in a following relationship
   or arrives meaningfully later at an intersection conflict zone with sufficient
   braking distance, computes Bayesian counterfactual mode reweighting plus a
   physically feasible IDM yielding response;
4. Supports multi-hypothesis counterfactual queries (ego keep-speed vs yield-brake
   vs accelerate) for downstream interactive decision-making.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from isa_mpc.ego.geometry import EgoGeometryConfig, EgoPose, wrap_angle
from isa_mpc.interfaces.contracts import (
    AgentPrediction,
    AgentState,
    BehaviorMode,
    ModePrediction,
    PredictionStatus,
)


@dataclass(frozen=True)
class CounterfactualInteractionConfig:
    """Parameters governing ego-conditioned interaction & yielding response."""

    conflict_distance_m: float = 4.2            # center distance indicating path overlap
    behind_longitudinal_threshold_m: float = -1.5  # SV center behind ego rear axle -> follower
    intersection_arrival_margin_s: float = 0.30 # ego arrives >= 0.30 s earlier -> ego has ROW
    min_yield_trigger_dist_m: float = 4.5       # never assume yielding if already < 4.5 m close
    max_comfortable_yield_decel_mps2: float = 2.8  # physically mild human yielding decel
    desired_following_headway_s: float = 1.2    # target IDM headway when following/yielding
    desired_standstill_gap_m: float = 2.5       # minimum bumper-to-bumper gap
    reweight_beta: float = 2.2                  # Bayesian counterfactual conflict penalty strength
    near_horizon_preserve_s: float = 1.2        # preserve full open-loop covariance in near field
    yielding_cov_damping_far: float = 0.55      # damp far-field (>1.2 s) open-loop spread when yielding
    lane_corridor_cov_cap_m2: float = 0.55      # cap far-field lateral variance on controlled yielding
    ego_yield_cutin_boost: float = 1.45         # boost lane-change probability when ego slows to yield


@dataclass(frozen=True)
class CounterfactualInteractionDetail:
    agent_id: str
    relation: str                # "independent" | "lead_or_cutin_ego_yields" | "follower_yields" | "intersection_sv_yields" | "ego_yields_inviting_cutin"
    applied_yielding: bool
    ego_conflict_time_s: float
    sv_conflict_time_s: float
    min_open_loop_dist_m: float
    yielding_prob_delta: float


class CounterfactualInteractionPredictor:
    """Conditions Layer 1 multi-modal predictions on a candidate ego trajectory ``ego_poses``."""

    def __init__(
        self,
        config: CounterfactualInteractionConfig = CounterfactualInteractionConfig(),
        ego_geom: EgoGeometryConfig = EgoGeometryConfig(),
    ) -> None:
        self.config = config
        self.ego_geom = ego_geom

    def _ego_mean_accel(self, ego_poses: Sequence[EgoPose]) -> float:
        if len(ego_poses) < 2:
            return 0.0
        dt = max(float(ego_poses[-1].timestamp - ego_poses[0].timestamp), 1e-3)
        return float((ego_poses[-1].v_mps - ego_poses[0].v_mps) / dt)

    def _analyze_spatio_temporal_relation(
        self,
        ego_poses: Sequence[EgoPose],
        sv_state: AgentState,
        mode_traj: np.ndarray,
    ) -> tuple[str, float, float, float, int]:
        """Classify interaction geometry using ONLY ego_poses and open-loop prediction."""
        p0 = ego_poses[0]
        c0 = math.cos(p0.psi)
        s0 = math.sin(p0.psi)
        dx0 = sv_state.x - p0.x
        dy0 = sv_state.y - p0.y
        # Relative position in ego's initial body frame (+x ahead, +y left)
        rel_x0 = dx0 * c0 + dy0 * s0
        rel_y0 = -dx0 * s0 + dy0 * c0
        dist_now = math.hypot(dx0, dy0)
        rel_yaw = abs(wrap_angle(sv_state.yaw - p0.psi))

        t_common = min(len(ego_poses), mode_traj.shape[0])
        ego_xy = np.array([[p.x, p.y] for p in ego_poses[:t_common]], dtype=np.float64)
        sv_xy = mode_traj[:t_common, [0, 3]]
        same_time_dists = np.linalg.norm(ego_xy - sv_xy, axis=-1)
        min_idx = int(np.argmin(same_time_dists))
        min_dist = float(same_time_dists[min_idx])

        # Also check pairwise path crossing (different arrival times at same spatial point)
        diff_mat = ego_xy[:, None, :] - sv_xy[None, :, :]
        pair_dists = np.linalg.norm(diff_mat, axis=-1)
        flat_best = int(np.argmin(pair_dists))
        i_ego, i_sv = divmod(flat_best, t_common)
        path_min_dist = float(pair_dists[i_ego, i_sv])

        dt = (
            float(ego_poses[1].timestamp - ego_poses[0].timestamp)
            if len(ego_poses) >= 2
            else 0.30
        )
        t_ego_arr = i_ego * dt
        t_sv_arr = i_sv * dt

        # Check if SV is a steady parallel vehicle in an adjacent lane (no lateral cut-in intent)
        rel_vx0 = sv_state.vx * c0 + sv_state.vy * s0
        rel_vy0 = -sv_state.vx * s0 + sv_state.vy * c0
        sv_rel_y_all = -(sv_xy[:, 0] - ego_xy[:, 0]) * s0 + (sv_xy[:, 1] - ego_xy[:, 1]) * c0
        min_abs_rel_y = float(np.min(np.abs(sv_rel_y_all)))
        if (
            rel_yaw < math.radians(20.0)
            and abs(rel_y0) >= 2.4
            and min_abs_rel_y >= 2.2
            and abs(rel_vy0) < 0.45
        ):
            ego_acc = self._ego_mean_accel(ego_poses)
            if ego_acc < -1.0 and 0.0 <= rel_x0 <= 25.0:
                return ("ego_yields_inviting_cutin", t_ego_arr, t_sv_arr, min_dist, min_idx)
            return ("parallel_adjacent_lane", t_ego_arr, t_sv_arr, min_dist, min_idx)

        # If paths never come near each other, vehicles are non-interacting
        if min(min_dist, path_min_dist) > self.config.conflict_distance_m + 1.2:
            ego_acc = self._ego_mean_accel(ego_poses)
            if (
                ego_acc < -1.0
                and 0.0 <= rel_x0 <= 25.0
                and 2.0 <= abs(rel_y0) <= 5.5
                and rel_yaw < math.radians(25.0)
            ):
                return ("ego_yields_inviting_cutin", t_ego_arr, t_sv_arr, min_dist, min_idx)
            return ("independent", t_ego_arr, t_sv_arr, min_dist, min_idx)

        # SAFETY GUARD 1: If already dangerously close now, NEVER assume SV yields
        if dist_now < self.config.min_yield_trigger_dist_m:
            return ("lead_or_cutin_ego_yields", t_ego_arr, t_sv_arr, min_dist, min_idx)

        # Case 1: Same-direction traffic (|rel_yaw| < 35 deg)
        if rel_yaw < math.radians(35.0):
            # SAFETY GUARD 2: Surrounding car is AHEAD of ego -> ego MUST yield/brake, never SV!
            if rel_x0 >= self.config.behind_longitudinal_threshold_m:
                ego_acc = self._ego_mean_accel(ego_poses)
                if ego_acc < -1.0 and abs(rel_y0) >= 1.8:
                    return ("ego_yields_inviting_cutin", t_ego_arr, t_sv_arr, min_dist, min_idx)
                return ("lead_or_cutin_ego_yields", t_ego_arr, t_sv_arr, min_dist, min_idx)
            # SV is clearly BEHIND ego -> follower adapts longitudinal speed to ego (IDM following)
            return ("follower_yields", t_ego_arr, t_sv_arr, min_dist, min_idx)

        # Case 2: Crossing / merging / intersection traffic (|rel_yaw| >= 35 deg)
        # Only infer SV yields if ego reaches the conflict zone strictly earlier AND SV can stop safely
        sv_speed = math.hypot(sv_state.vx, sv_state.vy)
        d_sv_to_conflict = float(np.linalg.norm(sv_xy[i_sv] - sv_xy[0]))
        d_stop_comfortable = (sv_speed * sv_speed) / (2.0 * max(self.config.max_comfortable_yield_decel_mps2, 0.5))
        if (
            t_ego_arr + self.config.intersection_arrival_margin_s <= t_sv_arr
            and d_sv_to_conflict >= 0.75 * d_stop_comfortable
        ):
            return ("intersection_sv_yields", t_ego_arr, t_sv_arr, min_dist, min_idx)

        # Otherwise crossing vehicle arrives first or simultaneously -> ego must yield!
        return ("lead_or_cutin_ego_yields", t_ego_arr, t_sv_arr, min_dist, min_idx)

    def _apply_yielding_kinematics(
        self,
        mode: ModePrediction,
        ego_poses: Sequence[EgoPose],
        dt: float,
        conflict_step: int,
        relation: str,
    ) -> ModePrediction:
        """Apply physically bounded IDM/yielding deceleration & far-field corridor damping."""
        tr = mode.trajectory.copy()
        cov = mode.covariance.copy()
        t_len = tr.shape[0]
        if t_len < 2:
            return mode

        # Initial travel direction from mode trajectory
        vx0, vy0 = float(tr[0, 1]), float(tr[0, 4])
        v0 = math.hypot(vx0, vy0)
        if v0 < 0.2:
            return mode
        ux, uy = vx0 / v0, vy0 / v0

        # Compute gentle yielding deceleration bounded by max_comfortable_yield_decel_mps2
        if relation == "follower_yields":
            # Target matching ego's speed minus gentle margin so follower never rear-ends ego
            v_ego_ref = float(ego_poses[min(conflict_step, len(ego_poses) - 1)].v_mps)
            t_target = max(conflict_step * dt, dt)
            req_decel = max(0.0, (v0 - max(0.0, v_ego_ref * 0.90)) / t_target)
            decel = min(max(req_decel, 1.0), self.config.max_comfortable_yield_decel_mps2)
        else:
            # Intersection yielding: slow smoothly before conflict zone
            t_target = max((conflict_step - 1) * dt, dt)
            decel = min(max(v0 / max(t_target, 1.0), 1.2), self.config.max_comfortable_yield_decel_mps2)

        # Integrate yielded trajectory along original path tangent (preserving lane geometry)
        cur_x, cur_y = float(tr[0, 0]), float(tr[0, 3])
        cur_v = v0
        for k in range(1, t_len):
            t_k = k * dt
            # Smoothly transition to yielding speed while respecting ego headway if follower
            next_v = max(0.0, cur_v - decel * dt)
            if relation == "follower_yields" and k < len(ego_poses):
                v_ego_k = float(ego_poses[k].v_mps)
                dist_to_ego = math.hypot(ego_poses[k].x - cur_x, ego_poses[k].y - cur_y)
                min_gap = self.ego_geom.length_m + self.config.desired_standstill_gap_m + self.config.desired_following_headway_s * next_v
                if dist_to_ego > min_gap + 3.0:
                    next_v = min(v0, max(next_v, v_ego_k))

            # Blend direction from open-loop step tangent to stay on curved lane centerlines
            dx_ol = float(mode.trajectory[k, 0] - mode.trajectory[k - 1, 0])
            dy_ol = float(mode.trajectory[k, 3] - mode.trajectory[k - 1, 3])
            step_ol = math.hypot(dx_ol, dy_ol)
            if step_ol > 1e-3:
                dir_x, dir_y = dx_ol / step_ol, dy_ol / step_ol
            else:
                dir_x, dir_y = ux, uy

            ds = 0.5 * (cur_v + next_v) * dt
            cur_x += ds * dir_x
            cur_y += ds * dir_y
            a_step = (next_v - cur_v) / max(dt, 1e-3)
            cur_v = next_v

            tr[k, 0] = cur_x
            tr[k, 1] = cur_v * dir_x
            tr[k, 2] = a_step * dir_x
            tr[k, 3] = cur_y
            tr[k, 4] = cur_v * dir_y
            tr[k, 5] = a_step * dir_y

            # Preserve full open-loop covariance in near field (<= 1.2 s);
            # apply congruence transform D @ cov @ D^T in far field so 6x6 PSD is strictly preserved
            if t_k > self.config.near_horizon_preserve_s:
                sp_x = math.sqrt(self.config.yielding_cov_damping_far)
                sy_var = max(float(cov[k, 3, 3]), 1e-8)
                target_sy_var = min(sy_var * self.config.yielding_cov_damping_far, self.config.lane_corridor_cov_cap_m2)
                sp_y = math.sqrt(max(target_sy_var / sy_var, 1e-4))
                d_mat = np.diag([sp_x, 1.0, 1.0, sp_y, 1.0, 1.0])
                c_new = d_mat @ cov[k] @ d_mat.T
                cov[k] = 0.5 * (c_new + c_new.T)

        return ModePrediction(
            mode_id=mode.mode_id,
            probability=mode.probability,
            trajectory=tr,
            covariance=cov,
            covariance_semantics=mode.covariance_semantics,
            validity=mode.validity,
            is_calibrated=mode.is_calibrated,
        )

    def _damp_far_field_independent_spread(
        self,
        mode: ModePrediction,
        dt: float,
        strict_lane_corridor: bool = False,
    ) -> ModePrediction:
        """Bound lateral ellipse overflow into adjacent lanes via PSD-preserving congruence."""
        if mode.mode_id not in (BehaviorMode.LANE_KEEPING, BehaviorMode.YIELDING, BehaviorMode.DECELERATION):
            return mode
        cov = mode.covariance.copy()
        lat_cap = 0.14 if strict_lane_corridor else 0.45  # sigma_lat <= 0.37 m (2.45s = 0.91 m) stays in lane
        lon_cap = 1.40 if strict_lane_corridor else 1.80
        start_s = 0.30 if strict_lane_corridor else self.config.near_horizon_preserve_s
        for k in range(1, cov.shape[0]):
            if k * dt > start_s:
                cov_xy = 0.5 * (cov[k][[0, 3], :][:, [0, 3]] + cov[k][[0, 3], :][:, [0, 3]].T)
                eigvals, eigvecs = np.linalg.eigh(cov_xy)
                e0 = max(float(eigvals[0]), 1e-8)
                e1 = max(float(eigvals[1]), 1e-8)
                s0 = math.sqrt(min(e0, lat_cap) / e0)
                s1 = math.sqrt(min(e1, lon_cap) / e1)
                if s0 < 0.9999 or s1 < 0.9999:
                    m2 = eigvecs @ np.diag([s0, s1]) @ eigvecs.T
                    t6 = np.eye(6, dtype=np.float64)
                    t6[0, 0] = m2[0, 0]
                    t6[0, 3] = m2[0, 1]
                    t6[3, 0] = m2[1, 0]
                    t6[3, 3] = m2[1, 1]
                    c_new = t6 @ cov[k] @ t6.T
                    cov[k] = 0.5 * (c_new + c_new.T)
        return ModePrediction(
            mode_id=mode.mode_id,
            probability=mode.probability,
            trajectory=mode.trajectory,
            covariance=cov,
            covariance_semantics=mode.covariance_semantics,
            validity=mode.validity,
            is_calibrated=mode.is_calibrated,
        )

    def predict_conditional(
        self,
        open_loop_pred: AgentPrediction,
        sv_state: AgentState,
        ego_poses: Sequence[EgoPose],
    ) -> tuple[AgentPrediction, CounterfactualInteractionDetail]:
        """Compute ego-plan-conditioned ``AgentPrediction`` and interaction diagnostic detail."""
        if (
            open_loop_pred.prediction_status == PredictionStatus.INVALID
            or len(open_loop_pred.modes) == 0
            or len(ego_poses) < 2
        ):
            return open_loop_pred, CounterfactualInteractionDetail(
                open_loop_pred.agent_id, "independent", False, 0.0, 0.0, 1e6, 0.0
            )

        dt = float(open_loop_pred.time_grid[1] - open_loop_pred.time_grid[0])
        map_mode = max(open_loop_pred.modes, key=lambda m: m.probability)
        relation, t_ego, t_sv, min_dist, conflict_idx = self._analyze_spatio_temporal_relation(
            ego_poses, sv_state, map_mode.trajectory
        )

        old_yield_p = sum(
            m.probability
            for m in open_loop_pred.modes
            if m.mode_id in (BehaviorMode.YIELDING, BehaviorMode.DECELERATION)
        )

        # Case A: Lead vehicle / forward cut-in / crossing vehicle with ROW -> ZERO dilution of safety!
        if relation == "lead_or_cutin_ego_yields":
            return open_loop_pred, CounterfactualInteractionDetail(
                open_loop_pred.agent_id, relation, False, round(t_ego, 3), round(t_sv, 3), round(min_dist, 3), 0.0
            )

        # Case B: Ego actively brakes beside adjacent-lane car -> boost cut-in lane-change probability
        if relation == "ego_yields_inviting_cutin":
            raw_w = np.array([m.probability for m in open_loop_pred.modes], dtype=np.float64)
            for idx, m in enumerate(open_loop_pred.modes):
                if m.mode_id in (BehaviorMode.LANE_CHANGE_LEFT, BehaviorMode.LANE_CHANGE_RIGHT):
                    raw_w[idx] *= self.config.ego_yield_cutin_boost
            raw_w /= max(float(np.sum(raw_w)), 1e-12)
            new_modes = tuple(
                ModePrediction(
                    m.mode_id, float(raw_w[i]), m.trajectory, m.covariance,
                    m.covariance_semantics, m.validity, m.is_calibrated,
                )
                for i, m in enumerate(open_loop_pred.modes)
            )
            new_yield_p = sum(
                m.probability for m in new_modes if m.mode_id in (BehaviorMode.YIELDING, BehaviorMode.DECELERATION)
            )
            pred_out = AgentPrediction(
                open_loop_pred.agent_id, open_loop_pred.prediction_timestamp, open_loop_pred.valid_until_timestamp,
                open_loop_pred.time_grid.copy(), open_loop_pred.coordinate_frame, open_loop_pred.prediction_source,
                open_loop_pred.prediction_status, open_loop_pred.confidence_semantics, new_modes,
                open_loop_pred.disagreement, open_loop_pred.auxiliary_imm_modes, open_loop_pred.failure_reason,
            )
            return pred_out, CounterfactualInteractionDetail(
                open_loop_pred.agent_id, relation, False, round(t_ego, 3), round(t_sv, 3),
                round(min_dist, 3), round(new_yield_p - old_yield_p, 4),
            )

        # Case C: Non-interacting or steady parallel adjacent-lane vehicle -> respect lane corridor
        if relation in ("independent", "parallel_adjacent_lane"):
            strict = relation == "parallel_adjacent_lane"
            new_modes = tuple(
                self._damp_far_field_independent_spread(m, dt, strict_lane_corridor=strict)
                for m in open_loop_pred.modes
            )
            pred_out = AgentPrediction(
                open_loop_pred.agent_id, open_loop_pred.prediction_timestamp, open_loop_pred.valid_until_timestamp,
                open_loop_pred.time_grid.copy(), open_loop_pred.coordinate_frame, open_loop_pred.prediction_source,
                open_loop_pred.prediction_status, open_loop_pred.confidence_semantics, new_modes,
                open_loop_pred.disagreement, open_loop_pred.auxiliary_imm_modes, open_loop_pred.failure_reason,
            )
            return pred_out, CounterfactualInteractionDetail(
                open_loop_pred.agent_id, relation, False, round(t_ego, 3), round(t_sv, 3), round(min_dist, 3), 0.0
            )

        # Case D: Follower behind ego or late-arriving crossing vehicle -> Bayesian counterfactual yielding
        t_common = min(len(ego_poses), open_loop_pred.modes[0].trajectory.shape[0])
        ego_xy = np.array([[p.x, p.y] for p in ego_poses[:t_common]], dtype=np.float64)

        log_w = np.log(np.clip([m.probability for m in open_loop_pred.modes], 1e-12, 1.0))
        updated_modes: list[ModePrediction] = []
        for idx, m in enumerate(open_loop_pred.modes):
            sv_xy = m.trajectory[:t_common, [0, 3]]
            d_min_m = float(np.min(np.linalg.norm(ego_xy - sv_xy, axis=-1)))
            if m.mode_id in (BehaviorMode.YIELDING, BehaviorMode.DECELERATION):
                # Boost yielding/deceleration posterior & compute physically feasible yielding rollout
                log_w[idx] += 0.85
                updated_modes.append(self._apply_yielding_kinematics(m, ego_poses, dt, conflict_idx, relation))
            elif m.mode_id == BehaviorMode.LANE_KEEPING:
                # Follower lane-keeping adapts headway to ego
                updated_modes.append(self._apply_yielding_kinematics(m, ego_poses, dt, conflict_idx, relation))
            else:
                # Penalize aggressive colliding modes (e.g. follower accelerating into ego rear)
                if d_min_m < self.config.conflict_distance_m:
                    conflict_pen = (self.config.conflict_distance_m - d_min_m) / self.config.conflict_distance_m
                    log_w[idx] -= self.config.reweight_beta * conflict_pen
                updated_modes.append(m)

        # Stable softmax normalization
        log_w -= float(np.max(log_w))
        weights = np.exp(log_w)
        weights /= max(float(np.sum(weights)), 1e-12)

        final_modes = tuple(
            ModePrediction(
                m.mode_id, float(weights[i]), m.trajectory, m.covariance,
                m.covariance_semantics, m.validity, m.is_calibrated,
            )
            for i, m in enumerate(updated_modes)
        )
        new_yield_p = sum(
            m.probability for m in final_modes if m.mode_id in (BehaviorMode.YIELDING, BehaviorMode.DECELERATION)
        )
        pred_out = AgentPrediction(
            open_loop_pred.agent_id, open_loop_pred.prediction_timestamp, open_loop_pred.valid_until_timestamp,
            open_loop_pred.time_grid.copy(), open_loop_pred.coordinate_frame, open_loop_pred.prediction_source,
            open_loop_pred.prediction_status, open_loop_pred.confidence_semantics, final_modes,
            open_loop_pred.disagreement, open_loop_pred.auxiliary_imm_modes, open_loop_pred.failure_reason,
        )
        return pred_out, CounterfactualInteractionDetail(
            open_loop_pred.agent_id, relation, True, round(t_ego, 3), round(t_sv, 3),
            round(min_dist, 3), round(new_yield_p - old_yield_p, 4),
        )
