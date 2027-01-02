#include "isa_mpc/integration/planning_integration.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

#ifdef ISA_MPC_HAS_OPENMP
#include <omp.h>
#endif

namespace isa_mpc {

MINCOConstraintBundle DynamicMINCOAdapter::build_constraints(
    const std::vector<EgoPose>& ref_poses,
    const std::vector<SafetyOccupancy>& occupancies,
    double now) const {
  if (ref_poses.size() < 2) throw std::invalid_argument("DynamicMINCOAdapter requires >= 2 poses");

  const std::size_t t_len = ref_poses.size();
  const double t0 = ref_poses[0].timestamp;

  MINCOConstraintBundle bundle;
  bundle.timestamp = now;
  bundle.valid_until_timestamp = now + 0.64;
  bundle.max_speed_profile_mps.assign(t_len, std::max(default_cruise_limit_mps_, 0.0));

  for (const auto& occ : occupancies) {
    if (!occ.validity || now > occ.valid_until_timestamp) {
      throw std::runtime_error("DynamicMINCOAdapter refused expired/invalid occupancy");
    }
    bundle.valid_until_timestamp = std::min(bundle.valid_until_timestamp, occ.valid_until_timestamp);
  }

  const double ego_half_w = 0.5 * geom_.width_m;
  const double ego_inflation = ego_half_w + geom_.localization_margin_m + extra_safety_margin_m_;
  const double front_reach = geom_.rear_axle_to_front_bumper_m();

  for (const auto& occ : occupancies) {
    const std::size_t t_common = std::min(t_len, occ.occupancy_polygons.size());
    for (std::size_t idx = 0; idx < t_common; ++idx) {
      const auto& poly = occ.occupancy_polygons[idx];
      double cx = 0.0, cy = 0.0;
      for (const auto& v : poly) {
        cx += v.x;
        cy += v.y;
      }
      cx /= static_cast<double>(poly.size());
      cy /= static_cast<double>(poly.size());

      const double vx = ref_poses[idx].x - cx;
      const double vy = ref_poses[idx].y - cy;
      const double dist = std::hypot(vx, vy);
      if (dist > activation_distance_m_) continue;

      Vec2 normal = (dist < 1e-6) ? Vec2{-1.0, 0.0} : Vec2{vx / dist, vy / dist};
      double obs_support = -std::numeric_limits<double>::infinity();
      for (const auto& v : poly) {
        obs_support = std::max(obs_support, v.x * normal.x + v.y * normal.y);
      }
      bundle.halfplanes.push_back({
          static_cast<int>(idx),
          ref_poses[idx].timestamp - t0,
          occ.agent_id,
          occ.mode_id,
          occ.mode_probability,
          normal,
          obs_support + ego_inflation,
      });

      const AABB2D& box = occ.polygon_aabbs[idx];
      const double ego_y = ref_poses[idx].y;
      const double ego_x = ref_poses[idx].x;
      if (box.min_y - ego_half_w <= ego_y && ego_y <= box.max_y + ego_half_w && box.min_x > ego_x) {
        const double gap = std::max(box.min_x - (ego_x + front_reach), 0.0);
        bundle.max_speed_profile_mps[idx] = std::min(bundle.max_speed_profile_mps[idx], gap / 1.8);
      }
    }
  }
  return bundle;
}

OTMPCCorrectionResult OTMPCAdapter::optimize_or_refine(
    const DynamicEgoState& initial_state,
    const std::vector<EgoPose>& nominal_poses,
    const std::vector<double>& nominal_steers_rad,
    const std::vector<SafetyOccupancy>& occupancies,
    double now,
    double mu_friction,
    std::optional<double> y_min_curb,
    std::optional<double> y_max_curb) const {
  const double dt = nominal_poses[1].timestamp - nominal_poses[0].timestamp;
  const std::size_t n_steps = nominal_poses.size() - 1;

  const EgoSweptEnvelope nom_env = env_builder_.build(nominal_poses, true);
  const InteractionSafetyReport nom_rep =
      evaluator_.evaluate(nom_env, occupancies, now, mu_friction, y_min_curb, y_max_curb);
  if (nom_rep.is_safe) {
    return {false, true, 0.0, nominal_poses, nom_rep, "nominal_trajectory_safe"};
  }

  const auto [a_brake_max, _] = dyn_.min_stopping_distance(initial_state.vx, mu_friction);
  OTMPCCorrectionResult last_res;

  for (double frac : decel_fractions_) {
    const double decel = -frac * a_brake_max;
    const double steer_scale = (!nom_rep.dynamic_report.feasible && mu_friction < 0.5) ? 0.75 : 1.0;
    std::vector<double> ax_cmds(n_steps, decel);
    std::vector<double> steers(n_steps);
    for (std::size_t i = 0; i < n_steps; ++i) steers[i] = nominal_steers_rad[i] * steer_scale;

    const auto cand_states = dyn_.rollout(initial_state, ax_cmds, steers, dt, mu_friction);
    std::vector<EgoPose> cand_poses;
    cand_poses.reserve(cand_states.size());
    for (const auto& st : cand_states) cand_poses.push_back(st.to_ego_pose());

    const EgoSweptEnvelope cand_env = env_builder_.build(cand_poses, true);
    const InteractionSafetyReport cand_rep =
        evaluator_.evaluate(cand_env, occupancies, now, mu_friction, y_min_curb, y_max_curb);

    if (cand_rep.is_safe) {
      return {true, true, decel, std::move(cand_poses), cand_rep, "otmpc_braking_refinement_safe"};
    }
    last_res = {true, false, decel, std::move(cand_poses), cand_rep,
                "otmpc_exhausted_defer_to_safety_manager_mrm"};
  }
  return last_res;
}

RuntimeHealthReport GaeaRTSafetyManager::check_health(
    const std::vector<AgentPrediction>& predictions,
    const std::vector<SafetyOccupancy>& occupancies,
    double now,
    double elapsed_ms) const {
  RuntimeHealthReport h;
  h.elapsed_ms = elapsed_ms;
  if (!std::isfinite(elapsed_ms) || elapsed_ms > cfg_.deadline_ms) {
    h.deadline_exceeded = true;
    h.issues.push_back("deadline_exceeded");
  }
  for (const auto& pred : predictions) {
    if (pred.status == PredictionStatus::INVALID) {
      h.invalid_predictions = true;
      h.issues.push_back("invalid_prediction:" + pred.agent_id);
    }
    if (pred.is_expired(now)) {
      h.expired_inputs = true;
      h.issues.push_back("expired_prediction:" + pred.agent_id);
    }
  }
  for (const auto& occ : occupancies) {
    if (!occ.validity || now > occ.valid_until_timestamp) {
      h.expired_inputs = true;
      h.issues.push_back("expired_occupancy:" + occ.agent_id);
    }
  }
  h.healthy = !(h.deadline_exceeded || h.expired_inputs || h.invalid_predictions);
  return h;
}

std::vector<EgoPose> GaeaRTSafetyManager::generate_mrm(const DynamicEgoState& initial_state,
                                                       int n_steps, double dt,
                                                       double mu_friction, bool emergency) const {
  const auto [a_max, _] = dyn_.min_stopping_distance(initial_state.vx, mu_friction);
  const double decel = emergency ? -a_max : (-cfg_.mrm_gentle_decel_ratio * a_max);
  std::vector<double> ax_cmds(static_cast<std::size_t>(std::max(n_steps, 1)), decel);
  std::vector<double> steers(static_cast<std::size_t>(std::max(n_steps, 1)), 0.0);
  const auto states = dyn_.rollout(initial_state, ax_cmds, steers, dt, mu_friction);
  std::vector<EgoPose> poses;
  poses.reserve(states.size());
  for (const auto& s : states) poses.push_back(s.to_ego_pose());
  return poses;
}

SafetyArbitrationResult GaeaRTSafetyManager::arbitrate(
    const DynamicEgoState& initial_state,
    const OTMPCCorrectionResult* otmpc_result,
    const std::vector<AgentPrediction>& predictions,
    const std::vector<SafetyOccupancy>& occupancies,
    double now,
    double elapsed_ms,
    double dt,
    int horizon_steps,
    double mu_friction) const {
  RuntimeHealthReport h = check_health(predictions, occupancies, now, elapsed_ms);
  std::vector<std::string> reasons = h.issues;

  if (!h.healthy || otmpc_result == nullptr) {
    if (otmpc_result == nullptr) reasons.push_back("missing_otmpc_result");
    return {
        SafetyAction::TRIGGER_MRM_DECEL_IN_LANE,
        true,
        generate_mrm(initial_state, horizon_steps, dt, mu_friction, false),
        std::move(h),
        std::move(reasons),
    };
  }

  if (otmpc_result->correction_succeeded && otmpc_result->safety_report.is_safe) {
    const SafetyAction act = otmpc_result->was_corrected ? SafetyAction::EXECUTE_OTMPC_CORRECTED
                                                         : SafetyAction::EXECUTE_NOMINAL;
    reasons.push_back(otmpc_result->reason);
    return {act, false, otmpc_result->trajectory, std::move(h), std::move(reasons)};
  }

  for (const auto& r : otmpc_result->safety_report.failure_reasons) reasons.push_back(r);
  const bool is_emerg = otmpc_result->safety_report.any_collision &&
                        otmpc_result->safety_report.earliest_conflict_time_s.has_value() &&
                        otmpc_result->safety_report.earliest_conflict_time_s.value() <=
                            cfg_.emergency_conflict_horizon_s;
  return {
      is_emerg ? SafetyAction::TRIGGER_MRM_EMERGENCY_STOP : SafetyAction::TRIGGER_MRM_DECEL_IN_LANE,
      true,
      generate_mrm(initial_state, static_cast<int>(otmpc_result->trajectory.size()) - 1, dt,
                   mu_friction, is_emerg),
      std::move(h),
      std::move(reasons),
  };
}

MultiAgentBatchResult run_multi_agent_layer1_layer2(
    std::vector<BayesianIMMFilter>& filters,
    const std::vector<AgentState>& current_states,
    const MultiModalOccupancyBuilder& occ_builder,
    double now,
    bool enable_parallel) {
  const std::size_t n = current_states.size();
  MultiAgentBatchResult res;
  res.predictions.resize(n);
  std::vector<std::vector<SafetyOccupancy>> per_agent_occ(n);

  const auto t1_start = std::chrono::steady_clock::now();
#ifdef ISA_MPC_HAS_OPENMP
#pragma omp parallel for schedule(static) if (enable_parallel && n >= 2)
#endif
  for (std::size_t i = 0; i < n; ++i) {
    res.predictions[i] = filters[i].update_and_predict(current_states[i]);
  }
  const auto t1_end = std::chrono::steady_clock::now();
  res.layer1_ms = std::chrono::duration<double, std::milli>(t1_end - t1_start).count();

  const auto t2_start = std::chrono::steady_clock::now();
#ifdef ISA_MPC_HAS_OPENMP
#pragma omp parallel for schedule(static) if (enable_parallel && n >= 2)
#endif
  for (std::size_t i = 0; i < n; ++i) {
    per_agent_occ[i] = occ_builder.build(res.predictions[i], current_states[i], now);
  }
  // Deterministic ordered merge across agents
  for (std::size_t i = 0; i < n; ++i) {
    for (auto& occ : per_agent_occ[i]) res.occupancies.push_back(std::move(occ));
  }
  const auto t2_end = std::chrono::steady_clock::now();
  res.layer2_ms = std::chrono::duration<double, std::milli>(t2_end - t2_start).count();
  return res;
}

}  // namespace isa_mpc
